"""COPLE lexical prompt optimization.

COPLE (Combinatorial Optimization for Prompt Lexical Enhancement) searches
small lexical neighborhoods of the task instructions.  This module contains
three pieces of the implementation:

``CopleInfluentialTokens``
    Ranks the words in every task instruction by the absolute change in
    proxy loss caused by deleting that word.

``CopleOptimizer``
    Generates masked-language-model substitutions, filters them by an L2
    distance constraint, and samples joint substitutions without enumerating
    the whole Cartesian product.

``COPLE``
    Integrates the two components with :class:`PromptAlgorithm`.  The first
    optimization iteration uses the most influential word of every task, the
    second uses the next word, and so on.  Only the best sampled joint
    substitution is accepted when it strictly improves proxy loss.

COPLE operates on whole words instead of tokenizer subword units.  Word spans
are extracted with a character-level pattern, so masking, deletion, and
substitution change exactly the target word while every other whitespace,
punctuation, and symbol in the instruction stays untouched.  The
masked-language model and embedding function remain lazy and injectable; a
normal run uses ``roberta-base``, while applications can provide
``candidate_generator`` and ``embedding_fn`` callbacks.  A Transformers
tokenizer is still required to encode masked instructions for the MLM.
"""

from __future__ import annotations

import heapq
import json
import math
import os
import random
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from difflib import SequenceMatcher
from typing import Any, ClassVar, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from concurry import ProgressBar

from morphic import Typed, validate
from morphic.typed import format_exception_msg
from pydantic import Field, PrivateAttr
from transformers import AutoModelForMaskedLM, AutoTokenizer, PreTrainedTokenizerBase

from ..data_input import Dataset
from ..data_structures import (
    Batch,
    NumericFeedback,
    OptimizerResult,
    Task,
    TextGradient,
    TextualFeedback,
)
from ..gradient_computer import GradientComputer
from ..loss_computer import LossComputer
from ..observability import ObservabilityManager, suppress_litellm_logging_noise
from ..prompt_algorithm import PromptAlgorithm, should_evaluate_at_step
from ..prompt_optimizer import PromptOptimizer
from ..prompt_template import PromptTemplate
from ..task_predictor import TaskPredictor


# ---------------------------------------------------------------------------
# Shared lexical/prompt helpers
# ---------------------------------------------------------------------------
def _require_tokenizer(tokenizer: Any) -> PreTrainedTokenizerBase:
    """Validate and return a tokenizer loaded through Transformers."""

    if not isinstance(tokenizer, PreTrainedTokenizerBase):
        raise TypeError(
            "COPLE requires a Transformers tokenizer returned by "
            "AutoTokenizer.from_pretrained()."
        )
    return tokenizer


# Whole words are maximal runs of Unicode letters or digits.  Punctuation,
# symbols, and whitespace are deliberately excluded from word spans so that
# masking or replacing a span never touches surrounding characters.
_WORD_SPAN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)


def _word_spans(text: str) -> List[Tuple[int, int]]:
    """Return zero-based ``(start, end)`` character spans of whole words.

    A word is a maximal run of Unicode letters or digits.  Punctuation,
    symbols, and whitespace belong to no span, so replacing a span leaves
    every surrounding character untouched.
    """

    return [
        (match.start(), match.end())
        for match in _WORD_SPAN_PATTERN.finditer(text)
    ]


def _replace_word(
    text: str,
    position: int,
    replacement: str,
    spans: Sequence[Tuple[int, int]],
) -> str:
    """Replace one whole word span; an empty replacement deletes the word.

    ``position`` is a zero-based index into ``spans``.  The replacement text
    is spliced between the unchanged characters before and after the span,
    so whitespace and punctuation are always preserved exactly.
    """

    if position < 0 or position >= len(spans):
        raise IndexError(
            f"COPLE word position {position} is out of range for an "
            f"instruction with {len(spans)} word(s)."
        )
    start, end = spans[position]
    return text[:start] + replacement + text[end:]


def _prompt_with_instructions(
    prompt: PromptTemplate,
    instructions: Mapping[str, str],
) -> PromptTemplate:
    """Copy ``prompt`` while replacing only its instruction mapping."""

    updated_tasks: List[Task] = []
    for task in prompt.tasks:
        updated_tasks.append(
            Task(
                task_name=task.task_name,
                task_description=task.task_description,
                task_instruction=instructions[task.task_name],
                gt_col=task.gt_col,
            )
        )

    return PromptTemplate(
        skeleton=prompt.skeleton,
        tasks=updated_tasks,
        instruction=dict(instructions),
        input_col_labels=prompt.input_col_labels,
        task_output_formats=prompt.task_output_formats,
        task_output_mappings=prompt.task_output_mappings,
    )


def _l2_distance(first: Sequence[float], second: Sequence[float]) -> float:
    """Compute finite-vector L2 distance with NumPy."""

    first_array = np.asarray(first, dtype=np.float64)
    second_array = np.asarray(second, dtype=np.float64)
    if first_array.shape != second_array.shape:
        raise ValueError(
            "CopleOptimizer embedding vectors must have the same shape: "
            f"got {first_array.shape} and {second_array.shape}."
        )
    if first_array.ndim != 1:
        raise ValueError(
            "CopleOptimizer embedding vectors must be one-dimensional; "
            f"got {first_array.ndim} dimensions."
        )
    if not np.all(np.isfinite(first_array)) or not np.all(
        np.isfinite(second_array)
    ):
        raise ValueError("CopleOptimizer embedding vectors must be finite.")

    distance = float(np.linalg.norm(first_array - second_array, ord=2))
    if not math.isfinite(distance):
        raise ValueError(
            f"CopleOptimizer received a non-finite L2 distance: {distance!r}."
        )
    return distance


# ---------------------------------------------------------------------------
# Influence analysis
# ---------------------------------------------------------------------------


class CopleInfluentialTokens(Typed):
    """Find influential word positions for each task instruction.

    For task ``j`` and word position ``i`` this class computes

    ``abs(loss(prompt) - loss(prompt with task-j word-i deleted))``.

    The returned positions are zero-based Python word positions sorted in
    decreasing influence.  Ties are resolved by the original position so
    that the result is deterministic.  The ranking is computed once for the
    initial prompt and is not recomputed after substitutions.

    ``evaluate_loss`` is intentionally a callback rather than a dependency on
    a particular predictor/loss implementation.  It may return either:

    - ``Mapping[str, NumericFeedback]`` for all task feedback, or
    - one ``NumericFeedback`` when the callback accepts ``task_name`` and
      evaluates one task at a time.

    This makes the class useful independently of the full training loop while
    preserving metric direction and metadata in the ranking implementation.
    """

    _heaps: Dict[str, List[Tuple[float, int]]] = PrivateAttr(default_factory=dict)
    _influences: Dict[str, Dict[int, float]] = PrivateAttr(default_factory=dict)

    @property
    def heaps(self) -> Dict[str, List[Tuple[float, int]]]:
        """Return a copy of the per-task min-heaps.

        Heap priorities are stored as negative influence values because
        ``heapq`` is a min-heap.  Consumers normally want
        :attr:`influential_tokens`, which is already sorted in descending
        influence order.
        """

        return {task_name: list(heap) for task_name, heap in self._heaps.items()}

    # Structure:
    #   _heaps[task_name] = [(-influence, token_position), ...]
    #   _influences[task_name][token_position] = influence
    # The heap is useful for priority-queue operations; the mapping is the
    # readable source of truth used to produce ``influential_tokens``.

    @property
    def influences(self) -> Dict[str, Dict[int, float]]:
        """Return ``task_name -> word_position -> influence``."""

        return {
            task_name: dict(position_to_value)
            for task_name, position_to_value in self._influences.items()
        }

    @property
    def influential_tokens(self) -> Dict[str, List[int]]:
        """Return positions in decreasing influence order for every task."""

        result: Dict[str, List[int]] = {}
        for task_name, position_to_value in self._influences.items():
            result[task_name] = [
                position
                for position, _ in sorted(
                    position_to_value.items(),
                    key=lambda item: (-item[1], item[0]),
                )
            ]
        return result

    @staticmethod
    def _coerce_loss(value: NumericFeedback, *, task_name: str) -> float:
        """Convert numeric feedback into a lower-is-better scalar loss."""

        if not isinstance(value, NumericFeedback):
            raise TypeError(
                "CopleInfluentialTokens evaluator must return NumericFeedback "
                f"for task {task_name!r}; got {type(value).__name__}."
            )

        # NumericFeedback is normally a score, so orient it as a loss.
        result = -float(value.normalized_score)
        if not math.isfinite(result):
            raise ValueError(
                f"CopleInfluentialTokens evaluator returned a non-finite loss "
                f"for task {task_name!r}: {result!r}."
            )
        return result

    @classmethod
    def _evaluate_prompt_losses(
        cls,
        *,
        prompt: PromptTemplate,
        tasks: Sequence[Task],
        evaluate_loss: Callable[..., Any],
    ) -> Dict[str, float]:
        """Evaluate a prompt using callbacks that return NumericFeedback."""

        # Prefer one callback invocation that returns all task feedback.  This
        # is important for COPLE because one forward pass can score all tasks.
        all_result: Any = None
        all_result_available = False
        try:
            all_result = evaluate_loss(prompt)
            all_result_available = True
        except TypeError:
            # The callback may require ``task_name``.  Retry below per task.
            all_result_available = False

        if all_result_available and isinstance(all_result, Mapping):
            losses: Dict[str, float] = {}
            for task in tasks:
                if task.task_name not in all_result:
                    raise ValueError(
                        "CopleInfluentialTokens evaluator omitted task "
                        f"{task.task_name!r}; available keys: "
                        f"{list(all_result.keys())}."
                    )
                losses[task.task_name] = cls._coerce_loss(
                    all_result[task.task_name], task_name=task.task_name
                )
            return losses

        if all_result_available and len(tasks) == 1:
            task_name = tasks[0].task_name
            return {task_name: cls._coerce_loss(all_result, task_name=task_name)}

        losses: Dict[str, float] = {}
        for task in tasks:
            try:
                value = evaluate_loss(prompt, task_name=task.task_name)
            except TypeError:
                try:
                    value = evaluate_loss(prompt, task.task_name)
                except TypeError as exc:
                    if all_result_available and len(tasks) == 1:
                        value = all_result
                    else:
                        raise TypeError(
                            "CopleInfluentialTokens evaluate_loss must accept "
                            "(prompt), (prompt, task_name), or "
                            "(prompt, task_name=...)."
                        ) from exc
            if isinstance(value, Mapping):
                if task.task_name not in value:
                    raise ValueError(
                        "CopleInfluentialTokens evaluator omitted task "
                        f"{task.task_name!r}; available keys: {list(value.keys())}."
                    )
                value = value[task.task_name]
            losses[task.task_name] = cls._coerce_loss(
                value, task_name=task.task_name
            )
        return losses

    def find_influential_tokens(
        self,
        *,
        prompt: PromptTemplate,
        tasks: Sequence[Task],
        evaluate_loss: Callable[..., Any],
        tokenizer: PreTrainedTokenizerBase,
    ) -> Dict[str, List[int]]:
        """Rank all instruction word positions by deletion influence.

        Args:
            prompt: Initial prompt whose per-task instructions are analyzed.
            tasks: Tasks whose instructions should be ranked.
            evaluate_loss: Callback returning per-task NumericFeedback.
            tokenizer: Transformers tokenizer retained for COPLE's MLM
                pipeline.  Word positions are character spans, so this method
                only validates the tokenizer and never tokenizes text.

        Returns:
            ``Dict[str, List[int]]`` with zero-based word positions in
            decreasing influence order.
        """

        task_list = list(tasks)
        if len(task_list) == 0:
            self._heaps = {}
            self._influences = {}
            return {}

        baseline_losses = self._evaluate_prompt_losses(
            prompt=prompt,
            tasks=task_list,
            evaluate_loss=evaluate_loss,
        )

        heaps: Dict[str, List[Tuple[float, int]]] = {}
        influences: Dict[str, Dict[int, float]] = {}
        _require_tokenizer(tokenizer)
        for task in task_list:
            instruction = prompt.instruction[task.task_name]
            spans = _word_spans(instruction)
            task_heap: List[Tuple[float, int]] = []
            task_influences: Dict[int, float] = {}

            for position in range(len(spans)):
                masked_instruction = _replace_word(
                    instruction, position, "", spans
                )
                masked_instructions = dict(prompt.instruction)
                masked_instructions[task.task_name] = masked_instruction
                masked_prompt = _prompt_with_instructions(
                    prompt, masked_instructions
                )

                masked_losses = self._evaluate_prompt_losses(
                    prompt=masked_prompt,
                    tasks=task_list,
                    evaluate_loss=evaluate_loss,
                )
                influence = abs(
                    baseline_losses[task.task_name]
                    - masked_losses[task.task_name]
                )
                if not math.isfinite(influence):
                    raise ValueError(
                        f"CopleInfluentialTokens computed a non-finite influence "
                        f"for task {task.task_name!r}, position {position}."
                    )

                task_influences[position] = influence
                # heapq is a min-heap; negate influence to make the most
                # influential item the first item after sorting.
                heapq.heappush(task_heap, (-influence, position))

            heaps[task.task_name] = task_heap
            influences[task.task_name] = task_influences

        self._heaps = heaps
        self._influences = influences
        return self.influential_tokens


# ---------------------------------------------------------------------------
# Candidate generation and combinatorial sampling
# ---------------------------------------------------------------------------
class CopleOptimizer(PromptOptimizer):
    """Generate constrained lexical substitutions for COPLE.

    This optimizer intentionally does not call an optimizer LLM.  It uses a
    masked language model to propose replacements for one selected word per
    task and filters each replacement using

    ``||embedding(candidate) - embedding(original)||_2 < max_acceptable_distance``.

    For testability, ``candidate_generator`` may return strings, ``(string,
    distance)`` pairs, or a mapping from candidate strings to distances.  If
    it returns strings, ``embedding_fn`` is required when the distance bound
    is finite.  The built-in generator obtains word embeddings from the MLM's
    input embedding matrix.
    """

    aliases: ClassVar[List[str]] = ["cople", "COPLE"]

    # ``num_model_candidates`` is the per-task MLM top-k.  COPLE's global
    # joint-combination budget is the algorithm's inherited ``num_candidates``.
    num_model_candidates: int = Field(default=3, ge=1)
    max_acceptable_distance: float = Field(default=float("inf"), ge=0.0)
    mlm_model_name: str = "roberta-base"
    include_original: bool = True
    include_deletion: bool = True
    random_seed: int = 0

    # These fields are optional dependency-injection seams.  ``Any`` is used
    # because callable objects and model clients are not Pydantic models.
    candidate_generator: Any = None
    embedding_fn: Any = None

    _tokenizer: Optional[PreTrainedTokenizerBase] = PrivateAttr(default=None)
    _mlm_model: Any = PrivateAttr(default=None)
    _loaded_mlm_name: Optional[str] = PrivateAttr(default=None)

    def set_tokenizer(self, tokenizer: PreTrainedTokenizerBase) -> None:
        """Set the Transformers tokenizer used throughout COPLE."""

        tokenizer = _require_tokenizer(tokenizer)
        # Typed instances are frozen, but this is an internal lazy resource,
        # just like ``_mlm_model``.
        self._tokenizer = tokenizer

    def _resolve_tokenizer(
        self,
        *,
        model_name: Optional[str] = None,
    ) -> PreTrainedTokenizerBase:
        """Return the injected or lazily loaded Transformers tokenizer."""

        if self._tokenizer is not None:
            return _require_tokenizer(self._tokenizer)
        tokenizer, model = self._load_mlm(model_name=model_name)
        del model
        return tokenizer

    @staticmethod
    def _clean_mlm_token(token: str) -> str:
        """Convert a tokenizer vocabulary token to replacement text."""

        cleaned = str(token).strip()
        if cleaned.startswith("##"):
            cleaned = cleaned[2:]
        cleaned = cleaned.replace("Ġ", " ").strip()
        return cleaned

    def _load_mlm(self, *, model_name: Optional[str] = None) -> Tuple[Any, Any]:
        """Lazy-load the AutoTokenizer and masked language model."""

        resolved_name = model_name or self.mlm_model_name
        if (
            self._tokenizer is not None
            and self._mlm_model is not None
            and self._loaded_mlm_name == resolved_name
        ):
            return _require_tokenizer(self._tokenizer), self._mlm_model

        try:
            tokenizer = (
                self._tokenizer
                if self._tokenizer is not None
                else AutoTokenizer.from_pretrained(resolved_name)
            )
            model = AutoModelForMaskedLM.from_pretrained(resolved_name)
            model.eval()
        except Exception as exc:
            raise RuntimeError(
                f"CopleOptimizer could not load masked language model "
                f"{resolved_name!r}: {format_exception_msg(exc)}"
            ) from exc

        self._tokenizer = _require_tokenizer(tokenizer)
        self._mlm_model = model
        self._loaded_mlm_name = resolved_name
        return self._tokenizer, model

    def _model_candidates(
        self,
        *,
        masked_instruction: str,
        num_candidates: int,
        model_name: Optional[str] = None,
    ) -> List[Tuple[str, Optional[float]]]:
        """Return top MLM predictions as ``(replacement, distance)`` pairs."""

        tokenizer, model = self._load_mlm(model_name=model_name)
        mask_token = tokenizer.mask_token
        mask_token_id = tokenizer.mask_token_id
        if mask_token is None or mask_token_id is None:
            raise ValueError(
                "CopleOptimizer requires a masked language model tokenizer "
                "with mask_token and mask_token_id."
            )

        encoded = tokenizer(masked_instruction, return_tensors="pt")
        input_ids = encoded["input_ids"]
        mask_locations = (input_ids == mask_token_id).nonzero(as_tuple=False)
        if len(mask_locations) == 0:
            raise ValueError(
                "CopleOptimizer masked instruction does not contain the MLM "
                f"mask token {mask_token!r}: {masked_instruction!r}"
            )
        mask_index = int(mask_locations[0][1])

        try:
            import torch

            with torch.no_grad():
                logits = model(**encoded).logits[0, mask_index]
            top_k = min(int(num_candidates), int(logits.shape[-1]))
            token_ids = torch.topk(logits, k=top_k).indices.tolist()
        except Exception as exc:
            raise RuntimeError(
                "CopleOptimizer failed to obtain masked-token predictions: "
                f"{format_exception_msg(exc)}"
            ) from exc

        candidates: List[Tuple[str, Optional[float]]] = []
        for token_id in token_ids:
            token = tokenizer.convert_ids_to_tokens(int(token_id))
            if isinstance(token, list):
                token = token[0]
            raw_token = str(token)
            # COPLE replaces one complete word with one MLM prediction.
            # Subword continuations (``##...``) and punctuation-only tokens
            # cannot stand in for a whole word, so they are skipped.
            if raw_token.startswith("##"):
                continue
            candidate = self._clean_mlm_token(raw_token)
            if candidate != "" and _WORD_SPAN_PATTERN.fullmatch(candidate):
                candidates.append((candidate, None))
        return candidates

    @staticmethod
    def _normalise_provider_output(raw: Any) -> List[Tuple[str, Optional[float]]]:
        """Normalize supported custom candidate-provider return shapes."""

        if raw is None:
            return []
        if isinstance(raw, Mapping):
            return [(str(candidate), float(distance)) for candidate, distance in raw.items()]
        if isinstance(raw, str):
            return [(raw, None)]

        try:
            items = list(raw)
        except TypeError as exc:
            raise ValueError(
                "CopleOptimizer candidate_generator must return an iterable "
                "of strings, (string, distance) pairs, or a mapping."
            ) from exc

        result: List[Tuple[str, Optional[float]]] = []
        for item in items:
            if isinstance(item, str):
                result.append((item, None))
                continue
            if isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
                if len(item) == 2 and isinstance(item[0], str):
                    distance = None if item[1] is None else float(item[1])
                    result.append((item[0], distance))
                    continue
            raise ValueError(
                "CopleOptimizer candidate_generator returned an unsupported "
                f"candidate item: {item!r}."
            )
        return result

    @staticmethod
    def _call_provider(
        provider: Callable[..., Any],
        *,
        masked_instruction: str,
        position: int,
        original_word: str,
        num_candidates: int,
        task_name: str,
    ) -> Any:
        """Call providers with keyword-rich and positional compatibility."""

        try:
            return provider(
                masked_instruction=masked_instruction,
                position=position,
                original_word=original_word,
                num_candidates=num_candidates,
                task_name=task_name,
            )
        except TypeError:
            try:
                return provider(masked_instruction, position, num_candidates)
            except TypeError:
                return provider(masked_instruction)

    def _embedding_for_text(
        self,
        text: str,
        *,
        embedding_fn: Optional[Callable[[str], Sequence[float]]] = None,
        model_name: Optional[str] = None,
    ) -> Sequence[float]:
        """Get an embedding from an injected function or the MLM matrix."""

        provider = embedding_fn or self.embedding_fn
        if provider is not None:
            vector = provider(text)
            return [float(value) for value in vector]

        tokenizer, model = self._load_mlm(model_name=model_name)
        try:
            import torch

            del torch
            encoded = tokenizer(text, add_special_tokens=False, return_tensors="pt")
            token_ids = encoded["input_ids"][0]
            if int(token_ids.numel()) == 0:
                # A deletion candidate has no token embedding.  Use a zero
                # vector with the same dimension as the MLM input matrix.
                matrix = model.get_input_embeddings().weight
                return [0.0] * int(matrix.shape[-1])
            matrix = model.get_input_embeddings().weight
            vector = matrix[token_ids].mean(dim=0).detach().cpu().tolist()
            return [float(value) for value in vector]
        except Exception as exc:
            raise RuntimeError(
                "CopleOptimizer failed to obtain an MLM embedding: "
                f"{format_exception_msg(exc)}"
            ) from exc

    def _distance_for_candidate(
        self,
        *,
        original_word: str,
        candidate: str,
        explicit_distance: Optional[float],
        max_acceptable_distance: float,
        embedding_fn: Optional[Callable[[str], Sequence[float]]] = None,
        model_name: Optional[str] = None,
    ) -> Optional[float]:
        """Resolve a candidate's L2 distance, returning ``None`` if unknown."""

        if explicit_distance is not None:
            distance = float(explicit_distance)
        elif math.isinf(max_acceptable_distance):
            # No finite bound means no embedding is needed.
            return 0.0
        else:
            try:
                original_vector = self._embedding_for_text(
                    original_word, embedding_fn=embedding_fn, model_name=model_name
                )
                candidate_vector = self._embedding_for_text(
                    candidate, embedding_fn=embedding_fn, model_name=model_name
                )
                distance = _l2_distance(original_vector, candidate_vector)
            except (ImportError, ModuleNotFoundError, RuntimeError, ValueError):
                # An unmeasurable candidate cannot satisfy a finite distance
                # constraint.  The original word is added separately with
                # distance zero, so the search remains valid and safe.
                return None

        if not math.isfinite(distance) or distance < 0:
            return None
        return distance

    def generate_candidates(
        self,
        *,
        current_prompt: Optional[PromptTemplate] = None,
        prompt: Optional[PromptTemplate] = None,
        tasks: Sequence[Task],
        token_positions: Optional[Mapping[str, Optional[int]]] = None,
        influential_tokens: Optional[Mapping[str, List[int]]] = None,
        iteration: int = 0,
        step: Optional[int] = None,
        num_model_candidates: Optional[int] = None,
        max_acceptable_distance: Optional[float] = None,
        candidate_words: Optional[Mapping[str, Sequence[Any]]] = None,
        candidate_generator: Optional[Callable[..., Any]] = None,
        embedding_fn: Optional[Callable[[str], Sequence[float]]] = None,
        mlm_model_name: Optional[str] = None,
        include_deletion: Optional[bool] = None,
        include_original: Optional[bool] = None,
    ) -> Dict[str, List[str]]:
        """Generate filtered replacement words for the selected position.

        Positions index the whole words extracted from each instruction;
        punctuation, symbols, and whitespace are never targeted.  The word's
        character span is masked with the MLM mask token and its replacement
        is spliced back over the same span.

        ``token_positions`` is preferred when the caller has already selected
        a position.  Otherwise the position is read from
        ``influential_tokens[task_name][iteration]``.  ``step`` is accepted as
        a compatibility alias for ``iteration`` and is interpreted as a
        zero-based iteration when supplied.

        The result maps each task to replacement strings.  A task with no
        remaining influential position receives its current instruction as a
        harmless placeholder; callers should preserve that instruction rather
        than replacing a word.
        """

        resolved_prompt = current_prompt or prompt
        if resolved_prompt is None:
            raise ValueError("CopleOptimizer.generate_candidates requires a prompt.")
        if step is not None:
            iteration = step

        tokenizer = self._resolve_tokenizer(model_name=mlm_model_name)
        task_list = list(tasks)
        position_map: Dict[str, Optional[int]] = {
            task.task_name: None for task in task_list
        }
        if token_positions is not None:
            for task in task_list:
                position_map[task.task_name] = token_positions.get(task.task_name)
        elif influential_tokens is not None:
            for task in task_list:
                positions = influential_tokens.get(task.task_name, [])
                if iteration < len(positions):
                    position_map[task.task_name] = positions[iteration]

        top_k = int(
            num_model_candidates
            if num_model_candidates is not None
            else self.num_model_candidates
        )
        if top_k < 1:
            raise ValueError("CopleOptimizer num_model_candidates must be >= 1.")
        max_distance = (
            float(
                max_acceptable_distance
                if max_acceptable_distance is not None
                else self.max_acceptable_distance
            )
        )
        if max_distance < 0 or math.isnan(max_distance):
            raise ValueError(
                "CopleOptimizer max_acceptable_distance must be non-negative."
            )
        deletion_enabled = (
            self.include_deletion
            if include_deletion is None
            else include_deletion
        )
        original_enabled = (
            self.include_original
            if include_original is None
            else bool(include_original)
        )
        provider = candidate_generator or self.candidate_generator

        result: Dict[str, List[str]] = {}
        for task in task_list:
            task_name = task.task_name
            instruction = resolved_prompt.instruction[task_name]
            position = position_map[task_name]
            spans = _word_spans(instruction)
            if position is None:
                result[task_name] = [instruction]
                continue
            if position < 0 or position >= len(spans):
                raise IndexError(
                    f"CopleOptimizer position {position} is out of range for task "
                    f"{task_name!r}, whose instruction has {len(spans)} word(s)."
                )

            word_start, word_end = spans[position]
            original_word = instruction[word_start:word_end]
            mask_token = tokenizer.mask_token
            if mask_token is None:
                raise ValueError(
                    "CopleOptimizer requires a Transformers tokenizer with "
                    "mask_token for candidate generation."
                )
            # Mask exactly the character span of the target word.  All other
            # whitespace, punctuation, and symbols stay untouched.
            masked_instruction = (
                instruction[:word_start] + mask_token + instruction[word_end:]
            )

            if candidate_words is not None and task_name in candidate_words:
                raw_candidates = self._normalise_provider_output(
                    candidate_words[task_name]
                )
            elif provider is not None:
                raw = self._call_provider(
                    provider,
                    masked_instruction=masked_instruction,
                    position=position,
                    original_word=original_word,
                    num_candidates=top_k,
                    task_name=task_name,
                )
                raw_candidates = self._normalise_provider_output(raw)
            else:
                raw_candidates = self._model_candidates(
                    masked_instruction=masked_instruction,
                    num_candidates=top_k,
                    model_name=mlm_model_name,
                )

            filtered: List[str] = []
            seen: set[str] = set()
            if original_enabled:
                filtered.append(original_word)
                seen.add(original_word)

            # ``top_k`` is the final per-task choice budget.  In particular,
            # the original token and deletion (when enabled) count toward the
            # same budget instead of silently expanding the Cartesian pool.
            for candidate, explicit_distance in raw_candidates:
                if len(filtered) >= top_k:
                    break
                candidate_text = str(candidate).strip()
                if candidate_text == original_word or candidate_text in seen:
                    continue
                if candidate_text == "" and not deletion_enabled:
                    continue
                distance = self._distance_for_candidate(
                    original_word=original_word,
                    candidate=candidate_text,
                    explicit_distance=explicit_distance,
                    max_acceptable_distance=max_distance,
                    embedding_fn=embedding_fn,
                    model_name=mlm_model_name,
                )
                # Strictly less than the configured bound, as specified by
                # COPLE.  The original word was already admitted at distance 0.
                if distance is None or distance >= max_distance:
                    continue
                filtered.append(candidate_text)
                seen.add(candidate_text)

            if (
                deletion_enabled
                and "" not in seen
                and len(filtered) < top_k
            ):
                deletion_distance = self._distance_for_candidate(
                    original_word=original_word,
                    candidate="",
                    explicit_distance=None,
                    max_acceptable_distance=max_distance,
                    embedding_fn=embedding_fn,
                    model_name=mlm_model_name,
                )
                if deletion_distance is not None and (
                    math.isinf(max_distance) or deletion_distance < max_distance
                ):
                    filtered.append("")
                    seen.add("")

            # Always leave a valid choice for the coordinate.  The fallback is
            # outside the normal ``m`` alternatives only when every generated
            # alternative was filtered out.
            if len(filtered) == 0:
                filtered = [original_word]
            result[task_name] = filtered

        return result

    @staticmethod
    def sample_combinations(
        candidate_words: Mapping[str, Sequence[str]],
        *,
        num_candidates: int,
        seed: int = 0,
    ) -> List[Dict[str, str]]:
        """Sample at most ``num_candidates`` joint substitutions.

        The method samples Cartesian-product indices directly, so a huge
        product is never materialized merely to choose a small random subset.
        Output order is deterministic for a fixed ``seed`` and mapping order.
        """

        if num_candidates < 1:
            raise ValueError("COPLE num_candidates must be >= 1.")
        task_names = list(candidate_words.keys())
        if len(task_names) == 0:
            return []
        choices: List[List[str]] = []
        for task_name in task_names:
            values = list(candidate_words[task_name])
            if len(values) == 0:
                raise ValueError(
                    f"CopleOptimizer has no candidates for task {task_name!r}."
                )
            choices.append(values)

        total = 1
        for values in choices:
            total *= len(values)
        count = min(total, int(num_candidates))
        rng = random.Random(seed)
        if count == total:
            product_indices = list(range(total))
        else:
            product_indices = rng.sample(range(total), count)

        combinations: List[Dict[str, str]] = []
        for flat_index in product_indices:
            index = flat_index
            selected: List[str] = [""] * len(choices)
            for choice_index in range(len(choices) - 1, -1, -1):
                values = choices[choice_index]
                index, remainder = divmod(index, len(values))
                selected[choice_index] = values[remainder]
            combinations.append(
                {
                    task_name: selected[i]
                    for i, task_name in enumerate(task_names)
                }
            )
        return combinations

    @staticmethod
    def build_candidate_prompt(
        *,
        current_prompt: PromptTemplate,
        token_positions: Mapping[str, Optional[int]],
        replacements: Mapping[str, str],
        tokenizer: PreTrainedTokenizerBase,
    ) -> PromptTemplate:
        """Apply one joint whole-word replacement mapping to a prompt."""

        _require_tokenizer(tokenizer)
        instructions = dict(current_prompt.instruction)
        for task_name, position in token_positions.items():
            if position is None:
                continue
            if task_name not in instructions:
                raise KeyError(
                    f"CopleOptimizer received position for unknown task {task_name!r}."
                )
            if task_name not in replacements:
                raise KeyError(
                    f"CopleOptimizer replacement mapping is missing task {task_name!r}."
                )
            instructions[task_name] = _replace_word(
                instructions[task_name],
                position,
                replacements[task_name],
                _word_spans(instructions[task_name]),
            )
        return _prompt_with_instructions(current_prompt, instructions)

    # ------------------------------------------------------------------
    # PromptOptimizer interface
    # ------------------------------------------------------------------

    def create_meta_prompt(
        self,
        *,
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        **kwargs: Any,
    ) -> str:
        """Describe a lexical search; no LLM meta-prompt is required."""

        del gradients, current_prompt, tasks, kwargs
        return "COPLE uses masked-language-model lexical substitutions; no LLM meta-prompt was used."

    def parse_meta_prompt_response(
        self,
        *,
        response: str,
        tasks: List[Task],
        **kwargs: Any,
    ) -> Dict[str, str]:
        """Parse a manually supplied candidate response for interface parity."""

        del kwargs
        try:
            parsed = json.loads(response)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(
                "CopleOptimizer expects a JSON object when parsing a response."
            ) from exc
        if not isinstance(parsed, dict) or not all(
            isinstance(value, str) for value in parsed.values()
        ):
            raise ValueError("CopleOptimizer response must map task names to strings.")
        return {
            task.task_name: parsed[task.task_name]
            for task in tasks
            if task.task_name in parsed
        }

    def optimize(
        self,
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        llm_pool: Any = None,
        verbosity: int = 1,
        *,
        influential_tokens: Optional[Mapping[str, List[int]]] = None,
        token_positions: Optional[Mapping[str, Optional[int]]] = None,
        iteration: int = 0,
        num_candidates: Optional[int] = None,
        num_model_candidates: Optional[int] = None,
        max_acceptable_distance: Optional[float] = None,
        **kwargs: Any,
    ) -> OptimizerResult:
        """Return the first sampled lexical candidate.

        The full COPLE algorithm evaluates all sampled combinations and uses
        this class's lower-level methods.  This implementation makes direct
        component use deterministic and, importantly, never calls ``llm_pool``.
        """

        del llm_pool, verbosity
        requested_candidates = (
            self.num_candidates if num_candidates is None else int(num_candidates)
        )
        requested_model_candidates = (
            self.num_model_candidates
            if num_model_candidates is None
            else int(num_model_candidates)
        )
        requested_distance = (
            self.max_acceptable_distance
            if max_acceptable_distance is None
            else float(max_acceptable_distance)
        )
        tokenizer = self._resolve_tokenizer(
            model_name=kwargs.get("mlm_model_name")
        )
        replacements = self.generate_candidates(
            current_prompt=current_prompt,
            tasks=tasks,
            token_positions=token_positions,
            influential_tokens=influential_tokens,
            iteration=iteration,
            num_model_candidates=requested_model_candidates,
            max_acceptable_distance=requested_distance,
            **{
                key: value
                for key, value in kwargs.items()
                if key
                in {
                    "candidate_words",
                    "candidate_generator",
                    "embedding_fn",
                    "mlm_model_name",
                    "include_deletion",
                    "include_original",
                }
            },
        )
        positions: Dict[str, Optional[int]] = {
            task.task_name: (
                token_positions.get(task.task_name)
                if token_positions is not None
                else (
                    influential_tokens.get(task.task_name, [])[iteration]
                    if influential_tokens is not None
                    and iteration < len(influential_tokens.get(task.task_name, []))
                    else None
                )
            )
            for task in tasks
        }
        combinations = self.sample_combinations(
            replacements,
            num_candidates=requested_candidates,
            seed=self.random_seed + iteration,
        )
        if len(combinations) == 0:
            raise RuntimeError("CopleOptimizer could not construct a candidate prompt.")
        new_prompt = self.build_candidate_prompt(
            current_prompt=current_prompt,
            token_positions=positions,
            replacements=combinations[0],
            tokenizer=tokenizer,
        )
        return OptimizerResult(
            new_prompt=new_prompt,
            meta_prompt=self.create_meta_prompt(
                gradients=gradients,
                current_prompt=current_prompt,
                tasks=tasks,
            ),
            raw_response=json.dumps(combinations[0]),
        )


# ---------------------------------------------------------------------------
# Deterministic pipeline component
# ---------------------------------------------------------------------------


class CopleGradientComputer(GradientComputer):
    """No-op gradient component for the black-box COPLE search."""

    aliases: ClassVar[List[str]] = ["cople", "COPLE"]

    def compute(
        self,
        feedbacks: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]],
        prompt_template: PromptTemplate,
        tasks: List[Task],
        llm_pool: Any,
        gradient_batch_size: int,
        verbosity: int = 1,
        **kwargs: Any,
    ) -> Dict[Task, List[TextGradient]]:
        """Return empty gradients; COPLE uses lexical influence instead."""

        del feedbacks, prompt_template, gradient_batch_size, kwargs
        if llm_pool is not None or verbosity != 1:
            pass
        return {task: [] for task in tasks}


# ---------------------------------------------------------------------------
# PromptAlgorithm integration
# ---------------------------------------------------------------------------


class COPLE(PromptAlgorithm):
    """COPLE prompt algorithm using black-box lexical coordinate search.

    ``num_steps`` is the number of ranked word positions traversed.  At each
    step one position is selected independently for every task.  If task ``j``
    has ``k_j`` valid lexical candidates, at most the algorithm-level
    ``num_candidates`` joint combinations are evaluated, even though the
    complete search space has ``prod(k_j)`` elements.

    The base PromptMOO training loop remains responsible for prediction,
    numeric loss computation, and evaluation logging.  COPLE customizes the
    one-time influence analysis and the optimization stage; it does not use a
    gradient LLM, loss LLM, or optimizer LLM.
    """

    aliases: ClassVar[List[str]] = ["cople", "COPLE"]

    loss_computer: Dict[str, Any] = Field(
        default_factory=lambda: {"name": "task-level"}
    )
    gradient_computer: Dict[str, Any] = Field(
        default_factory=lambda: {"name": "cople"}
    )
    prompt_optimizer: Dict[str, Any] = Field(
        default_factory=lambda: {"name": "cople"}
    )

    # ``steps`` is inherited for compatibility with PromptAlgorithm.  It is
    # optional at construction time because COPLE's public API is num_steps;
    # pre_initialize supplies the base-loop value before validation.
    num_steps: Optional[int] = Field(default=None, ge=1)
    num_candidates: int = Field(default=30, ge=1)
    num_model_candidates: int = Field(default=3, ge=1)
    max_acceptable_distance: float = Field(default=float("inf"), ge=0.0)
    mlm_model_name: str = "roberta-base"
    task_losses: Dict[str, str] = Field(default_factory=dict)
    include_original: bool = False
    include_deletion: bool = False
    proxy_batch_size: Optional[int] = Field(default=None, ge=1)
    random_seed: int = 0

    # Optional injection seams forwarded to CopleOptimizer.  The tokenizer is
    # shared by influence ranking, candidate generation, and prompt rebuilding.
    tokenizer: Optional[PreTrainedTokenizerBase] = None
    candidate_generator: Any = None
    embedding_fn: Any = None

    # COPLE uses only the task LLM for proxy evaluation.
    loss_llm: Optional[Any] = None
    gradient_llm: Optional[Any] = None
    optimizer_llm: Optional[Any] = None
    task_llm_temperature: Optional[float] = Field(default=0.0, ge=0.0, le=2.0)
    optimizer_llm_temperature: Optional[float] = None
    gradient_llm_temperature: Optional[float] = None
    loss_llm_temperature: Optional[float] = None

    # Example after influence analysis:
    #   _influential_tokens = {"task_a": [3, 0, 2, 1], "task_b": [1, 2, 0]}
    # Each list contains whole-word positions, independently ranked for
    # that task.  It is not a list of word strings.
    _influential_tokens: Dict[str, List[int]] = PrivateAttr(default_factory=dict)
    _influence_analyzer: Optional[CopleInfluentialTokens] = PrivateAttr(default=None)
    _candidate_optimizer: Optional[CopleOptimizer] = PrivateAttr(default=None)
    _tokenizer: Optional[PreTrainedTokenizerBase] = PrivateAttr(default=None)
    _last_candidate_pool_size: Optional[int] = PrivateAttr(default=None)
    _proxy_batch: Optional[Batch] = PrivateAttr(default=None)
    _current_proxy_loss: Optional[float] = PrivateAttr(default=None)
    # Per-task NumericFeedback of the currently accepted prompt on the fixed
    # proxy batch.  Populated before training and refreshed on acceptance, so
    # candidate logging can record the incumbent's performance without extra
    # proxy evaluations.
    _current_proxy_feedback: Dict[str, NumericFeedback] = PrivateAttr(
        default_factory=dict
    )
    _last_candidate_replacements: Optional[Dict[str, List[str]]] = PrivateAttr(
        default=None
    )
    _last_candidate_positions: Optional[Dict[str, Optional[int]]] = PrivateAttr(
        default=None
    )
    _coordinate_positions: Dict[str, Dict[int, Optional[int]]] = PrivateAttr(
        default_factory=dict
    )
    _last_step_accepted: bool = PrivateAttr(default=False)

    @classmethod
    def pre_initialize(cls, data: dict) -> None:
        """Synchronize ``num_steps`` with the base loop's ``steps`` field."""

        num_steps = data.get("num_steps")
        steps = data.get("steps")
        if num_steps is None and steps is None:
            num_steps = 1
            data["num_steps"] = num_steps
            data["steps"] = num_steps
        elif num_steps is None:
            data["num_steps"] = steps
        elif steps is None:
            data["steps"] = num_steps
        elif int(num_steps) != int(steps):
            raise ValueError(
                "COPLE received conflicting values for num_steps and steps: "
                f"{num_steps} != {steps}."
            )

        batch_size = data.get("batch_size")
        if batch_size is not None:
            if data.get("loss_batch_size") is None:
                data["loss_batch_size"] = batch_size
            if data.get("gradient_batch_size") is None:
                data["gradient_batch_size"] = batch_size

        # The COPLE optimizer and gradient component are local/programmatic.
        data["loss_llm"] = None
        data["gradient_llm"] = None
        data["optimizer_llm"] = None

        # PromptAlgorithm.train() requires these fields, even though COPLE
        # performs the lexical search in its optimizer hook.  Use one proxy
        # batch size for both inherited pipeline stages.
        if data.get("loss_batch_size") is None:
            data["loss_batch_size"] = data.get("batch_size")
        if data.get("gradient_batch_size") is None:
            data["gradient_batch_size"] = data.get("batch_size")

    def post_initialize(self) -> None:
        """Validate COPLE-specific synchronization and task configuration."""

        if self.num_steps is None:
            raise ValueError("COPLE requires num_steps to be initialized.")
        if self.steps != self.num_steps:
            raise ValueError(
                f"COPLE requires steps == num_steps, got steps={self.steps} and "
                f"num_steps={self.num_steps}."
            )
        if len(self.task_losses) == 0:
            raise ValueError(
                "COPLE requires task_losses mapping each task name to a metric "
                "(for example {'task_a': 'accuracy'})."
            )
        missing = [
            task.task_name
            for task in self.tasks
            if task.task_name not in self.task_losses
        ]
        if len(missing) > 0:
            raise ValueError(
                f"COPLE task_losses is missing task(s): {missing}."
            )

    @validate
    def train(
        self,
        dataset: Dataset,
        initial_prompt: PromptTemplate,
        output_dir: Optional[str] = None,
        start_step: int = 1,
    ) -> Dict[str, Any]:
        """Optimize the prompt with COPLE's coordinate-search procedure.

        Unlike :meth:`PromptAlgorithm.train`, COPLE does not run the generic
        predict/loss/gradient pipeline before proposing a lexical update.  Its
        optimization step is exactly:

        1. select the ``iteration``-th ranked coordinate for every task;
        2. generate the per-task candidate lists from ``current_prompt``;
        3. sample at most ``num_candidates`` mappings from their Cartesian pool;
        4. evaluate every sampled prompt on the fixed proxy set;
        5. accept the lowest-loss prompt only when it strictly beats the
           currently accepted prompt.

        The normal test-set evaluation and observability artifacts are kept so
        COPLE runs have the same result shape as the other algorithms.
        """

        if start_step < 1:
            raise ValueError(
                f"COPLE start_step must be >= 1, got {start_step}."
            )
        if self.num_steps is None:
            raise ValueError("COPLE requires num_steps to be initialized.")

        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        if output_dir is None:
            output_dir = (
                f"outputs/{self.class_name}_{dataset.dataset_name}_{self.name}_{run_id}"
            )
        suppress_litellm_logging_noise(enabled=self.verbosity >= 3)
        os.makedirs(output_dir, exist_ok=True)
        self._output_dir = output_dir
        if self.verbosity >= 1:
            print(f"Output directory: {output_dir}")

        run_config = self._build_run_config(
            initial_prompt=initial_prompt,
            start_step=start_step,
        )
        if hasattr(dataset, "task_output_mappings"):
            run_config["task_output_mappings"] = getattr(
                dataset, "task_output_mappings"
            )
        run_config["dataset_name"] = getattr(dataset, "dataset_name", None)
        observer = ObservabilityManager(
            output_dir=output_dir,
            verbosity=self.verbosity,
        )
        observer.log_config(run_config)
        self._write_agents_markdown(output_dir=output_dir)

        self._input_col_labels = dataset.input_col_labels
        self._task_output_specs = {
            task.task_name: dataset.task_output_specs[task.task_name]
            for task in self.tasks
            if task.task_name in dataset.task_output_specs
        }
        self._task_demonstrations = []
        self._fixed_batch = None
        self._candidate_optimizer = None
        self._tokenizer = None
        self._influential_tokens = {}
        self._influence_analyzer = None
        self._coordinate_positions = {}
        self._current_proxy_loss = None
        self._current_proxy_feedback = {}
        self._last_candidate_pool_size = None
        self._last_candidate_replacements = None
        self._last_candidate_positions = None
        self._last_step_accepted = False

        current_prompt = initial_prompt
        self._before_train(dataset=dataset, initial_prompt=initial_prompt)
        if self._candidate_optimizer is None or self._proxy_batch is None:
            raise RuntimeError("COPLE failed to initialize its proxy search state.")
        optimizer = self._candidate_optimizer

        # Baseline candidate ledger: the initial prompt evaluated on the
        # fixed proxy batch, before any lexical search.
        self._record_candidate_data(
            step=0,
            output_dir=output_dir,
            current_prompt=current_prompt,
            new_prompt=current_prompt,
            candidate_prompts=None,
            candidate_scores=None,
            current_proxy_loss=self._current_proxy_loss,
            current_proxy_feedback=dict(self._current_proxy_feedback),
            accepted=False,
            positions={task.task_name: None for task in self.tasks},
        )

        if should_evaluate_at_step(
            step=0,
            total_steps=int(self.num_steps),
            eval_every=self.eval_every,
            eval_initial_prompt=self.eval_initial_prompt,
            eval_first_step=self.eval_first_step,
            eval_last_step=self.eval_last_step,
        ):
            if self.verbosity >= 2:
                print("\\n===== Step 0 (Baseline Evaluation) =====")
            eval_results_0 = self.evaluate(
                dataset=dataset,
                prompt=current_prompt,
                step=0,
            )
            self._record_evaluation(
                observer=observer,
                step=0,
                results=eval_results_0,
            )

        current_step = start_step
        try:
            for step in ProgressBar(
                list(range(start_step, int(self.num_steps) + 1)),
                desc="COPLE Progress",
                disable=self.verbosity == 0,
                style="notebook",
            ):
                current_step = step
                if self.verbosity >= 2:
                    print(f"\\n===== COPLE step {step}/{self.num_steps} =====")
                observer.log_step_start(step)

                # Candidate scoring always uses this fixed proxy batch.  The
                # step number is changed only for logging; sample membership is
                # intentionally unchanged across all iterations.
                proxy_batch = Batch(
                    step=step,
                    samples=list(self._proxy_batch.samples),
                )
                self._record_batch(observer=observer, batch=proxy_batch)
                self._record_algorithm_context(observer=observer, step=step)

                old_prompt = current_prompt
                current_proxy_loss = self._current_proxy_loss
                current_proxy_feedback = dict(self._current_proxy_feedback)
                (
                    new_prompt,
                    meta_prompt,
                    raw_response,
                    candidate_prompts,
                    candidate_scores,
                ) = self._run_optimize(
                    optimizer=optimizer,
                    gradients={},
                    current_prompt=current_prompt,
                    batch=proxy_batch,
                    step=step,
                )

                accepted = self._last_step_accepted
                self._record_prompt_update(
                    observer=observer,
                    old_prompt=old_prompt,
                    new_prompt=new_prompt,
                    meta_prompt=meta_prompt,
                    optimizer_response=raw_response,
                    num_candidates_attempted=(
                        len(candidate_prompts)
                        if candidate_prompts is not None
                        else 0
                    ),
                    num_candidates_succeeded=(
                        len(candidate_prompts)
                        if candidate_prompts is not None
                        else 0
                    ),
                    candidate_scores=candidate_scores,
                )
                observer.record(key="prompt_accepted", value=accepted)

                if accepted:
                    self._update_coordinate_positions(
                        old_prompt=old_prompt,
                        new_prompt=new_prompt,
                    )
                self._update_state(
                    step=step,
                    feedbacks={},
                    gradients={},
                    current_prompt=old_prompt,
                    new_prompt=new_prompt,
                    all_candidates=candidate_prompts,
                    all_candidate_scores=candidate_scores,
                )
                current_prompt = new_prompt
                self._record_algorithm_state(observer=observer)

                self._record_candidate_data(
                    step=step,
                    output_dir=output_dir,
                    current_prompt=old_prompt,
                    new_prompt=new_prompt,
                    candidate_prompts=candidate_prompts,
                    candidate_scores=candidate_scores,
                    current_proxy_loss=current_proxy_loss,
                    current_proxy_feedback=current_proxy_feedback,
                    accepted=accepted,
                    positions=self._last_candidate_positions,
                )

                if self.verbosity >= 2:
                    status = "accepted" if accepted else "rejected"
                    print(f"  COPLE candidate {status}; loss={self._current_proxy_loss}")
                    print(current_prompt.render_instructions())

                if should_evaluate_at_step(
                    step=step,
                    total_steps=int(self.num_steps),
                    eval_every=self.eval_every,
                    eval_initial_prompt=self.eval_initial_prompt,
                    eval_first_step=self.eval_first_step,
                    eval_last_step=self.eval_last_step,
                ):
                    eval_results = self.evaluate(
                        dataset=dataset,
                        prompt=current_prompt,
                        step=step,
                    )
                    self._record_evaluation(
                        observer=observer,
                        step=step,
                        results=eval_results,
                    )

                observer.log_step_end(step)

            observer.finalize()
            run_logs = ObservabilityManager.read_run_logs(output_dir)
            return {
                "run_id": run_id,
                "run_config": run_config,
                "output_dir": output_dir,
                "final_prompt": self._get_final_prompt(current_prompt),
                "run_logs": run_logs,
            }
        except Exception as exc:
            observer.log_error(current_step, format_exception_msg(exc))
            raise

    @staticmethod
    def _feedback_display(feedback: NumericFeedback) -> float:
        """Return the raw metric value of one feedback for logging."""

        return float(feedback.value)

    def _log_instruction_tokens(
        self,
        prompt: PromptTemplate,
        task_name: str,
    ) -> List[str]:
        """Return the whole words of one instruction for candidate logging.

        Positions used for candidate generation index these exact words, so
        the logged ``current_token`` is always the complete word being
        substituted rather than a tokenizer subword unit.
        """

        instruction = prompt.instruction[task_name]
        return [
            instruction[start:end] for start, end in _word_spans(instruction)
        ]

    def _record_candidate_data(
        self,
        *,
        step: int,
        output_dir: str,
        current_prompt: PromptTemplate,
        new_prompt: PromptTemplate,
        candidate_prompts: Optional[List[PromptTemplate]],
        candidate_scores: Optional[List[Dict[Task, List[NumericFeedback]]]],
        current_proxy_loss: Optional[float],
        current_proxy_feedback: Dict[str, NumericFeedback],
        accepted: bool,
        positions: Optional[Mapping[str, Optional[int]]] = None,
    ) -> str:
        """Persist one COPLE search step as ``candidates/candidate_data_{step:04d}.parquet``.

        A single row per step captures:

        - ``current_instructions``: per-task instruction JSON of the incumbent.
        - ``candidate_tokens_per_task``: JSON dict per task with
          ``current_token`` (the complete word being substituted), its
          ``current_token_position`` (zero-based whole-word index in the
          incumbent instruction), and the ``candidates`` list of lexical
          alternatives generated for this step (``num_model_candidates``
          budget each).
        - ``evaluated_candidates``: JSON list of the per-task instruction
          dicts of every sampled joint combination evaluated on the proxy batch.
        - ``current_prompt``: fully rendered incumbent instructions.
        - ``candidate_performances``: JSON dict keyed by the candidate's
          instruction JSON, mapping task name -> mean proxy metric value.
        - ``current_prompt_performance``: JSON with the incumbent's per-task
          proxy metric values and its overall ``proxy_loss``.
        - ``final_prompt`` / ``final_instructions``: the prompt (rendered text
          and per-task instruction JSON) carried into the next step.
        - ``accepted``: whether the best candidate strictly improved proxy
          loss and replaced the incumbent.  Always ``False`` when
          ``final_prompt == current_prompt`` (baseline step 0, or a rejected
          search step where the original prompt is kept).

        Returns the absolute path of the written parquet file.
        """

        evaluated_candidates = [
            dict(prompt.instruction) for prompt in (candidate_prompts or [])
        ]
        candidate_performances: Dict[str, Dict[str, float]] = {}
        for candidate_prompt, scores in zip(
            candidate_prompts or [],
            candidate_scores or [],
        ):
            candidate_key = json.dumps(
                dict(candidate_prompt.instruction),
                sort_keys=True,
            )
            per_task = {}
            for task, feedbacks in scores.items():
                if len(feedbacks) == 0:
                    continue
                per_task[task.task_name] = float(
                    sum(self._feedback_display(fb) for fb in feedbacks)
                    / len(feedbacks)
                )
            candidate_performances[candidate_key] = per_task

        position_map = dict(positions or {})
        current_tokens_per_task: Dict[str, Any] = {}
        for task in self.tasks:
            task_name = task.task_name
            position = position_map.get(task_name)
            candidates = (self._last_candidate_replacements or {}).get(
                task_name, []
            )
            instruction_tokens = self._log_instruction_tokens(
                current_prompt, task_name
            )
            if position is None or not 0 <= position < len(instruction_tokens):
                current_token = None
                current_position = None
            else:
                current_token = instruction_tokens[position]
                current_position = position
            current_tokens_per_task[task_name] = {
                "current_token": current_token,
                "current_token_position": current_position,
                "candidates": list(candidates),
            }

        row: Dict[str, Any] = {
            "step": step,
            "current_instructions": json.dumps(
                dict(current_prompt.instruction),
                sort_keys=True,
            ),
            "candidate_tokens_per_task": json.dumps(
                current_tokens_per_task,
                sort_keys=True,
            ),
            "evaluated_candidates": json.dumps(
                evaluated_candidates,
                sort_keys=True,
            ),
            "current_prompt": current_prompt.render_instructions(),
            "candidate_performances": json.dumps(
                candidate_performances,
                sort_keys=True,
            ),
            "current_prompt_performance": json.dumps(
                {
                    "per_task": {
                        task_name: self._feedback_display(feedback)
                        for task_name, feedback in current_proxy_feedback.items()
                    },
                    "proxy_loss": current_proxy_loss,
                },
                sort_keys=True,
            ),
            "final_prompt": new_prompt.render_instructions(),
            "final_instructions": json.dumps(
                dict(new_prompt.instruction),
                sort_keys=True,
            ),
            "accepted": accepted,
        }

        candidates_dir = os.path.join(output_dir, "candidates")
        os.makedirs(candidates_dir, exist_ok=True)
        path = os.path.join(candidates_dir, f"candidate_data_{step:04d}.parquet")
        pd.DataFrame([row]).to_parquet(path, engine="pyarrow")
        return path

    @staticmethod
    def _write_agents_markdown(*, output_dir: str) -> str:
        """Write an AGENTS.md documenting the run directory layout.

        Describes the optimization loop, the proxy batch, and the schema of
        the per-step ``candidates/candidate_data_NNNN.parquet`` files so that
        automated or human consumers of the run directory know exactly what
        each artifact contains.
        """

        content = """# AGENTS.md — COPLE run directory

This directory contains one COPLE (Combinatorial Optimization for Prompt
Lexical Enhancement) optimization run. COPLE is a black-box lexical prompt
search: it ranks instruction words by deletion influence on a fixed proxy
batch sampled from the training split, proposes per-task word substitutions
with a masked language model (MLM), samples a bounded number of joint
combinations from the Cartesian pool, and accepts the lowest-loss sampled
prompt only on a strict proxy-loss decrease.

## Layout

- `run_config.json` / `run_summary.json` — full algorithm configuration and
  run summary written by the observability manager.
- `run_logs/step_NNNN.parquet` — per-step observability ledger pages.
- `eval_step_N.parquet` — test-set evaluation of the active prompt at logical
  step N (sample-level `gt_<task>` / `pred_<task>` columns plus metrics).
  Step 0 is the baseline evaluation of the initial prompt.
- `candidates/` — per-step lexical search evidence (see below).
- `AGENTS.md` — this file.

## Candidate search data

For each optimization step N (and baseline step 0), the file
`candidates/candidate_data_NNNN.parquet` holds one row with the following
columns:

| Column | Type | Meaning |
| --- | --- | --- |
| `step` | int | Optimization step; 0 = baseline (initial prompt). |
| `current_instructions` | JSON dict | `{task_name: instruction}` of the incumbent prompt at the start of the step. |
| `candidate_tokens_per_task` | JSON dict | Maps `task_name -> {"current_token": <complete word being substituted>, "current_token_position": <zero-based whole-word index of that word in the incumbent instruction>, "candidates": [<per-task lexical alternatives>]}`. Empty at step 0. |
| `evaluated_candidates` | JSON list | Per-task instruction dicts of every joint combination evaluated on the proxy batch (at most `num_candidates`, sampled without materializing the full `prod(per-task list lengths)` pool). |
| `current_prompt` | str | Fully rendered incumbent instructions (skeleton + output format + per-task instructions). |
| `candidate_performances` | JSON dict | Keyed by the candidate's instruction JSON; maps `task_name -> mean proxy metric value` for that candidate. |
| `current_prompt_performance` | JSON dict | `{"per_task": {task_name: proxy metric value}, "proxy_loss": scalar}` for the incumbent. `proxy_loss` is the mean lower-is-better task loss on the fixed proxy batch. |
| `final_prompt` | str | Fully rendered prompt carried into the next step. Equal to `current_prompt` when the step was rejected. |
| `final_instructions` | JSON dict | Per-task instructions of `final_prompt`. |
| `accepted` | bool | Whether the step's best candidate strictly improved the incumbent's proxy loss. Always `False` when `final_prompt == current_prompt` (baseline step 0, or a rejected step where the original prompt is kept). |

JSON-valued columns are stored as JSON *strings* inside parquet so the file
remains schema-simple; parse them with `json.loads`.

## Step semantics

- Step 0 (`candidate_data_0000.parquet`): initial prompt only. No candidates
  are evaluated; `evaluated_candidates` is empty, every
  `candidate_tokens_per_task` entry has `current_token`,
  `current_token_position`, and `candidates` as empty, and
  `final_prompt == current_prompt` with `accepted == False`.
- Steps 1..`num_steps`: at step N, the N-th most influential ranked word
  position of each task is targeted (the initial ranking is fixed; accepted
  edits rebase the coordinates onto the updated instruction). Word spans are
  character-based, so masking and substitution change exactly the target
  word while all other whitespace, punctuation, and symbols stay unchanged.
  The per-task candidate lists define a Cartesian pool of size
  `prod(len(list))`; at most `num_candidates` joint combinations are sampled
  and evaluated on the *fixed* proxy batch (same samples across all steps).
  Acceptance requires the best candidate's mean proxy loss to be strictly
  smaller than the incumbent's; on rejection the incumbent is kept and
  `accepted` is `False`.
- The proxy batch is logged in `run_logs/` and copied from the training
  split; test-set evaluation files use the test split.
"""

        path = os.path.join(output_dir, "AGENTS.md")
        candidates_dir = os.path.join(output_dir, "candidates")
        os.makedirs(candidates_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(content)
        return path

    def _update_coordinate_positions(
        self,
        *,
        old_prompt: PromptTemplate,
        new_prompt: PromptTemplate,
    ) -> None:
        """Rebase initial ranked coordinates after an accepted edit."""

        for task in self.tasks:
            task_name = task.task_name
            _require_tokenizer(self._tokenizer)
            old_instruction = old_prompt.instruction[task_name]
            new_instruction = new_prompt.instruction[task_name]
            old_words = [
                old_instruction[start:end] for start, end in _word_spans(old_instruction)
            ]
            new_words = [
                new_instruction[start:end] for start, end in _word_spans(new_instruction)
            ]
            old_to_new: Dict[int, Optional[int]] = {}
            matcher = SequenceMatcher(
                a=old_words,
                b=new_words,
                autojunk=False,
            )
            for tag, old_start, old_end, new_start, new_end in matcher.get_opcodes():
                if tag == "equal":
                    for offset in range(old_end - old_start):
                        old_to_new[old_start + offset] = new_start + offset
                elif tag == "replace":
                    new_length = new_end - new_start
                    for offset in range(old_end - old_start):
                        old_position = old_start + offset
                        if new_length == 0:
                            old_to_new[old_position] = None
                        else:
                            old_to_new[old_position] = new_start + min(
                                offset, new_length - 1
                            )
                elif tag == "delete":
                    for old_position in range(old_start, old_end):
                        old_to_new[old_position] = None

            previous_mapping = self._coordinate_positions.get(task_name, {})
            self._coordinate_positions[task_name] = {
                initial_position: (
                    None
                    if current_position is None
                    else old_to_new.get(current_position)
                )
                for initial_position, current_position in previous_mapping.items()
            }

    @property
    def influential_tokens(self) -> Dict[str, List[int]]:
        """The cached initial-prompt influence ranking."""

        return {
            task_name: list(positions)
            for task_name, positions in self._influential_tokens.items()
        }

    def _proxy_loss_by_task(
        self,
        *,
        prompt: PromptTemplate,
        step: int,
    ) -> Dict[str, float]:
        """Evaluate proxy loss for every task, oriented lower-is-better."""

        if self._proxy_batch is None:
            raise RuntimeError(
                "COPLE proxy batch is not initialized; call train() first."
            )
        scores = self._evaluate_proxy_prompt(prompt=prompt, step=step)
        result: Dict[str, float] = {}
        for task in self.tasks:
            feedbacks = scores.get(task, [])
            if len(feedbacks) == 0:
                result[task.task_name] = float("inf")
                continue
            result[task.task_name] = self._task_feedback_loss(
                feedbacks=feedbacks,
                task_name=task.task_name,
            )
        return result

    def _task_feedback_loss(
        self,
        *,
        feedbacks: Sequence[NumericFeedback],
        task_name: str,
    ) -> float:
        """Return the configured task metric as a lower-is-better loss."""

        if len(feedbacks) == 0:
            return float("inf")
        metric_name = self.task_losses[task_name]
        metric_cls = self._metric_class(metric_name)
        values = [float(feedback.value) for feedback in feedbacks]
        if metric_cls.optimization_direction == "minimize":
            loss = sum(values) / len(values)
        else:
            loss = -sum(values) / len(values)
        return float(loss)

    @staticmethod
    def _metric_class(metric_name: str) -> Any:
        """Resolve a configured metric without relying on score orientation."""

        from ..metrics import Metric

        return Metric.get_subclass(metric_name)

    def _proxy_loss(
        self,
        *,
        prompt: PromptTemplate,
        step: int,
    ) -> float:
        """Return the mean configured loss across all tasks on the proxy set."""

        losses = self._proxy_loss_by_task(prompt=prompt, step=step)
        if len(losses) != len(self.tasks) or any(
            not math.isfinite(loss) for loss in losses.values()
        ):
            return float("inf")
        return float(sum(losses.values()) / len(losses))

    def _evaluate_proxy_prompt(
        self,
        *,
        prompt: PromptTemplate,
        step: int,
    ) -> Dict[Task, List[NumericFeedback]]:
        """Evaluate one prompt once on the complete fixed proxy batch.

        COPLE compares candidates by the configured metric over the same
        examples.  Passing the whole proxy batch as one loss batch avoids
        averaging unequal sub-batch metrics and keeps every candidate on the
        exact same proxy data.
        """

        if self._proxy_batch is None:
            raise RuntimeError(
                "COPLE proxy batch is not initialized; call train() first."
            )
        predictor = TaskPredictor.of(self.task_predictor["name"])
        loss_comp = LossComputer.of(self.loss_computer["name"])
        context = self._get_algorithm_context(
            step=step,
            batch=self._proxy_batch,
        )
        loss_functions = context.get("loss_functions")
        if not isinstance(loss_functions, dict):
            raise ValueError(
                "COPLE proxy evaluation requires a loss_functions mapping."
            )
        numeric_context = dict(context)
        numeric_context["loss_functions"] = {
            task_name: {**config, "use_textual": False}
            for task_name, config in loss_functions.items()
        }
        predictions = predictor.predict(
            self._proxy_batch,
            prompt,
            self.task_llm,
            verbosity=0,
            **numeric_context,
        )
        feedbacks = loss_comp.compute(
            predictions=predictions,
            ground_truths=self._proxy_batch.samples,
            tasks=self.tasks,
            prompt_template=prompt,
            llm_pool=None,
            loss_batch_size=len(self._proxy_batch.samples),
            verbosity=0,
            **numeric_context,
        )
        return {
            task: [
                feedback
                for feedback in task_feedbacks
                if isinstance(feedback, NumericFeedback)
            ]
            for task, task_feedbacks in feedbacks.items()
        }

    def _proxy_feedback_by_task(
        self,
        *,
        prompt: PromptTemplate,
        step: int,
    ) -> Dict[str, NumericFeedback]:
        """Evaluate one proxy prompt and retain its numeric feedback objects."""

        scores = self._evaluate_proxy_prompt(prompt=prompt, step=step)
        result: Dict[str, NumericFeedback] = {}
        for task in self.tasks:
            feedbacks = scores.get(task, [])
            if len(feedbacks) != 1:
                raise ValueError(
                    "COPLE influence evaluation requires exactly one "
                    f"NumericFeedback for task {task.task_name!r}; got "
                    f"{len(feedbacks)}."
                )
            result[task.task_name] = feedbacks[0]
        return result

    def _proxy_loss_callback(
        self,
        *,
        cache: Dict[str, Dict[str, NumericFeedback]],
    ) -> Callable[..., Any]:
        """Build a NumericFeedback callback for CopleInfluentialTokens."""

        def evaluate_loss(
            prompt: PromptTemplate,
            task_name: Optional[str] = None,
        ) -> Any:
            key = prompt.render_instructions()
            if key not in cache:
                cache[key] = self._proxy_feedback_by_task(prompt=prompt, step=0)
            if task_name is None:
                return cache[key]
            return cache[key][task_name]

        return evaluate_loss

    def _before_train(
        self,
        *,
        dataset: Dataset,
        initial_prompt: PromptTemplate,
    ) -> None:
        """Build the fixed proxy set and rank initial instruction words."""

        train_data = dataset.train()
        full_proxy = self._sample_batch(
            data=train_data,
            dataset=dataset,
            step=0,
            full=True,
        )
        if self.proxy_batch_size is not None:
            proxy_samples = full_proxy.samples[: self.proxy_batch_size]
        else:
            proxy_samples = full_proxy.samples
        if len(proxy_samples) == 0:
            raise ValueError("COPLE requires at least one proxy training sample.")
        self._proxy_batch = Batch(step=0, samples=proxy_samples)

        cache: Dict[str, Dict[str, NumericFeedback]] = {}
        analyzer = CopleInfluentialTokens()
        self._influence_analyzer = analyzer
        optimizer = CopleOptimizer(
            num_model_candidates=self.num_model_candidates,
            max_acceptable_distance=self.max_acceptable_distance,
            mlm_model_name=self.mlm_model_name,
            include_original=self.include_original,
            include_deletion=self.include_deletion,
            candidate_generator=self.candidate_generator,
            embedding_fn=self.embedding_fn,
            random_seed=self.random_seed,
        )
        if self.tokenizer is not None:
            optimizer.set_tokenizer(self.tokenizer)
        tokenizer = optimizer._resolve_tokenizer(model_name=self.mlm_model_name)
        self._candidate_optimizer = optimizer
        self._influential_tokens = analyzer.find_influential_tokens(
            prompt=initial_prompt,
            tasks=self.tasks,
            evaluate_loss=self._proxy_loss_callback(cache=cache),
            tokenizer=tokenizer,
        )
        # Keep the exact tokenizer used for ranking on the optimizer instance
        # that will be resolved from the registry in the training loop.
        self._tokenizer = tokenizer
        self._coordinate_positions = {
            task.task_name: {
                position: position
                for position in range(
                    len(_word_spans(initial_prompt.instruction[task.task_name]))
                )
            }
            for task in self.tasks
        }

        # Evaluate the initial prompt once on the proxy set and retain the
        # per-task feedback.  The scalar loss mirrors ``_proxy_loss`` exactly.
        scores = self._evaluate_proxy_prompt(prompt=initial_prompt, step=0)
        initial_feedback: Dict[str, NumericFeedback] = {}
        initial_losses: Dict[str, float] = {}
        for task in self.tasks:
            feedbacks = scores.get(task, [])
            if len(feedbacks) == 0:
                initial_losses[task.task_name] = float("inf")
                continue
            initial_losses[task.task_name] = self._task_feedback_loss(
                feedbacks=feedbacks,
                task_name=task.task_name,
            )
            initial_feedback[task.task_name] = feedbacks[0]
        self._current_proxy_feedback = initial_feedback
        self._current_proxy_loss = (
            float(sum(initial_losses.values()) / len(initial_losses))
            if len(initial_losses) == len(self.tasks)
            and all(math.isfinite(loss) for loss in initial_losses.values())
            else float("inf")
        )

        if self.verbosity >= 2:
            print(f"COPLE influential tokens: {self._influential_tokens}")

    def _get_algorithm_context(
        self,
        step: int,
        batch: Optional[Batch] = None,
    ) -> Dict[str, Any]:
        """Provide loss configuration and COPLE search state.

        The optional ``batch`` is accepted to match the base algorithm hook;
        COPLE evaluates lexical candidates on its fixed proxy batch instead.
        The inherited ``PromptAlgorithm.train()`` loop still performs its
        normal predict/loss/gradient phases.  COPLE's gradient phase is a
        deliberate no-op; the lexical candidate pool and proxy evaluation
        happen in ``_run_optimize`` below.
        """

        loss_functions: Dict[str, Dict[str, Any]] = {
            task.task_name: self._build_loss_fn_config(
                task_name=task.task_name,
                use_textual=False,
            )
            for task in self.tasks
        }
        return {
            "algorithm": "cople",
            "cople_step": step,
            "loss_functions": loss_functions,
            "influential_tokens": self.influential_tokens,
            "num_steps": self.num_steps,
            "num_candidates": self.num_candidates,
            "num_model_candidates": self.num_model_candidates,
            "max_acceptable_distance": self.max_acceptable_distance,
            "include_original": self.include_original,
            "include_deletion": self.include_deletion,
        }

    def _run_optimize(
        self,
        *,
        optimizer: PromptOptimizer,
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
        batch: Batch,
        step: int,
    ) -> Tuple[
        PromptTemplate,
        str,
        str,
        Optional[List[PromptTemplate]],
        Optional[List[Dict[Task, List[NumericFeedback]]]],
    ]:
        """Run one COPLE coordinate-search step.

        The inherited loop calls this hook after its normal pipeline.  COPLE
        deliberately ignores those gradient results: the active prompt is
        used to build one per-task candidate list, the lists define a Cartesian
        pool, only the configured sample budget is evaluated on the fixed proxy
        set, and the best candidate is accepted only on strict loss decrease.
        """

        del gradients
        if batch.step < 0:
            raise ValueError("COPLE cannot optimize from a negative-step batch.")
        if not isinstance(optimizer, CopleOptimizer):
            raise TypeError(
                f"COPLE requires a CopleOptimizer, got {type(optimizer).__name__}."
            )

        iteration = step - 1
        positions = self._positions_for_iteration(
            current_prompt=current_prompt,
            iteration=iteration,
            tokenizer=self._tokenizer or optimizer._resolve_tokenizer(
                model_name=self.mlm_model_name
            ),
        )
        self._last_candidate_positions = dict(positions)
        tokenizer = self._tokenizer or optimizer._resolve_tokenizer(
            model_name=self.mlm_model_name
        )
        optimizer.set_tokenizer(tokenizer)
        replacements = optimizer.generate_candidates(
            current_prompt=current_prompt,
            tasks=self.tasks,
            token_positions=positions,
            num_model_candidates=self.num_model_candidates,
            max_acceptable_distance=self.max_acceptable_distance,
            candidate_generator=self.candidate_generator,
            embedding_fn=self.embedding_fn,
            mlm_model_name=self.mlm_model_name,
            include_original=self.include_original,
            include_deletion=self.include_deletion,
        )
        self._last_candidate_replacements = replacements
        self._last_candidate_pool_size = math.prod(
            len(values) for values in replacements.values()
        )
        combinations = optimizer.sample_combinations(
            replacements,
            num_candidates=self.num_candidates,
            seed=self.random_seed + iteration,
        )
        if len(combinations) == 0:
            self._last_step_accepted = False
            return current_prompt, "", "{}", None, None

        candidate_prompts: List[PromptTemplate] = []
        candidate_scores: List[Dict[Task, List[NumericFeedback]]] = []
        candidate_losses: List[float] = []
        for replacement_mapping in combinations:
            candidate = optimizer.build_candidate_prompt(
                current_prompt=current_prompt,
                token_positions=positions,
                replacements=replacement_mapping,
                tokenizer=tokenizer,
            )
            candidate_prompts.append(candidate)
            scores = self._evaluate_proxy_prompt(prompt=candidate, step=step)
            candidate_scores.append(scores)
            candidate_losses.append(self._proxy_loss_from_scores(scores))

        best_index = min(
            range(len(candidate_losses)), key=lambda index: candidate_losses[index]
        )
        best_loss = candidate_losses[best_index]
        current_loss = self._current_proxy_loss
        if current_loss is None:
            current_loss = self._proxy_loss(prompt=current_prompt, step=step)
        accepted = math.isfinite(best_loss) and best_loss < current_loss
        if accepted:
            selected_prompt = candidate_prompts[best_index]
            self._current_proxy_loss = best_loss
            # Keep the incumbent's per-task proxy feedback in sync so step
            # logging always reports the currently accepted prompt.
            self._current_proxy_feedback = {
                task.task_name: list(feedbacks)[0]
                for task, feedbacks in candidate_scores[best_index].items()
                if len(feedbacks) > 0
            }
        else:
            selected_prompt = current_prompt
        self._last_step_accepted = accepted

        meta_prompt = json.dumps(
            {
                "iteration": iteration,
                "positions": positions,
                "candidate_replacements": replacements,
                "num_combinations_evaluated": len(combinations),
                "candidate_pool_size": self._last_candidate_pool_size,
                "candidate_losses": candidate_losses,
                "current_loss": current_loss,
                "best_loss": best_loss,
                "accepted": accepted,
                "max_acceptable_distance": self.max_acceptable_distance,
            },
            sort_keys=True,
        )
        return (
            selected_prompt,
            meta_prompt,
            json.dumps(combinations[best_index]),
            candidate_prompts,
            candidate_scores,
        )

    def _positions_for_iteration(
        self,
        *,
        current_prompt: PromptTemplate,
        iteration: int,
        tokenizer: PreTrainedTokenizerBase,
    ) -> Dict[str, Optional[int]]:
        """Map each initial ranked coordinate to its current word position."""

        if iteration < 0:
            raise ValueError(f"COPLE iteration must be non-negative, got {iteration}.")
        _require_tokenizer(tokenizer)
        positions: Dict[str, Optional[int]] = {}
        for task in self.tasks:
            ranked = self._influential_tokens.get(task.task_name, [])
            if iteration >= len(ranked):
                positions[task.task_name] = None
                continue
            initial_position = ranked[iteration]
            current_position = self._coordinate_positions.get(task.task_name, {}).get(
                initial_position
            )
            word_count = len(
                _word_spans(current_prompt.instruction[task.task_name])
            )
            if current_position is None or current_position >= word_count:
                positions[task.task_name] = None
            else:
                positions[task.task_name] = current_position
        return positions

    def _proxy_loss_from_scores(
        self,
        scores: Dict[Task, List[NumericFeedback]],
    ) -> float:
        """Compute the average configured loss from one candidate evaluation."""

        task_losses: List[float] = []
        for task in self.tasks:
            feedbacks = scores.get(task, [])
            if len(feedbacks) == 0:
                return float("inf")
            task_losses.append(
                self._task_feedback_loss(
                    feedbacks=feedbacks,
                    task_name=task.task_name,
                )
            )
        if any(not math.isfinite(loss) for loss in task_losses):
            return float("inf")
        return float(sum(task_losses) / len(task_losses))

    def _update_state(
        self,
        step: int,
        feedbacks: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]],
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
        new_prompt: PromptTemplate,
        all_candidates: Optional[List[PromptTemplate]] = None,
        all_candidate_scores: Optional[List[Dict[Task, List[NumericFeedback]]]] = None,
    ) -> None:
        """COPLE keeps its immutable ranking fixed; no per-step state update."""

        del step, feedbacks, gradients, current_prompt, new_prompt
        del all_candidates, all_candidate_scores
        return None

    def _serialize_algorithm_context(self, *, step: int) -> Dict[str, Any]:
        """Serialize the search context for observability."""

        return {
            "algorithm": "cople",
            "step": step,
            "num_steps": self.num_steps,
            "num_candidates": self.num_candidates,
            "num_model_candidates": self.num_model_candidates,
            "max_acceptable_distance": self.max_acceptable_distance,
            "influential_tokens": self.influential_tokens,
            "candidate_pool_size": self._last_candidate_pool_size,
        }

    def _serialize_algorithm_state(self) -> Dict[str, Any]:
        """Serialize influence and latest candidate state."""

        return {
            "influential_tokens": self.influential_tokens,
            "influences": (
                self._influence_analyzer.influences
                if self._influence_analyzer is not None
                else {}
            ),
            "current_proxy_loss": self._current_proxy_loss,
            "last_candidate_positions": self._last_candidate_positions,
            "last_candidate_replacements": self._last_candidate_replacements,
            "last_candidate_pool_size": self._last_candidate_pool_size,
            "proxy_batch_size": (
                len(self._proxy_batch.samples) if self._proxy_batch is not None else 0
            ),
        }


# Backward-friendly spelling for callers that prefer title case.
Cople = COPLE


__all__ = [
    "COPLE",
    "Cople",
    "CopleInfluentialTokens",
    "CopleOptimizer",
    "CopleGradientComputer",
]
