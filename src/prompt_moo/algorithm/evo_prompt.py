"""EvoPrompt algorithm: evolutionary prompt optimization.

Implements EvoPrompt (Guo et al., ICLR 2024, https://arxiv.org/abs/2309.08532)
which uses LLM-based crossover and mutation operators within classical
evolutionary strategies to optimize prompts.

Two evolutionary strategies are supported:

**Genetic Algorithm (GA).**
  Selection uses roulette wheel sampling with probability proportional to
  fitness.  Crossover asks the LLM to combine two parent prompts.  Mutation
  asks the LLM to introduce a random variation.  The population is merged
  (old + new) and the top-*N* by fitness survive.

**Differential Evolution (DE).**
  The standard DE formula *v = P_base + F·(P_r1 − P_r2)* is adapted to
  natural language through a four-step LLM process:

  1. Select two random prompts *P_r1*, *P_r2*.  Ask the LLM: "What are the
     *different parts* between these two prompts?"  (Analog of *P_r1 − P_r2*.)
  2. Ask the LLM: "Mutate these differences."  (Analog of scaling factor *F*.)
  3. Select the fittest prompt as the base *P_base*.  Ask the LLM:
     "Incorporate these mutated differences into the base prompt."
     (Analog of *P_base + v*.)
  4. Crossover between the original and generated prompt.

  DE uses strict 1-to-1 replacement: offspring replaces parent only if it
  scores higher.

Module contents:
    EvoPromptPopulationMember — prompt candidate + fitness score + per-objective
        performance cache.
    DETriplet — three distinct population members for a DE mutation step.
    EvoPromptSampler — selection operators (roulette wheel for GA, uniform for DE).
    EvoPrompt — main algorithm class.
    EvoPromptOptimizer — LLM-based crossover/mutation optimizer.
    EvoPromptGradientComputer — deterministic score summary (no LLM).
"""

import json
import math
import os
import random as _random
import time
import warnings
from datetime import datetime
from typing import (
    Any,
    ClassVar,
    Dict,
    List,
    Optional,
    Tuple,
    Union,
)

import pandas as pd
from concurry import ProgressBar
from morphic import Typed, validate
from morphic.typed import format_exception_msg
from pydantic import Field, PrivateAttr

from ..data_structures import (
    Batch,
    DatasetSample,
    NumericFeedback,
    PredictionResult,
    Task,
    TextGradient,
    TextualFeedback,
    DETriplet,
    EvoPromptPopulationMember
)
from ..config import promptmoo_config
from ..data_input import Dataset
from ..gradient_computer import GradientComputer
from ..llm_utils import apply_prompt_suffix
from ..loss_computer import LossComputer
from ..metrics import Metric
from ..observability import ObservabilityManager
from ..prompt_algorithm import PromptAlgorithm, should_evaluate_at_step
from ..prompt_optimizer import PromptOptimizer
from ..prompt_template import PromptTemplate
from ..task_predictor import TaskPredictor
from ..prompt_trajectory import (
    PromptTrajectory,
    TrajectoryElement,
)
from ..types import EvoStrategy, extract_instructions_json

# ---------------------------------------------------------------------
# Selection / Sampling
# ---------------------------------------------------------------------


class EvoPromptSampler(Typed):
    """Stateless sampling utilities for EvoPrompt.

    Purely a namespace for selection strategies — carries **no population**.
    The caller passes the population list to each method.

    Two selection strategies:

    **GA — roulette wheel.**  Selection probability is proportional to
    fitness via softmax.  Members with higher ``fitness_score`` are more
    likely to be chosen as parents for crossover and mutation.  The
    ``temperature`` parameter controls exploration vs exploitation.

    **DE — uniform random.**  All eligible members have equal probability,
    matching the standard DE formula where ``P_{r1}`` and ``P_{r2}`` are
    drawn uniformly at random.

    Attributes:
        strategy: ``"ga"`` for roulette wheel or ``"de"`` for uniform random.
        temperature: Softmax temperature for GA selection (ignored for DE).
    """

    strategy: EvoStrategy
    temperature: float = 1.0

    # ------------------------------------------------------------------
    # Public API — population is always passed in
    # ------------------------------------------------------------------

    def sample_parents(
        self,
        population: List[EvoPromptPopulationMember],
        n: int = 2,
        *,
        exclude: Optional[int] = None,
    ) -> List[EvoPromptPopulationMember]:
        """Sample *n* distinct parents from *population*.

        Args:
            population: Current population to sample from.
            n: Number of parents to select.
            exclude: Optional index to exclude (e.g. the base prompt in DE
                so it is not also selected as ``P_r1`` or ``P_r2``).

        Returns:
            List of *n* distinct ``EvoPromptPopulationMember`` instances.

        Raises:
            ValueError: If the eligible population is smaller than *n*.
        """
        eligible: int = len(population) - (1 if exclude is not None else 0)
        if eligible < n:
            raise ValueError(
                f"EvoPromptSampler.sample_parents: need {n} parents but only "
                f"{eligible} eligible member(s) in population of size "
                f"{len(population)} (excluding index {exclude})."
            )

        if self.strategy == EvoStrategy.GA:
            indices: List[int] = self._roulette_wheel_indices(population, n, exclude=exclude)
        elif self.strategy == EvoStrategy.DE:
            indices = self._uniform_random_indices(population, n, exclude=exclude)
        else:
            raise ValueError(
                f"EvoPromptSampler: unknown strategy {self.strategy!r}. "
                f"Must be 'ga' or 'de'."
            )

        return [population[i] for i in indices]

    def sample_de_triplet(
        self,
        population: List[EvoPromptPopulationMember],
    ) -> DETriplet:
        """Sample a DE triplet for a mutation step.

        The *base* (``P_base``) is always the fittest member of the
        population, so the mutated differences are always incorporated
        into the best prompt found so far.  The two donors ``P_r1`` and
        ``P_r2`` are drawn uniformly at random from the remaining members,
        matching the standard DE formula.

        Args:
            population: Current population to sample from.

        Returns:
            ``DETriplet`` with ``base_idx``, ``r1_idx``, ``r2_idx`` and
            the corresponding ``EvoPromptPopulationMember`` references.

        Raises:
            ValueError: If the population has fewer than 3 members.
        """
        if len(population) < 3:
            raise ValueError(
                f"EvoPromptSampler.sample_de_triplet: DE requires at least 3 "
                f"population members, got {len(population)}."
            )

        base_idx: int = max(
            range(len(population)),
            key=lambda i: population[i].fitness_score,
        )
        donor_indices: List[int] = self._uniform_random_indices(
            population, 2, exclude=base_idx,
        )
        return DETriplet(
            base_idx=base_idx,
            r1_idx=donor_indices[0],
            r2_idx=donor_indices[1],
            base=population[base_idx],
            r1=population[donor_indices[0]],
            r2=population[donor_indices[1]],
        )

    # ------------------------------------------------------------------
    # Private: strategy-specific index sampling
    # ------------------------------------------------------------------

    def _roulette_wheel_indices(
        self,
        population: List[EvoPromptPopulationMember],
        n: int,
        *,
        exclude: Optional[int] = None,
    ) -> List[int]:
        """GA selection: softmax-weighted sampling without replacement.

        Args:
            population: Current population.
            n: Number of indices to sample.
            exclude: Index to exclude from the candidate pool.

        Returns:
            List of *n* distinct integer indices into *population*.
        """
        candidates: List[int] = []
        fitness_values: List[float] = []
        for i, member in enumerate(population):
            if i == exclude:
                continue
            candidates.append(i)
            fitness_values.append(member.fitness_score)

        if len(candidates) == 0:
            return []

        temp: float = max(self.temperature, 1e-8)
        scaled: List[float] = [f / temp for f in fitness_values]
        max_scaled: float = max(scaled)
        exp_values: List[float] = [math.exp(f - max_scaled) for f in scaled]
        total: float = sum(exp_values)
        probabilities: List[float] = [e / total for e in exp_values]

        selected: List[int] = []
        remaining_candidates: List[int] = list(candidates)
        remaining_probs: List[float] = list(probabilities)

        for _ in range(n):
            prob_sum: float = sum(remaining_probs)
            if prob_sum <= 1e-12:
                norm_probs: List[float] = [
                    1.0 / len(remaining_candidates)
                ] * len(remaining_candidates)
            else:
                norm_probs = [p / prob_sum for p in remaining_probs]

            r: float = _random.random()
            cumulative: float = 0.0
            chosen_local: int = 0
            for j, p in enumerate(norm_probs):
                cumulative += p
                if r < cumulative:
                    chosen_local = j
                    break

            selected.append(remaining_candidates[chosen_local])
            remaining_candidates.pop(chosen_local)
            remaining_probs.pop(chosen_local)

        return selected

    def _uniform_random_indices(
        self,
        population: List[EvoPromptPopulationMember],
        n: int,
        *,
        exclude: Optional[int] = None,
    ) -> List[int]:
        """DE selection: uniform random sampling without replacement.

        Args:
            population: Current population.
            n: Number of indices to sample.
            exclude: Index to exclude from the candidate pool.

        Returns:
            List of *n* distinct integer indices into *population*.
        """
        candidates: List[int] = [
            i for i in range(len(population)) if i != exclude
        ]
        return _random.sample(candidates, n)


# ---------------------------------------------------------------------
# EvoPrompt Gradient Computer
# ---------------------------------------------------------------------


class EvoPromptGradientComputer(GradientComputer):
    """EvoPrompt gradient computer — deterministic score summary only.

    Produces one ``TextGradient`` per task containing the average numeric
    score from the feedbacks.  No LLM calls are made; the optimizer
    infers improvement direction from the population fitness.

    For **DE** difference extraction (LLM-based), see
    ``EvoPromptOptimizer.extract_differences()``.

    Aliases: ``"evo_prompt"``, ``"evoprompt"``.
    """

    aliases = ["evo_prompt", "evoprompt"]

    # ------------------------------------------------------------------
    # Score summary (no LLM) — used by both GA and DE
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_score_summary(
        *,
        feedbacks: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]],
        tasks: List[Task],
    ) -> Dict[Task, List[TextGradient]]:
        """Deterministic score summary, no LLM calls."""
        result: Dict[Task, List[TextGradient]] = {}
        for task, feedback_list in feedbacks.items():
            scores = [
                fb.value for fb in feedback_list if isinstance(fb, NumericFeedback)
            ]
            if len(scores) > 0:
                avg = sum(scores) / len(scores)
                result[task] = [TextGradient(
                    task_name=task.task_name,
                    gradient_text=f"Average score: {avg:.4f}",
                    based_on_feedbacks=[],
                    gradient_prompt=None,
                )]
            else:
                result[task] = []
        return result

    @validate
    def compute(
        self,
        feedbacks: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]],
        prompt_template: PromptTemplate,
        tasks: List[Task],
        llm_pool: Optional[Any],
        gradient_batch_size: int,
        verbosity: int = 1,
        *,
        use_textual_feedback: bool = False,
        predictions: Optional[List[PredictionResult]] = None,
        ground_truths: Optional[List[DatasetSample]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        gradient_task_strategy: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[Task, List[TextGradient]]:
        """Compute gradients — deterministic score summary (no LLM).

        Returns one ``TextGradient`` per task with the average numeric
        score.  Strategy-independent: both GA and DE use this summary.
        """
        return self._compute_score_summary(feedbacks=feedbacks, tasks=tasks)


# ---------------------------------------------------------------------
# EvoPrompt Optimizer (stub — full implementation pending)
# ---------------------------------------------------------------------


class EvoPromptOptimizer(PromptOptimizer):
    """EvoPrompt-specific optimizer using LLM-based crossover and mutation.

    **GA operations:**

    - *Crossover*: "Here are two prompts. Combine them into a single new
      prompt that inherits the best qualities of each."
    - *Mutation*: "Alter this prompt slightly, introducing a random variation."

    **DE operations:**

    - *Extract differences* (step 1): Given two prompts P_r1 and P_r2,
      ask the LLM to identify the differing parts (analog of P_r1 − P_r2).
    - *Mutate differences* (step 2): Ask the LLM to mutate the extracted
      differences (analog of scaling factor F).
    - *Incorporate* (step 3): Take the mutated differences and the base
      prompt, ask the LLM to build a new prompt incorporating them
      (analog of P_base + F·(P_r1 − P_r2)).

    Aliases: ``"evo_prompt"``, ``"evoprompt"``.
    """

    aliases = ["evo_prompt", "evoprompt"]

    # ------------------------------------------------------------------
    # Meta-prompt builders
    # ------------------------------------------------------------------

    @staticmethod
    def _build_crossover_prompt(
        *,
        parent_a: PromptTemplate,
        parent_b: PromptTemplate,
    ) -> str:
        """GA crossover: combine two parent prompts.

        Shows only the per-task instruction lines, not the full skeleton.
        Returns a prompt that asks for a clean JSON object.
        """
        lines_a = "\n".join(
            f"- {t.task_name}: {parent_a.instruction[t.task_name]}"
            for t in parent_a.tasks
        )
        lines_b = "\n".join(
            f"- {t.task_name}: {parent_b.instruction[t.task_name]}"
            for t in parent_b.tasks
        )
        task_names_json = json.dumps([t.task_name for t in parent_a.tasks])
        return (
            "You are a serial Prompt Optimizer. Your task is to combine "
            "two sets of per-task instructions into a single improved set "
            "that inherits the best qualities of each.\n\n"
            "## Instructions A:\n"
            f"{lines_a}\n\n"
            "## Instructions B:\n"
            f"{lines_b}\n\n"
            "Create a new set of instructions that combines the strongest "
            "elements of both above. Return ONLY a JSON object mapping "
            f"each task name (one of {task_names_json}) to its instruction "
            "text. Do NOT include the output format or skeleton — just the "
            "instruction text per task.\n\n"
            "Example response format:\n"
            "{\"task_a\": \"improved instruction text...\", "
            "\"task_b\": \"other improved text...\"}"
        )

    @staticmethod
    def _build_mutation_prompt(
        *,
        parent: PromptTemplate,
    ) -> str:
        """GA mutation: introduce a random variation.

        Shows only the per-task instruction lines, not the full skeleton.
        """
        task_names_json = json.dumps([t.task_name for t in parent.tasks])
        lines = "\n".join(
            f"- {t.task_name}: {parent.instruction[t.task_name]}"
            for t in parent.tasks
        )
        return (
            "You are a serial Prompt Optimizer. Your task is to alter the "
            "following per-task instructions slightly, introducing a "
            "creative variation that may improve performance.\n\n"
            "## Original Instructions:\n"
            f"{lines}\n\n"
            "Produce a modified version of the instructions. Return ONLY "
            f"a JSON object mapping each task name (one of {task_names_json}) "
            "to its modified instruction text. Do NOT include the output "
            "format or skeleton — just the instruction text per task."
        )

    @staticmethod
    def _build_mutate_diffs_prompt(
        *,
        differences_json: str,
    ) -> str:
        """DE step 2: mutate the extracted differences.

        The differences JSON was produced by the gradient computer
        (P_r1 − P_r2).  This prompt asks the LLM to introduce creative
        variations (analog of scaling factor F).
        """
        return (
            "You are a serial Prompt Optimizer. Below is a JSON object "
            "describing the differences between two prompts. Your task is "
            "to mutate these differences — introduce creative variations "
            "that may lead to better performance.\n\n"
            "## Differences:\n"
            f"{differences_json}\n\n"
            "Return a mutated version of the differences in the same JSON "
            "format. Return ONLY the JSON, with no extra commentary."
        )

    @staticmethod
    def _build_incorporate_prompt(
        *,
        base_prompt: PromptTemplate,
        mutated_differences: List[str],
    ) -> str:
        """DE step 3: incorporate mutated differences into the base prompt.

        The analog of *P_base + F·(P_r1 − P_r2)*.
        Returns a prompt asking the LLM to build new per-task instructions.
        """
        diff_lines = "\n".join(
            f"{i + 1}. {d}" for i, d in enumerate(mutated_differences)
        )
        # Build a list of task names for the expected JSON format.
        task_names = [t.task_name for t in base_prompt.tasks]
        expected_json = "{\n" + ",\n".join(
            f'  "{name}": "<improved instruction for {name}>"'
            for name in task_names
        ) + "\n}"

        return (
            "You are a serial Prompt Optimizer and your task is to take "
            "the base prompt and the mutated differences, and build a new "
            "prompt that builds on the base prompt by incorporating the "
            "mutated differences.\n\n"
            "## Base-Prompt\n"
            f"{base_prompt.render_instructions()}\n\n"
            "## Mutated Differences\n"
            f"{diff_lines}\n\n"
            "Create a new improved prompt that incorporates the mutated "
            "differences into the base prompt.\n\n"
            "Return ONLY a JSON object mapping each task name to its "
            "improved instruction string.  Do NOT return the output format "
            "or scoring rubric — return the actual instruction text for "
            "each task.\n\n"
            f"{expected_json}\n\n"
            "Do NOT include any explanations or text outside the JSON."
        )

    @staticmethod
    def _parse_json_diffs(response: str) -> List[str]:
        """Parse the LLM's JSON diff response into a list of strings.

        Handles both the initial diff extraction (keys → values) and the
        mutated diff response.  Falls back to treating the entire response
        as a single diff if JSON parsing fails.
        """
        try:
            from ..types import clean_json_response
            import json

            cleaned = clean_json_response(response)
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return [f"{k}: {v}" for k, v in parsed.items()]
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        except Exception:
            pass
        # Fallback: return the raw text as a single diff
        return [response.strip()]

    # ------------------------------------------------------------------
    # Main interface
    # ------------------------------------------------------------------

    @validate
    def create_meta_prompt(
        self,
        *,
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        trajectory: Optional[PromptTrajectory] = None,
        batch: Optional[Batch] = None,
        task_demonstrations: Optional[List[DatasetSample]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        predictions: Optional[List[PredictionResult]] = None,
        ground_truths: Optional[List[DatasetSample]] = None,
        optimizer_task_strategy: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        """Build the meta-prompt for the evolutionary operation.

        The ``kwargs`` must contain:
        - ``operation``: ``"crossover"``, ``"mutation"``, ``"de_mutate_diff"``,
          or ``"de_incorporate"``.
        - ``parent_a`` / ``parent_b``: ``PromptTemplate`` (for crossover).
        - ``parent``: ``PromptTemplate`` (for mutation).
        - ``differences_json``: str (for de_mutate_diff).
        - ``base_prompt``: ``PromptTemplate`` (for de_incorporate).
        - ``mutated_differences``: ``List[str]`` (for de_incorporate).

        Returns:
            Meta-prompt string.
        """
        operation: str = kwargs.get("operation", "crossover")

        if operation == "crossover":
            parent_a: PromptTemplate = kwargs["parent_a"]
            parent_b: PromptTemplate = kwargs["parent_b"]
            return self._build_crossover_prompt(
                parent_a=parent_a, parent_b=parent_b,
            )

        if operation == "mutation":
            parent: PromptTemplate = kwargs["parent"]
            return self._build_mutation_prompt(parent=parent)

        if operation == "de_mutate_diff":
            differences_json: str = kwargs["differences_json"]
            return self._build_mutate_diffs_prompt(
                differences_json=differences_json,
            )

        if operation == "de_incorporate":
            base_prompt: PromptTemplate = kwargs["base_prompt"]
            mutated_differences: List[str] = kwargs["mutated_differences"]
            return self._build_incorporate_prompt(
                base_prompt=base_prompt,
                mutated_differences=mutated_differences,
            )

        raise ValueError(
            f"EvoPromptOptimizer: unknown operation {operation!r}. "
            f"Must be 'crossover', 'mutation', 'de_mutate_diff', "
            f"or 'de_incorporate'."
        )

    @validate
    def parse_meta_prompt_response(
        self,
        *,
        response: str,
        tasks: List[Task],
        **kwargs: Any,
    ) -> Dict[str, str]:
        """Parse the optimizer LLM response into a task → instruction dict.

        Uses ``extract_instructions_json`` for structured responses.
        For DE diff/mutate operations, the raw text is also accepted.
        """
        task_names: List[str] = [t.task_name for t in tasks]
        return extract_instructions_json(response, task_names=task_names)

    # ------------------------------------------------------------------
    # DE pipeline helpers (called by EvoPrompt._run_optimize)
    # ------------------------------------------------------------------

    @staticmethod
    def _build_diff_prompt(
        *,
        prompt_a: PromptTemplate,
        prompt_b: PromptTemplate,
    ) -> str:
        """Build the difference-extraction meta-prompt for DE step 1.

        Asks the LLM to compare two prompts and return a JSON dict mapping
        differing parts of Prompt 1 to their counterparts in Prompt 2.
        This is the analog of *P_r1 − P_r2* in standard DE.
        """
        return (
            "We have 2 prompts for the same task that will be given to you, "
            "you need to analyze both the prompts and find differences "
            "between the prompts.\n\n"
            "## Prompt 1:\n"
            f"{prompt_a.render_instructions()}\n\n"
            "## Prompt 2:\n"
            f"{prompt_b.render_instructions()}\n\n"
            "Return the different parts of the prompts from both prompts "
            "in a JSON Format:\n\n"
            "{\n"
            '  "Part-of-Prompt_1": "Corresponding Part of Prompt 2",\n'
            '  "Part-of-Prompt_1": "Corresponding Part of Prompt 2"\n'
            "}\n\n"
            "DO NOT include any explanations or text outside the JSON."
        )

    def extract_differences(
        self,
        *,
        prompt_a: PromptTemplate,
        prompt_b: PromptTemplate,
        llm_pool: Any,
        verbosity: int = 1,
    ) -> str:
        """DE step 1: extract differences between two prompts via LLM.

        The analog of *P_r1 − P_r2* in standard DE.  Asks the LLM to
        identify differing parts and return them as a JSON dict.

        Args:
            prompt_a: First prompt (P_r1).
            prompt_b: Second prompt (P_r2).
            llm_pool: LLM pool for calling the optimizer LLM.
            verbosity: Logging level.

        Returns:
            JSON string of differences (keys from prompt_a, values from
            prompt_b).
        """
        diff_prompt: str = self._build_diff_prompt(
            prompt_a=prompt_a, prompt_b=prompt_b,
        )
        prompts = apply_prompt_suffix([diff_prompt], llm_pool)
        responses = llm_pool.call_llm_batch(
            prompts=prompts,
            verbosity=verbosity,
        ).result(timeout=promptmoo_config.defaults.batch_invocation_timeout)
        return responses[0] if len(responses) > 0 else "{}"

    def mutate_differences(
        self,
        *,
        differences_json: str,
        llm_pool: Any,
        verbosity: int = 1,
    ) -> List[str]:
        """DE step 2: ask the LLM to mutate extracted differences.

        Args:
            differences_json: JSON string of differences from gradient computer.
            llm_pool: LLM pool for calling the optimizer LLM.
            verbosity: Logging level.

        Returns:
            List of mutated difference strings.
        """
        meta = self._build_mutate_diffs_prompt(
            differences_json=differences_json,
        )
        prompts = apply_prompt_suffix([meta], llm_pool)
        responses = llm_pool.call_llm_batch(
            prompts=prompts,
            verbosity=verbosity,
        ).result(timeout=promptmoo_config.defaults.batch_invocation_timeout)
        response = responses[0] if len(responses) > 0 else "{}"
        return self._parse_json_diffs(response)

    def incorporate_into_base(
        self,
        *,
        base_prompt: PromptTemplate,
        mutated_differences: List[str],
        llm_pool: Any,
        tasks: List[Task],
        verbosity: int = 1,
    ) -> Dict[str, str]:
        """DE step 3: incorporate mutated differences into base prompt.

        Returns:
            Dict mapping task_name → new instruction string.
        """
        meta = self._build_incorporate_prompt(
            base_prompt=base_prompt,
            mutated_differences=mutated_differences,
        )
        prompts = apply_prompt_suffix([meta], llm_pool)
        responses = llm_pool.call_llm_batch(
            prompts=prompts,
            verbosity=verbosity,
        ).result(timeout=promptmoo_config.defaults.batch_invocation_timeout)
        response = responses[0] if len(responses) > 0 else ""
        return self.parse_meta_prompt_response(
            response=response, tasks=tasks,
        )


# ---------------------------------------------------------------------
# EvoPrompt Algorithm
# ---------------------------------------------------------------------
class EvoPrompt(PromptAlgorithm):
    """EvoPrompt algorithm implementation (Guo et al., ICLR 2024).

    Maintains a population of prompt candidates and evolves them using
    LLM-based crossover and mutation operators within either a Genetic
    Algorithm (GA) or Differential Evolution (DE) framework.

    The user provides an initial ``List[PromptTemplate]`` which seeds the
    population.  The sampler keeps at most *K = len(initial_prompts)*
    members — the top-K most fit prompts at any time.

    Core loop (per optimization step):
    1. Predict — generate predictions using the current best prompt.
    2. Compute Losses — evaluate fitness of each population member.
    3. Compute Gradients — deterministic score summary (no LLM).
    4. Optimize — select parents, evolve offspring, update population.

    Key hyperparameters:
        strategy: ``"ga"`` (Genetic Algorithm) or ``"de"`` (Differential Evolution).
        initial_prompts: Seed prompts provided by the user.  The population
            size K equals ``len(initial_prompts)``.

    DE uses strict 1-to-1 replacement: offspring replaces parent only if its
    ``fitness_score`` is strictly higher.

    Aliases: ``"evo_prompt"``, ``"evoprompt"``.
    """

    aliases = ["evo_prompt", "evoprompt"]

    # Evolutionary strategy
    strategy: EvoStrategy = EvoStrategy.GA

    # Seed prompts — population size K = len(initial_prompts).
    initial_prompts: List[PromptTemplate] = Field(default_factory=list)  # List[PromptTemplate]

    # Optional dataset name — used to pick the default fitness metric
    # (see :attr:`DEFAULT_FITNESS_METRIC`).
    dataset_name: Optional[str] = None

    # Per-task fitness metric overrides: ``{task_name: metric_name}``.
    # Takes precedence over :attr:`DEFAULT_FITNESS_METRIC` and
    # :attr:`task_losses` in :meth:`_resolve_fitness_metric_name`.
    fitness_metric_overrides: Dict[str, str] = Field(default_factory=dict)

    # Components
    loss_computer: Dict[str, Any] = Field(
        default_factory=lambda: {"name": "task-level"}
    )
    gradient_computer: Dict[str, Any] = Field(
        default_factory=lambda: {"name": "evo_prompt"}
    )
    prompt_optimizer: Dict[str, Any] = Field(
        default_factory=lambda: {"name": "evo_prompt"}
    )

    # Task losses: task_name -> metric name
    task_losses: Dict[str, str] = Field(default_factory=dict)

    # Paper-faithful defaults: no LLM-generated textual feedback or gradients.
    loss_llm: Optional[Any] = None
    gradient_llm: Optional[Any] = None

    # LLM temperatures
    task_llm_temperature: Optional[float] = Field(default=0.0, ge=0.0, le=2.0)
    optimizer_llm_temperature: Optional[float] = Field(default=1.0, ge=0.0, le=2.0)

    # Population — the single source of truth for all prompt candidates.
    # Public so that pipeline components (gradient computer, optimizer)
    # can read it directly.
    population: List[EvoPromptPopulationMember] = Field(default_factory=list)

    # --- Private mutable state for snp_log / run_log tracking ---
    _last_selected_parents: Optional[List[EvoPromptPopulationMember]] = PrivateAttr(
        default=None
    )
    _last_selected_triplet: Optional[DETriplet] = PrivateAttr(default=None)
    _last_new_prompt: Optional[Any] = PrivateAttr(default=None)
    # DE-only: cached outputs of the 3 DE pipeline stages, recorded into
    # run_logs/step_NNNN.parquet as ``differences_json``, ``mutated_diffs``,
    # and ``incorporation_instructions`` columns so the full DE trajectory
    # is inspectable after a run.
    _last_differences_json: Optional[str] = PrivateAttr(default=None)
    _last_mutated_diffs: Optional[List[str]] = PrivateAttr(default=None)
    _last_incorporation_instructions: Optional[Dict[str, str]] = PrivateAttr(
        default=None
    )

    def add_or_replace(self, member: EvoPromptPopulationMember) -> bool:
        """Add *member* to the population, enforcing the top-K cap.

        Operates directly on :attr:`population`.  If the population has
        fewer than ``len(initial_prompts)`` members, the member is added
        unconditionally.  Otherwise the weakest member is replaced *only
        if* the new member is fitter.

        Returns:
            ``True`` if the member was admitted, ``False`` if discarded.
        """
        cap: int = len(self.initial_prompts)
        if len(self.population) < cap:
            self.population.append(member)
            return True
        weakest_idx: int = min(
            range(len(self.population)),
            key=lambda i: self.population[i].fitness_score,
        )
        if member.fitness_score > self.population[weakest_idx].fitness_score:
            self.population[weakest_idx] = member
            return True
        return False

    # ------------------------------------------------------------------
    # Final prompt selection
    # ------------------------------------------------------------------

    def _get_final_prompt(self, current_prompt: PromptTemplate) -> PromptTemplate:
        """Return the fittest prompt from the population.

        Overrides the base-class hook so that ``train()`` returns the
        prompt with the highest fitness score rather than the last
        accepted prompt.
        """
        if len(self.population) == 0:
            return current_prompt
        fittest: EvoPromptPopulationMember = max(
            self.population, key=lambda m: m.fitness_score
        )
        return fittest.prompt_template

    # ------------------------------------------------------------------
    # train() override — evaluate only the new prompt per step
    # ------------------------------------------------------------------

    @validate
    def train(
        self,
        dataset: Dataset,
        initial_prompt: PromptTemplate,
        output_dir: Optional[str] = None,
        start_step: int = 1,
    ) -> Dict[str, Any]:
        """EvoPrompt training loop — evaluates **only** the new prompt per step.

        The entire population is evaluated once on the **training** split in
        :meth:`_before_train` before the loop starts.  Each optimization
        step then:

        1. Selects parents (GA) or a triplet (DE) from the already-evaluated
           population — **no LLM evaluation** of existing members.
        2. Generates a new prompt via LLM-based crossover (+ optional
           mutation for GA).
        3. Evaluates **only** the new prompt on the training batch.
        4. Admits the new prompt into the population via
           :meth:`add_or_replace` (top-K cap); the weakest member is
           evicted only if the new prompt is fitter.

        Population fitness scores are driven exclusively by the training
        data.  The base class ``evaluate()`` (called for periodic / final
        evaluation) always uses the **test** split, so the returned
        ``final_prompt`` is the one with the highest training fitness,
        evaluated on held-out data.

        Args:
            dataset: Dataset object with train/test data.
            initial_prompt: Initial prompt template (used as the
                structural template for new prompts).
            output_dir: Optional output directory (auto-generated if None).
            start_step: Optimization step to start/resume from (default: 1).

        Returns:
            Dict with final_prompt, output_dir, run_id, run_config, run_logs.
        """
        run_id: str = datetime.now().strftime("%Y%m%d_%H%M%S")

        if self.loss_batch_size is None:
            raise ValueError(
                f"{self.__class__.__name__}: loss_batch_size is None. "
                f"Either pass it explicitly or use an algorithm subclass "
                f"that sets it automatically via pre_initialize."
            )
        if self.gradient_batch_size is None:
            raise ValueError(
                f"{self.__class__.__name__}: gradient_batch_size is None. "
                f"Either pass it explicitly or use an algorithm subclass "
                f"that sets it automatically via pre_initialize."
            )

        _substep_delay: Optional[float] = self.substep_delay
        if _substep_delay is None:
            _substep_delay = promptmoo_config.defaults.substep_delay
        if output_dir is None:
            output_dir = (
                f"outputs/{self.class_name}_{dataset.dataset_name}"
                f"_{self.name}_{run_id}"
            )
        os.makedirs(output_dir, exist_ok=True)
        self._output_dir = output_dir
        if self.verbosity >= 1:
            print(f"Output directory: {output_dir}")

        run_config: Dict[str, Any] = self._build_run_config(
            initial_prompt=initial_prompt, start_step=start_step,
        )
        observer: ObservabilityManager = ObservabilityManager(
            output_dir=output_dir, verbosity=self.verbosity,
        )
        observer.log_config(run_config)

        predictor: TaskPredictor = TaskPredictor.of(self.task_predictor["name"])
        loss_comp: LossComputer = LossComputer.of(self.loss_computer["name"])
        optimizer: PromptOptimizer = PromptOptimizer.of(
            self.prompt_optimizer["name"],
        )

        current_prompt: PromptTemplate = initial_prompt
        train_data: pd.DataFrame = dataset.train()
        self._input_col_labels = initial_prompt.input_col_labels
        self._task_output_specs = {
            task.task_name: dataset.task_output_specs[task.task_name]
            for task in self.tasks
            if task.task_name in dataset.task_output_specs
        }

        # --- Seed & evaluate the entire population once ---
        self._before_train(dataset=dataset, initial_prompt=initial_prompt)
        self._task_demonstrations = []

        # --- Step 0: Baseline evaluation (initial prompt, no optimisation) ---
        if should_evaluate_at_step(
            step=0,
            total_steps=self.steps,
            eval_every=self.eval_every,
            eval_initial_prompt=self.eval_initial_prompt,
            eval_first_step=self.eval_first_step,
            eval_last_step=self.eval_last_step,
        ):
            if self.verbosity >= 2:
                print("\n===== Step 0 (Baseline Evaluation) =====")
            eval_results_0: Dict[str, Any] = self.evaluate(
                dataset=dataset, prompt=current_prompt, step=0,
            )
            self._record_evaluation(
                observer=observer, step=0, results=eval_results_0,
            )
            if self.verbosity >= 2:
                print(
                    f"  Baseline evaluation complete on "
                    f"{len(eval_results_0['prompt_predictions'])} predictions"
                )

        # --- Optimisation loop: Steps 1..steps ---
        current_step: int = start_step
        try:
            for step in ProgressBar(
                list(range(start_step, self.steps + 1)),
                desc="Algorithm Progress",
                disable=self.verbosity == 0,
                style="notebook",
            ):
                current_step = step
                step_prefix: str = f"[Step {step}/{self.steps}]"
                if self.verbosity >= 2:
                    print(f"\n===== Step {step}/{self.steps} =====")
                observer.log_step_start(step)

                # Use the fittest prompt as the structural template
                current_prompt = self._get_final_prompt(current_prompt)

                # Sample a batch for evaluating the new prompt
                batch: Batch = self._sample_batch(
                    data=train_data, dataset=dataset, step=step,
                )
                self._record_batch(observer=observer, batch=batch)

                self._task_demonstrations = self._sample_task_demonstrations(
                    data=train_data,
                    dataset=dataset,
                    batch=batch,
                    step=step,
                )

                self._record_algorithm_context(observer=observer, step=step)

                if _substep_delay > 0:
                    time.sleep(_substep_delay)

                # ---- Step 4 (generate): crossover/mutation → new prompt ----
                if self.verbosity >= 2:
                    print(
                        f"\n{step_prefix} Generating new prompt via "
                        f"{self.strategy.upper()}..."
                    )

                empty_gradients: Dict[Task, List[TextGradient]] = {}
                (
                    new_prompt,
                    best_meta_prompt,
                    best_raw_response,
                    _candidate_prompts,
                    _candidate_scores,
                ) = self._run_optimize(
                    optimizer=optimizer,
                    gradients=empty_gradients,
                    current_prompt=current_prompt,
                    batch=batch,
                    step=step,
                )

                if _substep_delay > 0:
                    time.sleep(_substep_delay)

                # ---- Evaluate ONLY the new prompt ----
                if self.verbosity >= 2:
                    print(
                        f"\n{step_prefix} Evaluating new prompt on "
                        f"{len(batch.samples)} samples..."
                    )

                algo_ctx: Dict[str, Any] = self._get_algorithm_context(step)
                predictions: List[PredictionResult] = predictor.predict(
                    batch,
                    new_prompt,
                    self.task_llm,
                    verbosity=self.verbosity,
                    **algo_ctx,
                )
                self._record_predictions(
                    observer=observer, predictions=predictions,
                )

                loss_context: Dict[str, Any] = self._build_loss_context(step=step)
                feedbacks: Dict[
                    Task, List[Union[NumericFeedback, TextualFeedback]],
                ] = loss_comp.compute(
                    predictions=predictions,
                    ground_truths=batch.samples,
                    tasks=self.tasks,
                    prompt_template=new_prompt,
                    llm_pool=self.loss_llm,
                    loss_batch_size=self.loss_batch_size,
                    verbosity=self.verbosity,
                    **loss_context,
                )
                self._record_feedbacks(observer=observer, feedbacks=feedbacks)

                # Population fitness is based only on the training batch used
                # for optimization; the test split is reserved for step-end
                # eval_step_{step}.parquet logging.
                performance: List[Metric] = []
                for task in self.tasks:
                    task_fbs: List[NumericFeedback] = [
                        fb for fb in feedbacks.get(task, [])
                        if isinstance(fb, NumericFeedback)
                    ]
                    if len(task_fbs) > 0:
                        performance.append(
                            self._to_fitness_metric(
                                task_fbs[0].metric, task.task_name,
                            )
                        )
                    else:
                        metric_name: str = self._resolve_fitness_metric_name(
                            task.task_name,
                        )
                        metric_cls = Metric.get_subclass(metric_name)
                        performance.append(metric_cls(value=0.0))

                member: EvoPromptPopulationMember = (
                    EvoPromptPopulationMember(
                        member_id=len(self.population),
                        prompt_template=new_prompt,
                        performance_list=performance,
                        metadata={
                            "step": step,
                            "source": "crossover_mutation",
                        },
                    )
                )

                # Admission: replace weakest if new prompt is fitter
                accepted: bool = self.add_or_replace(member)

                if self.verbosity >= 1:
                    status: str = "accepted" if accepted else "rejected"
                    print(
                        f"  {step_prefix} New prompt "
                        f"fitness={member.fitness_score:.4f} — {status}"
                    )

                # Record prompt update to observer
                self._record_prompt_update(
                    observer=observer,
                    old_prompt=current_prompt,
                    new_prompt=new_prompt,
                    meta_prompt=best_meta_prompt,
                    optimizer_response=best_raw_response,
                    num_candidates_attempted=1,
                    num_candidates_succeeded=1,
                )
                observer.record(key="prompt_accepted", value=accepted)

                # DE-specific: record the full DE pipeline outputs so each
                # step_NNNN.parquet row in run_logs has the differences
                # JSON, mutated diffs, and parsed incorporation instructions
                # in dedicated columns (in addition to the concatenated
                # meta_prompt string). For GA, these are None and the
                # columns are still emitted (so schema is consistent).
                observer.record(
                    key="differences_json",
                    value=self._last_differences_json,
                )
                observer.record(
                    key="mutated_diffs",
                    value=self._last_mutated_diffs,
                )
                observer.record(
                    key="incorporation_instructions",
                    value=self._last_incorporation_instructions,
                )

                # Write population snapshot (snp_log) and algorithm state
                self._write_snp_log(step=step)
                self._record_algorithm_state(observer=observer)

                if self.verbosity >= 2:
                    best: PromptTemplate = self._get_final_prompt(current_prompt)
                    print("=" * 80)
                    print(best.render_instructions())
                    print("=" * 80)

                # Only the training split informs acceptance/rejection. The
                # test split is used after the step completes, strictly for
                # logging/checkpointing in eval_step_{step}.parquet.
                if should_evaluate_at_step(
                    step=step,
                    total_steps=self.steps,
                    eval_every=self.eval_every,
                    eval_initial_prompt=self.eval_initial_prompt,
                    eval_first_step=self.eval_first_step,
                    eval_last_step=self.eval_last_step,
                ):
                    eval_prompt: PromptTemplate = self._get_final_prompt(
                        current_prompt,
                    )
                    if self.verbosity >= 2:
                        print(f"\n{step_prefix} Evaluating best prompt on test set...")
                    eval_results: Dict[str, Any] = self.evaluate(
                        dataset=dataset, prompt=eval_prompt, step=step,
                    )
                    self._record_evaluation(
                        observer=observer, step=step, results=eval_results,
                    )
                    if self.verbosity >= 2:
                        print(
                            f"  Evaluation complete on "
                            f"{len(eval_results['prompt_predictions'])}"
                            f" predictions"
                        )

                observer.log_step_end(step)

            observer.finalize()
            if self.verbosity >= 1:
                print(f"\nTraining complete! Results saved to: {output_dir}")
            try:
                run_logs: pd.DataFrame = ObservabilityManager.read_run_logs(
                    output_dir,
                )
            except (IOError, FileNotFoundError, OSError) as e:
                raise IOError(
                    f"Failed to read run logs from {output_dir!r}:\n"
                    f"{format_exception_msg(e)}"
                ) from e
            final_prompt: PromptTemplate = self._get_final_prompt(current_prompt)
            return {
                "run_id": run_id,
                "run_config": run_config,
                "output_dir": output_dir,
                "final_prompt": final_prompt,
                "run_logs": run_logs,
            }
        except Exception as e:
            observer.log_error(current_step, format_exception_msg(e))
            raise

    # ------------------------------------------------------------------
    # Snapshot logging (snp_logs)
    # ------------------------------------------------------------------

    def _write_snp_log(self, *, step: int) -> None:
        """Write a population snapshot parquet to ``snp_logs/step_NNNN.parquet``.

        Each row is one population member at the given step.  Step-level
        columns (strategy, selected parents/triplet, new prompt) are
        repeated for every row.

        Args:
            step: The step number (0 for initial seeding).
        """
        if self._output_dir is None:
            return

        snp_dir: str = os.path.join(self._output_dir, "snp_logs")
        os.makedirs(snp_dir, exist_ok=True)

        # Resolve the fitness metric name (same for all members).
        fitness_name: str = "unknown"
        if len(self.tasks) > 0:
            fitness_name = self._resolve_fitness_metric_name(self.tasks[0].task_name)

        # Build step-level columns from cached selection info.
        parent_a_text: Optional[str] = None
        parent_b_text: Optional[str] = None
        triplet_base: Optional[str] = None
        triplet_r1: Optional[str] = None
        triplet_r2: Optional[str] = None
        new_prompt_text: Optional[str] = None

        if self._last_selected_parents is not None and len(self._last_selected_parents) >= 2:
            parent_a_text = self._last_selected_parents[0].prompt_template.render_instructions()
            parent_b_text = self._last_selected_parents[1].prompt_template.render_instructions()

        if self._last_selected_triplet is not None:
            triplet_base = self._last_selected_triplet.base.prompt_template.render_instructions()
            triplet_r1 = self._last_selected_triplet.r1.prompt_template.render_instructions()
            triplet_r2 = self._last_selected_triplet.r2.prompt_template.render_instructions()

        if self._last_new_prompt is not None:
            new_prompt_text = self._last_new_prompt.render_instructions()

        rows: List[Dict[str, Any]] = []
        for member in self.population:
            row: Dict[str, Any] = {
                "step": step,
                "member_id": member.member_id,
                "prompt": member.prompt_template.render_instructions(),
                "fitness_score": member.fitness_score,
                "fitness_score_name": fitness_name,
                "strategy": self.strategy,
                "selected_parent_a": parent_a_text,
                "selected_parent_b": parent_b_text,
                "selected_triplet_base": triplet_base,
                "selected_triplet_r1": triplet_r1,
                "selected_triplet_r2": triplet_r2,
                "new_updated_prompt": new_prompt_text,
            }
            # Per-objective fitness: log each task's metric value and
            # normalized_score keyed by the ground-truth column name.
            for task_idx, task in enumerate(self.tasks):
                gt_col: str = task.gt_col
                if task_idx < len(member.performance_list):
                    metric: Metric = member.performance_list[task_idx]
                    row[f"fitness_score_{gt_col}"] = metric.value
                    row[f"fitness_score_{gt_col}_normalized"] = metric.normalized_score
                    row[f"fitness_metric_name_{gt_col}"] = metric.name
                else:
                    row[f"fitness_score_{gt_col}"] = 0.0
                    row[f"fitness_score_{gt_col}_normalized"] = 0.0
                    row[f"fitness_metric_name_{gt_col}"] = fitness_name
            rows.append(row)

        new_df = pd.DataFrame(rows)
        path = os.path.join(snp_dir, f"step_{step:04d}.parquet")

        # If a snapshot for this step already exists (e.g. this method is
        # called more than once per step), concatenate the new rows with
        # the existing ones rather than overwriting — otherwise the prior
        # rows would be lost.
        if os.path.exists(path):
            try:
                existing_df = pd.read_parquet(path, engine="pyarrow")
                new_df = pd.concat([existing_df, new_df], ignore_index=True)
            except Exception as exc:
                warnings.warn(
                    f"EvoPrompt._write_snp_log: failed to read existing "
                    f"snapshot at {path} ({exc}); overwriting with new rows.",
                    stacklevel=2,
                )

        new_df.to_parquet(path, engine="pyarrow")
        if self.verbosity >= 2:
            print(
                f"[EvoPrompt] snp_log → {path} "
                f"({len(new_df)} members, {len(rows)} new)"
            )

    @classmethod
    def pre_initialize(cls, data: dict) -> None:
        """Default batch sizes and force unused LLMs to None.

        EvoPrompt evaluates the entire training batch as one unit (one
        aggregate score per task per population member).  Loss LLM is
        never used (scoring is programmatic).  Gradient LLM is only
        used for DE's difference-extraction step; GA forces it to None.
        """
        batch_size = data.get("batch_size")
        if batch_size is not None:
            if data.get("loss_batch_size") is None:
                data["loss_batch_size"] = batch_size
            if data.get("gradient_batch_size") is None:
                data["gradient_batch_size"] = batch_size

        if data.get("loss_llm") is not None:
            warnings.warn(
                "EvoPrompt does not use a loss LLM (scoring is programmatic). "
                "The provided loss_llm will be ignored and set to None.",
                stacklevel=2,
            )
        data["loss_llm"] = None

        # GA does not need a gradient LLM (score summary only).
        # DE needs it for difference extraction.
        strategy = EvoStrategy(data.get("strategy", "ga"))
        if strategy == EvoStrategy.GA and data.get("gradient_llm") is not None:
            warnings.warn(
                "EvoPrompt GA does not use a gradient LLM. "
                "The provided gradient_llm will be ignored and set to None.",
                stacklevel=2,
            )
            data["gradient_llm"] = None

    def post_initialize(self) -> None:
        """Validate batch sizes match training batch."""
        if self.loss_batch_size != self.batch_size:
            raise ValueError(
                f"EvoPrompt requires loss_batch_size == batch_size "
                f"(got loss_batch_size={self.loss_batch_size}, "
                f"batch_size={self.batch_size})."
            )
        if self.gradient_batch_size != self.batch_size:
            raise ValueError(
                f"EvoPrompt requires gradient_batch_size == batch_size "
                f"(got gradient_batch_size={self.gradient_batch_size}, "
                f"batch_size={self.batch_size})."
            )

    # ------------------------------------------------------------------
    # Seed population from initial_prompts
    # ------------------------------------------------------------------

    def _before_train(
        self,
        *,
        dataset: Any,
        initial_prompt: PromptTemplate,
    ) -> None:
        """Evaluate each seed prompt on the val/test set and add it to the population.

        Called once at the start of ``train()`` before the optimization
        loop.  Each prompt in ``self.initial_prompts`` is evaluated on the
        **training** split and wrapped as an ``EvoPromptPopulationMember``
        with the configured fitness metric (MAE for SummEval by default).
        """
        if len(self.initial_prompts) == 0:
            if self.verbosity >= 1:
                print("[EvoPrompt] No initial_prompts; skipping population seed.")
            return

        import pandas as pd

        predictor = TaskPredictor.of(self.task_predictor["name"])
        loss_comp = LossComputer.of(self.loss_computer["name"])

        # Evaluate on the training set to seed population fitness.
        train_data: pd.DataFrame = dataset.train()
        seed_batch: Batch = self._sample_batch(
            data=train_data, dataset=dataset, step=0, full=True,
        )

        # Build the loss-function config used for numeric-only evaluation.
        loss_functions: Dict[str, Dict[str, Any]] = {}
        for task in self.tasks:
            if task.task_name in self.task_losses:
                loss_functions[task.task_name] = self._build_loss_fn_config(
                    task_name=task.task_name,
                    use_textual=False,
                )
            else:
                raise ValueError(
                    f"Unsupported task: {task.task_name}. "
                    f"Add it to task_losses."
                )
        seed_context: Dict[str, Any] = {
            "loss_functions": loss_functions,
            "task_demonstrations": [],
        }

        if self.verbosity >= 1:
            print(
                f"\n[EvoPrompt] Seeding population with "
                f"{len(self.initial_prompts)} initial prompt(s) on "
                f"{len(seed_batch.samples)} val samples..."
            )

        for idx, seed_prompt in enumerate(self.initial_prompts):
            try:
                # 1. Predict
                predictions = predictor.predict(
                    seed_batch,
                    seed_prompt,
                    self.task_llm,
                    verbosity=self.verbosity,
                    **seed_context,
                )

                # 2. Compute numeric losses
                feedbacks = loss_comp.compute(
                    predictions=predictions,
                    ground_truths=seed_batch.samples,
                    tasks=self.tasks,
                    prompt_template=seed_prompt,
                    llm_pool=None,
                    loss_batch_size=self.loss_batch_size,
                    verbosity=self.verbosity,
                    **seed_context,
                )

                # 3. Wrap as EvoPromptPopulationMember
                performance: List[Metric] = []
                for task in self.tasks:
                    task_fbs = [
                        fb for fb in feedbacks.get(task, [])
                        if isinstance(fb, NumericFeedback)
                    ]
                    if len(task_fbs) > 0:
                        performance.append(
                            self._to_fitness_metric(task_fbs[0].metric, task.task_name)
                        )
                    else:
                        metric_name = self._resolve_fitness_metric_name(task.task_name)
                        metric_cls = Metric.get_subclass(metric_name)
                        performance.append(metric_cls(value=0.0))

                member = EvoPromptPopulationMember(
                    member_id=len(self.population),
                    prompt_template=seed_prompt,
                    performance_list=performance,
                    metadata={"seed_index": idx, "source": "initial_prompt"},
                )
                self.add_or_replace(member)

                if self.verbosity >= 1:
                    print(
                        f"  [EvoPrompt] Seed {idx + 1}/{len(self.initial_prompts)} "
                        f"added — fitness={member.fitness_score:.4f}"
                    )
            except Exception as exc:
                import traceback
                warnings.warn(
                    f"EvoPrompt: seed prompt {idx + 1}/{len(self.initial_prompts)} "
                    f"failed evaluation: {exc}",
                    stacklevel=2,
                )
                if self.verbosity >= 2:
                    traceback.print_exc()

        if self.verbosity >= 1:
            print(
                f"[EvoPrompt] Population seeded: {len(self.population)} "
                f"members (capacity={len(self.initial_prompts)})"
            )
            if self.verbosity >= 2:
                for i, m in enumerate(self.population):
                    print(f"  [{i}] {m}")

        # Write the initial population snapshot (step 0) to snp_logs.
        # At step 0 there is no selection (no crossover / no DE triplet),
        # so parents and new_prompt columns are left as None.
        self._last_selected_parents = None
        self._last_selected_triplet = None
        self._last_new_prompt = None
        self._last_differences_json = None
        self._last_mutated_diffs = None
        self._last_incorporation_instructions = None
        self._write_snp_log(step=0)

    # ------------------------------------------------------------------
    # Abstract method implementations
    # ------------------------------------------------------------------

    def _get_algorithm_context(
        self, step: int, batch: Optional[Batch] = None
    ) -> Dict[str, Any]:
        """Build EvoPrompt-specific context for pipeline components.

        Returns:
            Dict with keys: population, sampler, strategy, loss_functions.
        """
        loss_functions: Dict[str, Dict[str, Any]] = {}
        for task in self.tasks:
            if task.task_name in self.task_losses:
                loss_functions[task.task_name] = self._build_loss_fn_config(
                    task_name=task.task_name,
                    use_textual=False,
                )
            else:
                raise ValueError(
                    f"Unsupported task: {task.task_name}. "
                    f"Add it to task_losses."
                )

        return {
            "population": self.population,
            "sampler": EvoPromptSampler(strategy=self.strategy),
            "strategy": self.strategy,
            "loss_functions": loss_functions,
            "task_demonstrations": self._require_task_demonstrations(),
        }

    # ------------------------------------------------------------------
    # Fitness metric resolution
    # ------------------------------------------------------------------

    #: Default fitness metric for all datasets.  Higher is always better
    #: because ``Metric.normalized_score`` orients the value.  MAE is the
    #: natural error metric for ordinal scales (Likert 1-5, etc.) where
    #: the distance between classes matters.
    DEFAULT_FITNESS_METRIC_NAME: ClassVar[str] = "mae"

    def _resolve_fitness_metric_name(self, task_name: str) -> str:
        """Pick the metric class used in ``performance_list`` for ``task_name``.

        Order of precedence:
        1. ``task_name`` in :attr:`fitness_metric_overrides` (per-task override)
        2. ``self.task_losses[task_name]`` (the algorithm's configured loss)
        3. ``DEFAULT_FITNESS_METRIC_NAME`` — ``"mae"`` (default for all datasets)
        """
        if task_name in self.fitness_metric_overrides:
            return self.fitness_metric_overrides[task_name]
        if task_name in self.task_losses:
            return self.task_losses[task_name]
        return self.DEFAULT_FITNESS_METRIC_NAME

    def _to_fitness_metric(self, fb_metric: Metric, task_name: str) -> Metric:
        """Re-cast ``fb_metric`` to the fitness metric class for ``task_name``.

        The original ``value`` is preserved so the cached performance
        entry reflects the same evaluation result.  Only the metric
        class (and thus ``optimization_direction`` / ``normalized_score``)
        changes.
        """
        fitness_name: str = self._resolve_fitness_metric_name(task_name)
        if fb_metric.name == fitness_name:
            return fb_metric
        fitness_cls = Metric.get_subclass(fitness_name)
        try:
            return fitness_cls(value=fb_metric.value)
        except Exception:
            return fitness_cls(value=0.0)

    def _before_optimize(
        self,
        *,
        step: int,
        feedbacks: Dict,
        gradients: Dict,
        current_prompt: PromptTemplate,
    ) -> None:
        """Evaluate the current prompt and add it to the population.

        Called after Steps 2-3 (loss + gradient) but before Step 4
        (optimize).  Creates an ``EvoPromptPopulationMember`` from the
        current prompt's per-task ``Metric`` instances and admits it via
        the sampler's ``add_or_replace`` (top-K cap).

        The metric cached in ``performance_list`` is the configured
        *fitness* metric (MAE for SummEval by default), not the raw
        loss metric.  This makes the ``_fitness_score`` align with the
        validation metric used in evaluation.
        """
        # Build per-objective Metric list (one per task)
        performance: List[Metric] = []
        for task in self.tasks:
            task_fbs = [
                fb for fb in feedbacks.get(task, [])
                if isinstance(fb, NumericFeedback)
            ]
            if len(task_fbs) > 0:
                performance.append(
                    self._to_fitness_metric(task_fbs[0].metric, task.task_name)
                )
            else:
                # Fallback: zero-valued fitness metric for this task
                metric_name = self._resolve_fitness_metric_name(task.task_name)
                metric_cls = Metric.get_subclass(metric_name)
                performance.append(metric_cls(value=0.0))

        member = EvoPromptPopulationMember(
            member_id=len(self.population),
            prompt_template=current_prompt,
            performance_list=performance,
            metadata={"step": step},
        )
        self.add_or_replace(member)

    def _update_state(
        self,
        step: int,
        feedbacks: Dict,
        gradients: Dict,
        current_prompt: PromptTemplate,
        new_prompt: PromptTemplate,
        all_candidates: Optional[List[PromptTemplate]] = None,
        all_candidate_scores: Optional[List[Dict[Task, List[NumericFeedback]]]] = None,
    ) -> None:
        """Update population after an optimization step.

        Each evaluated candidate is wrapped as an ``EvoPromptPopulationMember``
        with ``Metric`` instances in ``performance_list`` and admitted via
        :meth:`add_or_replace` (top-K cap enforced for both GA and DE).
        """
        if all_candidates is not None and all_candidate_scores is not None:
            for cand, cand_scores in zip(all_candidates, all_candidate_scores):
                # Build per-objective Metric list for this candidate
                performance: List[Metric] = []
                for task in self.tasks:
                    task_fbs = cand_scores.get(task, [])
                    metrics = [
                        fb.metric for fb in task_fbs
                        if isinstance(fb, NumericFeedback)
                    ]
                    if len(metrics) > 0:
                        # Cast to the configured fitness metric so the
                        # _fitness_score aligns with the validation metric
                        # (MAE for SummEval, accuracy otherwise).
                        performance.append(
                            self._to_fitness_metric(metrics[0], task.task_name)
                        )
                    else:
                        metric_name = self._resolve_fitness_metric_name(task.task_name)
                        metric_cls = Metric.get_subclass(metric_name)
                        performance.append(metric_cls(value=0.0))

                member = EvoPromptPopulationMember(
                    member_id=len(self.population),
                    prompt_template=cand,
                    performance_list=performance,
                    metadata={"step": step, "source": "candidate"},
                )
                self.add_or_replace(member)

        if self.verbosity >= 2:
            cap = len(self.initial_prompts)
            print(
                f"\n[EvoPrompt Debug] Population ({len(self.population)}/{cap}):"
            )
            for i, m in enumerate(self.population):
                print(f"  [{i}] {m}")

        # Write this step's population snapshot to snp_logs.
        self._write_snp_log(step=step)

    # ------------------------------------------------------------------
    # _run_optimize: GA crossover/mutation, DE pipeline
    # ------------------------------------------------------------------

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
        """EvoPrompt-specific optimization step.

        For **GA**: selects two parents via roulette wheel, performs
        LLM-based crossover, and optionally LLM-based mutation.

        For **DE**: samples a DE triplet, extracts differences (step 1),
        mutates differences (step 2), and incorporates into the base
        prompt (step 3).

        Returns:
            ``(new_prompt, meta_prompt, raw_response, None, None)``
        """
        if self.strategy == EvoStrategy.GA:
            return self._run_optimize_ga(
                optimizer=optimizer,
                current_prompt=current_prompt,
                step=step,
            )
        elif self.strategy == EvoStrategy.DE:
            return self._run_optimize_de(
                optimizer=optimizer,
                current_prompt=current_prompt,
                step=step,
            )
        else:
            raise ValueError(
                f"EvoPrompt: unknown strategy {self.strategy!r}. "
                f"Must be 'ga' or 'de'."
            )

    def _call_optimizer_llm(
        self,
        *,
        meta_prompt: str,
        optimizer: PromptOptimizer,
        tasks: List[Task],
    ) -> Dict[str, str]:
        """Call the optimizer LLM and parse the response into instructions."""
        prompts_to_send = apply_prompt_suffix([meta_prompt], self.optimizer_llm)
        task_names: List[str] = [t.task_name for t in tasks]

        def _validator(response_text: str) -> Dict[str, str]:
            parsed: Dict[str, str] = optimizer.parse_meta_prompt_response(
                response=response_text, tasks=tasks,
            )
            if not isinstance(parsed, dict) or len(parsed) == 0:
                raise ValueError("Parsed instructions dict is empty")
            if len(set(task_names) & set(parsed.keys())) == 0:
                raise ValueError(
                    f"No expected task names found in parsed instructions. "
                    f"Expected: {task_names}, got: {list(parsed.keys())}"
                )
            return parsed

        responses = self.optimizer_llm.call_llm_batch(
            prompts=prompts_to_send,
            verbosity=self.verbosity,
            validator=_validator,
        ).result(timeout=promptmoo_config.defaults.batch_invocation_timeout)
        if len(responses) == 0:
            raise RuntimeError("EvoPrompt: no responses from optimizer LLM")
        return responses[0]

    def _build_prompt_from_instructions(
        self,
        *,
        current_prompt: PromptTemplate,
        instructions: Dict[str, str],
    ) -> PromptTemplate:
        """Build a new PromptTemplate from the parsed instruction dict."""
        updated_tasks: List[Task] = []
        for task in self.tasks:
            new_instr: Optional[str] = instructions.get(task.task_name)
            if new_instr is None:
                raise ValueError(
                    f"EvoPrompt: optimizer LLM did not produce instruction "
                    f"for task '{task.task_name}'. "
                    f"Received instructions for: {list(instructions.keys())}"
                )
            updated_tasks.append(
                Task(
                    task_name=task.task_name,
                    task_description=task.task_description,
                    task_instruction=new_instr,
                    gt_col=task.gt_col,
                )
            )
        return PromptTemplate(
            skeleton=current_prompt.skeleton,
            prefix=current_prompt.prefix,
            evaluation_directive=current_prompt.evaluation_directive,
            instruction=instructions,
            tasks=updated_tasks,
            input_col_labels=current_prompt.input_col_labels,
            task_output_mappings=current_prompt.task_output_mappings,
            task_output_formats=current_prompt.task_output_formats,
        )

    def _run_optimize_ga(
        self,
        *,
        optimizer: PromptOptimizer,
        current_prompt: PromptTemplate,
        step: int,
    ) -> Tuple[
        PromptTemplate, str, str,
        Optional[List[PromptTemplate]],
        Optional[List[Dict[Task, List[NumericFeedback]]]],
    ]:
        """GA optimization: crossover + optional mutation.

        1. Select two parents via roulette wheel.
        2. Crossover: ask the LLM to combine them into a new prompt.
        3. With 50% probability, mutate the result.
        4. Return the new prompt (or the mutated version if applied).
        """
        population = self.population
        if len(population) < 2:
            raise RuntimeError(
                f"EvoPrompt GA: need >= 2 population members for crossover, "
                f"got {len(population)}."
            )

        # Select two parents via roulette wheel
        sampler = EvoPromptSampler(strategy=self.strategy)
        parents: List[EvoPromptPopulationMember] = sampler.sample_parents(population, 2)
        parent_a, parent_b = parents[0], parents[1]

        if self.verbosity >= 2:
            print(f"  [GA] Selected parents: {parent_a} × {parent_b}")

        # Crossover
        crossover_prompt: str = optimizer.create_meta_prompt(
            gradients={},
            current_prompt=current_prompt,
            tasks=self.tasks,
            operation="crossover",
            parent_a=parent_a.prompt_template,
            parent_b=parent_b.prompt_template,
        )
        crossover_instructions: Dict[str, str] = self._call_optimizer_llm(
            meta_prompt=crossover_prompt,
            optimizer=optimizer,
            tasks=self.tasks,
        )
        new_prompt: PromptTemplate = self._build_prompt_from_instructions(
            current_prompt=current_prompt,
            instructions=crossover_instructions,
        )
        meta_prompt: str = crossover_prompt
        raw_response: str = str(crossover_instructions)

        if self.verbosity >= 2:
            print(f"  [GA] Crossover produced new prompt")

        # Optional mutation (50% probability)
        if _random.random() < 0.5:
            mut_parent_idx: int = _random.randint(0, len(population) - 1)
            mut_parent: EvoPromptPopulationMember = population[mut_parent_idx]
            mutation_prompt: str = optimizer.create_meta_prompt(
                gradients={},
                current_prompt=new_prompt,
                tasks=self.tasks,
                operation="mutation",
                parent=mut_parent.prompt_template,
            )
            try:
                mutation_instructions: Dict[str, str] = self._call_optimizer_llm(
                    meta_prompt=mutation_prompt,
                    optimizer=optimizer,
                    tasks=self.tasks,
                )
                new_prompt = self._build_prompt_from_instructions(
                    current_prompt=new_prompt,
                    instructions=mutation_instructions,
                )
                meta_prompt = mutation_prompt
                raw_response = str(mutation_instructions)
                if self.verbosity >= 2:
                    print(f"  [GA] Mutation applied on top of crossover")
            except (ValueError, RuntimeError) as exc:
                if self.verbosity >= 2:
                    print(f"  [GA] Mutation failed, keeping crossover result: {exc}")

        # Store selection info for snp_log + run_log tracking
        self._last_selected_parents = [parent_a, parent_b]
        self._last_selected_triplet = None
        self._last_new_prompt = new_prompt
        # GA does not produce DE outputs — clear any stale DE cache
        self._last_differences_json = None
        self._last_mutated_diffs = None
        self._last_incorporation_instructions = None

        return new_prompt, meta_prompt, raw_response, None, None

    def _run_optimize_de(
        self,
        *,
        optimizer: PromptOptimizer,
        current_prompt: PromptTemplate,
        step: int,
    ) -> Tuple[
        PromptTemplate, str, str,
        Optional[List[PromptTemplate]],
        Optional[List[Dict[Task, List[NumericFeedback]]]],
    ]:
        """DE optimization: extract differences → mutate → incorporate.

        1. Sample a DE triplet — base = fittest member, donors P_r1/P_r2
           drawn uniformly at random from the rest of the population.
        2. Extract differences between P_r1 and P_r2 (step 1).
        3. Mutate the differences (step 2).
        4. Incorporate mutated differences into P_base (step 3).
        """
        population = self.population
        if len(population) < 3:
            raise RuntimeError(
                f"EvoPrompt DE: need >= 3 population members, "
                f"got {len(population)}."
            )

        sampler = EvoPromptSampler(strategy=self.strategy)
        triplet: DETriplet = sampler.sample_de_triplet(population)
        if self.verbosity >= 2:
            print(
                f"  [DE] Triplet: base={triplet.base}, "
                f"r1={triplet.r1}, r2={triplet.r2}"
            )

        # Step 1: Extract differences (P_r1 − P_r2)
        differences_json: str = optimizer.extract_differences(
            prompt_a=triplet.r1.prompt_template,
            prompt_b=triplet.r2.prompt_template,
            llm_pool=self.optimizer_llm,
            verbosity=self.verbosity,
        )
        if self.verbosity >= 2:
            print(f"  [DE] Extracted differences: {differences_json[:200]}...")

        # Step 2: Mutate differences (analog of scaling factor F)
        mutated_diffs: List[str] = optimizer.mutate_differences(
            differences_json=differences_json,
            llm_pool=self.optimizer_llm,
            verbosity=self.verbosity,
        )
        if self.verbosity >= 2:
            print(f"  [DE] Mutated differences ({len(mutated_diffs)} items)")

        # Step 3: Incorporate mutated differences into base prompt
        incorporation_instructions: Dict[str, str] = optimizer.incorporate_into_base(
            base_prompt=triplet.base.prompt_template,
            mutated_differences=mutated_diffs,
            llm_pool=self.optimizer_llm,
            tasks=self.tasks,
            verbosity=self.verbosity,
        )
        new_prompt: PromptTemplate = self._build_prompt_from_instructions(
            current_prompt=current_prompt,
            instructions=incorporation_instructions,
        )

        # Build a meta_prompt string for logging
        meta_prompt: str = (
            f"[DE] base={triplet.base.prompt_template.render_instructions()}\n"
            f"[DE] differences={differences_json}\n"
            f"[DE] mutated={mutated_diffs}\n"
            f"[DE] result={incorporation_instructions}"
        )
        raw_response: str = str(incorporation_instructions)

        if self.verbosity >= 2:
            print(f"  [DE] Incorporated into base prompt")

        # Store selection info for snp_log + run_log tracking
        self._last_selected_parents = None
        self._last_selected_triplet = triplet
        self._last_new_prompt = new_prompt
        self._last_differences_json = differences_json
        self._last_mutated_diffs = mutated_diffs
        self._last_incorporation_instructions = incorporation_instructions

        return new_prompt, meta_prompt, raw_response, None, None

    def _serialize_algorithm_context(self, *, step: int) -> Dict[str, Any]:
        """Serialize algorithm context for observability logging."""
        return {
            "population_size": len(self.population),
            "population_capacity": len(self.initial_prompts),
            "strategy": self.strategy,
            "loss_functions": {
                task.task_name: self._build_loss_fn_config(
                    task_name=task.task_name,
                    use_textual=False,
                )
                for task in self.tasks
                if task.task_name in self.task_losses
            },
            "population_fitness": [
                m.fitness_score for m in self.population
            ],
        }

    def _serialize_algorithm_state(self) -> Dict[str, Any]:
        """Serialize algorithm state for observability logging."""
        return {
            "strategy": self.strategy,
            "population_size": len(self.population),
            "population_capacity": len(self.initial_prompts),
            "population": [
                {
                    "member_id": m.member_id,
                    "instructions": m.instructions,
                    "fitness_score": m.fitness_score,
                    "performance_list": [
                        {"name": met.name, "value": met.value, "direction": met.optimization_direction}
                        for met in m.performance_list
                    ],
                }
                for m in self.population
            ],
        }