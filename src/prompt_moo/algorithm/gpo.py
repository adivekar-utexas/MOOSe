"""GPO algorithm, optimizer, gradient computer, loss computer, and trajectory element."""

from typing import Any, Callable, ClassVar, Dict, List, Literal, Optional, Union

import numpy as np
from morphic.imports import optional_dependency
from morphic.typed import format_exception_msg
from pydantic import Field, PrivateAttr

from ..config import promptmoo_config
from ..data_structures import (
    Batch,
    CombinedFeedback,
    DatasetSample,
    NumericFeedback,
    PredictionResult,
    Task,
    TextGradient,
    TextualFeedback,
)
from ..gradient_computer import GradientComputer
from ..llm_utils import apply_prompt_suffix
from ..loss_computer import LossComputer, TaskLevelLossComputer
from ..prompt_algorithm import PromptAlgorithm
from ..prompt_optimizer import PromptOptimizer
from ..prompt_template_utils import PromptTemplate
from ..prompt_trajectory import (
    PromptTrajectory,
    TrajectoryElement,
    _instructions_to_text,
)
from ..types import extract_instructions_json

_TASK_LEVEL_LOSS_COMPUTER = TaskLevelLossComputer()


class GPO(PromptAlgorithm):
    """GPO algorithm implementation (Tang et al., AAAI 2025).

    Faithful to the paper: by default GPO uses only deterministic numeric
    scoring (no Loss LLM, no Gradient LLM).  The optimizer LLM sees the
    trajectory of (prompt, score) pairs, the current prompt template, and
    a cosine-decay edit distance constraint.

    The trajectory stores **all** past (prompt, score) pairs (unbounded).
    At each step the ``k`` most relevant entries are retrieved using the
    ``trajectory_strategy`` and shown to the optimizer in the meta-prompt.

    Trajectory strategies (GPO paper Section 3.1 "Analogical Momentum"):
        ``"relevance"``: Retrieve the k most semantically similar past prompts
            using sentence-transformer embeddings + cosine similarity.  This is
            the paper's winning configuration (+15% over recency).
        ``"importance"``: Retrieve the k highest-scoring past prompts.  This is
            the OPRO-style approach.

    Set ``use_textual_feedback=True`` to enable the non-paper hybrid mode
    that adds LLM-generated textual feedback (Loss LLM) and LLM-generated
    gradients (Gradient LLM).  This is useful for the gradient conflict
    analysis in the PromptMOO paper but is NOT the GPO paper's design.
    """

    aliases = ["gpo"]

    loss_computer: Dict[str, Any] = Field(default_factory=lambda: {"name": "gpo"})
    gradient_computer: Dict[str, Any] = Field(default_factory=lambda: {"name": "gpo"})
    prompt_optimizer: Dict[str, Any] = Field(default_factory=lambda: {"name": "gpo"})

    k: int = (
        7  # Paper: "best performance when setting the length of the trajectory to 7"
    )

    @classmethod
    def pre_initialize(cls, data: dict) -> None:
        """Auto-default batch sizes and force unused LLMs to None.

        The GPO paper evaluates the entire training batch as one unit,
        producing a single aggregate score per task per step.  When the
        user omits these fields (``None``), they are filled from
        ``batch_size`` so the user only needs to specify one batch size.

        The GPO paper uses only a Task LLM and an Optimizer LLM.  There
        is no Loss LLM or Gradient LLM (the paper found that LLM-generated
        reflection hurts performance).  When ``use_textual_feedback`` is
        False (the default), ``loss_llm`` and ``gradient_llm`` are forced
        to None regardless of what the caller passed.
        """
        batch_size = data.get("batch_size")
        if batch_size is not None:
            if data.get("loss_batch_size") is None:
                data["loss_batch_size"] = batch_size
            if data.get("gradient_batch_size") is None:
                data["gradient_batch_size"] = batch_size

        if not data.get("use_textual_feedback", False):
            data["loss_llm"] = None
            data["gradient_llm"] = None

    def post_initialize(self) -> None:
        """Validate that loss and gradient batch sizes equal the training batch size.

        If the user explicitly passed different values, this catches the mistake.
        """
        if self.loss_batch_size != self.batch_size:
            raise ValueError(
                f"GPO requires loss_batch_size == batch_size "
                f"(got loss_batch_size={self.loss_batch_size}, batch_size={self.batch_size}). "
                f"The GPO paper evaluates the full training batch as one unit, "
                f"producing exactly one aggregate score per task per step."
            )
        if self.gradient_batch_size != self.batch_size:
            raise ValueError(
                f"GPO requires gradient_batch_size == batch_size "
                f"(got gradient_batch_size={self.gradient_batch_size}, batch_size={self.batch_size}). "
                f"The GPO paper evaluates the full training batch as one unit."
            )

    warmup_steps: int = 0
    initial_step_size: int = 25
    final_step_size: int = (
        5  # Paper: "reduce to approximately 20% of its maximum value"
    )
    task_losses: Dict[str, str] = Field(default_factory=dict)

    # Paper: "we randomly sample 3 examples from the dataset and fill them
    # into the meta-prompt of the prompt optimizer" (Appendix A)
    num_task_demonstrations: int = 3

    # Paper: "8 candidate prompts generated per step" (Appendix A, line 38)
    num_candidates: int = 8

    # Paper-faithful default: no LLM-generated textual feedback or gradients.
    # Set True to enable the hybrid mode (Loss LLM + Gradient LLM).
    use_textual_feedback: bool = False

    # Trajectory retrieval strategy (GPO paper Section 3.1).
    # "relevance" = paper-faithful: semantic similarity via sentence-transformer.
    # "importance" = fallback: top-k by score (same as OPRO).
    trajectory_strategy: Literal["relevance", "importance"] = "relevance"

    # Sentence-transformer model for embedding prompt instructions when
    # trajectory_strategy="relevance".  Only loaded when first needed.
    embedding_model_name: str = "mixedbread-ai/mxbai-embed-xsmall-v1"

    # Trajectory order for presentation in the meta-prompt.
    # Paper (Appendix F): trajectory shown ascending (worst first, best last)
    # so the optimizer sees the best examples most recently in context.
    # For "relevance" strategy, elements are sorted by ascending similarity
    # regardless of this setting.
    trajectory_order: Literal["worst_to_best", "best_to_worst"] = "worst_to_best"

    # Trajectory — stores ALL past (prompt, score) pairs (k=None → unbounded).
    _trajectory: Optional[PromptTrajectory] = PrivateAttr(default=None)
    # Lazy-loaded sentence-transformer model (only for trajectory_strategy="relevance").
    _embedding_model: Optional[Any] = PrivateAttr(default=None)

    @property
    def trajectory(self) -> PromptTrajectory:
        if self._trajectory is None:
            metrics = list(dict.fromkeys(self.task_losses.values()))
            self._trajectory = PromptTrajectory(
                k=None,
                order=self.trajectory_order,
                metric_priority=metrics,
            )
        return self._trajectory

    def _get_embedding_model(self) -> Any:
        """Lazy-load the sentence-transformer model for similarity retrieval.

        Only called when ``trajectory_strategy="relevance"``.  The model is
        loaded once and reused across all steps.

        Returns:
            A SentenceTransformer model instance.
        """
        if self._embedding_model is None:
            with optional_dependency("sentence_transformers", error="raise"):
                from sentence_transformers import SentenceTransformer

            self._embedding_model = SentenceTransformer(self.embedding_model_name)
        return self._embedding_model

    def _embed_instructions(
        self,
        *,
        instructions: Union[str, Dict[str, str]],
    ) -> "np.ndarray":
        """Embed prompt instructions into an L2-normalized vector.

        Args:
            instructions: Single instruction string or dict mapping
                task_name -> instruction text.

        Returns:
            1-D numpy array (L2-normalized) suitable for cosine similarity
            via dot product.
        """
        text = _instructions_to_text(instructions)
        model = self._get_embedding_model()
        embedding = model.encode(text, normalize_embeddings=True)
        return embedding

    def _get_algorithm_context(
        self, step: int, batch: Optional[Batch] = None
    ) -> Dict[str, Any]:
        """Get GPO-specific context for loss, gradient, and optimizer components.

        When ``use_textual_feedback`` is False (default, paper-faithful):
        loss uses numeric-only scoring, gradient is a deterministic score
        summary (no LLM call), and the optimizer meta-prompt omits
        the "gradients" section.
        """
        loss_functions = {}
        for task in self.tasks:
            if task.task_name in self.task_losses:
                loss_functions[task.task_name] = self._build_loss_fn_config(
                    task_name=task.task_name,
                    use_textual=self.use_textual_feedback,
                )
            else:
                raise ValueError(f"Unsupported task: {task.task_name}")

        context: Dict[str, Any] = {
            "warmup_steps": self.warmup_steps,
            "total_steps": self.steps,
            "initial_step_size": self.initial_step_size,
            "final_step_size": self.final_step_size,
            "trajectory": self.trajectory,
            "loss_functions": loss_functions,
            "top_k_retrieve": self.k,
            "use_textual_feedback": self.use_textual_feedback,
            "trajectory_strategy": self.trajectory_strategy,
        }

        if self.trajectory_strategy == "relevance":
            context["embed_fn"] = self._embed_instructions

        task_demonstrations = self._require_task_demonstrations()
        if len(task_demonstrations) > 0:
            context["task_demonstrations"] = task_demonstrations

        if batch is not None:
            context["batch"] = batch

        return context

    def _after_feedbacks(
        self,
        *,
        step: int,
        feedbacks: Dict,
        gradients: Dict,
        current_prompt: PromptTemplate,
    ) -> None:
        """Push the current prompt's (instruction, score) to the trajectory.

        Same rationale as OPRO: the trajectory must contain the current
        prompt's evaluation before the optimizer builds its meta-prompt.

        When ``trajectory_strategy="relevance"``, the element is embedded
        at push time so ``get_most_similar()`` can retrieve it later.
        """
        use_embeddings = self.trajectory_strategy == "relevance"

        numeric_scores: Dict[str, List[NumericFeedback]] = {}
        for task, feedback_list in feedbacks.items():
            task_fbs = [fb for fb in feedback_list if isinstance(fb, NumericFeedback)]
            if len(task_fbs) > 0:
                numeric_scores[task.task_name] = task_fbs

        text_grads_list: List[str] = []
        if self.use_textual_feedback:
            for task, grad_list in gradients.items():
                text_grads_list.extend([g.gradient_text for g in grad_list])

        element = GPOTrajectoryElement(
            instructions=current_prompt.instruction,
            numeric_scores=numeric_scores,
            text_gradients=text_grads_list,
        )
        embedding = (
            self._embed_instructions(instructions=current_prompt.instruction)
            if use_embeddings
            else None
        )
        self.trajectory.push(element, embedding=embedding)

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
        """Push evaluated candidates to the trajectory.

        The current prompt's (instruction, score) pair was already pushed
        by ``_after_feedbacks`` before the optimizer ran.  Here we only
        add the candidate prompts generated and scored during Step 4.

        When ``trajectory_strategy="relevance"``, each element is embedded
        at push time so ``get_most_similar()`` can retrieve by cosine
        similarity later.

        When multi-candidate generation is active (num_candidates > 1),
        ALL candidates and their evaluation scores are pushed, matching
        the GPO paper where all candidates per step enter the history.
        """
        use_embeddings = self.trajectory_strategy == "relevance"

        if all_candidates is not None and all_candidate_scores is not None:
            for cand, cand_scores in zip(all_candidates, all_candidate_scores):
                cand_ns: Dict[str, List[NumericFeedback]] = {
                    task.task_name: fbs for task, fbs in cand_scores.items()
                }
                cand_element = GPOTrajectoryElement(
                    instructions=cand.instruction,
                    numeric_scores=cand_ns,
                    text_gradients=[],
                )
                cand_embedding = (
                    self._embed_instructions(instructions=cand.instruction)
                    if use_embeddings
                    else None
                )
                self.trajectory.push(cand_element, embedding=cand_embedding)

        if self.verbosity >= 2:
            print(
                f"\n[GPO Debug] Trajectory ({len(self.trajectory)} total, retrieving top {self.k}):"
            )
            print(self.trajectory.get_top_k_str(limit=self.k))

    def _serialize_algorithm_context(self, *, step: int) -> Dict[str, Any]:
        ctx: Dict[str, Any] = {
            "trajectory": self.trajectory.to_serializable_list(limit=self.k),
            "trajectory_k": self.trajectory.k,
            "loss_functions": {
                task.task_name: self._build_loss_fn_config(
                    task_name=task.task_name,
                    use_textual=self.use_textual_feedback,
                )
                for task in self.tasks
                if task.task_name in self.task_losses
            },
            "use_textual_feedback": self.use_textual_feedback,
            "trajectory_strategy": self.trajectory_strategy,
            "warmup_steps": self.warmup_steps,
            "total_steps": self.steps,
            "initial_step_size": self.initial_step_size,
            "final_step_size": self.final_step_size,
            "top_k_retrieve": self.k,
        }
        demos = self._require_task_demonstrations()
        if len(demos) > 0:
            ctx["task_demonstrations"] = [d.model_dump() for d in demos]
        return ctx

    def _serialize_algorithm_state(self) -> Dict[str, Any]:
        return {
            "trajectory": self.trajectory.to_serializable_list(),
            "trajectory_k": self.trajectory.k,
            "trajectory_size": len(self.trajectory),
            "k": self.k,
            "warmup_steps": self.warmup_steps,
            "initial_step_size": self.initial_step_size,
            "final_step_size": self.final_step_size,
        }


class GPOOptimizer(PromptOptimizer):
    """
    GPO-Specific Prompt Optimizer:
    1. Build meta-prompt using trajectory (top-k)
    2. Generate candidate prompts using LLM
    3. Evaluate each candidate
    4. Select best candidate and push to trajectory.
    """

    aliases: ClassVar[List[str]] = ["gpo"]

    def _calculate_step_size(
        self,
        *,
        step: int,
        warmup_steps: int,
        total_steps: int,
        initial_step_size: int,
        final_step_size: int,
    ) -> int:
        """Calculate the edit distance constraint (number of words) for this step.

        Implements the GPO paper's cosine-decay schedule:
        - During warmup (step < warmup_steps): linear ramp from 0 to
          initial_step_size.  warmup_steps=0 means no warmup.
        - After warmup: cosine decay from initial_step_size down to
          final_step_size (paper: "reduce to approximately 20% of its
          maximum value").

        Returns an absolute word count (int), not a percentage.
        """
        if warmup_steps > 0 and step < warmup_steps:
            progress = (step + 1) / warmup_steps
            current_step_size = initial_step_size * progress
        else:
            decay_start = warmup_steps
            decay_length = max(1, total_steps - warmup_steps)
            progress = min(1.0, (step - decay_start) / decay_length)
            cosine_decay = 0.5 * (1 + np.cos(np.pi * progress))
            current_step_size = (
                final_step_size + (initial_step_size - final_step_size) * cosine_decay
            )

        return max(1, round(current_step_size))

    def create_meta_prompt(
        self,
        *,
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        trajectory: Optional[Any] = None,
        batch: Optional[Any] = None,
        task_demonstrations: Optional[List[Any]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        predictions: Optional[List[Any]] = None,
        ground_truths: Optional[List[Any]] = None,
        use_textual_feedback: bool = False,
        optimizer_task_strategy: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        """Build GPO meta-prompt with trajectory and step-size scheduling.

        Paper-faithful mode (use_textual_feedback=False): the meta-prompt
        contains only trajectory (prompt, score) pairs + current prompt
        template + edit distance constraint.  No "gradient" section.

        Hybrid mode (use_textual_feedback=True): additionally includes
        LLM-generated improvement suggestions.
        """
        if batch is None:
            raise ValueError("[GPOOptimizer] Missing required 'batch'")
        if trajectory is None:
            raise ValueError("[GPOOptimizer] Missing required 'trajectory'")

        step: int = batch.step
        warmup_steps: int = kwargs.get("warmup_steps", 0)
        total_steps: int = kwargs.get("total_steps", 1)
        initial_step_size: int = kwargs.get("initial_step_size", 25)
        final_step_size: int = kwargs.get("final_step_size", 5)
        top_k_retrieve: Optional[int] = kwargs.get("top_k_retrieve")
        trajectory_strategy: str = kwargs.get("trajectory_strategy", "importance")
        embed_fn: Optional[Callable] = kwargs.get("embed_fn")

        max_word_changes = self._calculate_step_size(
            step=step,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            initial_step_size=initial_step_size,
            final_step_size=final_step_size,
        )

        if trajectory_strategy == "relevance":
            if embed_fn is None:
                raise ValueError(
                    "[GPOOptimizer] trajectory_strategy='relevance' requires "
                    "'embed_fn' in kwargs (set by GPO._get_algorithm_context)."
                )
            query_embedding = embed_fn(instructions=current_prompt.instruction)
            top_k_elements = trajectory.get_most_similar(
                query_embedding=query_embedding,
                limit=top_k_retrieve or 7,
            )
        elif trajectory_strategy == "importance":
            top_k_elements = trajectory.get_topk(limit=top_k_retrieve)
        else:
            raise ValueError(
                f"[GPOOptimizer] Unknown trajectory_strategy={trajectory_strategy!r}. "
                f"Must be 'relevance' or 'importance'."
            )

        top_k_text = "\n".join([str(e) for e in top_k_elements])

        has_llm_gradients = use_textual_feedback and any(
            g.gradient_prompt is not None
            for grad_list in gradients.values()
            for g in grad_list
        )

        gradient_section = ""
        if has_llm_gradients:
            gradient_text = self._format_gradients_for_meta_prompt(gradients)
            gradient_section = f"""
Below are the **Gradients / Improvement suggestions** from the last step:
{gradient_text}

Your primary goal is to incorporate the improvement suggestions above. You may make the instruction shorter, longer, or restructure it entirely.
Preserve aspects that are working well, but remove or rewrite aspects that are causing errors.
"""

        task_demos: List[Any] = (
            task_demonstrations if task_demonstrations is not None else []
        )
        col_labels: Dict[str, str] = current_prompt.input_col_labels
        demos_section = self._format_task_demonstrations(
            demonstrations=task_demos,
            tasks=tasks,
            input_col_labels=col_labels,
        )

        example_instruction = ",\n".join(
            [
                f'        "{task.task_name}": "Improved instruction for {task.task_name} based on all the things provided to you in this prompt."'
                for task in tasks
            ]
        )

        meta_prompt = f"""Your task is to write improved instructions to replace the current Instructions in the prompt template below.

The task LLM receives the following prompt template (the Instructions section is what you are optimizing):
---
{current_prompt.render_for_optimizer()}
---

Below are the previous instructions with their scores. The score ranges from 0 to 100, and higher scores indicate better quality.
{top_k_text}
{demos_section}{gradient_section}
Carefully analyze the previous instructions and their scores, and write new improved instructions.
You are allowed to change up to {max_word_changes} words in the current instructions for each task.

Generate exactly ONE improved instruction set **as a single JSON dictionary only**. 
Do not include any text outside the JSON.

The JSON structure should be:
{{
  "instructions": {{
{example_instruction}
  }}
}}""".strip()

        return meta_prompt

    def parse_meta_prompt_response(
        self,
        *,
        response: str,
        tasks: List[Task],
        **kwargs: Dict[str, Any],
    ) -> Dict[str, str]:
        """Parse GPO meta-prompt response.

        Args:
            response: Raw LLM response
            tasks: List of tasks
            **kwargs: Unused

        Returns:
            Dict mapping task names to new instructions

        Raises:
            ValueError: If parsing fails
        """
        task_names = [t.task_name for t in tasks]
        result = extract_instructions_json(response, task_names=task_names)
        for task in tasks:
            if task.task_name not in result:
                result[task.task_name] = task.task_instruction
        return result

    def _format_gradients_for_meta_prompt(
        self, gradients: Dict[Task, List[TextGradient]]
    ) -> str:
        """Format gradients into readable text for meta-prompt.

        Args:
            gradients: Dict mapping tasks to their gradients

        Returns:
            Formatted string of gradients
        """
        formatted: List[str] = []
        for task, grad_list in gradients.items():
            gtext = " ".join(g.gradient_text for g in grad_list)
            formatted.append(f"Task {task.task_name}: {gtext}")
        return "\n".join(formatted)

    @staticmethod
    def _format_task_demonstrations(
        *,
        demonstrations: List[DatasetSample],
        tasks: List[Task],
        input_col_labels: Dict[str, str],
    ) -> str:
        """Format task demonstrations for the meta-prompt.

        Follows the GPO paper's format: shows (input, expected output) pairs so
        the optimizer LLM understands how the prompt is applied to real data.
        Returns an empty string when no demonstrations are available.
        """
        if len(demonstrations) == 0:
            return ""

        lines = [
            "The following exemplars show how the prompt is applied to real data. "
            "The input is what the task LLM receives (after the prompt), and the "
            "output is the expected correct answer.",
            "",
        ]
        for i, demo in enumerate(demonstrations, 1):
            lines.append(f"Example {i}:")
            lines.append("  Input:")
            for col, val in demo.inputs.items():
                label = input_col_labels.get(col, col)
                lines.append(f"    {label}: {val}")
            lines.append("  Expected output:")
            gt_parts = []
            for task in tasks:
                gt_val = demo.ground_truths.get(task.task_name)
                if gt_val is not None:
                    gt_parts.append(f"{task.task_name}: {gt_val}")
            lines.append(f"    {', '.join(gt_parts)}")
            lines.append("")

        return "\n".join(lines) + "\n"


class GPOTrajectoryElement(TrajectoryElement):
    """GPO trajectory element — per-task instruction + aggregate score.

    Display format follows the GPO paper's meta-prompt (Appendix F):
    each task shows "Prompt: <instruction>" and "Score: <value>".

    Single-task::

        coherence:
        - Prompt: Rate coherence from 1 (worst) to 5 (best).
        - Score: 33

    Multi-task::

        coherence:
        - Prompt: Rate coherence from 1 (worst) to 5 (best).
        - Score: 33
        fluency:
        - Prompt: Rate fluency from 1 (worst) to 5 (best).
        - Score: 67

    Each task shows exactly one aggregate score (computed over the full
    training batch, guaranteed by GPO's ``pre_initialize`` which sets
    ``loss_batch_size = batch_size``).
    """

    def __str__(self) -> str:
        lines = []

        if isinstance(self.instructions, str):
            lines.append(f"Prompt: {self.instructions}")
            for task_name, feedbacks in self.numeric_scores.items():
                for fb in feedbacks:
                    lines.append(f"Score: {fb.to_score_str()}")
        else:
            for task_name, instruction_text in self.instructions.items():
                lines.append(f"{task_name}:")
                lines.append(f"- Prompt: {instruction_text}")
                if task_name in self.numeric_scores:
                    for fb in self.numeric_scores[task_name]:
                        lines.append(f"- Score: {fb.to_score_str()}")

        if len(self.text_gradients) > 0:
            lines.append(f"Textual Gradients ({len(self.text_gradients)}):")
            for idx, grad in enumerate(self.text_gradients, 1):
                lines.append(f"  {idx}. {grad}")
        return "\n".join(lines)


class GPOGradientComputer(GradientComputer):
    """GPO Gradient Computer (Tang et al., AAAI 2025).

    Paper-faithful mode (default): no LLM call.  Produces a deterministic
    score summary from numeric feedbacks, identical to OPROGradientComputer.
    The GPO paper found that LLM-generated "reflection" gradients hurt
    performance compared to trajectory-only optimization.

    Hybrid mode (when ``use_textual_feedback=True``): combines numeric and
    textual feedbacks and uses the Gradient LLM to synthesize per-task
    improvement suggestions.  This enables the gradient conflict analysis
    from the PromptMOO paper.
    """

    aliases = ["gpo"]

    def compute(
        self,
        feedbacks: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]],
        prompt_template: PromptTemplate,
        tasks: List[Task],
        llm_pool: Any,
        gradient_batch_size: int,
        verbosity: int = 1,
        *,
        use_textual_feedback: bool = False,
        predictions: Optional[List[Any]] = None,
        ground_truths: Optional[List[Any]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        gradient_task_strategy: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[Task, List[TextGradient]]:
        has_textual_feedbacks = any(
            isinstance(fb, TextualFeedback) for fbs in feedbacks.values() for fb in fbs
        )

        if not use_textual_feedback or not has_textual_feedbacks:
            return self._compute_numeric_only(feedbacks=feedbacks)

        return self._compute_with_llm(
            feedbacks=feedbacks,
            prompt_template=prompt_template,
            tasks=tasks,
            llm_pool=llm_pool,
            gradient_batch_size=gradient_batch_size,
            verbosity=verbosity,
        )

    def _compute_numeric_only(
        self,
        *,
        feedbacks: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]],
    ) -> Dict[Task, List[TextGradient]]:
        """Deterministic score summary — no LLM call.  Matches the GPO paper.

        The GPO paper has no gradient step at all; the optimizer LLM infers
        improvement direction entirely from the (prompt, score) trajectory.
        This method exists to satisfy the 4-step pipeline interface: it
        produces a lightweight, non-LLM TextGradient that is logged for
        observability but never included in the optimizer meta-prompt (the
        GPOOptimizer checks ``has_llm_gradients`` and omits the gradient
        section when all gradients have ``gradient_prompt is None``).
        """
        result = {}
        for task, feedback_list in feedbacks.items():
            scores = []
            for fb in feedback_list:
                if isinstance(fb, NumericFeedback):
                    scores.append(f"{fb.metric_name}: {fb.value:.4f}")

            if len(scores) > 0:
                gradient = TextGradient(
                    task_name=task.task_name,
                    gradient_text=f"Average scores: {', '.join(scores)}",
                    based_on_feedbacks=[],
                    gradient_prompt=None,
                )
                result[task] = [gradient]
            else:
                result[task] = []
        return result

    def _compute_with_llm(
        self,
        *,
        feedbacks: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]],
        prompt_template: PromptTemplate,
        tasks: List[Task],
        llm_pool: Any,
        gradient_batch_size: int,
        verbosity: int,
    ) -> Dict[Task, List[TextGradient]]:
        """Hybrid mode: use LLM to generate textual gradients from combined feedback."""
        result = {}

        for task, feedback_list in feedbacks.items():
            if len(feedback_list) == 0:
                result[task] = []
                continue

            combined_feedbacks = self._combine_feedbacks_by_samples(
                feedbacks=feedback_list, task=task
            )
            feedback_batches = self._batch_combined_feedbacks(
                feedbacks=combined_feedbacks, batch_size=gradient_batch_size
            )

            prompts = []
            for fb_batch in feedback_batches:
                grad_prompt = self._build_gradient_prompt(
                    feedbacks=fb_batch,
                    task=task,
                    prompt_template=prompt_template,
                    tasks=tasks,
                )
                prompts.append(grad_prompt)

            gradients = []
            if len(prompts) > 0:
                try:
                    prompts = apply_prompt_suffix(prompts, llm_pool)
                    responses = llm_pool.call_llm_batch(
                        prompts=prompts, verbosity=verbosity
                    ).result(timeout=promptmoo_config.defaults.batch_invocation_timeout)

                    for fb_batch, prompt, response in zip(
                        feedback_batches, prompts, responses
                    ):
                        feedback_ids = []
                        for combined_fb in fb_batch:
                            if len(combined_fb.aggregated_from_samples) > 0:
                                feedback_ids.extend(combined_fb.aggregated_from_samples)

                        gradient = TextGradient(
                            task_name=task.task_name,
                            gradient_text=response,
                            based_on_feedbacks=feedback_ids,
                            gradient_prompt=prompt,
                        )
                        gradients.append(gradient)
                except (RuntimeError, TimeoutError, ValueError) as e:
                    raise RuntimeError(
                        f"Failed to compute gradient for {task.task_name}:\n"
                        f"{format_exception_msg(e)}"
                    ) from e

            result[task] = gradients

        return result

    def _combine_feedbacks_by_samples(
        self,
        *,
        feedbacks: List[Union[NumericFeedback, TextualFeedback]],
        task: Task,
    ) -> List[CombinedFeedback]:
        """Combine numeric and textual feedbacks that share the same samples.

        GPO computes both numeric metrics and textual feedback on the same batches
        of samples. This method groups them together so they can be used to generate
        a single coherent gradient.

        Args:
            feedbacks: List of numeric and textual feedbacks
            task: Task object

        Returns:
            List of CombinedFeedback objects, each representing feedbacks for a
            unique set of samples
        """
        # Group feedbacks by their sample sets (using frozenset for hashability)
        sample_groups: Dict[frozenset, Dict[str, List]] = {}

        for fb in feedbacks:
            sample_key = frozenset(fb.aggregated_from_samples)

            if sample_key not in sample_groups:
                sample_groups[sample_key] = {
                    "numeric": [],
                    "textual": [],
                    "samples": list(sample_key),
                }

            if isinstance(fb, NumericFeedback):
                sample_groups[sample_key]["numeric"].append(fb)
            elif isinstance(fb, TextualFeedback):
                sample_groups[sample_key]["textual"].append(fb)

        # Create CombinedFeedback objects
        combined = []
        for sample_key, group in sample_groups.items():
            combined.append(
                CombinedFeedback(
                    task_name=task.task_name,
                    numeric_feedbacks=group["numeric"],
                    textual_feedbacks=group["textual"],
                    aggregated_from_samples=group["samples"],
                )
            )

        return combined

    def _batch_combined_feedbacks(
        self,
        *,
        feedbacks: List[CombinedFeedback],
        batch_size: int,
    ) -> List[List[CombinedFeedback]]:
        """Batch combined feedbacks into groups.

        Args:
            feedbacks: List of CombinedFeedback objects
            batch_size: Size of each batch

        Returns:
            List of CombinedFeedback batches
        """
        if batch_size <= 0:
            return [feedbacks]

        batches = []
        for i in range(0, len(feedbacks), batch_size):
            batches.append(feedbacks[i : i + batch_size])
        return batches

    def _build_gradient_prompt(
        self,
        *,
        feedbacks: List[CombinedFeedback],
        task: Task,
        prompt_template: PromptTemplate,
        tasks: List[Task],
    ) -> str:
        """
        Build a prompt for the LLM to generate text gradients for a task.

        Groups numeric and textual feedback by sample batch so the gradient LLM
        can see which metrics and critiques correspond to which examples.

        Args:
            feedbacks: Batch of CombinedFeedback objects (numeric + textual)
            task: Task object
            prompt_template: Current prompt template
            tasks: List of all tasks

        Returns:
            A string prompt for gradient generation
        """
        feedback_sections = []
        for i, combined_fb in enumerate(feedbacks, 1):
            section_lines = [
                f"Batch {i} (samples: {', '.join(combined_fb.aggregated_from_samples)}):"
            ]
            for nf in combined_fb.numeric_feedbacks:
                section_lines.append(
                    f"  - {nf.metric_name}: {nf.value:.4f} ({nf.optimization_direction})"
                )
            for tf in combined_fb.textual_feedbacks:
                section_lines.append(f"  - Textual: {tf.feedback_text}")
            if (
                len(combined_fb.numeric_feedbacks) == 0
                and len(combined_fb.textual_feedbacks) == 0
            ):
                section_lines.append("  (no feedback)")
            feedback_sections.append("\n".join(section_lines))

        prompt = f"""You are optimizing the task: {task.task_name}

Current prompt template:
{prompt_template.render_instructions()}

Feedback on performance (grouped by sample batch):
{chr(10).join(feedback_sections) if len(feedback_sections) > 0 else "None"}

Based on this feedback, suggest how to update or improve the instructions for this task.
Do not give abstract advice (e.g. "add more detail" or "consider providing examples").
Instead, write the specific sentences or phrases that should be added to, removed from, or changed in the current instruction to fix the identified issues.
Return concrete, ready-to-use instruction text in plain text.
"""
        return prompt


class GPOLossComputer(LossComputer):
    """
    GPO-specific Loss Computer:
    - Computes numeric feedback
    - Optionally uses LLM to generate textual feedback (like TaskLevel)
    - Designed to be light-weight and multi-task aware
    """

    aliases = ["gpo"]

    def compute(
        self,
        predictions: List[PredictionResult],
        ground_truths: List[DatasetSample],
        tasks: List[Task],
        prompt_template: PromptTemplate,
        llm_pool: Optional[Any],
        loss_batch_size: int,
        verbosity: int = 1,
        *,
        loss_functions: Optional[Dict[str, Dict[str, Any]]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        loss_task_strategy: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[Task, List[Union[NumericFeedback, TextualFeedback]]]:
        """
        Compute feedback for GPO:
        - Numeric for each task (always)
        - Textual feedback if llm_pool is provided and enabled for that task
        """
        if loss_functions is None:
            raise ValueError(
                f"{self.__class__.__name__}.compute() requires 'loss_functions'"
            )
        result: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]] = {}

        for task in tasks:
            if task.task_name not in loss_functions:
                continue

            loss_fn_config = loss_functions[task.task_name]

            # Batch predictions for this task
            task_batches = LossComputer.batch_predictions(
                predictions=predictions,
                ground_truths=ground_truths,
                task=task,
                batch_size=loss_batch_size,
            )

            feedbacks = []

            # First compute all numeric losses
            for pred_batch, gt_batch in task_batches:
                numeric = _TASK_LEVEL_LOSS_COMPUTER._compute_numeric_loss(
                    predictions=pred_batch,
                    ground_truths=gt_batch,
                    task=task,
                    loss_fn_config=loss_fn_config,
                )
                if numeric is not None:
                    feedbacks.append(numeric)

            # Optionally compute textual feedback via LLM (batched)
            if llm_pool is not None and loss_fn_config.get("use_textual", False):
                # Build all prompts first
                prompts = []
                for pred_batch, gt_batch in task_batches:
                    feedback_prompt = _TASK_LEVEL_LOSS_COMPUTER._build_feedback_prompt(
                        predictions=pred_batch,
                        ground_truths=gt_batch,
                        task=task,
                        prompt_template=prompt_template,
                        loss_fn_config=loss_fn_config,
                    )
                    prompts.append(feedback_prompt)

                # Call LLM with all prompts in a single batch
                if len(prompts) > 0:
                    try:
                        prompts = apply_prompt_suffix(prompts, llm_pool)
                        cfg = promptmoo_config.defaults
                        responses = llm_pool.call_llm_batch(
                            prompts=prompts, verbosity=verbosity
                        ).result(timeout=cfg.batch_invocation_timeout)

                        for (pred_batch, _gt_batch), prompt, response in zip(
                            task_batches, prompts, responses
                        ):
                            sample_ids = [p.sample_id for p in pred_batch]
                            textual = TextualFeedback(
                                task_name=task.task_name,
                                feedback_text=response,
                                aggregated_from_samples=sample_ids,
                                feedback_prompt=prompt,
                            )
                            feedbacks.append(textual)
                    except (RuntimeError, TimeoutError, ValueError) as e:
                        raise RuntimeError(
                            f"{self.__class__.__name__}: textual feedback LLM call "
                            f"failed for task {task.task_name}:\n{format_exception_msg(e)}"
                        ) from e

            result[task] = feedbacks

        return result
