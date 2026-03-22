"""
Gradient Computer: Transforms feedback into text gradients.

This is Step 3 of the optimization pipeline.
"""

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Dict, List, Optional, Union

from morphic import Registry, Typed
from morphic.typed import format_exception_msg

from .config import promptmoo_config
from .data_structures import (
    CombinedFeedback,
    NumericFeedback,
    Task,
    TextGradient,
    TextualFeedback,
)
from .llm_utils import apply_prompt_suffix
from .prompt_template_utils import PromptTemplate
from .types import COMBINE_ALL_TASKS, SEPARATE_TASKS

# Export validator for use when creating LLM pools
__all__ = [
    "GradientComputer",
    "StandardGradientComputer",
    "OPROGradientComputer",
    "GPOGradientComputer",
    "TextGradGradientComputer",
    "validate_gradient_response",
]


def validate_gradient_response(result: str, **context) -> bool:
    """Validator for gradient computer responses - ensures non-empty text.

    Args:
        result: Raw LLM response text
        **context: Additional context (unused)

    Returns:
        True if response contains non-empty text, False otherwise
    """
    # Gradient responses should be non-empty text (not necessarily JSON)
    return isinstance(result, str) and len(result.strip()) > 0


class GradientComputer(Typed, Registry, ABC):
    """Transforms feedback into text gradients.

    This is a transformer component that generates improvement suggestions from feedback.
    """

    _allow_subclass_override: ClassVar[bool] = True

    @abstractmethod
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
        predictions: Optional[List[Any]] = None,
        ground_truths: Optional[List[Any]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        gradient_task_strategy: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[Task, List[TextGradient]]:
        """Compute text gradients from feedbacks.

        Args:
            feedbacks: Dict of feedbacks from loss computer
            prompt_template: Current prompt template
            tasks: List of tasks
            llm_pool: LLM pool for gradient generation
            gradient_batch_size: Batch size for grouping feedbacks
            verbosity: 0=silent, 1=default, 2=detailed, 3=debug (with LLM I/O)
            use_textual_feedback: Whether to use textual feedback for gradient generation
            predictions: List of prediction results (used by TextGrad, PE2)
            ground_truths: List of ground truth samples (used by TextGrad, PE2)
            input_col_labels: Mapping of column names to display labels (used by TextGrad)
            gradient_task_strategy: Multi-task gradient strategy (used by TextGrad)
            **kwargs: Algorithm-specific context

        Returns:
            Dict with:
            - Keys: task_name or combined task tuple
            - Values: List of TextGradient objects
        """
        pass

    def _batch_feedbacks(
        self,
        *,
        feedbacks: List[Union[NumericFeedback, TextualFeedback]],
        batch_size: int,
    ) -> List[List[Union[NumericFeedback, TextualFeedback]]]:
        """Batch feedbacks into groups.

        Args:
            feedbacks: List of feedback objects
            batch_size: Size of each batch

        Returns:
            List of feedback batches
        """
        if batch_size <= 0:
            return [feedbacks]

        batches = []
        for i in range(0, len(feedbacks), batch_size):
            batches.append(feedbacks[i : i + batch_size])
        return batches


class StandardGradientComputer(GradientComputer):
    """Standard: Use LLM to generate improvement suggestions."""

    aliases = ["standard", "default"]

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
        """Compute gradients using LLM for improvement suggestions.

        Args:
            feedbacks: Feedbacks from loss computer
            prompt_template: Current prompt template
            tasks: List of tasks
            llm_pool: LLM pool
            gradient_batch_size: Gradient batch size
            verbosity: 0=silent, 1=default, 2=detailed, 3=debug (with LLM I/O)
            use_textual_feedback: Whether to use textual feedback (unused)
            predictions: Prediction results (unused)
            ground_truths: Ground truth samples (unused)
            input_col_labels: Column label mapping (unused)
            gradient_task_strategy: Multi-task strategy (unused)
            **kwargs: Unused

        Returns:
            Dict mapping task keys to text gradients
        """
        result = {}

        for task, feedback_list in feedbacks.items():
            if len(feedback_list) == 0:
                continue

            # Batch feedbacks for gradient computation
            feedback_batches = self._batch_feedbacks(
                feedbacks=feedback_list,
                batch_size=gradient_batch_size,
            )

            # Build all gradient prompts first
            prompts = []
            for fb_batch in feedback_batches:
                grad_prompt = self._build_gradient_prompt(
                    feedbacks=fb_batch,
                    task=task,
                    prompt_template=prompt_template,
                    tasks=tasks,
                )
                prompts.append(grad_prompt)

            # Call LLM with all prompts in a single batch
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
                        for fb in fb_batch:
                            feedback_ids.extend(fb.aggregated_from_samples)

                        gradient = TextGradient(
                            task_name=task.task_name,
                            gradient_text=response,
                            based_on_feedbacks=feedback_ids,
                            gradient_prompt=prompt,
                        )
                        gradients.append(gradient)
                except (RuntimeError, TimeoutError, ValueError) as e:
                    raise RuntimeError(
                        f"{self.__class__.__name__}: gradient LLM call "
                        f"failed for task {task.task_name}:\n{format_exception_msg(e)}"
                    ) from e

            result[task] = gradients

        return result

    def _build_gradient_prompt(
        self,
        *,
        feedbacks: List[Union[NumericFeedback, TextualFeedback]],
        task: Task,
        prompt_template: PromptTemplate,
        tasks: List[Task],
    ) -> str:
        """Build prompt for gradient computation.

        Groups feedback by sample batch so the gradient LLM can see which
        metrics and critiques correspond to which examples.

        Args:
            feedbacks: Batch of feedbacks
            task: Task object
            prompt_template: Current prompt template
            tasks: List of all tasks

        Returns:
            Prompt string for gradient generation
        """
        from collections import OrderedDict

        groups: OrderedDict[frozenset, Dict[str, list]] = OrderedDict()
        for fb in feedbacks:
            key = frozenset(fb.aggregated_from_samples)
            if key not in groups:
                groups[key] = {"samples": list(key), "items": []}
            if isinstance(fb, NumericFeedback):
                groups[key]["items"].append(
                    f"  - {fb.metric_name}: {fb.value:.4f} ({fb.optimization_direction})"
                )
            elif isinstance(fb, TextualFeedback):
                groups[key]["items"].append(f"  - Textual: {fb.feedback_text}")

        feedback_sections = []
        for i, (key, group) in enumerate(groups.items(), 1):
            header = f"Batch {i} (samples: {', '.join(group['samples'])}):"
            feedback_sections.append(header + "\n" + "\n".join(group["items"]))

        prompt = f"""You are given feedback on the performance of a task: {task.task_name}

Current prompt template:
{prompt_template.to_str()}

Feedback on performance (grouped by sample batch):
{chr(10).join(feedback_sections) if len(feedback_sections) > 0 else "None"}

Based on this feedback, write the specific sentences or phrases that should be added to, removed from, or changed in the current task instruction.
Do not give abstract advice (e.g. "add more detail"). Instead, write the concrete instruction text that would fix the identified issues.
Provide 2-3 specific, ready-to-use instruction edits:
"""
        return prompt


class OPROGradientComputer(GradientComputer):
    """OPRO: No gradients, just pass through numeric scores as summary."""

    aliases = ["opro"]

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
        """Convert numeric feedbacks to summary gradients (no LLM calls).

        OPRO doesn't use text gradients in the traditional sense - it uses
        the trajectory of prompt-score pairs. This just creates a summary.

        Args:
            feedbacks: Feedbacks from loss computer
            prompt_template: Current prompt (unused)
            tasks: List of tasks (unused)
            llm_pool: LLM pool (unused)
            gradient_batch_size: Batch size (unused - OPRO aggregates all feedbacks)
            verbosity: 0=silent, 1=default, 2=detailed, 3=debug (with LLM I/O)
            use_textual_feedback: Whether to use textual feedback (unused)
            predictions: Prediction results (unused)
            ground_truths: Ground truth samples (unused)
            input_col_labels: Column label mapping (unused)
            gradient_task_strategy: Multi-task strategy (unused)
            **kwargs: Unused

        Returns:
            Dict mapping task keys to summary gradients
        """
        result = {}

        for task, feedback_list in feedbacks.items():
            # Extract numeric scores from all feedbacks
            scores = []
            for fb in feedback_list:
                if isinstance(fb, NumericFeedback):
                    scores.append(fb.value)

            if len(scores) > 0:
                avg_score = sum(scores) / len(scores)

                gradient = TextGradient(
                    task_name=task.task_name,
                    gradient_text=f"Average score: {avg_score:.4f}",
                    based_on_feedbacks=[],
                    gradient_prompt=None,
                )
                result[task] = [gradient]
            else:
                result[task] = []

        return result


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
{prompt_template.to_str()}

Feedback on performance (grouped by sample batch):
{chr(10).join(feedback_sections) if len(feedback_sections) > 0 else "None"}

Based on this feedback, suggest how to update or improve the instructions for this task.
Do not give abstract advice (e.g. "add more detail" or "consider providing examples").
Instead, write the specific sentences or phrases that should be added to, removed from, or changed in the current instruction to fix the identified issues.
Return concrete, ready-to-use instruction text in plain text.
"""
        return prompt


class TextGradGradientComputer(GradientComputer):
    """TextGrad-specific Gradient Computer (Yuksekgonul et al., 2024).

    Implements the backward operator ``∇_LLM(variable, successor, ∂L/∂successor)``
    from the paper.  For each per-instance feedback, the gradient LLM sees:

    - ``<LM_SYSTEM_PROMPT>``: the current prompt template (the *variable*)
    - ``<LM_INPUT>``:  the input data for this instance
    - ``<LM_OUTPUT>``: the task LLM's prediction (the *successor*)
    - ``<OBJECTIVE_FUNCTION>``: the loss LLM's criticism (∂L/∂successor)
    - ``<VARIABLE>``: the specific instruction text to give feedback on

    Must be used with ``gradient_batch_size=1`` so each instance gets its own
    gradient computation, matching the paper's per-instance backward pass that
    are concatenated via ``tg.sum``.

    Multi-task strategy (``gradient_task_strategy``):
        ``"separate_tasks"`` (default): K gradient prompts per instance, each
            focused on one task.  ``<LM_OUTPUT>`` shows only that task's
            prediction; ``<VARIABLE>`` shows only that task's instruction.
        ``"combine_all_tasks"``: 1 gradient prompt per instance covering all
            tasks.  ``<LM_OUTPUT>`` shows the full model output (all tasks);
            ``<VARIABLE>`` shows all task instructions.  Produces a single
            combined gradient assigned to every task.
    """

    aliases = ["textgrad"]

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
        pred_by_sample = {}
        if predictions is not None:
            for p in predictions:
                pred_by_sample[p.sample_id] = p
        gt_by_sample = {}
        if ground_truths is not None:
            for g in ground_truths:
                gt_by_sample[g.sample_id] = g

        resolved_input_col_labels: Dict[str, str] = (
            input_col_labels if input_col_labels is not None else {}
        )
        strategy: str = (
            gradient_task_strategy
            if gradient_task_strategy is not None
            else SEPARATE_TASKS
        )
        if strategy not in (SEPARATE_TASKS, COMBINE_ALL_TASKS):
            raise ValueError(
                f"TextGradGradientComputer: unknown gradient_task_strategy={strategy!r}. "
                f"Must be {SEPARATE_TASKS!r} or {COMBINE_ALL_TASKS!r}."
            )

        if strategy == COMBINE_ALL_TASKS:
            return self._compute_combined(
                feedbacks=feedbacks,
                prompt_template=prompt_template,
                tasks=tasks,
                llm_pool=llm_pool,
                gradient_batch_size=gradient_batch_size,
                pred_by_sample=pred_by_sample,
                gt_by_sample=gt_by_sample,
                input_col_labels=resolved_input_col_labels,
                verbosity=verbosity,
            )
        return self._compute_separate(
            feedbacks=feedbacks,
            prompt_template=prompt_template,
            tasks=tasks,
            llm_pool=llm_pool,
            gradient_batch_size=gradient_batch_size,
            pred_by_sample=pred_by_sample,
            gt_by_sample=gt_by_sample,
            input_col_labels=resolved_input_col_labels,
            verbosity=verbosity,
        )

    def _compute_separate(
        self,
        *,
        feedbacks: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]],
        prompt_template: PromptTemplate,
        tasks: List[Task],
        llm_pool: Any,
        gradient_batch_size: int,
        pred_by_sample: Dict[str, Any],
        gt_by_sample: Dict[str, Any],
        input_col_labels: Dict[str, str],
        verbosity: int,
    ) -> Dict[Task, List[TextGradient]]:
        """Separate-tasks mode: K gradient prompts per instance."""
        result = {}

        for task, feedback_list in feedbacks.items():
            if len(feedback_list) == 0:
                result[task] = []
                continue

            feedback_batches = self._batch_feedbacks(
                feedbacks=feedback_list,
                batch_size=gradient_batch_size,
            )

            prompts = []
            for fb_batch in feedback_batches:
                grad_prompt = self._build_textgrad_gradient_prompt(
                    feedbacks=fb_batch,
                    task=task,
                    prompt_template=prompt_template,
                    pred_by_sample=pred_by_sample,
                    gt_by_sample=gt_by_sample,
                    input_col_labels=input_col_labels,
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
                        for fb in fb_batch:
                            if len(fb.aggregated_from_samples) > 0:
                                feedback_ids.extend(fb.aggregated_from_samples)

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

    def _compute_combined(
        self,
        *,
        feedbacks: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]],
        prompt_template: PromptTemplate,
        tasks: List[Task],
        llm_pool: Any,
        gradient_batch_size: int,
        pred_by_sample: Dict[str, Any],
        gt_by_sample: Dict[str, Any],
        input_col_labels: Dict[str, str],
        verbosity: int,
    ) -> Dict[Task, List[TextGradient]]:
        """Combine-all-tasks mode: 1 gradient prompt per instance for all tasks.

        Collects all TextualFeedback objects across tasks, groups by sample_id,
        and builds a single gradient prompt per sample that shows the full
        ``<LM_OUTPUT>`` (all tasks) and all task instructions in ``<VARIABLE>``.
        """
        all_textual: List[TextualFeedback] = []
        for task, feedback_list in feedbacks.items():
            for fb in feedback_list:
                if isinstance(fb, TextualFeedback):
                    all_textual.append(fb)

        if len(all_textual) == 0:
            return {task: [] for task in tasks}

        feedback_batches = self._batch_feedbacks(
            feedbacks=all_textual,
            batch_size=gradient_batch_size,
        )

        prompts = []
        for fb_batch in feedback_batches:
            grad_prompt = self._build_textgrad_combined_gradient_prompt(
                feedbacks=fb_batch,
                tasks=tasks,
                prompt_template=prompt_template,
                pred_by_sample=pred_by_sample,
                gt_by_sample=gt_by_sample,
                input_col_labels=input_col_labels,
            )
            prompts.append(grad_prompt)

        combined_gradients: List[TextGradient] = []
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
                    for fb in fb_batch:
                        if len(fb.aggregated_from_samples) > 0:
                            feedback_ids.extend(fb.aggregated_from_samples)

                    gradient = TextGradient(
                        task_name="_combined",
                        gradient_text=response,
                        based_on_feedbacks=feedback_ids,
                        gradient_prompt=prompt,
                    )
                    combined_gradients.append(gradient)
            except (RuntimeError, TimeoutError, ValueError) as e:
                raise RuntimeError(
                    f"Failed to compute combined gradient:\n{format_exception_msg(e)}"
                ) from e

        result: Dict[Task, List[TextGradient]] = {}
        for task in tasks:
            result[task] = [
                TextGradient(
                    task_name=task.task_name,
                    gradient_text=g.gradient_text,
                    based_on_feedbacks=g.based_on_feedbacks,
                    gradient_prompt=g.gradient_prompt,
                )
                for g in combined_gradients
            ]

        return result

    @staticmethod
    def _build_textgrad_gradient_prompt(
        *,
        feedbacks: List[Union[NumericFeedback, TextualFeedback]],
        task: Task,
        prompt_template: PromptTemplate,
        pred_by_sample: Dict[str, Any],
        gt_by_sample: Dict[str, Any],
        input_col_labels: Dict[str, str],
    ) -> str:
        """Build a per-task backward-pass prompt (separate_tasks mode).

        ``<LM_OUTPUT>`` shows only this task's prediction value.
        ``<VARIABLE>`` shows only this task's instruction.
        """
        current_instruction = ""
        instruction_dict = getattr(prompt_template, "instruction", None)
        if isinstance(instruction_dict, dict):
            current_instruction = instruction_dict.get(
                task.task_name, task.task_instruction
            )
        else:
            current_instruction = task.task_instruction

        prompt = (
            "You are the gradient (feedback) engine in an optimization system. "
            "Your job is to give constructive criticism to a prompt variable, "
            "given how it was used and the downstream evaluation.\n"
            "DO NOT propose a new version of the variable; only describe "
            "what should change and why.\n\n"
        )

        prompt += "You will give feedback to a variable with the following role: "
        prompt += f"<ROLE>instruction for the '{task.task_name}' task in the system prompt</ROLE>\n\n"

        for fb in feedbacks:
            if not isinstance(fb, TextualFeedback):
                continue

            sample_ids = fb.aggregated_from_samples
            for sid in sample_ids:
                pred_obj = pred_by_sample.get(sid)
                gt_obj = gt_by_sample.get(sid)

                prompt += "Here is a conversation with the task LLM:\n\n"
                prompt += f"<LM_SYSTEM_PROMPT>\n{prompt_template.to_str()}\n</LM_SYSTEM_PROMPT>\n\n"

                if gt_obj is not None:
                    prompt += "<LM_INPUT>\n"
                    for col, val in gt_obj.inputs.items():
                        label = input_col_labels.get(col, col)
                        text = str(val)
                        prompt += f"{label}: {text}\n"
                    prompt += "</LM_INPUT>\n\n"

                if pred_obj is not None:
                    pred_val = pred_obj.task_outputs.get(task.task_name, "N/A")
                    prompt += (
                        f"<LM_OUTPUT>\n{task.task_name}: {pred_val}\n</LM_OUTPUT>\n\n"
                    )

            prompt += (
                f"<OBJECTIVE_FUNCTION>\n{fb.feedback_text}\n</OBJECTIVE_FUNCTION>\n\n"
            )

        prompt += (
            f"We are interested in giving feedback to the instruction for '{task.task_name}'. "
            f"Specifically, give feedback to the following span:\n\n"
            f"<VARIABLE>{current_instruction}</VARIABLE>\n\n"
            f"Given the conversation above and the objective function feedback, "
            f"describe how this instruction could be improved. "
            f"Be specific: reference the input data and the model's output to explain "
            f"what the instruction should say differently."
        )

        return prompt

    @staticmethod
    def _build_textgrad_combined_gradient_prompt(
        *,
        feedbacks: List[Union[NumericFeedback, TextualFeedback]],
        tasks: List[Task],
        prompt_template: PromptTemplate,
        pred_by_sample: Dict[str, Any],
        gt_by_sample: Dict[str, Any],
        input_col_labels: Dict[str, str],
    ) -> str:
        """Build a combined all-tasks backward-pass prompt (combine_all_tasks mode).

        ``<LM_OUTPUT>`` shows the full model output (all tasks' predictions).
        ``<VARIABLE>`` shows all task instructions.
        ``<OBJECTIVE_FUNCTION>`` contains feedback from all tasks.
        """
        instruction_dict = getattr(prompt_template, "instruction", None)
        all_instructions = ""
        if isinstance(instruction_dict, dict):
            parts = [f"  {tn}: {instr}" for tn, instr in instruction_dict.items()]
            all_instructions = "\n".join(parts)
        else:
            all_instructions = "\n".join(
                f"  {t.task_name}: {t.task_instruction}" for t in tasks
            )

        task_names_str = ", ".join(t.task_name for t in tasks)

        prompt = (
            "You are the gradient (feedback) engine in an optimization system. "
            "Your job is to give constructive criticism to prompt variables, "
            "given how they were used and the downstream evaluation.\n"
            "DO NOT propose new versions of the variables; only describe "
            "what should change and why.\n\n"
        )

        prompt += "You will give feedback to variables with the following role: "
        prompt += f"<ROLE>instructions for tasks ({task_names_str}) in the system prompt</ROLE>\n\n"

        seen_samples = set()
        for fb in feedbacks:
            if not isinstance(fb, TextualFeedback):
                continue

            for sid in fb.aggregated_from_samples:
                if sid in seen_samples:
                    continue
                seen_samples.add(sid)

                pred_obj = pred_by_sample.get(sid)
                gt_obj = gt_by_sample.get(sid)

                prompt += "Here is a conversation with the task LLM:\n\n"
                prompt += f"<LM_SYSTEM_PROMPT>\n{prompt_template.to_str()}\n</LM_SYSTEM_PROMPT>\n\n"

                if gt_obj is not None:
                    prompt += "<LM_INPUT>\n"
                    for col, val in gt_obj.inputs.items():
                        label = input_col_labels.get(col, col)
                        text = str(val)
                        prompt += f"{label}: {text}\n"
                    prompt += "</LM_INPUT>\n\n"

                if pred_obj is not None:
                    prompt += "<LM_OUTPUT>\n"
                    for task_name, val in pred_obj.task_outputs.items():
                        prompt += f"{task_name}: {val}\n"
                    prompt += "</LM_OUTPUT>\n\n"

        for fb in feedbacks:
            if isinstance(fb, TextualFeedback):
                task_label = fb.task_name
                prompt += (
                    f'<OBJECTIVE_FUNCTION task="{task_label}">\n'
                    f"{fb.feedback_text}\n"
                    f"</OBJECTIVE_FUNCTION>\n\n"
                )

        prompt += (
            f"We are interested in giving feedback to the instructions for all tasks. "
            f"Specifically, give feedback to the following:\n\n"
            f"<VARIABLE>\n{all_instructions}\n</VARIABLE>\n\n"
            f"Given the conversations above and the objective function feedback, "
            f"describe how each task's instruction could be improved. "
            f"Be specific: reference the input data and the model's outputs to explain "
            f"what each instruction should say differently."
        )

        return prompt


class PE2GradientComputer(GradientComputer):
    """PE2 Gradient Computer: builds the multi-turn Step 1 conversation from
    the PE2 meta-prompt and generates structured per-example reasoning.

    PE2 does NOT use separate loss feedback.  Instead, it shows the proposal
    model the raw predictions and ground truths alongside the five structured
    reasoning questions.  The "gradient" is the model's own structured analysis.

    This component also stores the full conversation prefix (system + task
    description + acknowledgment + data turn) so the PE2Optimizer can
    continue the conversation for Step 2.
    """

    aliases = ["pe2"]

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
        if predictions is None or ground_truths is None:
            raise ValueError(
                "PE2GradientComputer requires 'predictions' and 'ground_truths'"
            )

        full_template: str = kwargs.get(
            "full_template",
            "{{prompt}}\n{{input}}",
        )
        batch_size_shown: int = kwargs.get("pe2_batch_size", 2)

        step1_prompt = self._build_pe2_step1_prompt(
            predictions=predictions,
            ground_truths=ground_truths,
            tasks=tasks,
            prompt_template=prompt_template,
            full_template=full_template,
            batch_size_shown=batch_size_shown,
        )

        prompts = apply_prompt_suffix([step1_prompt], llm_pool)
        responses = llm_pool.call_llm_batch(
            prompts=prompts, verbosity=verbosity
        ).result(timeout=promptmoo_config.defaults.batch_invocation_timeout)

        reasoning_text = responses[0] if len(responses) > 0 else ""

        pe2_conversation = kwargs.get("_pe2_conversation", {})
        pe2_conversation["step1_prompt"] = step1_prompt
        pe2_conversation["step1_reasoning"] = reasoning_text

        combined_gradient = TextGradient(
            task_name="all_tasks",
            gradient_text=reasoning_text,
            based_on_feedbacks=[],
            gradient_prompt=step1_prompt,
        )

        result: Dict[Task, List[TextGradient]] = {}
        for task in tasks:
            result[task] = [combined_gradient]
        return result

    def _build_pe2_step1_prompt(
        self,
        *,
        predictions: List,
        ground_truths: List,
        tasks: List[Task],
        prompt_template: PromptTemplate,
        full_template: str,
        batch_size_shown: int,
    ) -> str:
        """Build the PE2 Step 1 prompt: the full multi-turn conversation
        serialized as a single string (system + task description +
        acknowledgment + data with five-question template).
        """
        current_prompt_text = prompt_template.to_str()

        examples_text = self._format_examples(
            predictions=predictions,
            ground_truths=ground_truths,
            tasks=tasks,
            max_examples=batch_size_shown,
        )

        num_examples = min(batch_size_shown, len(predictions))

        prompt = f"""[System] You are a helpful assistant.

[User]
A prompt is a text paragraph that outlines the expected actions and instructs the model to generate a specific output. This prompt is concatenated with the input text, and the model then creates the required output.

In our collaboration, we'll work together to refine a prompt. The process consists of two main steps:

## Step 1
I will provide you with the current prompt, how the prompt is concatenated with the input text (i.e., "full template"), along with {num_examples} example(s) that are associated with this prompt. Each example contains the input, the final answer produced by the model, and the ground-truth label to the input. Your task is to analyze the examples, determining whether the existing prompt is describing the task reflected by these examples precisely, and suggest changes to the prompt.

## Step 2
Next, you will carefully review your reasoning in step 1, integrate the insights to craft a new, optimized prompt. Some extra instructions will be provided too.

[Assistant]
Sure, I'd be happy to help you with this prompt engineering problem. Please provide me with the current prompt and the examples you have.

[User]
## Prompt
{current_prompt_text}

## Full Template
This describes how the prompt of interest is concatenated with the input text. The prompt may appear before the input text, or after the input text. Optionally the full template may contain other template information.
```
{full_template}
```

## Examples
{examples_text}

## Instructions
For some of these examples, the output does not match with the label. This may be due to the prompt being misleading or not describing the task precisely.

Please examine the example(s) carefully. Note that the ground-truth labels are __absolutely correct__, but the prompts (task descriptions) may be incorrect and need modification. For each example, provide reasoning according to the following template:

### Example <id>
Input: <input summary>
Output: <model output>
Label: <ground-truth label>
Is the output correct compared to the label: <yes or no, and your reasoning>
Is the output correctly following the given prompt: <yes or no, and your reasoning>
Is the prompt correctly describing the task shown by the input-label pair: <yes or no, and your reasoning>
To output the correct label, is it necessary to edit the prompt: <yes or no, and your reasoning>
If yes, provide detailed analysis and actionable suggestions to edit the prompt: <analysis and suggestions>"""

        return prompt

    def _format_examples(
        self,
        *,
        predictions: List,
        ground_truths: List,
        tasks: List[Task],
        max_examples: int,
    ) -> str:
        """Format prediction/ground-truth pairs for the PE2 examples section.

        Prioritizes failure examples (hard negative sampling) following
        the default PE2 configuration.
        """
        failures = []
        successes = []

        for pred, gt in zip(predictions, ground_truths):
            is_failure = False
            for task in tasks:
                pred_val = pred.task_outputs.get(task.task_name)
                gt_val = gt.ground_truths.get(task.task_name)
                if pred_val is not None and gt_val is not None and pred_val != gt_val:
                    is_failure = True
                    break
            if is_failure:
                failures.append((pred, gt))
            else:
                successes.append((pred, gt))

        selected = failures[:max_examples]
        if len(selected) < max_examples:
            selected.extend(successes[: max_examples - len(selected)])

        lines = []
        for idx, (pred, gt) in enumerate(selected, 1):
            lines.append(f"### Example {idx}")

            input_parts = []
            for col, val in gt.inputs.items():
                text = str(val)
                input_parts.append(f"{col}: {text}")
            lines.append("Input: " + "; ".join(input_parts))

            output_parts = []
            for task in tasks:
                val = pred.task_outputs.get(task.task_name, "N/A")
                output_parts.append(f"{task.task_name}={val}")
            lines.append("Output: " + ", ".join(output_parts))

            label_parts = []
            for task in tasks:
                val = gt.ground_truths.get(task.task_name, "N/A")
                label_parts.append(f"{task.task_name}={val}")
            lines.append("Label: " + ", ".join(label_parts))
            lines.append("")

        return "\n".join(lines)
