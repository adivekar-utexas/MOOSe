"""
Gradient Computer: Transforms feedback into text gradients.

This is Step 3 of the optimization pipeline.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Union

from concurry import TaskWorker
from morphic import Registry, Typed

from .data_structures import (
    NumericFeedback,
    Task,
    TextGradient,
    TextualFeedback,
)
from .llm_workers import LLMWorkerPool
from .prompt_template_utils import PromptTemplate


class GradientComputer(Typed, Registry, ABC):
    """Transforms feedback into text gradients.

    This is a transformer component that generates improvement suggestions from feedback.
    """

    _allow_subclass_override = True

    @abstractmethod
    def compute(
        self,
        feedbacks: Dict[
            Union[str, Tuple[str, ...]], List[Union[NumericFeedback, TextualFeedback]]
        ],
        prompt_template: PromptTemplate,
        tasks: List[Task],
        llm_pool: LLMWorkerPool,
        gradient_batch_size: int,
        **kwargs,
    ) -> Dict[Union[str, Tuple[str, ...]], List[TextGradient]]:
        """Compute text gradients from feedbacks.

        Args:
            feedbacks: Dict of feedbacks from loss computer
            prompt_template: Current prompt template
            tasks: List of tasks
            llm_pool: LLM pool for gradient generation
            gradient_batch_size: Batch size for grouping feedbacks
            **kwargs: Algorithm-specific context

        Returns:
            Dict with:
            - Keys: task_name or combined task tuple
            - Values: List of TextGradient objects
        """
        pass


class StandardGradientComputer(GradientComputer):
    """Standard: Use LLM to generate improvement suggestions."""

    aliases = ["standard", "default"]

    def post_initialize(self) -> None:
        """Initialize with TaskWorker for parallel LLM calls."""
        self._task_worker = TaskWorker.options(mode="thread", max_workers=100).init()

    def compute(
        self,
        feedbacks: Dict[
            Union[str, Tuple[str, ...]], List[Union[NumericFeedback, TextualFeedback]]
        ],
        prompt_template: PromptTemplate,
        tasks: List[Task],
        llm_pool: LLMWorkerPool,
        gradient_batch_size: int,
        **kwargs,
    ) -> Dict[Union[str, Tuple[str, ...]], List[TextGradient]]:
        """Compute gradients using LLM for improvement suggestions.

        Args:
            feedbacks: Feedbacks from loss computer
            prompt_template: Current prompt template
            tasks: List of tasks
            llm_pool: LLM pool
            gradient_batch_size: Gradient batch size
            **kwargs: Unused

        Returns:
            Dict mapping task keys to text gradients
        """
        result = {}

        for task_key, feedback_list in feedbacks.items():
            if len(feedback_list) == 0:
                continue

            # Batch feedbacks for gradient computation
            feedback_batches = self._batch_feedbacks(
                feedbacks=feedback_list, batch_size=gradient_batch_size
            )

            # Submit all batches in parallel
            futures = []
            for fb_batch in feedback_batches:
                future = self._task_worker.submit(
                    self._process_gradient_batch,
                    fb_batch=fb_batch,
                    task_key=task_key,
                    prompt_template=prompt_template,
                    tasks=tasks,
                    llm_pool=llm_pool,
                )
                futures.append(future)

            # Collect results
            gradients = []
            for future in futures:
                try:
                    gradient = future.result(timeout=300)
                    if gradient is not None:
                        gradients.append(gradient)
                except Exception:
                    # Skip this batch on error
                    continue

            result[task_key] = gradients

        return result

    def _process_gradient_batch(
        self,
        *,
        fb_batch: List[Union[NumericFeedback, TextualFeedback]],
        task_key: Union[str, Tuple[str, ...]],
        prompt_template: PromptTemplate,
        tasks: List[Task],
        llm_pool: LLMWorkerPool,
    ) -> Union[TextGradient, None]:
        """Process a single feedback batch and generate gradient.

        Args:
            fb_batch: Batch of feedbacks
            task_key: Task identifier
            prompt_template: Current prompt template
            tasks: List of tasks
            llm_pool: LLM pool

        Returns:
            TextGradient or None if processing fails
        """
        try:
            # Build gradient prompt
            grad_prompt = self._build_gradient_prompt(
                feedbacks=fb_batch,
                task_key=task_key,
                prompt_template=prompt_template,
                tasks=tasks,
            )

            # Call LLM
            responses = llm_pool.call_batch([grad_prompt])
            gradient_text = responses[0] if len(responses) > 0 else ""

            # Create TextGradient
            task_name_str = (
                task_key if isinstance(task_key, str) else "|".join(task_key)
            )
            feedback_ids = []
            for fb in fb_batch:
                if hasattr(fb, "aggregated_from_samples"):
                    feedback_ids.extend(fb.aggregated_from_samples)

            gradient = TextGradient(
                task_name=task_name_str,
                gradient_text=gradient_text,
                based_on_feedbacks=feedback_ids,
                gradient_prompt=grad_prompt,
            )
            return gradient
        except Exception:
            return None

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

    def _build_gradient_prompt(
        self,
        *,
        feedbacks: List[Union[NumericFeedback, TextualFeedback]],
        task_key: Union[str, Tuple[str, ...]],
        prompt_template: PromptTemplate,
        tasks: List[Task],
    ) -> str:
        """Build prompt for gradient computation.

        Args:
            feedbacks: Batch of feedbacks
            task_key: Task identifier (string or tuple)
            prompt_template: Current prompt template
            tasks: List of all tasks

        Returns:
            Prompt string for gradient generation
        """
        task_name = task_key if isinstance(task_key, str) else ", ".join(task_key)

        prompt = f"""You are given feedback on the performance of a task: {task_name}

Current prompt template instructions:
{prompt_template.to_str()}

Feedback on performance:
"""

        for fb in feedbacks:
            if isinstance(fb, NumericFeedback):
                prompt += f"- {fb.metric_name}: {fb.value:.4f} ({fb.optimization_direction})\n"
            elif isinstance(fb, TextualFeedback):
                prompt += f"- {fb.feedback_text}\n"

        prompt += """
Based on this feedback, suggest how to improve the instructions for this task.
Provide 2-3 specific suggestions for improvement:
"""
        return prompt


class OPROGradientComputer(GradientComputer):
    """OPRO: No gradients, just pass through numeric scores as summary."""

    aliases = ["opro"]

    def compute(
        self,
        feedbacks: Dict[
            Union[str, Tuple[str, ...]], List[Union[NumericFeedback, TextualFeedback]]
        ],
        prompt_template: PromptTemplate,
        tasks: List[Task],
        llm_pool: LLMWorkerPool,
        gradient_batch_size: int,
        **kwargs,
    ) -> Dict[Union[str, Tuple[str, ...]], List[TextGradient]]:
        """Convert numeric feedbacks to summary gradients (no LLM calls).

        OPRO doesn't use text gradients in the traditional sense - it uses
        the trajectory of prompt-score pairs. This just creates a summary.

        Args:
            feedbacks: Feedbacks from loss computer
            prompt_template: Current prompt (unused)
            tasks: List of tasks (unused)
            llm_pool: LLM pool (unused)
            gradient_batch_size: Batch size (unused - OPRO aggregates all feedbacks)
            **kwargs: Unused

        Returns:
            Dict mapping task keys to summary gradients
        """
        result = {}

        for task_key, feedback_list in feedbacks.items():
            # Extract numeric scores from all feedbacks
            scores = []
            for fb in feedback_list:
                if isinstance(fb, NumericFeedback):
                    scores.append(fb.value)

            if len(scores) > 0:
                avg_score = sum(scores) / len(scores)
                task_name_str = (
                    task_key if isinstance(task_key, str) else "|".join(task_key)
                )

                gradient = TextGradient(
                    task_name=task_name_str,
                    gradient_text=f"Average score: {avg_score:.4f}",
                    based_on_feedbacks=[],
                    gradient_prompt=None,
                )
                result[task_key] = [gradient]
            else:
                result[task_key] = []

        return result


class GPOGradientComputer(GradientComputer):
    """GPO GradientComputer: Generate textual gradients for candidate prompts using feedbacks."""

    aliases = ["gpo"]

    def post_initialize(self) -> None:
        """Initialize with TaskWorker for parallel LLM calls."""
        self._task_worker = TaskWorker.options(mode="thread", max_workers=100).init()

    def compute(
        self,
        feedbacks: Dict[
            Union[str, Tuple[str, ...]], List[Union[NumericFeedback, TextualFeedback]]
        ],
        prompt_template: PromptTemplate,
        tasks: List[Task],
        llm_pool: LLMWorkerPool,
        gradient_batch_size: int,
        **kwargs,
    ) -> Dict[Union[str, Tuple[str, ...]], List[TextGradient]]:
        """Compute GPO-style gradients from feedbacks.

        Args:
            feedbacks: Feedbacks from loss computer
            prompt_template: Current prompt
            tasks: Task definitions
            llm_pool: LLM pool to generate textual gradients
            gradient_batch_size: Number of feedbacks per gradient computation
            **kwargs: Algorithm-specific context (e.g., trajectory)

        Returns:
            Dict mapping task keys to lists of TextGradient
        """
        result = {}

        for task_key, feedback_list in feedbacks.items():
            if len(feedback_list) == 0:
                result[task_key] = []
                continue

            # Batch feedbacks for gradient computation
            feedback_batches = self._batch_feedbacks(
                feedbacks=feedback_list, batch_size=gradient_batch_size
            )

            # Submit all batches in parallel
            futures = []
            for fb_batch in feedback_batches:
                future = self._task_worker.submit(
                    self._process_task_gradient,
                    fb_list=fb_batch,
                    task_key=task_key,
                    prompt_template=prompt_template,
                    tasks=tasks,
                    llm_pool=llm_pool,
                )
                futures.append(future)

            # Collect results
            gradients = []
            for future in futures:
                try:
                    gradient = future.result(timeout=300)
                    if gradient is not None:
                        gradients.append(gradient)
                except Exception as e:
                    print(f"[WARN] Failed to compute gradient for {task_key}: {e}")
                    continue

            result[task_key] = gradients

        return result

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

    def _process_task_gradient(
        self,
        *,
        fb_list: List[Union[NumericFeedback, TextualFeedback]],
        task_key: Union[str, Tuple[str, ...]],
        prompt_template: PromptTemplate,
        tasks: List[Task],
        llm_pool: LLMWorkerPool,
    ) -> Union[TextGradient, None]:
        """Process gradient computation for a single task.

        Args:
            fb_list: List of feedbacks for this task
            task_key: Task identifier
            prompt_template: Current prompt template
            tasks: List of tasks
            llm_pool: LLM pool

        Returns:
            TextGradient or None if processing fails
        """
        try:
            # Build the gradient-generation prompt using the helper
            grad_prompt = self._build_gradient_prompt(
                feedbacks=fb_list,
                task_key=task_key,
                prompt_template=prompt_template,
                tasks=tasks,
            )

            # Call the LLM to compute a text gradient
            responses = llm_pool.call_batch([grad_prompt])
            gradient_text = responses[0] if responses else ""

            # Aggregate feedback IDs (if any)
            feedback_ids = []
            for fb in fb_list:
                if (
                    hasattr(fb, "aggregated_from_samples")
                    and fb.aggregated_from_samples
                ):
                    feedback_ids.extend(fb.aggregated_from_samples)

            # Create and store the gradient
            task_name_str = (
                task_key if isinstance(task_key, str) else "|".join(task_key)
            )
            gradient = TextGradient(
                task_name=task_name_str,
                gradient_text=gradient_text,
                based_on_feedbacks=feedback_ids,
                gradient_prompt=grad_prompt,
            )
            return gradient
        except Exception:
            return None

    def _build_gradient_prompt(
        self,
        *,
        feedbacks: List[Union[NumericFeedback, TextualFeedback]],
        task_key: Union[str, Tuple[str, ...]],
        prompt_template: PromptTemplate,
        tasks: List[Task],
    ) -> str:
        """
        Build a prompt for the LLM to generate text gradients for a task.

        Args:
            feedbacks: Batch of feedbacks (numeric + textual)
            task_key: Task name (or tuple of names)
            prompt_template: Current prompt template
            tasks: List of all tasks

        Returns:
            A string prompt for gradient generation
        """
        task_name = task_key if isinstance(task_key, str) else ", ".join(task_key)

        # Separate numeric and textual feedback
        numeric_summary = [
            f"- {fb.metric_name}: {fb.value:.4f} ({fb.optimization_direction})"
            for fb in feedbacks
            if isinstance(fb, NumericFeedback)
        ]
        textual_summary = [
            f"- {fb.feedback_text}"
            for fb in feedbacks
            if isinstance(fb, TextualFeedback)
        ]

        prompt = f"""You are optimizing the task: {task_name}

Current prompt instructions:
{prompt_template.to_str()}

Feedback on performance:
Numeric feedback:
{"\n".join(numeric_summary) if numeric_summary else "None"}
Textual feedback:
{"\n".join(textual_summary) if textual_summary else "None"}

Based on this feedback, suggest how to update or improve the instructions for this task.
Focus on clarity, correctness, and alignment with the intended goal.
Return a concise improvement suggestion in plain text.
    """
        return prompt


class TextGradGradientComputer(GradientComputer):
    """
    TextGrad-specific Gradient Computer:
    - Generates textual gradients from textual feedback only
    - Uses LLM to refine and structure feedback into actionable improvement suggestions
    """

    aliases = ["textgrad"]

    def post_initialize(self) -> None:
        """Initialize with TaskWorker for parallel LLM calls."""
        self._task_worker = TaskWorker.options(mode="thread", max_workers=100).init()

    def compute(
        self,
        feedbacks: Dict[
            Union[str, Tuple[str, ...]], List[Union[NumericFeedback, TextualFeedback]]
        ],
        prompt_template: PromptTemplate,
        tasks: List[Task],
        llm_pool: LLMWorkerPool,
        gradient_batch_size: int,
        **kwargs,
    ) -> Dict[Union[str, Tuple[str, ...]], List[TextGradient]]:
        """
        Compute TextGrad-style gradients from textual feedbacks.

        Args:
            feedbacks: Textual feedbacks from loss computer
            prompt_template: Current prompt
            tasks: Task definitions
            llm_pool: LLM pool to generate textual gradients
            gradient_batch_size: Number of feedbacks per gradient computation
            **kwargs: Algorithm-specific context

        Returns:
            Dict mapping task keys to lists of TextGradient
        """
        result = {}

        for task_key, feedback_list in feedbacks.items():
            if len(feedback_list) == 0:
                result[task_key] = []
                continue

            # Batch feedbacks for gradient computation
            feedback_batches = self._batch_feedbacks(feedback_list, gradient_batch_size)

            # Submit all batches in parallel
            futures = []
            for fb_batch in feedback_batches:
                future = self._task_worker.submit(
                    self._process_task_gradient,
                    fb_list=fb_batch,
                    task_key=task_key,
                    prompt_template=prompt_template,
                    tasks=tasks,
                    llm_pool=llm_pool,
                )
                futures.append(future)

            # Collect results
            gradients = []
            for future in futures:
                try:
                    gradient = future.result(timeout=300)
                    if gradient is not None:
                        gradients.append(gradient)
                except Exception as e:
                    print(f"[WARN] Failed to compute gradient for {task_key}: {e}")
                    continue

            result[task_key] = gradients

        return result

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

    def _process_task_gradient(
        self,
        *,
        fb_list: List[Union[NumericFeedback, TextualFeedback]],
        task_key: Union[str, Tuple[str, ...]],
        prompt_template: PromptTemplate,
        tasks: List[Task],
        llm_pool: LLMWorkerPool,
    ) -> Union[TextGradient, None]:
        """Process gradient computation for a single task.

        Args:
            fb_list: List of feedbacks for this task
            task_key: Task identifier
            prompt_template: Current prompt template
            tasks: List of tasks
            llm_pool: LLM pool

        Returns:
            TextGradient or None if processing fails
        """
        try:
            # Build the gradient-generation prompt using the helper
            grad_prompt = self._build_gradient_prompt(
                feedbacks=fb_list,
                task_key=task_key,
                prompt_template=prompt_template,
                tasks=tasks,
            )

            # Call the LLM to compute a text gradient
            responses = llm_pool.call_batch([grad_prompt])
            gradient_text = responses[0] if responses else ""

            # Aggregate feedback IDs (if any)
            feedback_ids = []
            for fb in fb_list:
                if (
                    hasattr(fb, "aggregated_from_samples")
                    and fb.aggregated_from_samples
                ):
                    feedback_ids.extend(fb.aggregated_from_samples)

            # Create and store the gradient
            task_name_str = (
                task_key if isinstance(task_key, str) else "|".join(task_key)
            )
            gradient = TextGradient(
                task_name=task_name_str,
                gradient_text=gradient_text,
                based_on_feedbacks=feedback_ids,
                gradient_prompt=grad_prompt,
            )
            return gradient
        except Exception:
            return None

    def _build_gradient_prompt(
        self,
        *,
        feedbacks: List[Union[NumericFeedback, TextualFeedback]],
        task_key: Union[str, Tuple[str, ...]],
        prompt_template: PromptTemplate,
        tasks: List[Task],
    ) -> str:
        """
        Build a prompt for the LLM to generate text gradients for a task.

        For TextGrad, we only use textual feedback (no numeric metrics).

        Args:
            feedbacks: Batch of feedbacks (should be textual only)
            task_key: Task name (or tuple of names)
            prompt_template: Current prompt template
            tasks: List of all tasks

        Returns:
            A string prompt for gradient generation
        """
        task_name = task_key if isinstance(task_key, str) else ", ".join(task_key)

        # Extract only textual feedback (TextGrad doesn't use numeric)
        textual_summary = [
            f"- {fb.textual_feedback if hasattr(fb, 'textual_feedback') else fb.feedback_text}"
            for fb in feedbacks
            if isinstance(fb, TextualFeedback)
        ]

        prompt = f"""You are optimizing the task: {task_name}

Current prompt instructions:
{prompt_template.to_str()}

Textual feedback on performance:
{chr(10).join(textual_summary) if textual_summary else "No feedback available"}

Based on this textual feedback, suggest how to update or improve the instructions for this task.
Focus on addressing the specific issues mentioned in the feedback.
Provide clear, actionable suggestions for improving clarity, correctness, and effectiveness.
Return a concise improvement suggestion in plain text.
"""
        return prompt
