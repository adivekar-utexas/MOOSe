"""
Gradient Computer: Transforms feedback into text gradients.

This is Step 3 of the optimization pipeline.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Union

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
        batch_size: int,
        **kwargs,
    ) -> Dict[Union[str, Tuple[str, ...]], List[TextGradient]]:
        """Compute text gradients from feedbacks.

        Args:
            feedbacks: Dict of feedbacks from loss computer
            prompt_template: Current prompt template
            tasks: List of tasks
            llm_pool: LLM pool for gradient generation
            batch_size: Batch size for grouping feedbacks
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

    def compute(
        self,
        feedbacks: Dict[
            Union[str, Tuple[str, ...]], List[Union[NumericFeedback, TextualFeedback]]
        ],
        prompt_template: PromptTemplate,
        tasks: List[Task],
        llm_pool: LLMWorkerPool,
        batch_size: int,
        **kwargs,
    ) -> Dict[Union[str, Tuple[str, ...]], List[TextGradient]]:
        """Compute gradients using LLM for improvement suggestions.

        Args:
            feedbacks: Feedbacks from loss computer
            prompt_template: Current prompt template
            tasks: List of tasks
            llm_pool: LLM pool
            batch_size: Gradient batch size
            **kwargs: Unused

        Returns:
            Dict mapping task keys to text gradients
        """
        result = {}

        for task_key, feedback_list in feedbacks.items():
            if len(feedback_list) == 0:
                continue

            # Batch feedbacks for gradient computation
            feedback_batches = self._batch_feedbacks(feedback_list, batch_size)

            gradients = []
            for fb_batch in feedback_batches:
                # Build gradient prompt
                grad_prompt = self._build_gradient_prompt(
                    fb_batch, task_key, prompt_template, tasks
                )

                # Call LLM
                try:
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
                    )
                    gradients.append(gradient)
                except Exception:
                    # Skip this batch on error
                    continue

            result[task_key] = gradients

        return result

    def _batch_feedbacks(
        self, feedbacks: List[Union[NumericFeedback, TextualFeedback]], batch_size: int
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
        batch_size: int,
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
            batch_size: Batch size (unused)
            **kwargs: Unused

        Returns:
            Dict mapping task keys to summary gradients
        """
        result = {}

        for task_key, feedback_list in feedbacks.items():
            # Extract numeric scores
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
                )
                result[task_key] = [gradient]
            else:
                result[task_key] = []

        return result


class GPOGradientComputer(GradientComputer):
    """GPO GradientComputer: Generate textual gradients for candidate prompts using feedbacks."""

    aliases = ["gpo"]

    def compute(
        self,
        feedbacks: Dict[
            Union[str, Tuple[str, ...]], List[Union[NumericFeedback, TextualFeedback]]
        ],
        prompt_template: PromptTemplate,
        tasks: List[Task],
        llm_pool: LLMWorkerPool,
        batch_size: int,
        **kwargs,
    ) -> Dict[Union[str, Tuple[str, ...]], List[TextGradient]]:
        """Compute GPO-style gradients from feedbacks.

        Args:
            feedbacks: Feedbacks from loss computer
            prompt_template: Current prompt
            tasks: Task definitions
            llm_pool: LLM pool to generate textual gradients
            batch_size: Number of feedbacks per LLM call
            **kwargs: Algorithm-specific context (e.g., trajectory)

        Returns:
            Dict mapping task keys to lists of TextGradient
        """
        result = {}

        for task_key, fb_list in feedbacks.items():
            if not fb_list:
                result[task_key] = []
                continue

            numeric_summary = []
            textual_summary = []

            # Separate numeric vs textual feedback
            for fb in fb_list:
                if isinstance(fb, NumericFeedback):
                    numeric_summary.append(
                        f"{fb.metric_name}: {fb.value:.4f} ({fb.optimization_direction})"
                    )
                elif isinstance(fb, TextualFeedback):
                    textual_summary.append(fb.feedback_text)

            # Combine into one gradient prompt text
            combined_text = ""
            if numeric_summary:
                combined_text += "Numeric feedback:\n" + "\n".join(numeric_summary) + "\n"
            if textual_summary:
                combined_text += "Textual feedback:\n" + "\n".join(textual_summary)

            # Flatten feedback IDs for Pydantic validation
            feedback_ids = []
            for fb in fb_list:
                if hasattr(fb, "aggregated_from_samples") and fb.aggregated_from_samples:
                    feedback_ids.extend(fb.aggregated_from_samples)

            task_name_str = task_key if isinstance(task_key, str) else "|".join(task_key)

            gradient = TextGradient(
                task_name=task_name_str,
                gradient_text=combined_text,
                based_on_feedbacks=feedback_ids
            )

            result[task_key] = [gradient]

        return result
