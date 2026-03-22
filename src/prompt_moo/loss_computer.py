"""
Loss Computer: Transforms predictions into feedback (numeric and/or textual).

This is Step 2 of the optimization pipeline.
"""

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Dict, List, Optional, Tuple, Union

from morphic import Registry, Typed
from morphic.typed import format_exception_msg

from .config import promptmoo_config
from .data_structures import (
    DatasetSample,
    NumericFeedback,
    PredictionResult,
    Task,
    TextualFeedback,
)
from .llm_utils import apply_prompt_suffix
from .metrics import Metric
from .prompt_template_utils import PromptTemplate
from .types import COMBINE_ALL_TASKS, SEPARATE_TASKS

# Export validator for use when creating LLM pools
__all__ = [
    "LossComputer",
    "TaskLevelLossComputer",
    "OPROLossComputer",
    "GPOLossComputer",
    "TextGradLossComputer",
    "validate_loss_feedback_response",
]


def validate_loss_feedback_response(result: str, **context) -> bool:
    """Validator for loss computer textual feedback - ensures non-empty text.

    Args:
        result: Raw LLM response text
        **context: Additional context (unused)

    Returns:
        True if response contains non-empty text, False otherwise
    """
    # Textual feedback should be non-empty text
    return isinstance(result, str) and len(result.strip()) > 0


class LossComputer(Typed, Registry, ABC):
    """Transforms predictions into feedback (numeric and/or textual).

    This is a transformer component that computes losses/feedback for predictions.
    """

    _allow_subclass_override: ClassVar[bool] = True

    @abstractmethod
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
        """Compute feedback for predictions.

        Args:
            predictions: List of prediction results from task predictor
            ground_truths: List of dataset samples with ground truth values
            tasks: List of tasks to compute losses for
            prompt_template: Current prompt template (used for the actual optimized
                instruction text in textual feedback prompts)
            llm_pool: Optional LLM pool for computing textual feedback
            loss_batch_size: Batch size for grouping predictions/samples
            verbosity: 0=silent, 1=default, 2=detailed, 3=debug (with LLM I/O)
            loss_functions: Dict mapping task_name to loss function config
            input_col_labels: Dict mapping column names to display labels
            loss_task_strategy: Multi-task loss strategy (e.g., "separate_tasks",
                "combine_all_tasks")
            **kwargs: Algorithm-specific context

        Returns:
            Dict with:
            - Keys: task_name (str) or combined tasks (tuple of sorted task names)
            - Values: List of feedback objects (numeric or textual)
        """
        pass


class TaskLevelLossComputer(LossComputer):
    """Compute losses independently per task."""

    aliases = ["task-level", "independent"]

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
        """Compute losses independently for each task.

        Args:
            predictions: Prediction results
            ground_truths: Ground truth samples
            tasks: Tasks to compute losses for
            prompt_template: Current prompt template (carries the optimized instruction)
            llm_pool: Optional LLM for textual feedback
            loss_batch_size: Loss batch size
            verbosity: 0=silent, 1=default, 2=detailed, 3=debug (with LLM I/O)
            loss_functions: Dict mapping task_name to loss function config
            input_col_labels: Dict mapping column names to display labels (unused)
            loss_task_strategy: Multi-task loss strategy (unused)
            **kwargs: Additional algorithm-specific context

        Returns:
            Dict mapping task_name to list of feedback objects
        """
        if loss_functions is None:
            raise ValueError(
                f"{self.__class__.__name__}.compute() requires 'loss_functions'"
            )
        result = {}

        for task in tasks:
            if task.task_name not in loss_functions:
                continue

            loss_fn_config = loss_functions[task.task_name]

            # Batch predictions for this task
            task_batches = self._batch_predictions(
                predictions=predictions,
                ground_truths=ground_truths,
                task=task,
                batch_size=loss_batch_size,
            )

            feedbacks = []

            # First compute all numeric losses
            for pred_batch, gt_batch in task_batches:
                numeric = self._compute_numeric_loss(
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
                    feedback_prompt = self._build_feedback_prompt(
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

    def _batch_predictions(
        self,
        *,
        predictions: List[PredictionResult],
        ground_truths: List[DatasetSample],
        task: Task,
        batch_size: int,
    ) -> List[Tuple[List[PredictionResult], List[DatasetSample]]]:
        """Batch predictions for a specific task.

        Returns:
            List of (prediction_batch, ground_truth_batch) tuples
        """
        batches = []
        for i in range(0, len(predictions), batch_size):
            pred_batch = predictions[i : i + batch_size]
            gt_batch = ground_truths[i : i + batch_size]
            batches.append((pred_batch, gt_batch))
        return batches

    def _compute_numeric_loss(
        self,
        *,
        predictions: List[PredictionResult],
        ground_truths: List[DatasetSample],
        task: Task,
        loss_fn_config: dict,
    ) -> Optional[NumericFeedback]:
        """Compute numeric loss for a batch using the Metric registry.

        Resolves the metric name from ``loss_fn_config["metric"]`` to a
        ``Metric`` subclass via ``Metric.get_subclass()``, extracts
        y_true/y_pred arrays, computes the value, and wraps the result in
        a ``NumericFeedback`` containing the ``Metric`` instance.

        Metric-specific kwargs (e.g. ``num_classes`` for LCE) are extracted
        from ``loss_fn_config`` and forwarded to both ``compute()`` and
        the ``Metric`` constructor.

        Args:
            predictions: Batch of predictions.
            ground_truths: Batch of ground truths.
            task: Task to compute loss for.
            loss_fn_config: Must contain ``"metric"`` key (e.g. ``"accuracy"``).
                May contain additional metric-specific keys (e.g. ``"num_classes"``
                for LCE).

        Returns:
            NumericFeedback object, or None if no valid pairs found.
        """
        metric_name = loss_fn_config.get("metric", "accuracy")

        try:
            metric_cls = Metric.get_subclass(metric_name)
        except (KeyError, ValueError) as e:
            raise ValueError(
                f"{self.__class__.__name__}: unknown metric {metric_name!r}. "
                f"Register it as a Metric subclass in metrics.py."
            ) from e

        metric_kwargs = {
            k: v
            for k, v in loss_fn_config.items()
            if k not in ("metric", "use_textual")
        }

        y_true, y_pred = self._extract_task_arrays(
            predictions=predictions,
            ground_truths=ground_truths,
            task_name=task.task_name,
        )
        if len(y_true) == 0:
            return None

        try:
            value = metric_cls.compute(y_true=y_true, y_pred=y_pred, **metric_kwargs)
            constructor_kwargs = {
                k: v for k, v in metric_kwargs.items() if k in metric_cls.model_fields
            }
            metric_instance = metric_cls(value=value, **constructor_kwargs)
            sample_ids = [p.sample_id for p in predictions]
            return NumericFeedback(
                task_name=task.task_name,
                metric=metric_instance,
                aggregated_from_samples=sample_ids,
            )
        except (KeyError, ValueError, ZeroDivisionError) as e:
            raise RuntimeError(
                f"{self.__class__.__name__}: numeric loss computation "
                f"failed for task {task.task_name} ({metric_name}):\n{format_exception_msg(e)}"
            ) from e

    @staticmethod
    def _extract_task_arrays(
        *,
        predictions: List[PredictionResult],
        ground_truths: List[DatasetSample],
        task_name: str,
    ) -> Tuple[List[Any], List[Any]]:
        """Extract aligned (y_true, y_pred) lists for a single task.

        Skips samples where either the prediction or the ground truth is
        missing for the given task.

        Args:
            predictions: Batch of prediction results.
            ground_truths: Batch of ground truth samples.
            task_name: Task to extract values for.

        Returns:
            Tuple of (y_true, y_pred) lists with matching lengths.
        """
        y_true = []
        y_pred = []
        for pred, gt in zip(predictions, ground_truths):
            if task_name in pred.task_outputs and task_name in gt.ground_truths:
                y_true.append(gt.ground_truths[task_name])
                y_pred.append(pred.task_outputs[task_name])
        return y_true, y_pred

    def _build_feedback_prompt(
        self,
        *,
        predictions: List[PredictionResult],
        ground_truths: List[DatasetSample],
        task: Task,
        prompt_template: PromptTemplate,
        loss_fn_config: dict,
    ) -> str:
        """Build prompt for textual feedback generation.

        Uses the current optimized instruction from ``prompt_template`` rather
        than the frozen ``task.task_instruction`` so the loss LLM evaluates
        predictions against the instruction the task LLM actually received.
        """
        current_instruction = self._get_current_instruction(
            task=task, prompt_template=prompt_template
        )
        prompt = f"""You are given evaluation results for the task: {task.task_name}

Task Description: {task.task_description}
Task Instruction: {current_instruction}

Analyze the following predictions and ground truths, and provide feedback on what's wrong:

"""
        for pred, gt in zip(predictions, ground_truths):
            if (
                task.task_name in pred.task_outputs
                and task.task_name in gt.ground_truths
            ):
                prompt += f"Predicted: {pred.task_outputs[task.task_name]}, Ground Truth: {gt.ground_truths[task.task_name]}\n"

        prompt += "\nProvide 2-3 sentences of feedback on what's wrong with these predictions:"
        return prompt

    @staticmethod
    def _get_current_instruction(
        *,
        task: Task,
        prompt_template: PromptTemplate,
    ) -> str:
        """Return the current optimized instruction for *task*.

        Reads from the prompt template's ``instruction`` dict when available
        (multi-objective templates), falling back to ``task.task_instruction``
        for uni-objective templates or when the task key is missing.
        """
        instruction_dict = getattr(prompt_template, "instruction", None)
        if isinstance(instruction_dict, dict):
            return instruction_dict.get(task.task_name, task.task_instruction)
        if isinstance(instruction_dict, str):
            return instruction_dict
        return task.task_instruction


class OPROLossComputer(LossComputer):
    """OPRO-specific: only numeric losses, no textual feedback."""

    aliases = ["opro"]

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
        """Compute only numeric losses for OPRO.

        Args:
            predictions: Prediction results
            ground_truths: Ground truth samples
            tasks: Tasks to compute losses for
            prompt_template: Current prompt template (unused by OPRO — numeric only)
            llm_pool: Unused (OPRO doesn't use textual feedback)
            loss_batch_size: Batch size for processing predictions
            verbosity: 0=silent, 1=default, 2=detailed, 3=debug (with LLM I/O)
            loss_functions: Dict mapping task_name to loss function config
            input_col_labels: Dict mapping column names to display labels (unused)
            loss_task_strategy: Multi-task loss strategy (unused)
            **kwargs: Additional algorithm-specific context

        Returns:
            Dict mapping task_name to list of NumericFeedback objects
        """
        # OPRO doesn't use textual feedback
        if llm_pool is not None:
            pass  # Ignore, don't assert to allow flexibility

        if loss_functions is None:
            raise ValueError(
                f"{self.__class__.__name__}.compute() requires 'loss_functions'"
            )
        result = {}

        # Use TaskLevelLossComputer's methods
        task_computer = TaskLevelLossComputer()

        for task in tasks:
            if task.task_name not in loss_functions:
                continue

            loss_fn_config = loss_functions[task.task_name]

            # Batch predictions for this task
            task_batches = task_computer._batch_predictions(
                predictions=predictions,
                ground_truths=ground_truths,
                task=task,
                batch_size=loss_batch_size,
            )

            feedbacks = []
            for pred_batch, gt_batch in task_batches:
                # Compute numeric loss for each batch
                numeric = task_computer._compute_numeric_loss(
                    predictions=pred_batch,
                    ground_truths=gt_batch,
                    task=task,
                    loss_fn_config=loss_fn_config,
                )
                if numeric is not None:
                    feedbacks.append(numeric)

            result[task] = feedbacks

        return result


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
        Compute feedback for GPO
        - Numeric for Task (always)
        - Textual feedback if llm_pool is provided and enabled for that task
        """

        if loss_functions is None:
            raise ValueError(
                f"{self.__class__.__name__}.compute() requires 'loss_functions'"
            )
        if verbosity >= 2:
            print(loss_functions)
        result: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]] = {}

        task_computer = TaskLevelLossComputer()

        for task in tasks:
            if task.task_name not in loss_functions:
                continue

            loss_fn_config = loss_functions[task.task_name]

            # Batch predictions for this task
            task_batches = task_computer._batch_predictions(
                predictions=predictions,
                ground_truths=ground_truths,
                task=task,
                batch_size=loss_batch_size,
            )

            feedbacks = []

            # First compute all numeric losses
            for pred_batch, gt_batch in task_batches:
                numeric = task_computer._compute_numeric_loss(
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
                    feedback_prompt = task_computer._build_feedback_prompt(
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


class PE2LossComputer(LossComputer):
    """PE2-specific Loss Computer: numeric losses only, no textual feedback.

    PE2 does not use a separate loss LLM.  Instead, the proposal model
    sees raw predictions and ground truths directly in the gradient step.
    This loss computer computes numeric metrics (accuracy) purely for
    trajectory tracking and observability; the actual "feedback" consumed
    by PE2's gradient step is the raw prediction data, not these numbers.
    """

    aliases = ["pe2"]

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
        if loss_functions is None:
            raise ValueError(
                f"{self.__class__.__name__}.compute() requires 'loss_functions'"
            )
        result = {}
        task_computer = TaskLevelLossComputer()

        for task in tasks:
            if task.task_name not in loss_functions:
                continue
            loss_fn_config = loss_functions[task.task_name]
            task_batches = task_computer._batch_predictions(
                predictions=predictions,
                ground_truths=ground_truths,
                task=task,
                batch_size=loss_batch_size,
            )
            feedbacks = []
            for pred_batch, gt_batch in task_batches:
                numeric = task_computer._compute_numeric_loss(
                    predictions=pred_batch,
                    ground_truths=gt_batch,
                    task=task,
                    loss_fn_config=loss_fn_config,
                )
                if numeric is not None:
                    feedbacks.append(numeric)
            result[task] = feedbacks
        return result


class TextGradLossComputer(LossComputer):
    """TextGrad-specific Loss Computer (Yuksekgonul et al., 2024).

    Produces per-instance textual feedback (the ``OBJECTIVE_FUNCTION`` in the
    paper).  Each loss prompt includes the input data, the task LLM's
    prediction, and the ground truth so the loss LLM can produce contextualized
    criticism rather than a bare "predicted X, expected Y" comparison.

    Must be used with ``loss_batch_size=1`` (enforced by the TextGrad
    algorithm class) so that each instance gets its own loss evaluation,
    matching the paper's ``tg.sum`` over per-instance losses.

    Multi-task strategy (``loss_task_strategy`` in algorithm context):
        ``"separate_tasks"`` (default): K independent loss calls per instance,
            one per task.  Each evaluator sees only that task's prediction and
            ground truth.  Returns ``Dict[Task, List[TextualFeedback]]``.
        ``"combine_all_tasks"``: 1 loss call per instance covering all K tasks.
            The evaluator sees all tasks' predictions and ground truths.
            Returns the combined feedback under a synthetic ``_all_tasks`` key
            AND copies it to each individual task key so downstream components
            that iterate per-task still work.
    """

    aliases = ["textgrad"]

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
        if llm_pool is None:
            raise ValueError(
                "TextGrad requires an LLM pool for textual feedback generation"
            )

        if loss_functions is None:
            raise ValueError(
                f"{self.__class__.__name__}.compute() requires 'loss_functions'"
            )

        resolved_input_col_labels: Dict[str, str] = (
            input_col_labels if input_col_labels is not None else {}
        )
        strategy: str = (
            loss_task_strategy if loss_task_strategy is not None else SEPARATE_TASKS
        )
        if strategy not in (SEPARATE_TASKS, COMBINE_ALL_TASKS):
            raise ValueError(
                f"TextGradLossComputer: unknown loss_task_strategy={strategy!r}. "
                f"Must be {SEPARATE_TASKS!r} or {COMBINE_ALL_TASKS!r}."
            )

        if strategy == COMBINE_ALL_TASKS:
            return self._compute_combined(
                predictions=predictions,
                ground_truths=ground_truths,
                tasks=tasks,
                prompt_template=prompt_template,
                llm_pool=llm_pool,
                loss_batch_size=loss_batch_size,
                loss_functions=loss_functions,
                input_col_labels=resolved_input_col_labels,
                verbosity=verbosity,
            )
        return self._compute_separate(
            predictions=predictions,
            ground_truths=ground_truths,
            tasks=tasks,
            prompt_template=prompt_template,
            llm_pool=llm_pool,
            loss_batch_size=loss_batch_size,
            loss_functions=loss_functions,
            input_col_labels=resolved_input_col_labels,
            verbosity=verbosity,
        )

    def _compute_separate(
        self,
        *,
        predictions: List[PredictionResult],
        ground_truths: List[DatasetSample],
        tasks: List[Task],
        prompt_template: PromptTemplate,
        llm_pool: Any,
        loss_batch_size: int,
        loss_functions: Dict[str, Any],
        input_col_labels: Dict[str, str],
        verbosity: int,
    ) -> Dict[Task, List[Union[NumericFeedback, TextualFeedback]]]:
        """Separate-tasks mode: K independent loss calls per instance."""
        result: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]] = {}
        task_computer = TaskLevelLossComputer()

        for task in tasks:
            task_name = task.task_name
            if task_name not in loss_functions:
                if verbosity >= 2:
                    print(f"Task {task_name} not found in loss_functions")
                continue

            task_batches = task_computer._batch_predictions(
                predictions=predictions,
                ground_truths=ground_truths,
                task=task,
                batch_size=loss_batch_size,
            )

            prompts = []
            for pred_batch, gt_batch in task_batches:
                feedback_prompt = self._build_textgrad_feedback_prompt(
                    predictions=pred_batch,
                    ground_truths=gt_batch,
                    task=task,
                    prompt_template=prompt_template,
                    input_col_labels=input_col_labels,
                )
                prompts.append(feedback_prompt)

            feedbacks: List[Union[NumericFeedback, TextualFeedback]] = []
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
                        f"TextGradLossComputer: textual feedback LLM call "
                        f"failed for task {task.task_name}:\n{format_exception_msg(e)}"
                    ) from e

            result[task] = feedbacks

        return result

    def _compute_combined(
        self,
        *,
        predictions: List[PredictionResult],
        ground_truths: List[DatasetSample],
        tasks: List[Task],
        prompt_template: PromptTemplate,
        llm_pool: Any,
        loss_batch_size: int,
        loss_functions: Dict[str, Any],
        input_col_labels: Dict[str, str],
        verbosity: int,
    ) -> Dict[Task, List[Union[NumericFeedback, TextualFeedback]]]:
        """Combine-all-tasks mode: 1 loss call per instance covering all tasks."""
        task_computer = TaskLevelLossComputer()
        active_tasks = [t for t in tasks if t.task_name in loss_functions]
        if len(active_tasks) == 0:
            return {}

        task_batches = task_computer._batch_predictions(
            predictions=predictions,
            ground_truths=ground_truths,
            task=active_tasks[0],
            batch_size=loss_batch_size,
        )

        prompts = []
        for pred_batch, gt_batch in task_batches:
            feedback_prompt = self._build_textgrad_combined_feedback_prompt(
                predictions=pred_batch,
                ground_truths=gt_batch,
                tasks=active_tasks,
                prompt_template=prompt_template,
                input_col_labels=input_col_labels,
            )
            prompts.append(feedback_prompt)

        combined_feedbacks: List[TextualFeedback] = []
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
                        task_name="_combined",
                        feedback_text=response,
                        aggregated_from_samples=sample_ids,
                        feedback_prompt=prompt,
                    )
                    combined_feedbacks.append(textual)
            except (RuntimeError, TimeoutError, ValueError) as e:
                raise RuntimeError(
                    f"TextGradLossComputer: combined textual feedback LLM call "
                    f"failed:\n{format_exception_msg(e)}"
                ) from e

        result: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]] = {}
        for task in active_tasks:
            result[task] = [
                TextualFeedback(
                    task_name=task.task_name,
                    feedback_text=fb.feedback_text,
                    aggregated_from_samples=fb.aggregated_from_samples,
                    feedback_prompt=fb.feedback_prompt,
                )
                for fb in combined_feedbacks
            ]

        return result

    @staticmethod
    def _build_textgrad_feedback_prompt(
        *,
        predictions: List[PredictionResult],
        ground_truths: List[DatasetSample],
        task: Task,
        prompt_template: PromptTemplate,
        input_col_labels: Dict[str, str],
    ) -> str:
        """Build a per-instance, per-task loss prompt (separate_tasks mode).

        The paper's evaluator sees the question, the prediction, and the ground
        truth -- but NOT the prompt template or instruction text.  This is a
        deliberate design: the loss should judge output quality, not instruction
        wording.  Showing the instruction to the evaluator would leak the
        optimization variable into the loss signal.

        We include the task name and description so the loss LLM knows which
        dimension of quality it is judging (necessary for multi-task), but we
        omit the mutable instruction text.
        """
        prompt = (
            f"You are evaluating a language model's output for the task: {task.task_name}\n\n"
            f"Task Description: {task.task_description}\n\n"
        )

        for pred, gt in zip(predictions, ground_truths):
            prompt += "--- Instance ---\n"

            for col, val in gt.inputs.items():
                label = input_col_labels.get(col, col)
                text = str(val)
                prompt += f"{label}: {text}\n"

            pred_val = pred.task_outputs.get(task.task_name, "N/A")
            gt_val = gt.ground_truths.get(task.task_name, "N/A")
            prompt += f"\nModel Prediction ({task.task_name}): {pred_val}\n"
            prompt += f"Ground Truth ({task.task_name}): {gt_val}\n"
            prompt += "---\n\n"

        prompt += (
            "Evaluate the model's prediction against the ground truth. "
            "If the prediction is wrong, analyze the likely cause of the error "
            "given the input data. "
            "If the prediction is correct, note what the model did well and any "
            "remaining weaknesses in how it handles this type of input. "
            "Provide 2-3 sentences of specific, actionable feedback:"
        )
        return prompt

    @staticmethod
    def _build_textgrad_combined_feedback_prompt(
        *,
        predictions: List[PredictionResult],
        ground_truths: List[DatasetSample],
        tasks: List[Task],
        prompt_template: PromptTemplate,
        input_col_labels: Dict[str, str],
    ) -> str:
        """Build a per-instance, all-tasks loss prompt (combine_all_tasks mode).

        Like the single-task variant, the evaluator sees the question,
        predictions, and ground truths for ALL tasks at once, but still does
        NOT see the prompt template or mutable instructions.
        """
        task_list = ", ".join(t.task_name for t in tasks)
        prompt = f"You are evaluating a language model's output across {len(tasks)} tasks: {task_list}\n\n"

        for task in tasks:
            prompt += f"- {task.task_name}: {task.task_description}\n"
        prompt += "\n"

        for pred, gt in zip(predictions, ground_truths):
            prompt += "--- Instance ---\n"

            for col, val in gt.inputs.items():
                label = input_col_labels.get(col, col)
                text = str(val)
                prompt += f"{label}: {text}\n"

            prompt += "\nModel Predictions:\n"
            for task in tasks:
                pred_val = pred.task_outputs.get(task.task_name, "N/A")
                prompt += f"  {task.task_name}: {pred_val}\n"

            prompt += "\nGround Truths:\n"
            for task in tasks:
                gt_val = gt.ground_truths.get(task.task_name, "N/A")
                prompt += f"  {task.task_name}: {gt_val}\n"

            prompt += "---\n\n"

        prompt += (
            "For each task, evaluate the model's prediction against the ground truth. "
            "If a prediction is wrong, analyze the likely cause of the error "
            "given the input data. "
            "If a prediction is correct, note what the model did well. "
            "Provide specific, actionable feedback covering all tasks:"
        )
        return prompt
