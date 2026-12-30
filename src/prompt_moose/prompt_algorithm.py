"""
Main Algorithm Implementation: Core prompt optimization loop.

This module implements the base algorithm class and specific algorithm implementations like OPRO.
"""

import hashlib
import json
import os
import time
import warnings
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, ClassVar, Dict, List, Optional, Set, Tuple, Union

import pandas as pd
from concurry import ProgressBar
from morphic import Registry, Typed, validate
from morphic.typed import format_exception_msg
from pydantic import Field, PrivateAttr

from .config import moose_config
from .data_input import Dataset
from .data_structures import (
    Batch,
    DatasetSample,
    NumericFeedback,
    PredictionResult,
    Task,
    TextGradient,
    TextualFeedback,
)
from .gradient_computer import GradientComputer
from .loss_computer import LossComputer
from .observability import ObservabilityManager, suppress_litellm_logging_noise
from .prompt_optimizer import PromptOptimizer
from .prompt_template import PromptTemplate
from .prompt_trajectory import PromptTrajectory, TrajectoryElement
from .resume import ResumePoint, check_output_dir, find_resume_point
from .task_predictor import (
    TaskPredictor,
    check_task_predictor_matches_model,
    resolve_task_predictor_name,
)


# @validate omitted: Morphic lifecycle helper that edits the raw pre-validation
# data dict in place (validation would copy it, losing the edit).
def _task_ground_truths(*, row: pd.Series, dataset: Dataset) -> Dict[str, Any]:
    """Ground truths keyed by task name, which is how every consumer looks them up.

    ``dataset.gt_cols`` holds column names, and a task's column may differ from its
    task name. Keying by column silently dropped such tasks from loss, gradient and
    exemplar prompts, so map each task's column onto its task name. Columns with no
    matching task keep their column name.
    """
    by_column: Dict[str, Any] = {col: row[col] for col in dataset.gt_cols if col in row}
    tasks: List[Task] = list(getattr(dataset, "tasks", []) or [])
    if len(tasks) == 0:
        return by_column
    mapped: Dict[str, Any] = {
        task.task_name: by_column[task.gt_col]
        for task in tasks
        if task.gt_col in by_column
    }
    mapped_columns: Set[str] = {task.gt_col for task in tasks}
    for column, value in by_column.items():
        if column not in mapped_columns:
            mapped[column] = value
    return mapped


def _derive_task_predictor(data: Dict[str, Any]) -> None:
    """Set or check ``data["task_predictor"]`` against ``data["task_llm"]`` before validation.

    Shared by ``PromptAlgorithm`` and ``GEPAMutator`` (which is ``Typed`` but
    not a ``PromptAlgorithm``). An omitted predictor is derived from the task
    model; an explicit one must match it.
    """
    if "task_llm" not in data:
        raise ValueError(f"task_llm is required to select the task predictor; received keys {list(data.keys())}.")
    task_llm: Any = data["task_llm"]
    if "task_predictor" not in data or data["task_predictor"] is None:
        data["task_predictor"] = {"name": resolve_task_predictor_name(task_llm=task_llm)}
        return
    task_predictor: Dict[str, Any] = data["task_predictor"]
    if "name" not in task_predictor:
        raise ValueError(f"task_predictor must have a 'name'; received {task_predictor!r}.")
    check_task_predictor_matches_model(task_predictor_name=task_predictor["name"], task_llm=task_llm)


class PromptAlgorithm(Typed, Registry, ABC):
    """Base class for prompt optimization algorithms.

    This implements the core 4-step optimization loop:
    1. Predict: Generate predictions using task LLM
    2. Compute Losses: Calculate feedback from predictions
    3. Compute Gradients: Generate improvement suggestions
    4. Optimize: Update prompt based on gradients

    Step numbering convention:
        Step 0: Initial prompt registration (no held-out evaluation).
        Steps 1..steps: Optimization steps.  Each step runs predict, loss,
        gradient and optimize, with internal candidate scoring as needed.
    """

    _allow_subclass_override = True

    # Core components (configured via dicts or Registry keys).
    # ``task_predictor`` has no default: ``pre_initialize`` derives it from the
    # task model when omitted (decision model -> "decision", else "standard").
    task_predictor: Dict[str, Any]
    loss_computer: Dict[str, Any]
    gradient_computer: Dict[str, Any]
    prompt_optimizer: Dict[str, Any]

    # LLM workers (typed as Any because Pydantic's is_instance_of validation
    # rejects the LLMPool Protocol at construction time; duck-typing is
    # enforced at call sites via the LLMPool Protocol in types.py).
    task_llm: Any
    gradient_llm: Optional[Any] = None
    optimizer_llm: Any
    loss_llm: Optional[Any] = None

    # Per-role LLM temperatures.  These are algorithm hyperparameters: changing
    # them produces different experimental results (low temperature = deterministic
    # task predictions; high temperature = creative optimizer suggestions).
    # ``None`` means "defer to moose_config.defaults.*_temperature" at LLM
    # creation time.  Subclasses override with paper-sourced values.
    task_llm_temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    optimizer_llm_temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    gradient_llm_temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    loss_llm_temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)

    # Training hyperparameters
    steps: int
    batch_size: int
    loss_batch_size: Optional[int] = None
    gradient_batch_size: Optional[int] = None
    name: str
    verbosity: int = (
        1  # 0=silent, 1=default (progress bar), 2=detailed, 3=debug (with LLM I/O)
    )
    substep_delay: Optional[float] = None

    # Tasks
    tasks: List[Task]

    # Task demonstrations: (input, ground_truth) examples sampled from the
    # training set and shown to the optimizer LLM so it understands how the
    # prompt is applied.  GPO sets this to 3 following the paper.
    num_task_demonstrations: int = 0

    # Number of candidate prompts to generate per step.  When > 1, each
    # candidate is evaluated on the current batch and the one with the
    # highest direction-aware score is selected as the new prompt.  All
    # candidates (not just the winner) are passed to _update_state so
    # trajectory-based algorithms can add them all to the trajectory.
    # OPRO paper default: 8.  Other algorithms default to 1.
    num_candidates: int = 1

    # Rows of the fixed validation set (first ``val_size`` rows of the seeded
    # ``dataset.val()`` split).  Training batches change every step; prompts
    # are compared on this set, which never enters the training loop.
    val_size: int = Field(default=100, gt=0)

    # --- Mutable per-run state (set at the start of train()) ---
    _input_col_labels: Optional[Dict[str, str]] = PrivateAttr(default=None)
    _task_demonstrations: Optional[List[DatasetSample]] = PrivateAttr(default=None)
    _task_output_specs: Optional[Dict[str, Any]] = PrivateAttr(
        default=None
    )  # Dict[str, TaskOutputSpec]
    _task_output_mappings: Dict[str, Dict[str, int]] = PrivateAttr(default_factory=dict)
    _retrieved_trajectory: Optional[List[Dict[str, Any]]] = PrivateAttr(default=None)
    _validation_batch: Optional[Batch] = PrivateAttr(default=None)
    _validation_cache: Dict[str, Dict[Task, List[NumericFeedback]]] = PrivateAttr(default_factory=dict)
    _output_dir: Optional[str] = PrivateAttr(default=None)
    _observer: Optional[ObservabilityManager] = PrivateAttr(default=None)

    #: Whether ``train(resume=True)`` can restart this algorithm mid-run.
    supports_resume: ClassVar[bool] = False

    #: Score a task with no usable predictions in a batch as its metric's
    #: worst value instead of dropping it (OPRO, GPO, TextGrad, EmoPrompt).
    #: Rows with missing predictions are still dropped from the denominator.
    score_empty_task_as_worst: ClassVar[bool] = False

    #: Record ``algorithm_context`` right before Step 4 (after
    #: ``_before_optimize``) instead of after Step 1, so a trajectory pushed in
    #: ``_before_optimize`` is included (OPRO, GPO).
    record_context_before_optimize: ClassVar[bool] = False

    #: Score every candidate (and the trajectory's current prompt) on the fixed
    #: validation set instead of the step's training batch (OPRO, GPO).  The
    #: optimizer, candidate selection and the final pick all use these scores.
    score_on_validation: ClassVar[bool] = False

    @classmethod
    def pre_initialize(cls, data: dict) -> None:
        """Derive ``task_predictor`` from the task model, or check an explicit one.

        Morphic runs this base hook before every subclass ``pre_initialize``.
        """
        _derive_task_predictor(data)

    @validate
    def train(
        self,
        dataset: Dataset,
        initial_prompt: PromptTemplate,
        output_dir: Optional[str] = None,
        start_step: int = 1,
        resume: bool = False,
    ) -> Dict[str, Any]:
        """Main training loop. Subclasses customize via hooks, never by overriding.

        Step numbering:
            Step 0: Register ``initial_prompt`` (no held-out evaluation).
            Steps 1..steps: Optimization steps.

        Args:
            dataset: Dataset object with train/test data
            initial_prompt: Initial prompt template
            output_dir: Optional output directory (auto-generated if None)
            start_step: Optimization step to start/resume from (default: 1).
                Step 0 registers the initial prompt regardless of ``start_step``.
                Ignored when ``resume`` finds a previous run.
            resume: Restart an interrupted run in ``output_dir`` at its first
                unfinished (failed) step, from the prompt and algorithm state
                logged by the last completed step. Starts fresh when
                ``output_dir`` holds no previous run.

        Returns:
            Dict with final_prompt, output_dir, and run_id
        """
        run_id: str = datetime.now().strftime("%Y%m%d_%H%M%S")
        resume_point: Optional[ResumePoint] = self._resume_point(
            output_dir=output_dir, resume=resume,
        )
        if resume_point is not None:
            start_step = resume_point.start_step

        if self.loss_batch_size is None:
            raise ValueError(
                f"{self.__class__.__name__}: loss_batch_size is None. "
                f"Either pass it explicitly or use an algorithm subclass "
                f"(GPO, TextGrad) that sets it automatically via pre_initialize."
            )
        if self.gradient_batch_size is None:
            raise ValueError(
                f"{self.__class__.__name__}: gradient_batch_size is None. "
                f"Either pass it explicitly or use an algorithm subclass "
                f"(GPO, TextGrad) that sets it automatically via pre_initialize."
            )

        _substep_delay: Optional[float] = self.substep_delay
        if _substep_delay is None:
            _substep_delay = moose_config.defaults.substep_delay
        if output_dir is None:
            output_dir = (
                f"outputs/{self.class_name}_{dataset.dataset_name}_{self.name}_{run_id}"
            )
        suppress_litellm_logging_noise(enabled=self.verbosity >= 3)

        os.makedirs(output_dir, exist_ok=True)
        self._output_dir = output_dir
        if self.verbosity >= 1:
            print(f"Output directory: {output_dir}")

        run_config: Dict[str, Any] = self._build_run_config(
            initial_prompt=initial_prompt, start_step=start_step
        )
        if hasattr(dataset, "task_output_mappings"):
            run_config["task_output_mappings"] = getattr(dataset, "task_output_mappings")
        run_config["dataset_name"] = getattr(dataset, "dataset_name", None)
        observer: ObservabilityManager = ObservabilityManager(
            output_dir=output_dir, verbosity=self.verbosity
        )
        self._observer = observer
        run_config["evaluation_settings"] = self._evaluation_settings(dataset)
        observer.log_config(run_config, resume=self._resume_record(resume_point))
        if resume_point is None or resume_point.initial_prompt_artifact is None:
            observer.save_prompt(initial_prompt, step=0)

        predictor: TaskPredictor = TaskPredictor.of(self.task_predictor["name"])
        loss_comp: LossComputer = LossComputer.of(self.loss_computer["name"])
        grad_comp: GradientComputer = GradientComputer.of(
            self.gradient_computer["name"]
        )
        optimizer: PromptOptimizer = PromptOptimizer.of(self.prompt_optimizer["name"])

        current_prompt: PromptTemplate = initial_prompt
        train_data: pd.DataFrame = self._prepare_splits(dataset=dataset)
        observer.record_summary(key="validation_set", value=self._validation_set_record())
        self._input_col_labels = initial_prompt.input_col_labels
        self._task_output_specs = {
            task.task_name: dataset.task_output_specs[task.task_name]
            for task in self.tasks
            if task.task_name in dataset.task_output_specs
        }
        self._task_output_mappings = dict(getattr(dataset, "task_output_mappings", None) or {})

        self._before_train(dataset=dataset, initial_prompt=initial_prompt)
        if resume_point is not None:
            current_prompt = resume_point.prompt_before(start_step, default=initial_prompt)
            if start_step > 1:
                self._restore_state(
                    resume_point=resume_point, step=start_step - 1, current_prompt=current_prompt,
                )

        # The initial prompt has no task demonstrations.
        # The per-step loop re-samples demonstrations at each step.
        self._task_demonstrations = []

        # --- Optimization loop: Steps 1..steps ---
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

                batch: Batch = self._sample_batch(
                    data=train_data, dataset=dataset, step=step
                )
                self._record_batch(observer=observer, batch=batch)

                self._task_demonstrations = self._sample_task_demonstrations(
                    data=train_data,
                    dataset=dataset,
                    batch=batch,
                    step=step,
                )

                # Step 1: Predict
                if self.verbosity >= 2:
                    print(
                        f"\n{step_prefix} 1/4: Predicting with {len(batch.samples)} samples..."
                    )
                predictions: List[PredictionResult] = predictor.predict(
                    batch,
                    current_prompt,
                    self.task_llm,
                    verbosity=self.verbosity,
                    **self._predictor_kwargs(prompt=current_prompt),
                    **self._get_algorithm_context(step),
                )
                self._record_predictions(observer=observer, predictions=predictions)
                if self.verbosity >= 2:
                    print(f"  Generated {len(predictions)} predictions")

                self._after_predict(step=step, predictions=predictions, batch=batch)
                if not self.record_context_before_optimize:
                    self._record_algorithm_context(observer=observer, step=step)

                if _substep_delay > 0:
                    time.sleep(_substep_delay)

                # Step 2: Compute losses/feedback
                if self.verbosity >= 2:
                    print(f"\n{step_prefix} 2/4: Computing losses...")
                loss_context: Dict[str, Any] = self._build_loss_context(step=step)
                feedbacks: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]] = (
                    loss_comp.compute(
                        predictions=predictions,
                        ground_truths=batch.samples,
                        tasks=self.tasks,
                        prompt_template=current_prompt,
                        llm_pool=self.loss_llm,
                        loss_batch_size=self.loss_batch_size,
                        verbosity=self.verbosity,
                        **loss_context,
                    )
                )
                self._record_feedbacks(observer=observer, feedbacks=feedbacks)
                if self.verbosity >= 2:
                    print(f"  Computed feedbacks for {len(feedbacks)} tasks")

                if _substep_delay > 0:
                    time.sleep(_substep_delay)

                # Step 3: Compute gradients
                if self.verbosity >= 2:
                    print(f"\n{step_prefix} 3/4: Computing gradients...")
                gradient_context: Dict[str, Any] = self._build_gradient_context(
                    step=step
                )
                gradients: Dict[Task, List[TextGradient]] = grad_comp.compute(
                    feedbacks=feedbacks,
                    prompt_template=current_prompt,
                    tasks=self.tasks,
                    llm_pool=self.gradient_llm,
                    gradient_batch_size=self.gradient_batch_size,
                    verbosity=self.verbosity,
                    **gradient_context,
                )
                self._record_gradients(observer=observer, gradients=gradients)
                if self.verbosity >= 2:
                    print(f"  Computed gradients for {len(gradients)} tasks")

                self._before_optimize(
                    step=step,
                    feedbacks=feedbacks,
                    gradients=gradients,
                    current_prompt=current_prompt,
                )
                if self.record_context_before_optimize:
                    self._record_algorithm_context(observer=observer, step=step)

                if _substep_delay > 0:
                    time.sleep(_substep_delay)

                # Step 4: Optimize prompt (with multi-candidate selection)
                if self.verbosity >= 2:
                    print(f"\n{step_prefix} 4/4: Optimizing prompt...")
                (
                    new_prompt,
                    best_meta_prompt,
                    best_raw_response,
                    candidate_prompts,
                    candidate_scores,
                ) = self._run_optimize(
                    optimizer=optimizer,
                    gradients=gradients,
                    current_prompt=current_prompt,
                    batch=batch,
                    step=step,
                )
                if self._retrieved_trajectory is not None:
                    observer.record(key="retrieved_trajectory", value=self._retrieved_trajectory)
                observer.record(key="candidate_prompt_artifacts", value=[observer.save_prompt(p, step=step) for p in candidate_prompts or [new_prompt]])
                self._record_prompt_update(
                    observer=observer,
                    old_prompt=current_prompt,
                    new_prompt=new_prompt,
                    meta_prompt=best_meta_prompt,
                    optimizer_response=best_raw_response,
                    num_candidates_attempted=max(1, self.num_candidates),
                    num_candidates_succeeded=len(candidate_prompts)
                    if candidate_prompts is not None
                    else 1,
                    candidate_scores=candidate_scores,
                )

                accepted: bool = self._should_accept_prompt_update(
                    current_prompt=current_prompt,
                    new_prompt=new_prompt,
                    step=step,
                    observer=observer,
                )
                observer.record(
                    key="prompt_accepted",
                    value=accepted,
                )
                if not accepted:
                    new_prompt = current_prompt

                self._update_state(
                    step,
                    feedbacks,
                    gradients,
                    current_prompt,
                    new_prompt,
                    all_candidates=candidate_prompts,
                    all_candidate_scores=candidate_scores,
                )
                current_prompt = new_prompt

                self._record_algorithm_state(observer=observer)
                if self.verbosity >= 2:
                    print("=" * 80)
                    print(current_prompt.render_instructions())
                    print("=" * 80)

                observer.log_step_end(step)

            final_prompt = self._get_final_prompt(current_prompt)
            final_path = observer.save_prompt(final_prompt, step=self.steps, final=True)
            observer.finalize()
            if self.verbosity >= 1:
                print(f"\nTraining complete! Results saved to: {output_dir}")
            try:
                run_logs: pd.DataFrame = ObservabilityManager.read_run_logs(output_dir)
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
                "final_prompt_artifact": os.path.join(output_dir, final_path),
                "run_logs": run_logs,
            }
        except Exception as e:
            observer.log_error(current_step, format_exception_msg(e))
            raise

    def _predictor_kwargs(
        self,
        *,
        prompt: PromptTemplate,
        dataset: Optional[Dataset] = None,
    ) -> Dict[str, Any]:
        """Per-call kwargs every TaskPredictor receives (``DecisionTaskPredictor`` requires them).

        Specs come from ``train()``'s per-run state, or from ``dataset`` for
        calls made outside ``train()`` (e.g. ``evaluate``).
        """
        if dataset is not None:
            specs: Dict[str, Any] = {
                task.task_name: dataset.task_output_specs[task.task_name]
                for task in self.tasks
                if task.task_name in dataset.task_output_specs
            }
        elif self._task_output_specs is not None:
            specs = self._task_output_specs
        else:
            raise RuntimeError(
                f"{self.__class__.__name__}._task_output_specs is None. It is set at the start of "
                f"train(); pass dataset= when predicting outside train()."
            )
        return {"task_output_specs": specs, "input_col_labels": prompt.input_col_labels}

    def _resume_point(
        self, *, output_dir: Optional[str], resume: bool,
    ) -> Optional[ResumePoint]:
        """Locate the restart point when ``resume`` is set (None starts a fresh run).

        Raises:
            DirectoryContainsPreviousResultException: ``output_dir`` already holds
                a ``run_summary.json`` and ``resume`` is False.
        """
        if output_dir is not None:
            check_output_dir(output_dir, resume=resume)
        if not resume:
            return None
        if not self.supports_resume:
            raise ValueError(f"{self.__class__.__name__} does not support resuming a run.")
        if output_dir is None:
            raise ValueError("Resuming a run requires an explicit output_dir.")
        point: Optional[ResumePoint] = find_resume_point(
            output_dir, algo_name=self.__class__.__name__,
        )
        if point is not None and self.verbosity >= 1:
            print(point.describe())
        return point

    @staticmethod
    def _resume_record(point: Optional[ResumePoint]) -> Optional[Dict[str, Any]]:
        if point is None:
            return None
        return {"start_step": point.start_step, "error_step": point.error_step, "error": point.error}

    def _restore_state(
        self,
        *,
        resume_point: ResumePoint,
        step: int,
        current_prompt: PromptTemplate,
    ) -> None:
        """Hook: restore algorithm state logged at the end of completed ``step``.

        Called after ``_before_train`` when resuming at ``step + 1``.
        Algorithms with cross-step state override it (OPRO/GPO trajectory,
        TextGrad previous instructions and validation score).
        """
        pass

    def _evaluation_settings(self, dataset: Dataset) -> Dict[str, Any]:
        from .context_manager import SingleRunContext
        return SingleRunContext.reconstruction_settings(dataset, self.tasks, self.task_llm, self.task_predictor)

    # ------------------------------------------------------------------
    # Abstract methods: subclasses MUST implement
    # ------------------------------------------------------------------
    @abstractmethod
    def _get_algorithm_context(
        self, step: int, batch: Optional[Batch] = None
    ) -> Dict[str, Any]:
        """Get algorithm-specific context for pipeline components.

        Returns:
            Dict with algorithm-specific data (trajectory, loss configs, etc.)
        """
        pass

    @abstractmethod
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
        """Update algorithm-specific state after a step."""
        pass

    @abstractmethod
    def _serialize_algorithm_context(self, *, step: int) -> Dict[str, Any]:
        """Return a JSON-serializable dict of algorithm context for logging.

        The observer stores this as-is. All domain serialization happens here.
        """
        pass

    @abstractmethod
    def _serialize_algorithm_state(self) -> Dict[str, Any]:
        """Return a JSON-serializable dict of algorithm state for logging.

        The observer stores this as-is. All domain serialization happens here.
        """
        pass

    # ------------------------------------------------------------------
    # Hooks: subclasses MAY override for algorithm-specific behavior
    # ------------------------------------------------------------------
    def _before_train(
        self,
        *,
        dataset: Dataset,
        initial_prompt: PromptTemplate,
    ) -> None:
        """Hook called once at the start of ``train()``, before the step loop.

        Override to perform one-time setup that requires the dataset
        (e.g. TextGrad samples a fixed validation batch here).

        Args:
            dataset: The Dataset instance passed to ``train()``.
            initial_prompt: The initial prompt template.
        """
        pass

    def _get_final_prompt(
        self, current_prompt: PromptTemplate
    ) -> PromptTemplate:
        """Hook to determine the final prompt returned by ``train()``.

        The default implementation returns ``current_prompt`` (the last
        prompt accepted during the optimization loop).  Subclasses may
        override to return a different prompt — e.g. the fittest member
        of an evolutionary population, or OPRO/GPO's highest-scoring
        trajectory entry (``_best_trajectory_prompt``).

        Args:
            current_prompt: The prompt at the end of the optimization loop.

        Returns:
            The prompt to include as ``final_prompt`` in the train result.
        """
        return current_prompt

    def _best_trajectory_prompt(
        self, *, trajectory: PromptTrajectory, current_prompt: PromptTemplate
    ) -> PromptTemplate:
        """The trajectory's highest-ranked prompt (ties: latest push), for OPRO/GPO.

        Trajectory scores are validation-set scores (``score_on_validation``),
        so this is the best prompt on the fixed validation set.  OPRO paper
        (exp.tex:390) picks the highest-scoring solution as the final result.
        """
        best: Optional[TrajectoryElement] = trajectory.get_best()
        if best is None:
            return current_prompt
        return current_prompt.with_instructions(best.instructions)

    def _should_accept_prompt_update(
        self,
        *,
        current_prompt: PromptTemplate,
        new_prompt: PromptTemplate,
        step: int,
        observer: ObservabilityManager,
    ) -> bool:
        """Hook called after Step 4 to decide whether to accept the new prompt.

        The default implementation always accepts (returns ``True``).
        TextGrad overrides this to implement validation gating: the new
        prompt is evaluated on a held-out validation batch and accepted
        only if it does not regress.

        Args:
            current_prompt: The prompt before this step's optimization.
            new_prompt: The candidate prompt produced by Step 4.
            step: Current optimization step number.
            observer: ObservabilityManager for recording the decision.

        Returns:
            True to accept ``new_prompt``, False to keep ``current_prompt``.
        """
        return True

    def _after_predict(
        self,
        *,
        step: int,
        predictions: List[PredictionResult],
        batch: Batch,
    ) -> None:
        """Hook called after Step 1 (predict).

        Override to store per-instance data needed by later steps
        (e.g. TextGrad/PE2 store predictions+ground_truths).
        """
        pass

    def _before_optimize(
        self,
        *,
        step: int,
        feedbacks: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]],
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
    ) -> None:
        """Hook called after Steps 2-3 (loss + gradient), before Step 4 (optimize).

        Trajectory-based algorithms (OPRO, GPO) override this to push the
        current prompt's (instruction, score) pair into the trajectory so
        the optimizer meta-prompt always contains the current prompt's
        evaluation.  Without this, the trajectory is empty on the first
        step --- the OPRO paper seeds the trajectory with the initial
        instruction before optimization begins.
        """
        pass

    def _build_loss_context(
        self,
        *,
        step: int,
    ) -> Dict[str, Any]:
        """Build context dict for the loss computer. Override to customize."""
        return self._get_algorithm_context(step)

    def _build_gradient_context(
        self,
        *,
        step: int,
    ) -> Dict[str, Any]:
        """Build context dict for the gradient computer. Override to inject
        predictions/ground_truths for TextGrad/PE2."""
        return self._get_algorithm_context(step)

    def _build_optimizer_context(
        self,
        *,
        step: int,
        batch: Batch,
    ) -> Dict[str, Any]:
        """Build context dict for the optimizer. Override to inject extra data."""
        return self._get_algorithm_context(step=step, batch=batch)

    # ------------------------------------------------------------------
    # Recording helpers: serialize domain objects → observer.record()
    # ------------------------------------------------------------------
    def _build_run_config(
        self,
        *,
        initial_prompt: PromptTemplate,
        start_step: int,
    ) -> Dict[str, Any]:
        llm_field_names: Set[str] = {
            "task_llm",
            "optimizer_llm",
            "gradient_llm",
            "loss_llm",
        }
        algo_config: Dict[str, Any] = self.model_dump(exclude=llm_field_names)

        def _make_json_safe(value: Any) -> Any:
            if value is None or isinstance(value, (bool, int, float, str)):
                return value
            if isinstance(value, dict):
                return {str(k): _make_json_safe(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [_make_json_safe(v) for v in value]
            return repr(value)

        algo_config = _make_json_safe(algo_config)
        algo_config["algo_name"] = self.__class__.__name__
        algo_config["initial_prompt"] = initial_prompt.render_instructions()
        algo_config["start_step"] = start_step

        def _resolve_llm_model_name(worker: Any) -> str:
            """Extract the LLM model name from a pool/worker object.

            PromptMOO holds concurry ``WorkerProxy`` objects (slowburn pools)
            whose ``__getattr__`` returns a callable wrapper for ANY unknown
            attribute, so ``getattr(worker, "model_name", None)`` yields a
            bound function instead of raising ``AttributeError`` (the
            fallback never fires and the function repr gets logged).  The
            real worker configuration therefore lives in the proxy's
            ``init_kwargs``; read it from there and only fall back to the
            class name when nothing else is available.
            """
            for attr in ("model_name", "model"):
                value: Any = getattr(worker, attr, None)
                if isinstance(value, str):
                    return value
            init_kwargs: Any = getattr(worker, "init_kwargs", None) or {}
            if isinstance(init_kwargs, dict):
                model: Any = (
                    init_kwargs.get("model_name") or init_kwargs.get("model")
                )
                if isinstance(model, str):
                    return model
                endpoints: Any = init_kwargs.get("endpoints")
                if isinstance(endpoints, (list, tuple)):
                    names: List[str] = []
                    for ep in endpoints:
                        if not isinstance(ep, dict):
                            continue
                        name: Any = ep.get("model") or ep.get("model_name")
                        if isinstance(name, str):
                            names.append(name)
                    if names:
                        return ", ".join(names)
            return type(worker).__name__

        llm_models: Dict[str, Optional[str]] = {}
        for role in llm_field_names:
            worker: Any = getattr(self, role, None)
            if worker is not None:
                llm_models[role] = _resolve_llm_model_name(worker)
            else:
                llm_models[role] = None
        algo_config["llm_models"] = llm_models

        return algo_config

    @staticmethod
    def _record_batch(
        *,
        observer: ObservabilityManager,
        batch: Batch,
    ) -> None:
        observer.record(
            key="batch",
            value={
                "step": batch.step,
                "num_samples": len(batch.samples),
                "samples": [s.model_dump() for s in batch.samples],
            },
        )

    @staticmethod
    def _record_predictions(
        *,
        observer: ObservabilityManager,
        predictions: List[PredictionResult],
    ) -> None:
        observer.record(
            key="predictions",
            value={
                "num_predictions": len(predictions),
                "predictions": [p.model_dump() for p in predictions],
            },
        )

    def _record_algorithm_context(
        self, *, observer: ObservabilityManager, step: int
    ) -> None:
        observer.record(
            key="algorithm_context",
            value=self._serialize_algorithm_context(step=step),
        )

    @staticmethod
    def _record_feedbacks(
        *,
        observer: ObservabilityManager,
        feedbacks: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]],
    ) -> None:
        serialized: Dict[str, List[Dict[str, Any]]] = {}
        for task, feedback_list in feedbacks.items():
            serialized[task.task_name] = [fb.model_dump() for fb in feedback_list]
        observer.record(
            key="feedbacks",
            value={
                "num_tasks": len(feedbacks),
                "feedbacks": serialized,
            },
        )

    @staticmethod
    def _record_gradients(
        *,
        observer: ObservabilityManager,
        gradients: Dict[Task, List[TextGradient]],
    ) -> None:
        serialized: Dict[str, List[Dict[str, Any]]] = {}
        for task, gradient_list in gradients.items():
            serialized[task.task_name] = [g.model_dump() for g in gradient_list]
        observer.record(
            key="gradients",
            value={
                "num_tasks": len(gradients),
                "gradients": serialized,
            },
        )

    @staticmethod
    def _record_prompt_update(
        *,
        observer: ObservabilityManager,
        old_prompt: PromptTemplate,
        new_prompt: PromptTemplate,
        meta_prompt: Optional[str],
        optimizer_response: Optional[str],
        num_candidates_attempted: int,
        num_candidates_succeeded: int,
        candidate_scores: Optional[List[Dict[Task, List[NumericFeedback]]]] = None,
    ) -> None:
        observer.record(
            key="old_prompt_template",
            value=old_prompt.render_instructions(),
        )
        observer.record(key="old_prompt_artifact", value=observer.save_prompt(old_prompt, step=observer.current_step_data.get("step", 0)))
        observer.record(key="new_prompt_artifact", value=observer.save_prompt(new_prompt, step=observer.current_step_data.get("step", 0)))
        observer.record(key="meta_prompt", value=meta_prompt)
        observer.record(key="meta_prompt_response", value=optimizer_response)
        observer.record(
            key="new_prompt_template",
            value=new_prompt.render_instructions(),
        )

        serialized_candidate_scores = None
        if candidate_scores is not None:
            serialized_candidate_scores = [
                {
                    task.task_name: [fb.model_dump() for fb in fbs]
                    for task, fbs in cs.items()
                }
                for cs in candidate_scores
            ]

        observer.record(
            key="prompt_update",
            value={
                "old_instruction": old_prompt.instruction,
                "new_instruction": new_prompt.instruction,
                "num_candidates_attempted": num_candidates_attempted,
                "num_candidates_succeeded": num_candidates_succeeded,
                "candidate_scores": serialized_candidate_scores,
            },
        )

    def _record_algorithm_state(self, *, observer: ObservabilityManager) -> None:
        observer.record(
            key="algorithm_state",
            value=self._serialize_algorithm_state(),
        )

    def _record_evaluation(
        self,
        *,
        observer: ObservabilityManager,
        step: int,
        results: Dict[str, Any],
        prompt_column_name: str = "prompt",
    ) -> None:
        """Flatten evaluation results into a DataFrame, compute all metrics, and write to parquet.

        Computes every registered Metric subclass on each task's (y_true, y_pred)
        arrays.  Metrics that require extra kwargs (e.g. ``num_classes`` for LCE)
        receive them from ``self._num_classes``.  Metrics that fail on a particular
        task (e.g. Spearman on constant predictions) are recorded as None.

        The per-sample prompt text is written to the column named by
        ``prompt_column_name`` (default ``"prompt"``; EmoPrompt renames it
        to ``"pareto-front"`` and stores a JSON index -> prompt mapping).

        This lives on the algorithm (not the observer) because it knows the
        shape of PredictionResult and DatasetSample.
        """
        from .metrics import Metric

        predictions: List[PredictionResult] = results["prompt_predictions"]
        dataset_inputs: List[DatasetSample] = results["dataset_inputs"]

        pred_map: Dict[str, PredictionResult] = {p.sample_id: p for p in predictions}
        input_map: Dict[str, DatasetSample] = {s.sample_id: s for s in dataset_inputs}

        flattened: List[Dict[str, Any]] = []
        for sid, sample in input_map.items():
            pred_obj: Optional[PredictionResult] = pred_map.get(sid)
            if pred_obj is None:
                raise ValueError(f"No prediction found for sample {sid}")

            ground_truth_flat: Dict[str, Any] = {
                f"gt_{k}": v for k, v in sample.ground_truths.items()
            }
            pred_flat: Dict[str, Any] = {
                f"pred_{k}": v for k, v in pred_obj.task_outputs.items()
            }

            row: Dict[str, Any] = {
                "step": step,
                "sample_id": sid,
                prompt_column_name: pred_obj.prompt,
                "raw_response": pred_obj.raw_response,
                "parser_error": pred_obj.parser_error,
                "inputs": sample.inputs,
            }
            row.update(ground_truth_flat)
            row.update(pred_flat)
            flattened.append(row)

        dataframe: pd.DataFrame = pd.DataFrame(flattened)
        num_parse_failures: int = int(dataframe["parser_error"].notna().sum())
        output_path: str = observer.write_parquet(
            relative_path=f"eval_step_{step}.parquet",
            dataframe=dataframe,
        )

        all_metric_classes: List[type] = Metric.subclasses()
        task_metrics: Dict[str, Dict[str, Optional[float]]] = {}

        for task in self.tasks:
            task_name: str = task.task_name
            gt_col: str = f"gt_{task_name}"
            pred_col: str = f"pred_{task_name}"
            if gt_col not in dataframe.columns or pred_col not in dataframe.columns:
                continue

            valid_mask = dataframe[gt_col].notna() & dataframe[pred_col].notna()
            y_true: List[Any] = dataframe.loc[valid_mask, gt_col].tolist()
            y_pred: List[Any] = dataframe.loc[valid_mask, pred_col].tolist()

            task_metric_results: Dict[str, Optional[float]] = {}
            metric_kwargs: Dict[str, Any] = {}
            if (
                self._task_output_specs is not None
                and task_name in self._task_output_specs
            ):
                nc: int = self._task_output_specs[task_name].num_classes
                if nc > 0:
                    metric_kwargs["num_classes"] = nc

            for metric_cls in all_metric_classes:
                try:
                    value: float = metric_cls.compute(
                        y_true=y_true, y_pred=y_pred, **metric_kwargs
                    )
                    task_metric_results[metric_cls.__name__] = value
                except (TypeError, ValueError, ZeroDivisionError):
                    task_metric_results[metric_cls.__name__] = None

            task_metrics[task_name] = task_metric_results

        observer.record(
            key="evaluation",
            value={
                "step": step,
                "num_samples": len(flattened),
                "num_parse_failures": num_parse_failures,
                "results_file": output_path,
                "task_metrics": task_metrics,
            },
        )

    # ------------------------------------------------------------------
    # Multi-candidate optimize helper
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
        """Run Step 4 with optional multi-candidate selection.

        Returns:
            Tuple of (new_prompt, best_meta_prompt, best_raw_response,
            candidate_prompts_or_None, candidate_scores_or_None).
        """
        opt_context = self._build_optimizer_context(step=step, batch=batch)
        trajectory: Optional[PromptTrajectory] = opt_context.get("trajectory")
        retrieved: List[List[TrajectoryElement]] = []
        if isinstance(trajectory, PromptTrajectory):
            opt_context["record_retrieved"] = retrieved.append
        n_candidates = max(1, self.num_candidates)
        candidate_prompts: List[PromptTemplate] = []
        candidate_scores: List[Dict[Task, List[NumericFeedback]]] = []
        candidate_meta_prompts: List[str] = []
        candidate_raw_responses: List[str] = []

        for ci in range(n_candidates):
            try:
                result_i = optimizer.optimize(
                    gradients,
                    current_prompt,
                    self.tasks,
                    self.optimizer_llm,
                    verbosity=self.verbosity if ci == 0 else 0,
                    **opt_context,
                )
                candidate_prompts.append(result_i.new_prompt)
                candidate_meta_prompts.append(result_i.meta_prompt)
                candidate_raw_responses.append(result_i.raw_response)
            except (ValueError, RuntimeError) as exc:
                if self.verbosity >= 1:
                    warnings.warn(
                        f"Candidate {ci + 1}/{n_candidates} "
                        f"failed to generate a valid instruction: "
                        f"{format_exception_msg(exc)}",
                        stacklevel=2,
                    )
                continue

        if len(candidate_prompts) == 0:
            raise RuntimeError(
                f"All {n_candidates} candidate generations failed at step {step}."
            )

        score_candidates: bool = self.num_candidates > 1 or self.score_on_validation
        if score_candidates:
            if self.verbosity >= 2:
                where = "the validation set" if self.score_on_validation else "batch samples"
                print(f"  Evaluating {len(candidate_prompts)} candidate(s) on {where}...")
            for cand in candidate_prompts:
                scores_i = (
                    self._validation_scores(prompt=cand, step=step)
                    if self.score_on_validation
                    else self._evaluate_candidate_prompt(candidate=cand, batch=batch, step=step)
                )
                candidate_scores.append(scores_i)
            ranking = [self._candidate_ranking_score(cs) for cs in candidate_scores]
            best_idx = int(max(range(len(ranking)), key=lambda i: ranking[i]))
            if self.verbosity >= 2:
                ranking_strs = [f"{r:.4f}" for r in ranking]
                print(
                    f"  Candidate scores: [{', '.join(ranking_strs)}] "
                    f"-> best = #{best_idx + 1}"
                )
        else:
            best_idx = 0

        if self.verbosity >= 2:
            print(f"  Selected candidate #{best_idx + 1} of {len(candidate_prompts)}")

        # Every candidate call sees the same context, so one retrieval describes the step.
        self._retrieved_trajectory = (
            trajectory.serialize_elements(retrieved[0])
            if isinstance(trajectory, PromptTrajectory) and len(retrieved) > 0 else None
        )

        return (
            candidate_prompts[best_idx],
            candidate_meta_prompts[best_idx],
            candidate_raw_responses[best_idx],
            candidate_prompts if score_candidates else None,
            candidate_scores if score_candidates else None,
        )

    def _validation_scores(self, *, prompt: PromptTemplate, step: int) -> Dict[Task, List[NumericFeedback]]:
        """Numeric per-task scores of *prompt* on the fixed validation set, cached by prompt content.

        Every prompt is scored once on the same rows, so scores are comparable
        across steps.
        """
        if self._validation_batch is None:
            raise RuntimeError(f"{self.__class__.__name__}: the validation set is built by train().")
        key: str = json.dumps(
            {name: value.model_dump() for name, value in prompt.instruction.items()}, sort_keys=True,
        )
        if key not in self._validation_cache:
            self._validation_cache[key] = self._evaluate_candidate_prompt(
                candidate=prompt, batch=self._validation_batch, step=step,
            )
        return self._validation_cache[key]

    def _record_validation_predictions(
        self, *, prompt: PromptTemplate, batch: Batch, predictions: List[PredictionResult],
    ) -> None:
        """Log predictions made on the fixed validation set (train validation slice).

        Written to ``evals/val/train/train_val_prompt_<id>.parquet`` once the
        prompt is saved; predictions on other batches are ignored.
        """
        if self._observer is None or batch is not self._validation_batch:
            return
        self._observer.record_train_val_predictions(
            prompt=prompt, samples=batch.samples, predictions=predictions,
        )

    def _validation_numeric_scores(self, *, prompt: PromptTemplate, step: int) -> Dict[str, List[NumericFeedback]]:
        """:meth:`_validation_scores` keyed by task name (trajectory element format)."""
        return {task.task_name: fbs for task, fbs in self._validation_scores(prompt=prompt, step=step).items()}

    def _require_input_col_labels(self) -> Dict[str, str]:
        """Return input_col_labels, raising if train() has not been called."""
        if self._input_col_labels is None:
            raise RuntimeError(
                f"{self.__class__.__name__}._input_col_labels is None. "
                f"This field is set at the start of train(). "
                f"If calling _get_algorithm_context outside of train(), "
                f"set _input_col_labels = initial_prompt.input_col_labels first."
            )
        return self._input_col_labels

    def _require_task_demonstrations(self) -> List[DatasetSample]:
        """Return task_demonstrations, raising if train() has not been called."""
        if self._task_demonstrations is None:
            raise RuntimeError(
                f"{self.__class__.__name__}._task_demonstrations is None. "
                f"This field is set each step in train(). "
                f"If calling _get_algorithm_context outside of train(), "
                f"set _task_demonstrations = [] first."
            )
        return self._task_demonstrations

    def _build_loss_fn_config(
        self,
        *,
        task_name: str,
        use_textual: bool,
    ) -> Dict[str, Any]:
        """Build per-task loss function config dict with metric-specific kwargs.

        Injects ``num_classes`` from the task's ``TaskOutputSpec`` when
        available and > 0 (discrete tasks).  Continuous tasks
        (``num_classes == 0``) do not receive ``num_classes``.

        Args:
            task_name: Name of the task.
            use_textual: Whether to enable textual feedback for this task.

        Returns:
            Config dict suitable for ``_compute_numeric_loss(loss_fn_config=...)``.
        """
        config: Dict[str, Any] = {
            "metric": self.task_losses[task_name],
            "use_textual": use_textual,
        }
        if self._task_output_specs is not None and task_name in self._task_output_specs:
            nc: int = self._task_output_specs[task_name].num_classes
            if nc > 0:
                config["num_classes"] = nc
        config.update(self._empty_task_config(task_name=task_name))
        return config

    def _empty_task_config(self, *, task_name: str) -> Dict[str, Any]:
        """Loss-config keys that score a task with no usable predictions as its worst value.

        ``value_range`` is the task's (min, max) label range: the output
        spec's ``min_val``/``max_val``, else the span of its label mapping
        codes.  It is omitted when neither exists; metrics that need it
        (MAE) then raise only if such an empty task occurs.  Empty when the
        algorithm does not opt in (``score_empty_task_as_worst``).
        """
        if not self.score_empty_task_as_worst:
            return {}
        config: Dict[str, Any] = {"score_empty_as_worst": True}
        spec = (self._task_output_specs or {}).get(task_name)
        if spec is not None and getattr(spec, "min_val", None) is not None and getattr(spec, "max_val", None) is not None:
            config["value_range"] = [float(spec.min_val), float(spec.max_val)]
        elif self._task_output_mappings.get(task_name):
            codes = [float(code) for code in self._task_output_mappings[task_name].values()]
            config["value_range"] = [min(codes), max(codes)]
        return config

    def _evaluate_candidate_prompt(
        self,
        *,
        candidate: PromptTemplate,
        batch: Batch,
        step: int,
    ) -> Dict[Task, List[NumericFeedback]]:
        """Run predict + numeric loss for a candidate prompt on the batch.

        This is the common "score a candidate" operation used by multi-candidate
        selection (OPRO generates 8 candidates per step, evaluates each, keeps
        the best).  Only numeric metrics are computed — no LLM-based textual
        feedback — because the purpose is fast, cheap candidate ranking.

        Args:
            candidate: The prompt template to evaluate.
            batch: The training batch to evaluate on.
            step: Current optimization step (for algorithm context).

        Returns:
            Dict mapping Task -> list of NumericFeedback for that candidate.
        """
        predictor: TaskPredictor = TaskPredictor.of(self.task_predictor["name"])
        loss_comp: LossComputer = LossComputer.of(self.loss_computer["name"])
        algorithm_context: Dict[str, Any] = self._get_algorithm_context(step)

        predictions: List[PredictionResult] = predictor.predict(
            batch,
            candidate,
            self.task_llm,
            verbosity=0,
            **self._predictor_kwargs(prompt=candidate),
            **algorithm_context,
        )
        self._record_validation_predictions(prompt=candidate, batch=batch, predictions=predictions)

        force_numeric_context: Dict[str, Any] = dict(algorithm_context)
        if "loss_functions" not in force_numeric_context:
            raise ValueError(
                f"algorithm_context must contain 'loss_functions', "
                f"but only found keys: {list(force_numeric_context.keys())}."
            )
        loss_fns: Dict[str, Dict[str, Any]] = force_numeric_context["loss_functions"]
        numeric_only_loss_fns: Dict[str, Dict[str, Any]] = {
            k: {**v, "use_textual": False} for k, v in loss_fns.items()
        }
        force_numeric_context["loss_functions"] = numeric_only_loss_fns

        # One score per task over the whole batch: the validation set can be
        # larger than loss_batch_size, and splitting it would yield several
        # unequally sized scores per task.
        feedbacks = loss_comp.compute(
            predictions=predictions,
            ground_truths=batch.samples,
            tasks=self.tasks,
            prompt_template=candidate,
            llm_pool=None,
            loss_batch_size=max(1, len(batch.samples)),
            verbosity=0,
            **force_numeric_context,
        )

        numeric_scores: Dict[Task, List[NumericFeedback]] = {}
        for task, fb_list in feedbacks.items():
            nfbs: List[NumericFeedback] = [
                fb for fb in fb_list if isinstance(fb, NumericFeedback)
            ]
            if len(nfbs) > 0:
                numeric_scores[task] = nfbs
        return numeric_scores

    @staticmethod
    def _candidate_ranking_score(
        numeric_scores: Dict[Task, List[NumericFeedback]],
    ) -> float:
        """Compute a single scalar ranking score for candidate selection.

        Uses NumericFeedback.normalized_score (higher-is-better regardless of
        direction) so that "maximize accuracy" and "minimize loss" are handled
        uniformly.  The ranking score is the mean of per-task means.

        Args:
            numeric_scores: Per-task numeric feedbacks for one candidate.

        Returns:
            Scalar ranking score (higher is better).
        """
        if len(numeric_scores) == 0:
            return float("-inf")

        task_means: List[float] = []
        for _task, feedbacks in numeric_scores.items():
            if len(feedbacks) > 0:
                task_mean: float = sum(fb.normalized_score for fb in feedbacks) / len(
                    feedbacks
                )
                task_means.append(task_mean)

        if len(task_means) == 0:
            return float("-inf")
        return sum(task_means) / len(task_means)

    def _sample_batch(
        self,
        *,
        data: pd.DataFrame,
        dataset: Dataset,
        step: int,
        full: bool = False,
    ) -> Batch:
        """Sample batch from dataset.

        Each step samples a different training batch using ``step`` as the
        random seed (reproducible across runs).  ``full=True`` calls
        (evaluation, the fixed validation set) use a fixed shuffle seed
        (``random_state=0``).

        Args:
            data: Full dataset DataFrame
            dataset: Dataset object (for column info)
            step: Step number (used as random seed)
            full: If True, use all data (for evaluation).

        Returns:
            Batch object with samples
        """
        shuffled: pd.DataFrame = data.sample(
            frac=1,
            random_state=0 if full else abs(int(step)),
        ).reset_index(drop=True)
        batch_data: pd.DataFrame = shuffled if full else shuffled.head(self.batch_size)

        samples: List[DatasetSample] = []
        for idx, row in batch_data.iterrows():
            inputs: Dict[str, Any] = {}
            ground_truths: Dict[str, Any] = {}

            # Extract input columns
            for col in dataset.input_cols:
                if col in row:
                    inputs[col] = row[col]

            # Ground truths are keyed by task name, not by column name.
            ground_truths = _task_ground_truths(row=row, dataset=dataset)

            samples.append(
                DatasetSample(
                    sample_id=f"step{step}_sample{idx}",
                    inputs=inputs,
                    ground_truths=ground_truths,
                )
            )

        return Batch(step=step, samples=samples)

    def _prepare_splits(self, *, dataset: Dataset) -> pd.DataFrame:
        """Build the fixed validation batch and return leak-free training rows.

        The validation set is the first ``val_size`` rows of ``dataset.val()``
        (a seeded split, so identical across runs).  Training rows whose
        inputs and ground truths match a validation row are dropped with a
        warning, so no validation example enters the training loop.
        """
        val_rows: pd.DataFrame = dataset.val().head(self.val_size).reset_index(drop=True)
        if val_rows.empty:
            raise ValueError(f"{self.__class__.__name__}: dataset.val() returned no validation rows.")
        train_rows: pd.DataFrame = dataset.train()
        key_cols: List[str] = [c for c in (*dataset.input_cols, *dataset.gt_cols)
                               if c in train_rows.columns and c in val_rows.columns]
        if len(key_cols) > 0:
            def row_keys(frame: pd.DataFrame) -> pd.Series:
                return frame[key_cols].astype(str).agg("\x1f".join, axis=1)
            leaked = row_keys(train_rows).isin(set(row_keys(val_rows)))
            if leaked.any():
                warnings.warn(
                    f"{self.__class__.__name__}: dropped {int(leaked.sum())} training row(s) that "
                    f"duplicate validation rows (same inputs and ground truths).",
                    stacklevel=2,
                )
                train_rows = train_rows.loc[~leaked].reset_index(drop=True)
        if train_rows.empty:
            raise ValueError(f"{self.__class__.__name__}: no training rows remain after the validation split.")
        self._validation_cache = {}
        self._validation_batch = Batch(step=-1, samples=[
            DatasetSample(
                sample_id=f"val_sample{i}",
                inputs={c: row[c] for c in dataset.input_cols if c in row},
                ground_truths=_task_ground_truths(row=row, dataset=dataset),
            )
            for i, row in val_rows.iterrows()
        ])
        return train_rows

    def _validation_set_record(self) -> Dict[str, Any]:
        """Size and content fingerprint of the fixed validation set, for comparing runs."""
        samples = self._validation_batch.samples if self._validation_batch is not None else []
        payload = json.dumps([[s.inputs, s.ground_truths] for s in samples], sort_keys=True, default=str)
        return {"val_size": len(samples), "fingerprint": hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]}

    def _sample_task_demonstrations(
        self,
        *,
        data: pd.DataFrame,
        dataset: Dataset,
        batch: Batch,
        step: int,
    ) -> List[DatasetSample]:
        """Sample task demonstrations from the training set, excluding the current batch.

        These are (input, ground_truth) pairs shown to the optimizer LLM so it
        understands how the prompt is applied to real data.  The GPO paper uses
        3 such examples (Appendix A: "we randomly sample 3 examples from the
        dataset and fill them into the meta-prompt of the prompt optimizer").

        Returns an empty list when ``num_task_demonstrations == 0``.

        .. todo:: Hard-negative sampling (OPRO paper, application.tex L95):
            "choose the ones the previous instructions fall short of."
            Accept predictions from the current step and preferentially
            select exemplars where the scorer LLM got the wrong answer,
            giving the optimizer indirect signal about failure modes.
        """
        if self.num_task_demonstrations <= 0:
            return []

        batch_sample_ids: Set[str] = {s.sample_id for s in batch.samples}

        shuffled: pd.DataFrame = data.sample(
            frac=1,
            random_state=abs(int(step)),
        ).reset_index(drop=True)

        demos: List[DatasetSample] = []
        for idx, row in shuffled.iterrows():
            if len(demos) >= self.num_task_demonstrations:
                break
            sample_id: str = f"step{step}_demo{idx}"
            if sample_id in batch_sample_ids:
                continue

            inputs: Dict[str, Any] = {
                col: row[col] for col in dataset.input_cols if col in row
            }
            ground_truths: Dict[str, Any] = _task_ground_truths(row=row, dataset=dataset)
            demos.append(
                DatasetSample(
                    sample_id=sample_id,
                    inputs=inputs,
                    ground_truths=ground_truths,
                )
            )

        return demos

    @validate
    def evaluate(
        self,
        dataset: Dataset,
        prompt: PromptTemplate,
        step: int,
    ) -> Dict[str, Any]:
        """Evaluate prompt on test set.

        Args:
            dataset: Dataset object
            prompt: Prompt template to evaluate
            step: Current step number

        Returns:
            Dict with prompt_predictions, dataset_inputs
        """
        # Default implementation: return empty dict
        # Subclasses can override for actual evaluation
        test_data = dataset.test()
        test_batch = self._sample_batch(
            data=test_data,
            dataset=dataset,
            step=step,
            full=True,
        )
        predictor: TaskPredictor = TaskPredictor.of(self.task_predictor["name"])
        if self.verbosity >= 2:
            print(
                f"Evaluating {len(test_batch.samples)} samples using {self.task_predictor['name']} predictor"
            )

        context_kwargs = self._get_algorithm_context(step=step, batch=test_batch)
        context_kwargs.pop("batch", None)

        predictions = predictor.predict(
            test_batch,
            prompt,
            self.task_llm,
            verbosity=self.verbosity,
            **self._predictor_kwargs(prompt=prompt, dataset=dataset),
            **context_kwargs,
        )

        if self.verbosity >= 2:
            print(f"Generated {len(predictions)} predictions.")

        return {
            "prompt_predictions": predictions,
            "dataset_inputs": test_batch.samples,
        }
