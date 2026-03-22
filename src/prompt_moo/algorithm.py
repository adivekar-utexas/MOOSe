"""
Main Algorithm Implementation: Core prompt optimization loop.

This module implements the base algorithm class and specific algorithm implementations like OPRO.
"""

import os
import time
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd
from concurry import ProgressBar
from morphic import Registry, Typed
from morphic.typed import format_exception_msg
from pydantic import Field, PrivateAttr

from .config import promptmoo_config
from .data_input import Dataset
from .data_structures import (
    Batch,
    DatasetSample,
    NumericFeedback,
    Task,
)
from .gradient_computer import GradientComputer
from .loss_computer import LossComputer
from .observability import ObservabilityManager
from .prompt_optimizer import PromptOptimizer
from .prompt_template_utils import PromptTemplate
from .prompt_trajectory import (
    GPOTrajectoryElement,
    OPROTrajectoryElement,
    PromptTrajectory,
    _instructions_to_text,
)
from .task_predictor import TaskPredictor
from .types import COMBINE_ALL_TASKS


class PromptAlgorithm(Typed, Registry, ABC):
    """Base class for prompt optimization algorithms.

    This implements the core 4-step optimization loop:
    1. Predict: Generate predictions using task LLM
    2. Compute Losses: Calculate feedback from predictions
    3. Compute Gradients: Generate improvement suggestions
    4. Optimize: Update prompt based on gradients
    """

    _allow_subclass_override = True

    # Core components (configured via dicts or Registry keys)
    task_predictor: Dict[str, Any] = Field(default_factory=lambda: {"name": "standard"})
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

    # Training hyperparameters
    steps: int
    batch_size: int
    loss_batch_size: Optional[int] = None
    gradient_batch_size: Optional[int] = None
    eval_every: int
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

    # --- Mutable per-run state (set at the start of train()) ---
    _input_col_labels: Optional[Dict[str, str]] = PrivateAttr(default=None)
    _task_demonstrations: Optional[List[DatasetSample]] = PrivateAttr(default=None)
    _num_classes: Optional[Dict[str, int]] = PrivateAttr(default=None)

    def train(
        self,
        dataset: Dataset,
        initial_prompt: PromptTemplate,
        output_dir: Optional[str] = None,
        start_step: int = 0,
    ) -> Dict[str, Any]:
        """Main training loop. Subclasses customize via hooks, never by overriding.

        Args:
            dataset: Dataset object with train/test data
            initial_prompt: Initial prompt template
            output_dir: Optional output directory (auto-generated if None)
            start_step: Step to start/resume training from (default: 0)

        Returns:
            Dict with final_prompt, output_dir, and run_id
        """
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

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

        _substep_delay = self.substep_delay
        if _substep_delay is None:
            _substep_delay = promptmoo_config.defaults.substep_delay
        if output_dir is None:
            output_dir = (
                f"outputs/{self.class_name}_{dataset.dataset_name}_{self.name}_{run_id}"
            )
        os.makedirs(output_dir, exist_ok=True)
        if self.verbosity >= 1:
            print(f"Output directory: {output_dir}")

        run_config = self._build_run_config(
            initial_prompt=initial_prompt, start_step=start_step
        )
        observer = ObservabilityManager(output_dir=output_dir, verbosity=self.verbosity)
        observer.log_config(run_config)

        predictor = TaskPredictor.of(self.task_predictor["name"])
        loss_comp = LossComputer.of(self.loss_computer["name"])
        grad_comp = GradientComputer.of(self.gradient_computer["name"])
        optimizer = PromptOptimizer.of(self.prompt_optimizer["name"])

        current_prompt = initial_prompt
        train_data = dataset.train()
        self._input_col_labels = dataset.input_col_labels
        self._num_classes = getattr(dataset, "num_classes", None)

        current_step = start_step
        try:
            for step in ProgressBar(
                list(range(start_step, self.steps)),
                desc="Algorithm Progress",
                disable=self.verbosity == 0,
                style="notebook",
            ):
                current_step = step
                step_prefix = f"[Step {step + 1}/{self.steps}]"
                if self.verbosity >= 2:
                    print(f"\n===== Step {step + 1}/{self.steps} =====")
                observer.log_step_start(step)

                batch = self._sample_batch(data=train_data, dataset=dataset, step=step)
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
                predictions = predictor.predict(
                    batch,
                    current_prompt,
                    self.task_llm,
                    verbosity=self.verbosity,
                    **self._get_algorithm_context(step),
                )
                self._record_predictions(observer=observer, predictions=predictions)
                if self.verbosity >= 2:
                    print(f"  Generated {len(predictions)} predictions")

                self._after_predict(step=step, predictions=predictions, batch=batch)
                self._record_algorithm_context(observer=observer, step=step)

                if _substep_delay > 0:
                    time.sleep(_substep_delay)

                # Step 2: Compute losses/feedback
                if self.verbosity >= 2:
                    print(f"\n{step_prefix} 2/4: Computing losses...")
                loss_context = self._build_loss_context(step=step)
                feedbacks = loss_comp.compute(
                    predictions=predictions,
                    ground_truths=batch.samples,
                    tasks=self.tasks,
                    prompt_template=current_prompt,
                    llm_pool=self.loss_llm,
                    loss_batch_size=self.loss_batch_size,
                    verbosity=self.verbosity,
                    **loss_context,
                )
                self._record_feedbacks(observer=observer, feedbacks=feedbacks)
                if self.verbosity >= 2:
                    print(f"  Computed feedbacks for {len(feedbacks)} tasks")

                if _substep_delay > 0:
                    time.sleep(_substep_delay)

                # Step 3: Compute gradients
                if self.verbosity >= 2:
                    print(f"\n{step_prefix} 3/4: Computing gradients...")
                gradient_context = self._build_gradient_context(step=step)
                gradients = grad_comp.compute(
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
                self._record_prompt_update(
                    observer=observer,
                    step=step,
                    old_prompt=current_prompt,
                    new_prompt=new_prompt,
                    meta_prompt=best_meta_prompt,
                    optimizer_response=best_raw_response,
                )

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
                    print(current_prompt.to_str())
                    print("=" * 80)

                if step % self.eval_every == 0 or step == self.steps - 1:
                    if self.verbosity >= 2:
                        print(f"\n{step_prefix} Evaluating...")
                    eval_results = self.evaluate(
                        dataset=dataset,
                        prompt=current_prompt,
                        step=step,
                    )
                    self._record_evaluation(
                        observer=observer, step=step, results=eval_results
                    )
                    if self.verbosity >= 2:
                        print(
                            f"  Evaluation complete on {len(eval_results['prompt_predictions'])} predictions"
                        )

                observer.log_step_end(step)

            observer.finalize()
            if self.verbosity >= 1:
                print(f"\nTraining complete! Results saved to: {output_dir}")
            try:
                run_logs = ObservabilityManager.read_run_logs(output_dir)
            except (IOError, FileNotFoundError, OSError) as e:
                raise IOError(
                    f"Failed to read run logs from {output_dir!r}:\n"
                    f"{format_exception_msg(e)}"
                ) from e
            return {
                "run_id": run_id,
                "run_config": run_config,
                "output_dir": output_dir,
                "final_prompt": current_prompt,
                "run_logs": run_logs,
            }
        except Exception as e:
            observer.log_error(current_step, str(e))
            raise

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
        feedbacks: Dict,
        gradients: Dict,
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
    def _after_predict(
        self,
        *,
        step: int,
        predictions: List,
        batch: Batch,
    ) -> None:
        """Hook called after Step 1 (predict).

        Override to store per-instance data needed by later steps
        (e.g. TextGrad/PE2 store predictions+ground_truths).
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
        return {
            "algorithm": self.__class__.__name__,
            "task_predictor": self.task_predictor,
            "loss_computer": self.loss_computer,
            "gradient_computer": self.gradient_computer,
            "prompt_optimizer": self.prompt_optimizer,
            "steps": self.steps,
            "batch_size": self.batch_size,
            "loss_batch_size": self.loss_batch_size,
            "gradient_batch_size": self.gradient_batch_size,
            "eval_every": self.eval_every,
            "tasks": [t.model_dump() for t in self.tasks],
            "initial_prompt": initial_prompt.to_str(),
            "start_step": start_step,
        }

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
        predictions: List,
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
    def _record_feedbacks(*, observer: ObservabilityManager, feedbacks: Dict) -> None:
        serialized = {}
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
    def _record_gradients(*, observer: ObservabilityManager, gradients: Dict) -> None:
        serialized = {}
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
        step: int,
        old_prompt: PromptTemplate,
        new_prompt: PromptTemplate,
        meta_prompt: Optional[str],
        optimizer_response: Optional[str],
    ) -> None:
        observer.write_file(
            relative_path=f"prompts/step_{step}_old.txt",
            content=old_prompt.to_str(),
        )
        observer.write_file(
            relative_path=f"prompts/step_{step}_new.txt",
            content=new_prompt.to_str(),
        )
        if meta_prompt is not None:
            observer.write_file(
                relative_path=f"prompts/step_{step}_meta_prompt.txt",
                content=meta_prompt,
            )
        if optimizer_response is not None:
            observer.write_file(
                relative_path=f"prompts/step_{step}_optimizer_response.txt",
                content=optimizer_response,
            )
        observer.record(
            key="prompt_update",
            value={
                "old_prompt_file": f"prompts/step_{step}_old.txt",
                "new_prompt_file": f"prompts/step_{step}_new.txt",
                "old_instruction": old_prompt.instruction,
                "new_instruction": new_prompt.instruction,
                "instructions_changed": new_prompt.instruction,
                "meta_prompt": meta_prompt,
                "optimizer_response": optimizer_response,
                "meta_prompt_file": f"prompts/step_{step}_meta_prompt.txt"
                if meta_prompt is not None
                else None,
                "optimizer_response_file": f"prompts/step_{step}_optimizer_response.txt"
                if optimizer_response is not None
                else None,
            },
        )

    def _record_algorithm_state(self, *, observer: ObservabilityManager) -> None:
        observer.record(
            key="algorithm_state",
            value=self._serialize_algorithm_state(),
        )

    @staticmethod
    def _record_evaluation(
        *,
        observer: ObservabilityManager,
        step: int,
        results: Dict[str, Any],
    ) -> None:
        """Flatten evaluation results into a DataFrame and write to parquet.

        This lives on the algorithm (not the observer) because it knows the
        shape of PredictionResult and DatasetSample.
        """
        prompt: str = results["task_prompt"]
        preds = results["prompt_predictions"]
        inputs = results["dataset_inputs"]

        pred_map = {p.sample_id: p for p in preds}
        input_map = {s.sample_id: s for s in inputs}

        flattened = []
        for sid, sample in input_map.items():
            pred_obj = pred_map.get(sid)
            if pred_obj is None:
                raise ValueError(f"No prediction found for sample {sid}")

            ground_truth_flat = {f"gt_{k}": v for k, v in sample.ground_truths.items()}
            pred_flat = {f"pred_{k}": v for k, v in pred_obj.task_outputs.items()}

            row = {
                "step": step,
                "sample_id": sid,
                "task_prompt": prompt,
                "inputs": sample.inputs,
                "prediction_score": pred_obj.raw_response,
            }
            row.update(ground_truth_flat)
            row.update(pred_flat)
            flattened.append(row)

        dataframe = pd.DataFrame(flattened)
        output_path = observer.write_parquet(
            relative_path=f"eval_step_{step}.parquet",
            dataframe=dataframe,
        )
        observer.record(
            key="evaluation",
            value={
                "step": step,
                "results_file": output_path,
            },
        )

    # ------------------------------------------------------------------
    # Multi-candidate optimize helper
    # ------------------------------------------------------------------
    def _run_optimize(
        self,
        *,
        optimizer: PromptOptimizer,
        gradients: Dict,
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
                if self.verbosity >= 2:
                    print(f"  Candidate {ci + 1}/{n_candidates} failed: {exc}")
                continue

        if len(candidate_prompts) == 0:
            raise RuntimeError(
                f"All {n_candidates} candidate generations failed at step {step}."
            )

        if len(candidate_prompts) == 1:
            best_idx = 0
        else:
            if self.verbosity >= 2:
                print(
                    f"  Evaluating {len(candidate_prompts)} candidates on "
                    f"{len(batch.samples)} batch samples..."
                )
            for cand in candidate_prompts:
                scores_i = self._evaluate_candidate_prompt(
                    candidate=cand,
                    batch=batch,
                    step=step,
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

        if self.verbosity >= 2:
            print(f"  Selected candidate #{best_idx + 1} of {len(candidate_prompts)}")

        return (
            candidate_prompts[best_idx],
            candidate_meta_prompts[best_idx],
            candidate_raw_responses[best_idx],
            candidate_prompts if len(candidate_scores) > 0 else None,
            candidate_scores if len(candidate_scores) > 0 else None,
        )

    def _require_input_col_labels(self) -> Dict[str, str]:
        """Return input_col_labels, raising if train() has not been called."""
        if self._input_col_labels is None:
            raise RuntimeError(
                f"{self.__class__.__name__}._input_col_labels is None. "
                f"This field is set at the start of train(). "
                f"If calling _get_algorithm_context outside of train(), "
                f"set _input_col_labels = dataset.input_col_labels first."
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

        Injects ``num_classes`` from ``self._num_classes`` when the dataset
        provides it for this task (required by metrics like LCE).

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
        num_classes = (self._num_classes or {}).get(task_name)
        if num_classes is not None:
            config["num_classes"] = num_classes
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
        predictor = TaskPredictor.of(self.task_predictor["name"])
        loss_comp = LossComputer.of(self.loss_computer["name"])
        algorithm_context = self._get_algorithm_context(step)

        predictions = predictor.predict(
            batch,
            candidate,
            self.task_llm,
            verbosity=0,
            **algorithm_context,
        )

        force_numeric_context = dict(algorithm_context)
        loss_fns = force_numeric_context.get("loss_functions", {})
        numeric_only_loss_fns = {
            k: {**v, "use_textual": False} for k, v in loss_fns.items()
        }
        force_numeric_context["loss_functions"] = numeric_only_loss_fns

        feedbacks = loss_comp.compute(
            predictions=predictions,
            ground_truths=batch.samples,
            tasks=self.tasks,
            prompt_template=candidate,
            llm_pool=None,
            loss_batch_size=self.loss_batch_size,
            verbosity=0,
            **force_numeric_context,
        )

        numeric_scores: Dict[Task, List[NumericFeedback]] = {}
        for task, fb_list in feedbacks.items():
            nfbs = [fb for fb in fb_list if isinstance(fb, NumericFeedback)]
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

        task_means = []
        for _task, feedbacks in numeric_scores.items():
            if len(feedbacks) > 0:
                task_mean = sum(fb.normalized_score for fb in feedbacks) / len(
                    feedbacks
                )
                task_means.append(task_mean)

        if len(task_means) == 0:
            return float("-inf")
        return sum(task_means) / len(task_means)

    def _sample_batch(
        self, *, data: pd.DataFrame, dataset: Dataset, step: int, full: bool = False
    ) -> Batch:
        """Sample batch from dataset.

        Args:
            data: Full dataset DataFrame
            dataset: Dataset object (for column info)
            step: Step number (used as random seed)

        Returns:
            Batch object with samples
        """
        # Shuffle with step as seed for reproducibility
        shuffled = data.sample(frac=1, random_state=step).reset_index(drop=True)
        batch_data = shuffled if full else shuffled.head(self.batch_size)

        samples = []
        for idx, row in batch_data.iterrows():
            inputs = {}
            ground_truths = {}

            # Extract input columns
            for col in dataset.input_cols:
                if col in row:
                    inputs[col] = row[col]

            # Extract ground truth columns
            for col in dataset.gt_cols:
                if col in row:
                    ground_truths[col] = row[col]

            samples.append(
                DatasetSample(
                    sample_id=f"step{step}_sample{idx}",
                    inputs=inputs,
                    ground_truths=ground_truths,
                )
            )

        return Batch(step=step, samples=samples)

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

        batch_sample_ids = {s.sample_id for s in batch.samples}

        shuffled = data.sample(frac=1, random_state=step + 10_000).reset_index(
            drop=True
        )

        demos: List[DatasetSample] = []
        for idx, row in shuffled.iterrows():
            if len(demos) >= self.num_task_demonstrations:
                break
            sample_id = f"step{step}_demo{idx}"
            if sample_id in batch_sample_ids:
                continue

            inputs = {col: row[col] for col in dataset.input_cols if col in row}
            ground_truths = {col: row[col] for col in dataset.gt_cols if col in row}
            demos.append(
                DatasetSample(
                    sample_id=sample_id,
                    inputs=inputs,
                    ground_truths=ground_truths,
                )
            )

        return demos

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
            Dict with task_prompt, prompt_predictions, dataset_inputs
        """
        # Default implementation: return empty dict
        # Subclasses can override for actual evaluation
        test_data = dataset.test()
        test_batch = self._sample_batch(
            data=test_data, dataset=dataset, step=step, full=True
        )

        predictor = TaskPredictor.of(self.task_predictor["name"])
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
            **context_kwargs,
        )

        if self.verbosity >= 2:
            print(f"Generated {len(predictions)} predictions.")

        return {
            "task_prompt": prompt.to_str(),
            "prompt_predictions": predictions,
            "dataset_inputs": test_batch.samples,
        }


class OPRO(PromptAlgorithm):
    """OPRO algorithm implementation (Yang et al., ICLR 2024).

    OPRO uses a top-k trajectory of (prompt, score) pairs to guide optimization.
    """

    loss_computer: Dict[str, Any] = Field(default_factory=lambda: {"name": "opro"})
    gradient_computer: Dict[str, Any] = Field(default_factory=lambda: {"name": "opro"})
    prompt_optimizer: Dict[str, Any] = Field(default_factory=lambda: {"name": "opro"})

    k: int = 20  # Paper default: top 20 instructions in trajectory
    task_losses: Dict[str, str] = Field(default_factory=dict)
    num_task_demonstrations: int = 3
    num_candidates: int = 8  # Paper: 8 candidates per step
    trajectory_order: Literal["worst_to_best", "best_to_worst"] = "worst_to_best"

    @classmethod
    def pre_initialize(cls, data: dict) -> None:
        """Default loss_batch_size and gradient_batch_size to batch_size.

        OPRO evaluates the entire training batch as one unit (one aggregate
        score enters the trajectory), matching GPO's behavior.
        """
        batch_size = data.get("batch_size")
        if batch_size is not None:
            if data.get("loss_batch_size") is None:
                data["loss_batch_size"] = batch_size
            if data.get("gradient_batch_size") is None:
                data["gradient_batch_size"] = batch_size

    def post_initialize(self) -> None:
        """Validate that loss and gradient batch sizes equal the training batch size.

        OPRO computes one aggregate accuracy score per instruction across the
        entire training batch.  If loss_batch_size != batch_size, the loss
        computer would produce multiple NumericFeedback objects per task,
        resulting in multiple score lines per trajectory element instead of
        one.  The paper's trajectory format is strictly one score per
        instruction (exp.tex L36, application.tex Fig 2).
        """
        if self.loss_batch_size != self.batch_size:
            raise ValueError(
                f"OPRO requires loss_batch_size == batch_size "
                f"(got loss_batch_size={self.loss_batch_size}, batch_size={self.batch_size}). "
                f"The OPRO paper computes one aggregate accuracy per instruction "
                f"over the full training batch."
            )
        if self.gradient_batch_size != self.batch_size:
            raise ValueError(
                f"OPRO requires gradient_batch_size == batch_size "
                f"(got gradient_batch_size={self.gradient_batch_size}, batch_size={self.batch_size}). "
                f"The OPRO paper evaluates the full training batch as one unit."
            )

    _trajectory: Optional[PromptTrajectory] = PrivateAttr(default=None)

    @property
    def trajectory(self) -> PromptTrajectory:
        if self._trajectory is None:
            metrics = list(dict.fromkeys(self.task_losses.values()))
            self._trajectory = PromptTrajectory(
                k=self.k,
                order=self.trajectory_order,
                metric_priority=metrics,
            )
        return self._trajectory

    def _get_algorithm_context(
        self, step: int, batch: Optional[Batch] = None
    ) -> Dict[str, Any]:
        loss_functions = {}
        for task in self.tasks:
            if task.task_name in self.task_losses:
                loss_functions[task.task_name] = self._build_loss_fn_config(
                    task_name=task.task_name,
                    use_textual=False,
                )
            else:
                raise ValueError(f"Unsupported task: {task.task_name}")
        return {
            "trajectory": self.trajectory,
            "loss_functions": loss_functions,
            "task_demonstrations": self._require_task_demonstrations(),
            "input_col_labels": self._require_input_col_labels(),
        }

    def _build_loss_fn_config(
        self,
        *,
        task_name: str,
        use_textual: bool,
    ) -> Dict[str, Any]:
        """OPRO override: inject ``decimals=0`` for integer-rounded scores.

        The OPRO paper (exp.tex L286) rounds accuracy to integers (100
        buckets), which the ablation showed outperforms coarser bucketing.
        """
        config = super()._build_loss_fn_config(
            task_name=task_name,
            use_textual=use_textual,
        )
        config["decimals"] = 0
        return config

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
        """Update OPRO trajectory with (evaluated_instructions, scores) pairs.

        The trajectory must pair instructions with the scores computed from
        evaluating those instructions.

        When multi-candidate generation is active (num_candidates > 1), ALL
        candidates and their evaluation scores are pushed to the trajectory,
        matching the OPRO paper where all 8 candidates per step enter the
        history.  The current_prompt (which was scored via Steps 1-2) is also
        added using the feedbacks from this step.
        """
        numeric_scores: Dict[str, List[NumericFeedback]] = {}
        for task, feedback_list in feedbacks.items():
            task_fbs = [fb for fb in feedback_list if isinstance(fb, NumericFeedback)]
            if len(task_fbs) > 0:
                numeric_scores[task.task_name] = task_fbs

        element = OPROTrajectoryElement(
            instructions=current_prompt.instruction,
            numeric_scores=numeric_scores,
            text_gradients=[],
        )
        self.trajectory.push(element)

        if all_candidates is not None and all_candidate_scores is not None:
            for cand, cand_scores in zip(all_candidates, all_candidate_scores):
                cand_ns: Dict[str, List[NumericFeedback]] = {
                    task.task_name: fbs for task, fbs in cand_scores.items()
                }
                cand_element = OPROTrajectoryElement(
                    instructions=cand.instruction,
                    numeric_scores=cand_ns,
                    text_gradients=[],
                )
                self.trajectory.push(cand_element)

        if self.verbosity >= 2:
            print(f"\n[OPRO Debug] Trajectory ({len(self.trajectory)}/{self.k}):")
            print(self.trajectory.get_top_k_str())

    def _serialize_algorithm_context(self, *, step: int) -> Dict[str, Any]:
        ctx: Dict[str, Any] = {
            "trajectory": self.trajectory.to_serializable_list(),
            "trajectory_k": self.trajectory.k,
            "loss_functions": {
                task.task_name: self._build_loss_fn_config(
                    task_name=task.task_name,
                    use_textual=False,
                )
                for task in self.tasks
                if task.task_name in self.task_losses
            },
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
        }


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
            from morphic.imports import optional_dependency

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

        context["input_col_labels"] = self._require_input_col_labels()

        if batch is not None:
            context["batch"] = batch

        return context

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
        """Update GPO trajectory with (evaluated_instructions, scores) pairs.

        The trajectory must pair instructions with the scores computed from
        evaluating those instructions.

        When ``trajectory_strategy="relevance"``, each element is embedded
        at push time so ``get_most_similar()`` can retrieve by cosine
        similarity later.

        When multi-candidate generation is active (num_candidates > 1), ALL
        candidates and their evaluation scores are pushed to the trajectory,
        matching the GPO paper where all candidates per step enter the history.
        The current_prompt (which was scored via Steps 1-2) is also added using
        the feedbacks from this step.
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


class TextGrad(PromptAlgorithm):
    """TextGrad algorithm implementation (Yuksekgonul et al., 2024).

    TextGrad backpropagates natural-language feedback through the computation
    graph. Each instance gets its own per-instance loss and gradient;
    gradients are concatenated (analogous to ``tg.sum``).

    Per the paper's minibatch SGD design, ``loss_batch_size`` and
    ``gradient_batch_size`` MUST both be 1.

    Multi-task strategy:
        ``"separate_tasks"``: K independent LLM calls, one per task.
        ``"combine_all_tasks"``: 1 LLM call covering all K tasks.
        Constraint: once a stage combines, all downstream must also combine.
    """

    aliases = ["text-g", "textgrad"]

    loss_computer: Dict[str, Any] = Field(default_factory=lambda: {"name": "textgrad"})
    gradient_computer: Dict[str, Any] = Field(
        default_factory=lambda: {"name": "textgrad"}
    )
    prompt_optimizer: Dict[str, Any] = Field(
        default_factory=lambda: {"name": "textgrad"}
    )

    loss_task_strategy: Literal["separate_tasks", "combine_all_tasks"] = (
        "separate_tasks"
    )
    gradient_task_strategy: Literal["separate_tasks", "combine_all_tasks"] = (
        "separate_tasks"
    )
    optimizer_task_strategy: Literal["separate_tasks", "combine_all_tasks"] = (
        "combine_all_tasks"
    )

    _previous_instructions: Optional[Dict[str, str]] = PrivateAttr(default=None)
    _last_predictions: Optional[list] = PrivateAttr(default=None)
    _last_ground_truths: Optional[list] = PrivateAttr(default=None)

    @classmethod
    def pre_initialize(cls, data: dict) -> None:
        """Auto-default loss_batch_size and gradient_batch_size to 1.

        TextGrad computes per-instance losses and per-instance backward-pass
        gradients that are concatenated via ``tg.sum``.  When the user omits
        these fields (``None``), they are filled with ``1``.
        """
        if data.get("loss_batch_size") is None:
            data["loss_batch_size"] = 1
        if data.get("gradient_batch_size") is None:
            data["gradient_batch_size"] = 1

    def post_initialize(self) -> None:
        if self.loss_batch_size != 1:
            raise ValueError(
                f"TextGrad requires loss_batch_size=1 (got {self.loss_batch_size})."
            )
        if self.gradient_batch_size != 1:
            raise ValueError(
                f"TextGrad requires gradient_batch_size=1 (got {self.gradient_batch_size})."
            )

        if self.loss_task_strategy == COMBINE_ALL_TASKS:
            if self.gradient_task_strategy != COMBINE_ALL_TASKS:
                raise ValueError(
                    f"loss_task_strategy='{COMBINE_ALL_TASKS}' produces combined "
                    f"multi-task feedback that cannot be split back into per-task "
                    f"pieces. gradient_task_strategy must also be '{COMBINE_ALL_TASKS}' "
                    f"(got '{self.gradient_task_strategy}')."
                )
        if self.gradient_task_strategy == COMBINE_ALL_TASKS:
            if self.optimizer_task_strategy != COMBINE_ALL_TASKS:
                raise ValueError(
                    f"gradient_task_strategy='{COMBINE_ALL_TASKS}' produces combined "
                    f"multi-task gradients that cannot be split back into per-task "
                    f"pieces. optimizer_task_strategy must also be '{COMBINE_ALL_TASKS}' "
                    f"(got '{self.optimizer_task_strategy}')."
                )

    def _get_algorithm_context(
        self, step: int, batch: Optional[Batch] = None
    ) -> Dict[str, Any]:
        loss_functions = {}
        for task in self.tasks:
            loss_functions[task.task_name] = {"use_textual": True}

        context: Dict[str, Any] = {
            "algorithm": "textgrad",
            "step": step,
            "loss_functions": loss_functions,
            "input_col_labels": self._require_input_col_labels(),
            "loss_task_strategy": self.loss_task_strategy,
            "gradient_task_strategy": self.gradient_task_strategy,
            "optimizer_task_strategy": self.optimizer_task_strategy,
        }

        if self._previous_instructions is not None:
            context["previous_instructions"] = self._previous_instructions

        if batch is not None:
            context["batch"] = batch

        return context

    # -- Hooks: inject predictions/ground_truths for backward pass --

    def _after_predict(
        self,
        *,
        step: int,
        predictions: List,
        batch: Batch,
    ) -> None:
        self._last_predictions = predictions
        self._last_ground_truths = batch.samples

    def _build_gradient_context(self, *, step: int) -> Dict[str, Any]:
        context = self._get_algorithm_context(step)
        context["predictions"] = self._last_predictions
        context["ground_truths"] = self._last_ground_truths
        return context

    def _build_optimizer_context(self, *, step: int, batch: Batch) -> Dict[str, Any]:
        context = self._get_algorithm_context(step=step, batch=batch)
        context["predictions"] = self._last_predictions
        context["ground_truths"] = self._last_ground_truths
        return context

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
        self._previous_instructions = new_prompt.instruction
        self._last_predictions = None
        self._last_ground_truths = None

    def _serialize_algorithm_context(self, *, step: int) -> Dict[str, Any]:
        return {
            "algorithm": "textgrad",
            "step": step,
            "loss_task_strategy": self.loss_task_strategy,
            "gradient_task_strategy": self.gradient_task_strategy,
            "optimizer_task_strategy": self.optimizer_task_strategy,
        }

    def _serialize_algorithm_state(self) -> Dict[str, Any]:
        return {"previous_instructions": self._previous_instructions}


class PE2(PromptAlgorithm):
    """PE2 algorithm implementation (Ye et al., ICLR 2024).

    PE2 uses a single "proposal model" in a multi-turn conversation to
    both analyze errors (Step 1: structured five-question reasoning) and
    generate an improved prompt (Step 2: refinement).
    """

    aliases = ["pe2"]

    loss_computer: Dict[str, Any] = Field(default_factory=lambda: {"name": "pe2"})
    gradient_computer: Dict[str, Any] = Field(default_factory=lambda: {"name": "pe2"})
    prompt_optimizer: Dict[str, Any] = Field(default_factory=lambda: {"name": "pe2"})

    task_losses: Dict[str, str] = Field(default_factory=dict)

    @classmethod
    def pre_initialize(cls, data: dict) -> None:
        """Default loss_batch_size and gradient_batch_size to batch_size."""
        batch_size = data.get("batch_size")
        if batch_size is not None:
            if data.get("loss_batch_size") is None:
                data["loss_batch_size"] = batch_size
            if data.get("gradient_batch_size") is None:
                data["gradient_batch_size"] = batch_size

    pe2_batch_size: int = 2
    max_prompt_tokens: int = 50
    step_size: Optional[int] = None

    _pe2_conversation: Optional[Dict[str, str]] = PrivateAttr(default=None)
    _previous_instructions: Optional[Dict[str, str]] = PrivateAttr(default=None)
    _last_predictions: Optional[list] = PrivateAttr(default=None)
    _last_ground_truths: Optional[list] = PrivateAttr(default=None)

    def _get_algorithm_context(
        self, step: int, batch: Optional[Batch] = None
    ) -> Dict[str, Any]:
        loss_functions = {}
        for task in self.tasks:
            if task.task_name in self.task_losses:
                loss_functions[task.task_name] = self._build_loss_fn_config(
                    task_name=task.task_name,
                    use_textual=False,
                )
            else:
                raise ValueError(f"Unsupported task: {task.task_name}")

        if self._pe2_conversation is None:
            self._pe2_conversation = {}

        context: Dict[str, Any] = {
            "algorithm": "pe2",
            "step": step,
            "loss_functions": loss_functions,
            "input_col_labels": self._require_input_col_labels(),
            "_pe2_conversation": self._pe2_conversation,
            "pe2_batch_size": self.pe2_batch_size,
            "max_prompt_tokens": self.max_prompt_tokens,
        }

        if self.step_size is not None:
            context["step_size"] = self.step_size
        if self._last_predictions is not None:
            context["predictions"] = self._last_predictions
        if self._last_ground_truths is not None:
            context["ground_truths"] = self._last_ground_truths
        if batch is not None:
            context["batch"] = batch

        return context

    # -- Hooks --

    def _after_predict(
        self,
        *,
        step: int,
        predictions: List,
        batch: Batch,
    ) -> None:
        self._last_predictions = predictions
        self._last_ground_truths = batch.samples
        self._pe2_conversation = {}

    def _build_loss_context(self, *, step: int) -> Dict[str, Any]:
        context = self._get_algorithm_context(step)
        context.pop("predictions", None)
        context.pop("ground_truths", None)
        return context

    def _build_gradient_context(self, *, step: int) -> Dict[str, Any]:
        return self._get_algorithm_context(step)

    def _build_optimizer_context(self, *, step: int, batch: Batch) -> Dict[str, Any]:
        return self._get_algorithm_context(step=step, batch=batch)

    def _build_run_config(
        self, *, initial_prompt: PromptTemplate, start_step: int
    ) -> Dict[str, Any]:
        config = super()._build_run_config(
            initial_prompt=initial_prompt,
            start_step=start_step,
        )
        config["pe2_batch_size"] = self.pe2_batch_size
        config["max_prompt_tokens"] = self.max_prompt_tokens
        config["step_size"] = self.step_size
        return config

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
        self._previous_instructions = new_prompt.instruction
        self._last_predictions = None
        self._last_ground_truths = None
        self._pe2_conversation = None

    def _serialize_algorithm_context(self, *, step: int) -> Dict[str, Any]:
        return {
            "algorithm": "pe2",
            "step": step,
            "pe2_batch_size": self.pe2_batch_size,
            "max_prompt_tokens": self.max_prompt_tokens,
        }

    def _serialize_algorithm_state(self) -> Dict[str, Any]:
        return {"previous_instructions": self._previous_instructions}
