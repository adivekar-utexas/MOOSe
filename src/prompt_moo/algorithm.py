"""
Main Algorithm Implementation: Core prompt optimization loop.

This module implements the base algorithm class and specific algorithm implementations like OPRO.
"""

import os
import time
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Union

import numpy as np
import pandas as pd
from pydantic import Field, PrivateAttr

# from tqdm import tqdm as ProgressBar
from concurry import ProgressBar
from morphic import Registry, Typed
from morphic.typed import format_exception_msg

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

    # LLM workers (Ray workers with AsyncIO pools)
    task_llm: Any
    gradient_llm: Optional[Any] = None  # For gradient computation
    optimizer_llm: Any  # For prompt optimization
    loss_llm: Optional[Any] = None  # For textual feedback

    # Training hyperparameters
    steps: int
    batch_size: int
    loss_batch_size: int
    gradient_batch_size: int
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
    # prompt is applied.  Default 0 means no demonstrations (backward compat).
    # GPO sets this to 3 following the paper.
    num_task_demonstrations: int = 0

    # Number of candidate prompts to generate per step.  When > 1, each
    # candidate is evaluated on the current batch and the one with the
    # highest direction-aware score is selected as the new prompt.  All
    # candidates (not just the winner) are passed to _update_state so
    # trajectory-based algorithms can add them all to the trajectory.
    # OPRO paper default: 8.  Other algorithms default to 1.
    num_candidates: int = 1

    # --- Set once at the start of train(), read by _get_algorithm_context ---
    # Human-readable labels for input columns, from the Dataset.
    _input_col_labels: Optional[Dict[str, str]] = None
    # (input, ground_truth) demonstrations for the optimizer meta-prompt.
    _task_demonstrations: Optional[List[DatasetSample]] = None
    # Per-task number of ordinal classes, from the Dataset.
    # Used by metrics like LCE that normalize predictions to probabilities.
    _num_classes: Optional[Dict[str, int]] = None

    def train(
        self,
        dataset: Dataset,
        initial_prompt: PromptTemplate,
        output_dir: Optional[str] = None,
        start_step: int = 0,  ## Resume from this step
    ) -> Dict[str, Any]:
        """Main training loop.

        Args:
            dataset: Dataset object with train/test data
            initial_prompt: Initial prompt template
            output_dir: Optional output directory (auto-generated if None)
            start_step: Step to start/resume training from (default: 0)

        Returns:
            Dict with final_prompt, output_dir, and run_id
        """
        # Setup observability
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Resolve substep_delay from config if not explicitly set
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

        run_config = {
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
        observer = ObservabilityManager(output_dir)
        observer.log_config(run_config)

        # Get component instances
        predictor = TaskPredictor.of(self.task_predictor["name"])
        loss_comp = LossComputer.of(self.loss_computer["name"])
        grad_comp = GradientComputer.of(self.gradient_computer["name"])
        optimizer = PromptOptimizer.of(self.prompt_optimizer["name"])

        current_prompt = initial_prompt
        train_data = dataset.train()
        self._input_col_labels = dataset.input_col_labels
        self._num_classes = dataset.num_classes

        # Control progress bar based on verbosity
        disable_progress_bar = self.verbosity == 0
        current_step = start_step
        try:
            for step in ProgressBar(
                list(range(start_step, self.steps)),
                desc="Algorithm Progress",
                disable=disable_progress_bar,
                style="notebook",
            ):
                current_step = step
                if self.verbosity >= 2:
                    print(f"\n===== Step {step + 1}/{self.steps} =====")
                observer.log_step_start(step)

                # Sample batch
                batch = self._sample_batch(data=train_data, dataset=dataset, step=step)
                observer.log_batch(batch)

                # Sample task demonstrations (excluded from batch) for optimizer context
                self._task_demonstrations = self._sample_task_demonstrations(
                    data=train_data, dataset=dataset, batch=batch, step=step,
                )

                step_prefix = f"[Step {step + 1}/{self.steps}]"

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
                observer.log_predictions(predictions)
                if self.verbosity >= 2:
                    print(f"  Generated {len(predictions)} predictions")

                # Log algorithm context used for this step
                algorithm_context = self._get_algorithm_context(step)
                observer.log_algorithm_context(algorithm_context)

                # Delay between substeps for rate limiting
                if _substep_delay > 0:
                    time.sleep(_substep_delay)

                # Step 2: Compute losses/feedback
                if self.verbosity >= 2:
                    print(f"\n{step_prefix} 2/4: Computing losses...")
                feedbacks = loss_comp.compute(
                    predictions=predictions,
                    ground_truths=batch.samples,
                    tasks=self.tasks,
                    prompt_template=current_prompt,
                    llm_pool=self.loss_llm,
                    loss_batch_size=self.loss_batch_size,
                    verbosity=self.verbosity,
                    **algorithm_context,
                )
                observer.log_feedbacks(feedbacks)
                if self.verbosity >= 2:
                    print(f"  Computed feedbacks for {len(feedbacks)} tasks")

                # Delay between substeps for rate limiting
                if _substep_delay > 0:
                    time.sleep(_substep_delay)

                # Step 3: Compute gradients
                if self.verbosity >= 2:
                    print(f"\n{step_prefix} 3/4: Computing gradients...")
                gradients = grad_comp.compute(
                    feedbacks=feedbacks,
                    prompt_template=current_prompt,
                    tasks=self.tasks,
                    llm_pool=self.gradient_llm,
                    gradient_batch_size=self.gradient_batch_size,
                    verbosity=self.verbosity,
                    **self._get_algorithm_context(step),
                )
                observer.log_gradients(gradients)
                if self.verbosity >= 2:
                    print(f"  Computed gradients for {len(gradients)} tasks")

                # Delay between substeps for rate limiting
                if _substep_delay > 0:
                    time.sleep(_substep_delay)

                # Step 4: Optimize prompt (with optional multi-candidate selection)
                if self.verbosity >= 2:
                    print(f"\n{step_prefix} 4/4: Optimizing prompt...")
                candidates_context = self._get_algorithm_context(step=step, batch=batch)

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
                            **candidates_context,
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
                            candidate=cand, batch=batch, step=step,
                        )
                        candidate_scores.append(scores_i)

                    ranking = [
                        self._candidate_ranking_score(cs) for cs in candidate_scores
                    ]
                    best_idx = int(max(range(len(ranking)), key=lambda i: ranking[i]))
                    if self.verbosity >= 2:
                        ranking_strs = [f"{r:.4f}" for r in ranking]
                        print(
                            f"  Candidate scores: [{', '.join(ranking_strs)}] "
                            f"-> best = #{best_idx + 1}"
                        )

                new_prompt = candidate_prompts[best_idx]
                observer.log_prompt_update(
                    current_prompt,
                    new_prompt,
                    meta_prompt=candidate_meta_prompts[best_idx],
                    optimizer_response=candidate_raw_responses[best_idx],
                )
                if self.verbosity >= 2:
                    print(
                        f"  Selected candidate #{best_idx + 1} "
                        f"of {len(candidate_prompts)}"
                    )

                # Update algorithm state with all candidates so trajectory-based
                # algorithms (OPRO, GPO) can add them all to the trajectory.
                self._update_state(
                    step, feedbacks, gradients, current_prompt, new_prompt,
                    all_candidates=candidate_prompts,
                    all_candidate_scores=candidate_scores,
                )
                current_prompt = new_prompt

                # Log updated algorithm state
                observer.log_algorithm_state(self._get_algorithm_state())
                if self.verbosity >= 2:
                    print("=" * 80)
                    print(current_prompt.to_str())
                    print("=" * 80)

                # Evaluate if needed
                if step % self.eval_every == 0 or step == self.steps - 1:
                    if self.verbosity >= 2:
                        print(f"\n{step_prefix} Evaluating...")
                    eval_results: Dict[str, Any] = self.evaluate(
                        dataset=dataset,
                        prompt=current_prompt,
                        step=step,
                    )
                    observer.log_evaluation(step, eval_results)
                    if self.verbosity >= 2:
                        print(
                            f"  Evaluation complete on {len(eval_results['prompt_predictions'])} predictions"
                        )

                observer.log_step_end(step)

            # Finalize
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
            raise e

    @abstractmethod
    def _get_algorithm_context(
        self, step: int, batch: Optional[Batch] = None
    ) -> Dict[str, Any]:
        """Get algorithm-specific context for components.

        Args:
            step: Current step number

        Returns:
            Dict with algorithm-specific data (e.g., trajectory, loss configs)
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
    ):
        """Update algorithm-specific state.

        Args:
            step: Current step number
            feedbacks: Feedbacks from loss computer
            gradients: Gradients from gradient computer
            current_prompt: The prompt that was evaluated this step (scores belong to this)
            new_prompt: The newly generated prompt (not yet evaluated)
            all_candidates: All candidate prompts generated this step (for multi-
                candidate algorithms that want to add all to the trajectory).
                None when num_candidates == 1.
            all_candidate_scores: Per-candidate NumericFeedback dicts, parallel
                to all_candidates.  None when num_candidates == 1 or when
                candidates were not evaluated (single candidate).
        """
        pass

    @abstractmethod
    def _get_algorithm_state(self) -> Dict[str, Any]:
        """Get current algorithm state for logging.

        Returns:
            Dict with algorithm-specific state (trajectory, previous_instructions, etc.)
        """
        pass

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
                task_mean = sum(fb.normalized_score for fb in feedbacks) / len(feedbacks)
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
        """
        if self.num_task_demonstrations <= 0:
            return []

        batch_sample_ids = {s.sample_id for s in batch.samples}

        shuffled = data.sample(frac=1, random_state=step + 10_000).reset_index(drop=True)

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
        **kwargs,
    ) -> Dict[str, Any]:
        """Evaluate prompt on test set.

        Args:
            dataset: Dataset object
            prompt: Prompt template to evaluate

        Returns:
            Dict with evaluation metrics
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

    _trajectory: Optional[PromptTrajectory] = PrivateAttr(default=None)

    @property
    def trajectory(self) -> PromptTrajectory:
        if self._trajectory is None:
            metrics = list(dict.fromkeys(self.task_losses.values()))
            self._trajectory = PromptTrajectory(
                k=self.k,
                order="worst_to_best",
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

    def _update_state(
        self,
        step: int,
        feedbacks: Dict,
        gradients: Dict,
        current_prompt: PromptTemplate,
        new_prompt: PromptTemplate,
        all_candidates: Optional[List[PromptTemplate]] = None,
        all_candidate_scores: Optional[List[Dict[Task, List[NumericFeedback]]]] = None,
    ):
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

    def _get_algorithm_state(self) -> Dict[str, Any]:
        return {"trajectory": self.trajectory, "k": self.k}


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

    k: int = 7  # Paper: "best performance when setting the length of the trajectory to 7"
    warmup_steps: int = 0
    initial_step_size: int = 25
    final_step_size: int = 5  # Paper: "reduce to approximately 20% of its maximum value"
    use_warmup: bool = False  # Paper: "the warmup strategy does not yield improvement"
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
            "use_warmup": self.use_warmup,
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
    ):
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
            print(f"\n[GPO Debug] Trajectory ({len(self.trajectory)} total, retrieving top {self.k}):")
            print(self.trajectory.get_top_k_str(limit=self.k))

    def _get_algorithm_state(self) -> Dict[str, Any]:
        """Get GPO algorithm state.

        Returns:
            Dict with trajectory and GPO-specific parameters
        """
        return {
            "trajectory": self.trajectory,
            "k": self.k,
            "warmup_steps": self.warmup_steps,
            "use_warmup": self.use_warmup,
            "initial_step_size": self.initial_step_size,
            "final_step_size": self.final_step_size,
        }


class TextGrad(PromptAlgorithm):
    """TextGrad algorithm implementation (Yuksekgonul et al., 2024).

    TextGrad backpropagates natural-language feedback through the computation
    graph: Prompt + Question -> Task LLM -> Prediction -> Evaluator -> Loss.
    Each instance in the batch gets its own per-instance loss and per-instance
    gradient; gradients are concatenated (analogous to ``tg.sum``) and the
    optimizer sees all of them when producing the updated prompt.

    Per the paper's minibatch SGD design, ``loss_batch_size`` and
    ``gradient_batch_size`` MUST both be 1 so that each instance flows through
    the backward pass independently.

    Multi-task strategy:
        Each of the three LLM-calling stages (loss, gradient, optimizer) can
        operate in one of two modes:

        ``"separate_tasks"``:
            K independent LLM calls, one per task.  Each call sees only
            that task's prediction/feedback/gradient.

        ``"combine_all_tasks"``:
            1 LLM call covering all K tasks simultaneously.  The call
            sees predictions/feedback/gradients for every task at once.

        Constraint: once a stage uses ``"combine_all_tasks"``, all
        downstream stages must also use ``"combine_all_tasks"`` (combined
        output cannot be split back into per-task pieces).

        Default: ``loss_task_strategy="separate_tasks"``,
        ``gradient_task_strategy="separate_tasks"``,
        ``optimizer_task_strategy="combine_all_tasks"`` — matching the
        current implementation where loss and gradient run per-task but
        the optimizer produces all instructions in one call.
    """

    aliases = ["text-g", "textgrad"]

    loss_computer: Dict[str, Any] = Field(default_factory=lambda: {"name": "textgrad"})
    gradient_computer: Dict[str, Any] = Field(default_factory=lambda: {"name": "textgrad"})
    prompt_optimizer: Dict[str, Any] = Field(default_factory=lambda: {"name": "textgrad"})

    loss_task_strategy: Literal["separate_tasks", "combine_all_tasks"] = "separate_tasks"
    gradient_task_strategy: Literal["separate_tasks", "combine_all_tasks"] = "separate_tasks"
    optimizer_task_strategy: Literal["separate_tasks", "combine_all_tasks"] = "combine_all_tasks"

    _previous_instructions: Optional[Dict[str, str]] = PrivateAttr(default=None)
    _last_predictions: Optional[list] = PrivateAttr(default=None)
    _last_ground_truths: Optional[list] = PrivateAttr(default=None)

    def post_initialize(self) -> None:
        """Enforce per-instance batch sizes and validate multi-task strategy.

        The original TextGrad paper (Yuksekgonul et al., 2024) computes
        per-instance losses and per-instance backward-pass gradients that are
        then concatenated via ``tg.sum``.  Aggregating multiple samples into a
        single loss or gradient prompt violates this design.

        Multi-task strategy validation: once a stage combines all tasks,
        all downstream stages must also combine (combined output cannot be
        split back into per-task pieces).
        """
        if self.loss_batch_size != 1:
            raise ValueError(
                f"TextGrad requires loss_batch_size=1 (got {self.loss_batch_size}). "
                f"Each instance must receive its own loss evaluation, matching "
                f"the paper's per-instance evaluator calls concatenated via tg.sum."
            )
        if self.gradient_batch_size != 1:
            raise ValueError(
                f"TextGrad requires gradient_batch_size=1 (got {self.gradient_batch_size}). "
                f"Each instance must receive its own backward-pass gradient via "
                f"the ∇_LLM(variable, successor, ∂L/∂successor) operator."
            )

        _COMBINE = "combine_all_tasks"
        _SEPARATE = "separate_tasks"

        if self.loss_task_strategy == _COMBINE:
            if self.gradient_task_strategy != _COMBINE:
                raise ValueError(
                    f"loss_task_strategy='{COMBINE_ALL_TASKS}' produces combined "
                    f"multi-task feedback that cannot be split back into per-task "
                    f"pieces. gradient_task_strategy must also be '{COMBINE_ALL_TASKS}' "
                    f"(got '{self.gradient_task_strategy}')."
                )
        if self.gradient_task_strategy == _COMBINE:
            if self.optimizer_task_strategy != _COMBINE:
                raise ValueError(
                    f"gradient_task_strategy='{COMBINE_ALL_TASKS}' produces combined "
                    f"multi-task gradients that cannot be split back into per-task "
                    f"pieces. optimizer_task_strategy must also be '{COMBINE_ALL_TASKS}' "
                    f"(got '{self.optimizer_task_strategy}')."
                )

    def train(
        self,
        dataset: Dataset,
        initial_prompt: PromptTemplate,
        output_dir: Optional[str] = None,
        start_step: int = 0,
    ) -> Dict[str, Any]:
        """Override train to inject per-instance data into the algorithm context.

        TextGrad needs predictions and ground_truths in the algorithm context
        so the gradient computer can include per-instance <LM_INPUT>/<LM_OUTPUT>
        in the backward prompt. We store them after Step 1 and clear after Step 4.
        """
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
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

        run_config = {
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
        observer = ObservabilityManager(output_dir)
        observer.log_config(run_config)

        predictor = TaskPredictor.of(self.task_predictor["name"])
        loss_comp = LossComputer.of(self.loss_computer["name"])
        grad_comp = GradientComputer.of(self.gradient_computer["name"])
        optimizer = PromptOptimizer.of(self.prompt_optimizer["name"])

        current_prompt = initial_prompt
        train_data = dataset.train()
        self._input_col_labels = dataset.input_col_labels
        self._num_classes = dataset.num_classes

        disable_progress_bar = self.verbosity == 0
        current_step = start_step
        try:
            for step in ProgressBar(
                list(range(start_step, self.steps)),
                desc="TextGrad Progress",
                disable=disable_progress_bar,
                style="notebook",
            ):
                current_step = step
                if self.verbosity >= 2:
                    print(f"\n===== Step {step + 1}/{self.steps} =====")
                observer.log_step_start(step)

                batch = self._sample_batch(data=train_data, dataset=dataset, step=step)
                observer.log_batch(batch)
                step_prefix = f"[Step {step + 1}/{self.steps}]"

                # Step 1: Predict
                if self.verbosity >= 2:
                    print(f"\n{step_prefix} 1/4: Predicting...")
                predictions = predictor.predict(
                    batch,
                    current_prompt,
                    self.task_llm,
                    verbosity=self.verbosity,
                    input_col_labels=dataset.input_col_labels,
                )
                observer.log_predictions(predictions)

                # Store predictions + ground truths so _get_algorithm_context
                # exposes them to the gradient computer and optimizer.
                self._last_predictions = predictions
                self._last_ground_truths = batch.samples

                algorithm_context = self._get_algorithm_context(step)
                observer.log_algorithm_context(algorithm_context)

                if _substep_delay > 0:
                    time.sleep(_substep_delay)

                # Step 2: Compute losses
                if self.verbosity >= 2:
                    print(f"\n{step_prefix} 2/4: Computing losses...")
                feedbacks = loss_comp.compute(
                    predictions=predictions,
                    ground_truths=batch.samples,
                    tasks=self.tasks,
                    prompt_template=current_prompt,
                    llm_pool=self.loss_llm,
                    loss_batch_size=self.loss_batch_size,
                    verbosity=self.verbosity,
                    **algorithm_context,
                )
                observer.log_feedbacks(feedbacks)

                if _substep_delay > 0:
                    time.sleep(_substep_delay)

                # Step 3: Compute gradients -- TextGrad needs per-instance
                # predictions and ground_truths in the backward pass.
                if self.verbosity >= 2:
                    print(f"\n{step_prefix} 3/4: Computing gradients...")
                grad_context = self._get_algorithm_context(step)
                grad_context["predictions"] = self._last_predictions
                grad_context["ground_truths"] = self._last_ground_truths
                gradients = grad_comp.compute(
                    feedbacks=feedbacks,
                    prompt_template=current_prompt,
                    tasks=self.tasks,
                    llm_pool=self.gradient_llm,
                    gradient_batch_size=self.gradient_batch_size,
                    verbosity=self.verbosity,
                    **grad_context,
                )
                observer.log_gradients(gradients)

                if _substep_delay > 0:
                    time.sleep(_substep_delay)

                # Step 4: Optimize prompt -- also needs predictions/ground_truths
                # for the <CONTEXT> block in the TGD.step prompt.
                if self.verbosity >= 2:
                    print(f"\n{step_prefix} 4/4: Optimizing prompt...")
                opt_context = self._get_algorithm_context(step=step, batch=batch)
                opt_context["predictions"] = self._last_predictions
                opt_context["ground_truths"] = self._last_ground_truths
                optimizer_result = optimizer.optimize(
                    gradients,
                    current_prompt,
                    self.tasks,
                    self.optimizer_llm,
                    verbosity=self.verbosity,
                    **opt_context,
                )
                new_prompt = optimizer_result.new_prompt
                observer.log_prompt_update(
                    current_prompt,
                    new_prompt,
                    meta_prompt=optimizer_result.meta_prompt,
                    optimizer_response=optimizer_result.raw_response,
                )

                self._update_state(step, feedbacks, gradients, current_prompt, new_prompt)
                current_prompt = new_prompt

                observer.log_algorithm_state(self._get_algorithm_state())

                if step % self.eval_every == 0 or step == self.steps - 1:
                    if self.verbosity >= 2:
                        print(f"\n{step_prefix} Evaluating...")
                    eval_results: Dict[str, Any] = self.evaluate(
                        dataset=dataset,
                        prompt=current_prompt,
                        step=step,
                    )
                    observer.log_evaluation(step, eval_results)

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
            raise e

    def _get_algorithm_context(
        self, step: int, batch: Optional[Batch] = None
    ) -> Dict[str, Any]:
        loss_functions = {}
        for task in self.tasks:
            loss_functions[task.task_name] = {
                "use_textual": True,
            }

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

    def _update_state(
        self,
        step: int,
        feedbacks: Dict,
        gradients: Dict,
        current_prompt: PromptTemplate,
        new_prompt: PromptTemplate,
        all_candidates: Optional[List[PromptTemplate]] = None,
        all_candidate_scores: Optional[List[Dict[Task, List[NumericFeedback]]]] = None,
    ):
        instructions = new_prompt.instruction
        self._previous_instructions = instructions
        self._last_predictions = None
        self._last_ground_truths = None

    def _get_algorithm_state(self) -> Dict[str, Any]:
        return {
            "previous_instructions": self._previous_instructions,
        }


class PE2(PromptAlgorithm):
    """PE2 algorithm implementation (Ye et al., ICLR 2024).

    PE2 uses a single "proposal model" in a multi-turn conversation to
    both analyze errors (Step 1: structured five-question reasoning) and
    generate an improved prompt (Step 2: refinement).

    Key differences from GPO/TextGrad:
    - The gradient and optimizer steps share conversation context
    - The gradient step sees raw predictions + ground truths (not loss feedback)
    - No trajectory is maintained (the default PE2 does not use momentum)
    - A single proposal LLM serves as both gradient_llm and optimizer_llm
    """

    aliases = ["pe2"]

    loss_computer: Dict[str, Any] = Field(default_factory=lambda: {"name": "pe2"})
    gradient_computer: Dict[str, Any] = Field(default_factory=lambda: {"name": "pe2"})
    prompt_optimizer: Dict[str, Any] = Field(default_factory=lambda: {"name": "pe2"})

    task_losses: Dict[str, str] = Field(default_factory=dict)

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

    def train(
        self,
        dataset: Dataset,
        initial_prompt: PromptTemplate,
        output_dir: Optional[str] = None,
        start_step: int = 0,
    ) -> Dict[str, Any]:
        """Override train to inject predictions/ground_truths into the
        algorithm context before the gradient step.
        """
        from datetime import datetime

        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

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

        run_config = {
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
            "pe2_batch_size": self.pe2_batch_size,
            "max_prompt_tokens": self.max_prompt_tokens,
            "step_size": self.step_size,
        }
        from .observability import ObservabilityManager

        observer = ObservabilityManager(output_dir)
        observer.log_config(run_config)

        predictor = TaskPredictor.of(self.task_predictor["name"])
        loss_comp = LossComputer.of(self.loss_computer["name"])
        grad_comp = GradientComputer.of(self.gradient_computer["name"])
        optimizer = PromptOptimizer.of(self.prompt_optimizer["name"])

        current_prompt = initial_prompt
        train_data = dataset.train()
        self._input_col_labels = dataset.input_col_labels
        self._num_classes = dataset.num_classes

        disable_progress_bar = self.verbosity == 0
        current_step = start_step
        try:
            for step in ProgressBar(
                list(range(start_step, self.steps)),
                desc="PE2 Progress",
                disable=disable_progress_bar,
                style="notebook",
            ):
                current_step = step
                if self.verbosity >= 2:
                    print(f"\n===== Step {step + 1}/{self.steps} =====")
                observer.log_step_start(step)

                batch = self._sample_batch(data=train_data, dataset=dataset, step=step)
                observer.log_batch(batch)

                step_prefix = f"[Step {step + 1}/{self.steps}]"

                # Step 1: Predict
                if self.verbosity >= 2:
                    print(f"\n{step_prefix} 1/4: Predicting...")
                predictions = predictor.predict(
                    batch,
                    current_prompt,
                    self.task_llm,
                    verbosity=self.verbosity,
                    input_col_labels=dataset.input_col_labels,
                )
                observer.log_predictions(predictions)

                self._last_predictions = predictions
                self._last_ground_truths = batch.samples
                self._pe2_conversation = {}

                algorithm_context = self._get_algorithm_context(step)
                observer.log_algorithm_context(algorithm_context)

                if _substep_delay > 0:
                    import time
                    time.sleep(_substep_delay)

                # Step 2: Compute losses (numeric only for PE2)
                if self.verbosity >= 2:
                    print(f"\n{step_prefix} 2/4: Computing losses...")
                loss_context = {
                    k: v for k, v in algorithm_context.items()
                    if k not in ("predictions", "ground_truths")
                }
                feedbacks = loss_comp.compute(
                    predictions=predictions,
                    ground_truths=batch.samples,
                    tasks=self.tasks,
                    prompt_template=current_prompt,
                    llm_pool=None,
                    loss_batch_size=self.loss_batch_size,
                    verbosity=self.verbosity,
                    **loss_context,
                )
                observer.log_feedbacks(feedbacks)

                if _substep_delay > 0:
                    import time
                    time.sleep(_substep_delay)

                # Step 3: Compute gradients (PE2 Step 1: structured reasoning)
                if self.verbosity >= 2:
                    print(f"\n{step_prefix} 3/4: PE2 Step 1 reasoning...")

                proposal_llm = self.gradient_llm or self.optimizer_llm
                gradients = grad_comp.compute(
                    feedbacks=feedbacks,
                    prompt_template=current_prompt,
                    tasks=self.tasks,
                    llm_pool=proposal_llm,
                    gradient_batch_size=self.gradient_batch_size,
                    verbosity=self.verbosity,
                    **algorithm_context,
                )
                observer.log_gradients(gradients)

                if _substep_delay > 0:
                    import time
                    time.sleep(_substep_delay)

                # Step 4: Optimize prompt (PE2 Step 2: refinement)
                if self.verbosity >= 2:
                    print(f"\n{step_prefix} 4/4: PE2 Step 2 refinement...")
                candidates_context = self._get_algorithm_context(step=step, batch=batch)
                optimizer_result = optimizer.optimize(
                    gradients,
                    current_prompt,
                    self.tasks,
                    self.optimizer_llm,
                    verbosity=self.verbosity,
                    **candidates_context,
                )
                new_prompt = optimizer_result.new_prompt
                observer.log_prompt_update(
                    current_prompt,
                    new_prompt,
                    meta_prompt=optimizer_result.meta_prompt,
                    optimizer_response=optimizer_result.raw_response,
                )

                self._update_state(step, feedbacks, gradients, current_prompt, new_prompt)
                current_prompt = new_prompt

                observer.log_algorithm_state(self._get_algorithm_state())

                if step % self.eval_every == 0 or step == self.steps - 1:
                    if self.verbosity >= 2:
                        print(f"\n{step_prefix} Evaluating...")
                    eval_results: Dict[str, Any] = self.evaluate(
                        dataset=dataset,
                        prompt=current_prompt,
                        step=step,
                    )
                    observer.log_evaluation(step, eval_results)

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
            raise e

    def _update_state(
        self,
        step: int,
        feedbacks: Dict,
        gradients: Dict,
        current_prompt: PromptTemplate,
        new_prompt: PromptTemplate,
        all_candidates: Optional[List[PromptTemplate]] = None,
        all_candidate_scores: Optional[List[Dict[Task, List[NumericFeedback]]]] = None,
    ):
        instructions = new_prompt.instruction
        self._previous_instructions = instructions
        self._last_predictions = None
        self._last_ground_truths = None
        self._pe2_conversation = None

    def _get_algorithm_state(self) -> Dict[str, Any]:
        return {
            "previous_instructions": self._previous_instructions,
        }
