"""
Main Algorithm Implementation: Core prompt optimization loop.

This module implements the base algorithm class and specific algorithm implementations like OPRO.
"""

import os
import time
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
from pydantic import Field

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
)
from .task_predictor import TaskPredictor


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
                    input_col_labels=dataset.input_col_labels,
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

                # Step 4: Optimize prompt
                if self.verbosity >= 2:
                    print(f"\n{step_prefix} 4/4: Optimizing prompt...")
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
                if self.verbosity >= 2:
                    print("  Generated new prompt")

                # Update algorithm state
                self._update_state(step, feedbacks, gradients, new_prompt)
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
        self, step: int, feedbacks: Dict, gradients: Dict, new_prompt: PromptTemplate
    ):
        """Update algorithm-specific state.

        Args:
            step: Current step number
            feedbacks: Feedbacks from loss computer
            gradients: Gradients from gradient computer
            new_prompt: New prompt template
        """
        pass

    @abstractmethod
    def _get_algorithm_state(self) -> Dict[str, Any]:
        """Get current algorithm state for logging.

        Returns:
            Dict with algorithm-specific state (trajectory, previous_instructions, etc.)
        """
        pass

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
            input_col_labels=dataset.input_col_labels,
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
    """OPRO algorithm implementation.

    OPRO uses a top-k trajectory of (prompt, score) pairs to guide optimization.
    """

    # Component configuration (will be dicts with "name" key)
    loss_computer: Dict[str, Any] = Field(default_factory=lambda: {"name": "opro"})
    gradient_computer: Dict[str, Any] = Field(default_factory=lambda: {"name": "opro"})
    prompt_optimizer: Dict[str, Any] = Field(default_factory=lambda: {"name": "opro"})

    # OPRO-specific parameters
    k: int = 3  # Top-k tracking
    task_losses: Dict[str, str] = Field(default_factory=dict)  # Map of task_name -> metric_name

    # Trajectory tracking (initialized lazily)
    _trajectory: Optional[PromptTrajectory] = None

    @property
    def trajectory(self) -> PromptTrajectory:
        """Get or create trajectory."""
        if self._trajectory is None:
            self._trajectory = PromptTrajectory(k=self.k)
        return self._trajectory

    def _get_algorithm_context(
        self, step: int, batch: Optional[Batch] = None
    ) -> Dict[str, Any]:
        """Get OPRO-specific context.

        Args:
            step: Current step number

        Returns:
            Dict with trajectory and loss_functions config
        """
        # Build loss functions config
        loss_functions = {}
        for task in self.tasks:
            if task.task_name in self.task_losses:
                loss_functions[task.task_name] = {
                    "metric": self.task_losses[task.task_name],
                    "use_textual": False,  # OPRO doesn't use textual feedback
                }
            else:
                raise ValueError(f"Unsupported task: {task.task_name}")
        return {"trajectory": self.trajectory, "loss_functions": loss_functions}

    def _update_state(
        self, step: int, feedbacks: Dict, gradients: Dict, new_prompt: PromptTemplate
    ):
        """Update OPRO trajectory.

        Args:
            step: Current step number
            feedbacks: Feedbacks from loss computer
            gradients: Gradients from gradient computer
            new_prompt: New prompt template
        """
        # Extract scores from feedbacks - AVERAGE scores per metric across batches
        scores = {}
        score_counts = {}  # Track count for averaging
        for task, feedback_list in feedbacks.items():
            if task.task_name not in scores:
                scores[task.task_name] = {}
                score_counts[task.task_name] = {}
            for fb in feedback_list:
                if isinstance(fb, NumericFeedback):
                    metric = fb.metric_name
                    if metric not in scores[task.task_name]:
                        scores[task.task_name][metric] = 0.0
                        score_counts[task.task_name][metric] = 0
                    scores[task.task_name][metric] += fb.value
                    score_counts[task.task_name][metric] += 1

        # Compute averages
        for task_name in scores:
            for metric in scores[task_name]:
                count = score_counts[task_name][metric]
                if count > 0:
                    scores[task_name][metric] /= count

        # Extract grads text
        grads = {}
        # for task, grad_list in gradients.items():
        #     grads[task.task_name] = " ".join(g.gradient_text for g in grad_list)
        for task_name, task_scores in scores.items():
            metric_strs = [
                f"{metric}: {value:.4f}" for metric, value in task_scores.items()
            ]
            grads[task_name] = ", ".join(metric_strs)

        # Extract instructions
        instructions = new_prompt.instruction

        # Build loss_fns dict for TrajectoryElement (simplified - just metadata)
        loss_fns = {}
        for task in self.tasks:
            if task.task_name in self.task_losses:
                metric = self.task_losses[task.task_name]
                loss_type = "max" if metric.lower() in ["accuracy", "f1"] else "min"
                loss_fns[task.task_name] = {
                    "metric": metric,
                    "type": loss_type,
                }
            else:
                raise ValueError(f"Unsupported task: {task.task_name}")

        # Create trajectory element
        element = OPROTrajectoryElement(
            loss_fns=loss_fns, scores=scores, grads=grads, instructions=instructions
        )
        self.trajectory.push(element)

        # Debug output when verbosity >= 2
        if self.verbosity >= 2:
            top_k_str = self.trajectory.get_top_k_str()
            print(
                f"\\n[OPRO Debug] Trajectory top-k string length: {len(top_k_str)} chars"
            )
            print(
                f"[OPRO Debug] Trajectory element count: {len(self.trajectory)}/{self.k}"
            )
            print("[OPRO Debug] Top-k string:")
            print(top_k_str)

    def _get_algorithm_state(self) -> Dict[str, Any]:
        """Get OPRO algorithm state.

        Returns:
            Dict with trajectory state
        """
        return {
            "trajectory": self.trajectory,
            "k": self.k,
        }


class GPO(PromptAlgorithm):
    """GPO algorithm implementation (Tang et al., AAAI 2025).

    Faithful to the paper: by default GPO uses only deterministic numeric
    scoring (no Loss LLM, no Gradient LLM).  The optimizer LLM sees the
    trajectory of (prompt, score) pairs, the current prompt template, and
    a cosine-decay edit distance constraint.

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

    # Paper-faithful default: no LLM-generated textual feedback or gradients.
    # Set True to enable the hybrid mode (Loss LLM + Gradient LLM).
    use_textual_feedback: bool = False

    # Trajectory
    _trajectory: Optional[PromptTrajectory] = None

    @property
    def trajectory(self) -> PromptTrajectory:
        """Get or create trajectory."""
        if self._trajectory is None:
            self._trajectory = PromptTrajectory(k=self.k)
        return self._trajectory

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
                loss_functions[task.task_name] = {
                    "metric": self.task_losses[task.task_name],
                    "use_textual": self.use_textual_feedback,
                }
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
        }

        task_demonstrations = getattr(self, "_task_demonstrations", None)
        if task_demonstrations is not None and len(task_demonstrations) > 0:
            context["task_demonstrations"] = task_demonstrations

        if batch is not None:
            context["batch"] = batch

        return context

    def _update_state(
        self, step: int, feedbacks: Dict, gradients: Dict, new_prompt: PromptTemplate
    ):
        """Update GPO trajectory after each step.

        Paper-faithful mode (use_textual_feedback=False): stores only
        (instructions, scores) in the trajectory, matching the GPO paper's
        meta-prompt which shows only (Prompt, Score) pairs.

        Hybrid mode (use_textual_feedback=True): additionally stores
        textual gradients in the trajectory for gradient conflict analysis.
        """
        scores = {}
        score_counts = {}
        for task, feedback_list in feedbacks.items():
            if task.task_name not in scores:
                scores[task.task_name] = {}
                score_counts[task.task_name] = {}
            for fb in feedback_list:
                if isinstance(fb, NumericFeedback):
                    metric = fb.metric_name
                    if metric not in scores[task.task_name]:
                        scores[task.task_name][metric] = 0.0
                        score_counts[task.task_name][metric] = 0
                    scores[task.task_name][metric] += fb.value
                    score_counts[task.task_name][metric] += 1

        for task_name in scores:
            for metric in scores[task_name]:
                count = score_counts[task_name][metric]
                if count > 0:
                    scores[task_name][metric] /= count

        # Deterministic score summary (like OPRO) — no LLM-generated text
        grads = {}
        for task_name, task_scores in scores.items():
            metric_strs = [
                f"{metric}: {value:.4f}" for metric, value in task_scores.items()
            ]
            grads[task_name] = ", ".join(metric_strs)

        instructions = new_prompt.instruction

        loss_fns = {}
        for task in self.tasks:
            if task.task_name in self.task_losses:
                metric = self.task_losses[task.task_name]
                loss_type = "max" if metric.lower() in ["accuracy", "f1"] else "min"
                loss_fns[task.task_name] = {"metric": metric, "type": loss_type}
            else:
                raise ValueError(f"Unsupported task: {task.task_name}")

        # Only store textual gradients in the trajectory when hybrid mode is on
        text_grads_list: List[str] = []
        numerical_summary: Optional[str] = None
        if self.use_textual_feedback:
            for task, grad_list in gradients.items():
                text_grads_list.extend([g.gradient_text for g in grad_list])
                task_scores = scores.get(task.task_name, {})
                numerical_summary = ", ".join(
                    f"{m}: {v:.4f}" for m, v in task_scores.items()
                )

        element = GPOTrajectoryElement(
            loss_fns=loss_fns,
            scores=scores,
            grads=grads,
            instructions=instructions,
            text_grads=text_grads_list if len(text_grads_list) > 0 else None,
            numerical_grads=numerical_summary,
        )
        self.trajectory.push(element)

        if self.verbosity >= 2:
            top_k_str = self.trajectory.get_top_k_str()
            print(
                f"\\n[GPO Debug] Trajectory top-k string length: {len(top_k_str)} chars"
            )
            print(
                f"[GPO Debug] Trajectory element count: {len(self.trajectory)}/{self.k}"
            )
            print("[GPO Debug] Top-k string:")
            print(top_k_str)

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
    """

    aliases = ["text-g", "textgrad"]

    loss_computer: Dict[str, Any] = Field(default_factory=lambda: {"name": "textgrad"})
    gradient_computer: Dict[str, Any] = Field(default_factory=lambda: {"name": "textgrad"})
    prompt_optimizer: Dict[str, Any] = Field(default_factory=lambda: {"name": "textgrad"})

    _previous_instructions: Optional[Dict[str, str]] = None
    _last_predictions: Optional[list] = None
    _last_ground_truths: Optional[list] = None

    def train(
        self,
        dataset: Dataset,
        initial_prompt: PromptTemplate,
        output_dir: Optional[str] = None,
        start_step: int = 0,
    ) -> Dict[str, Any]:
        """Override train to validate batch sizes and inject per-instance data.

        TextGrad needs predictions and ground_truths in the algorithm context
        so the gradient computer can include per-instance <LM_INPUT>/<LM_OUTPUT>
        in the backward prompt. We store them after Step 1 and clear after Step 4.
        """
        if self.loss_batch_size != 1:
            raise ValueError(
                f"TextGrad requires loss_batch_size=1 (got {self.loss_batch_size}). "
                f"The original TextGrad paper (Yuksekgonul et al., 2024) computes "
                f"per-instance losses that are concatenated via tg.sum; aggregating "
                f"multiple samples into a single loss prompt violates this design."
            )
        if self.gradient_batch_size != 1:
            raise ValueError(
                f"TextGrad requires gradient_batch_size=1 (got {self.gradient_batch_size}). "
                f"The original TextGrad paper computes per-instance gradients using "
                f"the backward operator ∇_LLM(variable, successor, ∂L/∂successor); "
                f"aggregating feedbacks before gradient computation loses the "
                f"per-instance context required by this operator."
            )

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

                self._update_state(step, feedbacks, gradients, new_prompt)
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
        }

        if self._previous_instructions is not None:
            context["previous_instructions"] = self._previous_instructions

        if batch is not None:
            context["batch"] = batch

        return context

    def _update_state(
        self, step: int, feedbacks: Dict, gradients: Dict, new_prompt: PromptTemplate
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

    _pe2_conversation: Optional[Dict[str, str]] = None
    _previous_instructions: Optional[Dict[str, str]] = None
    _last_predictions: Optional[list] = None
    _last_ground_truths: Optional[list] = None

    def _get_algorithm_context(
        self, step: int, batch: Optional[Batch] = None
    ) -> Dict[str, Any]:
        loss_functions = {}
        for task in self.tasks:
            if task.task_name in self.task_losses:
                loss_functions[task.task_name] = {
                    "metric": self.task_losses[task.task_name],
                    "use_textual": False,
                }
            else:
                raise ValueError(f"Unsupported task: {task.task_name}")

        if self._pe2_conversation is None:
            self._pe2_conversation = {}

        context: Dict[str, Any] = {
            "algorithm": "pe2",
            "step": step,
            "loss_functions": loss_functions,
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
                feedbacks = loss_comp.compute(
                    predictions=predictions,
                    ground_truths=batch.samples,
                    tasks=self.tasks,
                    llm_pool=None,
                    loss_batch_size=self.loss_batch_size,
                    verbosity=self.verbosity,
                    **algorithm_context,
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

                self._update_state(step, feedbacks, gradients, new_prompt)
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
        self, step: int, feedbacks: Dict, gradients: Dict, new_prompt: PromptTemplate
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
