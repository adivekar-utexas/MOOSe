"""OPRO algorithm, optimizer, gradient computer, loss computer, and trajectory element."""

from typing import Any, ClassVar, Dict, List, Literal, Optional, Union

from pydantic import Field, PrivateAttr

from ..data_structures import (
    Batch,
    DatasetSample,
    NumericFeedback,
    PredictionResult,
    Task,
    TextGradient,
    TextualFeedback,
)
from ..gradient_computer import GradientComputer
from ..loss_computer import LossComputer, TaskLevelLossComputer
from ..prompt_algorithm import PromptAlgorithm
from ..prompt_optimizer import PromptOptimizer
from ..prompt_template_utils import PromptTemplate
from ..prompt_trajectory import (
    PromptTrajectory,
    TrajectoryElement,
)
from ..types import extract_instructions_json


class OPRO(PromptAlgorithm):
    """OPRO algorithm implementation (Yang et al., ICLR 2024).

    OPRO uses a top-k trajectory of (prompt, score) pairs to guide
    optimization.  It has exactly two LLM roles: a scorer (task LLM) and
    an optimizer LLM.  There is no gradient LLM or loss LLM.

    Key paper hyperparameters:
        k: 20 (top instructions kept in trajectory)
        num_candidates: 8 (instructions generated per step)
        num_task_demonstrations: 3 (exemplars in meta-prompt)
        trajectory_order: worst_to_best (ascending, best last)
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
        score enters the trajectory).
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
        """Lazy-initialized trajectory heap.

        Uses ``task_losses`` to determine the metric priority and ``k``
        to set the bounded capacity.
        """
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
        """Build the algorithm context dict passed to all pipeline components.

        Returns:
            Dict with keys: trajectory, loss_functions, task_demonstrations.
        """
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

    def _after_feedbacks(
        self,
        *,
        step: int,
        feedbacks: Dict,
        gradients: Dict,
        current_prompt: PromptTemplate,
    ) -> None:
        """Push the current prompt's (instruction, score) to the trajectory.

        The OPRO paper seeds the trajectory with the initial instruction
        before optimization begins.  By pushing here (after the current
        prompt is scored but before the optimizer runs), the meta-prompt
        always contains at least one (instruction, score) pair, even on
        the very first step.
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

        When multi-candidate generation is active (num_candidates > 1),
        ALL candidates and their evaluation scores are pushed, matching
        the OPRO paper where all 8 candidates per step enter the history.
        """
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
        """Serialize algorithm context for observability logging.

        Returns:
            Dict with trajectory elements, trajectory capacity, loss function
            configs, and task demonstrations (when present).
        """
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
        """Serialize algorithm state for observability logging.

        Returns:
            Dict with trajectory elements, capacity info, and current size.
        """
        return {
            "trajectory": self.trajectory.to_serializable_list(),
            "trajectory_k": self.trajectory.k,
            "trajectory_size": len(self.trajectory),
            "k": self.k,
        }


class OPROOptimizer(PromptOptimizer):
    """OPRO-specific optimizer (Yang et al., ICLR 2024).

    The meta-prompt follows the paper's three-component structure:
    1. Meta-instructions telling the optimizer what to do
    2. Optimization trajectory: past (instruction, score) pairs
    3. Task exemplars: (input, ground_truth) pairs with ``<INS_task>``
       placeholders showing where each instruction will be inserted
    """

    aliases: ClassVar[List[str]] = ["opro"]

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
        """Build the OPRO meta-prompt.

        The meta-prompt has three sections (no full prompt template shown):
        1. Meta-instructions + trajectory (with ``---`` delimiters)
        2. Task exemplars with ``<INS_taskname>`` placeholders
        3. Generation instruction + JSON output format

        The trajectory order description is dynamically generated from
        ``trajectory.order``.

        Args:
            gradients: Unused by OPRO (no gradient section in meta-prompt).
            current_prompt: Current prompt template (used to extract the
                evaluation directive for exemplar formatting).
            tasks: List of tasks to generate instructions for.
            trajectory: PromptTrajectory containing past (instruction, score)
                pairs.  Required.
            task_demonstrations: List of DatasetSample exemplars.
            input_col_labels: Mapping of column names to display labels.
            **kwargs: Absorbed for interface compatibility.

        Returns:
            The complete meta-prompt string.

        Raises:
            ValueError: If trajectory is None.
        """
        if trajectory is None:
            raise ValueError("[OPROOptimizer] Missing required 'trajectory'")

        top_k_str: str = ""
        if len(trajectory) > 0:
            top_k_str = trajectory.get_top_k_str(separator="\n---\n")

        task_names: List[str] = [t.task_name for t in tasks]

        task_demos: List[Any] = (
            task_demonstrations if task_demonstrations is not None else []
        )
        col_labels: Dict[str, str] = current_prompt.input_col_labels

        evaluation_directive = current_prompt.skeleton.split("\n")[0].rstrip(".")
        demos_section = self._format_task_exemplars(
            demonstrations=task_demos,
            tasks=tasks,
            input_col_labels=col_labels,
            evaluation_directive=evaluation_directive,
        )

        if trajectory.order == "worst_to_best":
            order_description = (
                "The instructions are arranged in ascending order based on "
                "their scores, where instructions with higher scores appear last."
            )
        elif trajectory.order == "best_to_worst":
            order_description = (
                "The instructions are arranged in descending order based on "
                "their scores, where instructions with higher scores appear first."
            )
        else:
            raise ValueError(
                f"Unknown trajectory order: {trajectory.order!r}. "
                f"Must be 'worst_to_best' or 'best_to_worst'."
            )

        example_instruction = ",\n".join(
            [f'    "{tn}": "improved instruction for {tn}"' for tn in task_names]
        )

        meta_prompt = f"""Your task is to generate improved instructions for each task listed below. Below are some previous instruction sets with their scores. {order_description}

{top_k_str}
---
{demos_section}
Generate an instruction for each task that is different from all the instruction sets above and improves the performance scores. The instructions should be concise, effective, and generally applicable to all inputs.

Return ONLY a valid JSON object in this format:
{{
  "instructions": {{
{example_instruction}
  }}
}}

DO NOT include any explanations or text outside the JSON.
"""
        return meta_prompt

    def parse_meta_prompt_response(
        self,
        *,
        response: str,
        tasks: List[Task],
        **kwargs: Dict[str, Any],
    ) -> Dict[str, str]:
        """Parse the optimizer LLM response into a task -> instruction dict."""
        task_names = [t.task_name for t in tasks]
        return extract_instructions_json(response, task_names=task_names)

    @staticmethod
    def _format_task_exemplars(
        *,
        demonstrations: List[DatasetSample],
        tasks: List[Task],
        input_col_labels: Dict[str, str],
        evaluation_directive: str,
    ) -> str:
        """Format task exemplars for the OPRO meta-prompt.

        Follows the OPRO paper's exemplar structure (application.tex Fig 2)
        adapted for multi-task: each exemplar shows the input data, the
        evaluation directive with per-task ``<INS_taskname>`` placeholders
        indicating where each instruction will be inserted, and the
        expected output.

        The ``<INS_taskname>`` placeholders serve the same role as the
        paper's ``<INS>`` in ``A: <INS>``.

        Args:
            demonstrations: List of DatasetSample exemplars from training set.
            tasks: List of tasks (order is preserved in placeholder listing).
            input_col_labels: Mapping of column names to display labels.
            evaluation_directive: First line of the skeleton (e.g.
                "Evaluate the Summary of the Source Text").

        Returns:
            Formatted exemplar section string, or empty string if no
            demonstrations are provided.
        """
        if len(demonstrations) == 0:
            return ""

        task_names = [t.task_name for t in tasks]
        ins_placeholders = ", ".join(f"<INS_{tn}>" for tn in task_names)

        lines = [
            "",
            f"The following exemplars show how your instructions are applied. "
            f"You replace {ins_placeholders} in the prompt with your "
            f"instructions, then the task LLM reads the input and produces "
            f"an output. The output is correct if it matches the expected output.",
            "",
        ]
        for i, demo in enumerate(demonstrations, 1):
            lines.append(f"Exemplar {i}:")
            lines.append("  Input:")
            for col, val in demo.inputs.items():
                label = input_col_labels.get(col, col)
                lines.append(f"    {label}: {val}")
            lines.append(f"  Instructions: {evaluation_directive}")
            for tn in task_names:
                lines.append(f"    {tn}: <INS_{tn}>")
            gt_parts = []
            for task in tasks:
                gt_val = demo.ground_truths.get(task.task_name)
                if gt_val is not None:
                    gt_parts.append(f"{task.task_name}: {gt_val}")
            lines.append(f"  Expected output: {', '.join(gt_parts)}")
            lines.append("")
        return "\n".join(lines)


class OPROTrajectoryElement(TrajectoryElement):
    """OPRO trajectory element — interleaved (instruction, score) per task.

    Display format shows each task's instruction immediately followed by
    its score, matching the paper's ``text: .../score: N`` pattern adapted
    for multi-task.

    Single-task::

        coherence:
        - Instruction: Rate coherence from 1 (worst) to 5 (best).
        - Score: 33

    Multi-task::

        coherence:
        - Instruction: Rate coherence from 1 (worst) to 5 (best).
        - Score: 33
        fluency:
        - Instruction: Rate fluency from 1 (worst) to 5 (best).
        - Score: 67
    """

    def __str__(self) -> str:
        """Render as interleaved (task, instruction, score) lines."""
        lines = []

        if isinstance(self.instructions, str):
            lines.append(f"Instruction: {self.instructions}")
            for task_name, feedbacks in self.numeric_scores.items():
                for fb in feedbacks:
                    lines.append(f"Score: {fb.to_score_str()}")
        else:
            for task_name, instruction_text in self.instructions.items():
                lines.append(f"{task_name}:")
                lines.append(f"- Instruction: {instruction_text}")
                if task_name in self.numeric_scores:
                    for fb in self.numeric_scores[task_name]:
                        lines.append(f"- Score: {fb.to_score_str()}")
        return "\n".join(lines)


class OPROGradientComputer(GradientComputer):
    """OPRO gradient computer: deterministic score summary, no LLM calls.

    OPRO does not use textual gradients.  The optimizer LLM infers
    improvement direction entirely from the (prompt, score) trajectory.
    This component produces a lightweight summary for observability
    logging only; it is never included in the optimizer meta-prompt.
    """

    aliases = ["opro"]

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
        """Convert numeric feedbacks to summary gradients (no LLM calls).

        Produces one ``TextGradient`` per task containing the average
        numeric score.  The ``gradient_prompt`` is ``None`` (no LLM was
        called), which downstream components use to detect non-LLM
        gradients.

        Args:
            feedbacks: Per-task feedback lists from the loss computer.
            prompt_template: Current prompt (unused by OPRO).
            tasks: List of tasks (unused by OPRO).
            llm_pool: LLM pool (unused by OPRO; should be None).
            gradient_batch_size: Batch size (unused; OPRO aggregates all).
            verbosity: Logging verbosity level.

        Returns:
            Dict mapping each Task to a single-element list containing the
            score summary TextGradient.
        """
        result: Dict[Task, List[TextGradient]] = {}

        for task, feedback_list in feedbacks.items():
            scores = [
                fb.value for fb in feedback_list if isinstance(fb, NumericFeedback)
            ]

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


class OPROLossComputer(TaskLevelLossComputer):
    """OPRO loss computer: numeric losses only, no textual feedback.

    Inherits from ``TaskLevelLossComputer`` to reuse its batching and
    metric computation infrastructure (``batch_predictions``,
    ``compute_numeric_loss``).  Overrides ``compute`` to skip all
    textual feedback logic.
    """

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
        """Compute only numeric losses for OPRO (no LLM calls).

        OPRO uses programmatic evaluation (exact-match accuracy) as the
        sole feedback signal.  No loss LLM is used.

        Args:
            predictions: Prediction results from the task LLM.
            ground_truths: Ground truth samples from the training batch.
            tasks: Tasks to compute losses for.
            prompt_template: Current prompt template (unused by OPRO).
            llm_pool: Should be None (OPRO has no loss LLM).
            loss_batch_size: Batch size (should equal batch_size).
            verbosity: Logging verbosity level.
            loss_functions: Per-task loss config dicts.  Required.

        Returns:
            Dict mapping each Task to a list of NumericFeedback objects.

        Raises:
            ValueError: If loss_functions is None.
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

            task_batches = LossComputer.batch_predictions(
                predictions=predictions,
                ground_truths=ground_truths,
                task=task,
                batch_size=loss_batch_size,
            )

            feedbacks: List[Union[NumericFeedback, TextualFeedback]] = []
            for pred_batch, gt_batch in task_batches:
                numeric = self._compute_numeric_loss(
                    predictions=pred_batch,
                    ground_truths=gt_batch,
                    task=task,
                    loss_fn_config=loss_fn_config,
                )
                if numeric is not None:
                    feedbacks.append(numeric)

            result[task] = feedbacks

        return result
