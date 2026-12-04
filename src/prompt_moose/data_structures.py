"""
Immutable data structures for prompt optimization framework.

All classes use Morphic's Typed pattern for immutability and validation.

This module contains:
- Task: Represents an evaluation task
- TaskInstruction: Per-task instruction text plus label-level criteria
- DatasetSample: Single sample from dataset
- Batch: Collection of samples for one optimization step
- PredictionResult: LLM prediction result for a sample
- NumericFeedback: Numeric loss/score for evaluation
- TextualFeedback: Textual description of errors/issues
- CombinedFeedback: Combined numeric and textual feedback (for GPO)
- TextGradient: Suggested improvement direction for prompt
- OptimizerResult: Result from prompt optimizer
"""

from typing import TYPE_CHECKING, Any, Dict, List, Optional

from morphic import Typed
from pydantic import Field, PrivateAttr, model_validator

from .context_manager import SingleRunContext
from .metrics import Metric

if TYPE_CHECKING:
    # prompt_template imports this module, so OptimizerResult's PromptTemplate
    # annotation is resolved by OptimizerResult.model_rebuild in prompt_template.
    from .prompt_template import PromptTemplate


class Task(Typed):  # Subclassing Typed makes Task immutable
    """Represents an evaluation task with name, description, and instruction.

    This is an immutable data container - once created, fields cannot be modified.

    Task equality and hashing is based on task_name only, so tasks with the
    same name are considered equal even if their instructions differ.

    Attributes:
        task_name: Human-readable name of the task (used for hashing)
        task_description: Description of what the task does
        task_instruction: Initial instruction for the task
        gt_col: Column name in the dataset DataFrame containing ground truth values
    """

    task_name: str
    task_description: str
    task_instruction: str = ""
    gt_col: str  # Dataset column name for ground truth

    def __hash__(self) -> int:
        """Hash based on task_name only."""
        return hash(self.task_name)

    def __eq__(self, other: Any) -> bool:
        """Equality based on task_name only."""
        if not isinstance(other, Task):
            return False
        return self.task_name == other.task_name

    def __str__(self) -> str:
        return f"Task name: {self.task_name}\nTask description: {self.task_description}\nTask instruction: {self.task_instruction}"


class TaskInstruction(Typed):
    """One task's optimizable instruction in the decision-model question shape.

    Mirrors a LiteLLM decisions question minus ``type``: ``instructions`` is
    the task-level text and ``criteria`` maps each frozen label (from the
    task's output spec or label mapping) to an optional one-line description.
    Decision task models receive it directly as ``questions[task]``; vanilla
    LLMs receive ``flatten()``.

    A plain string coerces to ``TaskInstruction(instructions=text)`` with no
    criteria (the vanilla prompt form); ``PromptTemplate`` then fills in the
    frozen labels with ``None`` descriptions.

    Attributes:
        instructions: Task-level instruction text.
        criteria: Ordered ``{label: description}``; ``None`` when the
            instruction already covers the label.
    """

    instructions: str
    criteria: Dict[str, Optional[str]] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _coerce_plain_text(cls, data: Any) -> Any:
        if isinstance(data, str):
            return {"instructions": data}
        return data

    def flatten(self) -> str:
        """Vanilla-LLM rendering: the instruction, then one indented line per described label.

        Labels whose description is ``None`` are omitted, so an instruction
        without descriptions renders exactly as its ``instructions`` text.
        """
        described: List[str] = [
            f"    - {label}: {description}"
            for label, description in self.criteria.items()
            if description is not None
        ]
        if len(described) == 0:
            return self.instructions
        return "\n".join([self.instructions, *described])


# ---------------------------------------------------------------------------
#  EvoPrompt Data Structures
# --------------------------------------------------------------------------
class EvoPromptPopulationMember(Typed):
    """A single member of the EvoPrompt evolutionary population.

    Modelled after ``GEPANode``: stores the full ``PromptTemplate``, a
    list of per-objective ``Metric`` instances, and an aggregate fitness
    score.  Each entry in ``performance_list`` is a ``Metric`` subclass
    instance (e.g. ``Accuracy(value=0.85)``) carrying its own
    ``optimization_direction`` and ``normalized_score``.

    Purpose
    -------
    - Persist a prompt candidate together with its evaluated objective metrics.
    - Cache per-objective ``Metric`` results so repeated evaluations are avoided.
    - Provide the fitness scalar needed by selection operators.

    Parameters
    ----------
    member_id:
        Unique identifier within the population.
    prompt_template:
        The full prompt (skeleton + instruction) for this candidate.
    performance_list:
        Per-objective (per-task) ``Metric`` instances cached after
        evaluation.  Each element corresponds to one task's metric, in
        the same order as the algorithm's ``tasks`` list.
    metadata:
        Optional arbitrary key-value data (e.g., step, parent ids).

    Private attrs
    -------------
    _fitness_score:
        The aggregate fitness (average of ``Metric.normalized_score``
        across ``performance_list``).  Higher is always better.
        Computed automatically by ``pre_initialize``.
    """

    member_id: int
    prompt_template: Any  # PromptTemplate — string annotation avoids circular import
    performance_list: List[Any] = Field(default_factory=list)  # List[Metric]
    metadata: Dict[str, Any] = Field(default_factory=dict)

    _fitness_score: float = PrivateAttr(default=0.0)

    @classmethod
    def pre_initialize(cls, data: dict) -> None:
        """Pre-init hook (no longer mutates ``data``).

        ``_fitness_score`` is a ``PrivateAttr`` and must NOT appear in the
        data dict passed to ``__init__`` (the model is ``extra="forbid"``).
        It is computed after construction in :meth:`post_initialize`.
        """
        return

    def post_initialize(self) -> None:
        """Compute ``_fitness_score`` from ``performance_list``.

        Averages ``metric.normalized_score`` across all entries.  A
        missing or empty ``performance_list`` yields a fitness of 0.0.
        Uses ``object.__setattr__`` to bypass the frozen model when
        writing the private attribute.
        """
        perf = self.performance_list or []
        if len(perf) > 0:
            score: float = sum(
                m.normalized_score for m in perf
            ) / len(perf)
        else:
            score = 0.0
        object.__setattr__(self, "_fitness_score", score)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def fitness_score(self) -> float:
        """Aggregate fitness (average of ``Metric.normalized_score``).

        Higher is always better — ``normalized_score`` is already oriented
        regardless of the metric's ``optimization_direction``.
        """
        return self._fitness_score

    @property
    def instructions(self) -> Dict[str, TaskInstruction]:
        """Convenience accessor: ``{task_name: TaskInstruction}`` from the template."""
        return dict(self.prompt_template.instruction)

    @property
    def n_objectives(self) -> int:
        """Number of cached objective metrics."""
        return len(self.performance_list)

    def __repr__(self) -> str:
        return (
            f"EvoPromptPopulationMember(id={self.member_id}, "
            f"fitness={self._fitness_score:.4f}, "
            f"n_objectives={self.n_objectives})"
        )


class DETriplet(Typed):
    """Three distinct population members for a DE mutation step.

    In the standard DE formula ``v = P_base + F·(P_r1 − P_r2)``,
    the three roles are:

    - **base** (``P_base``): the fittest member of the population, into
      which the LLM incorporates the mutated differences.
    - **r1** (``P_r1``): first random donor used to compute the difference.
    - **r2** (``P_r2``): second random donor used to compute the difference.

    Attributes:
        base_idx: Index of *base* in the population list.
        r1_idx: Index of *r1* in the population list.
        r2_idx: Index of *r2* in the population list.
        base: The base population member.
        r1: First random donor.
        r2: Second random donor.
    """

    base_idx: int
    r1_idx: int
    r2_idx: int
    base: EvoPromptPopulationMember
    r1: EvoPromptPopulationMember
    r2: EvoPromptPopulationMember


class DatasetSample(Typed):
    """Single sample from dataset with inputs and ground truths.

    Attributes:
        sample_id: Unique identifier for this sample
        inputs: Dictionary of input features (input_cols from dataset)
        ground_truths: Dictionary of ground truth values (gt_cols from dataset)
    """

    sample_id: str
    inputs: Dict[str, Any]
    ground_truths: Dict[str, Any]


class Batch(Typed):
    """Collection of samples for one optimization step.

    Attributes:
        step: Step number in the optimization process
        samples: List of DatasetSample objects in this batch
    """

    step: int
    samples: List[DatasetSample]


class PredictionResult(Typed):
    """LLM prediction result for a single sample.

    Attributes:
        sample_id: ID of the sample that was predicted
        prompt: The prompt that was sent to the LLM
        task_outputs: Dictionary mapping task names to predicted values
        raw_response: Raw text response from LLM before parsing
        parser_error: Error message if parsing failed, None if parsing succeeded
    """

    sample_id: str
    prompt: str
    task_outputs: Dict[str, Any]
    raw_response: str
    parser_error: Optional[str] = None


class NumericFeedback(Typed):
    """Numeric loss/score for evaluation.

    The ``metric`` field holds a ``Metric`` instance (e.g. ``Accuracy(value=0.71)``)
    which is the single source of truth for the metric's name, optimization
    direction, display formatting, and normalized score.

    Delegation properties (``metric_name``, ``value``, ``optimization_direction``,
    ``normalized_score``, ``display_score``) are provided so that all downstream
    code that reads these attributes continues to work unchanged.

    Attributes:
        task_name: Name of the task this feedback is for.
        metric: Metric instance holding the computed score.
        aggregated_from_samples: List of sample IDs this feedback was computed from.
    """

    task_name: str
    metric: Metric
    aggregated_from_samples: List[str]

    @property
    def metric_name(self) -> str:
        """Canonical metric name (e.g. ``"accuracy"``, ``"lce"``)."""
        return self.metric.name

    @property
    def value(self) -> float:
        """Raw numeric score."""
        return self.metric.value

    @property
    def optimization_direction(self) -> str:
        """``"maximize"`` or ``"minimize"``."""
        return self.metric.optimization_direction

    @property
    def normalized_score(self) -> float:
        """Return value oriented so that higher is always better."""
        return self.metric.normalized_score

    @property
    def display_score(self) -> str:
        """Format the score for display.

        Delegates to the Metric subclass which knows how to format its
        own values (e.g. Accuracy returns ``"70.8"``, LCE returns ``"0.342"``).
        """
        return self.metric.display_score


class TextualFeedback(Typed):
    """Textual description of errors/issues in predictions.

    Attributes:
        task_name: Name of the task this feedback is for
        feedback_text: Textual description of what's wrong
        aggregated_from_samples: List of sample IDs this feedback was based on
    """

    task_name: str
    feedback_text: str
    aggregated_from_samples: List[str]
    feedback_prompt: Optional[str]


class CombinedFeedback(Typed):
    """Combined numeric and textual feedback for the same samples (used in GPO).

    This represents both numeric metrics and textual feedback computed on the same
    set of samples, allowing GPO to generate a single coherent gradient from both
    types of information.

    Attributes:
        task_name: Name of the task this feedback is for
        numeric_feedbacks: List of NumericFeedback objects (may be empty)
        textual_feedbacks: List of TextualFeedback objects (may be empty)
        aggregated_from_samples: List of sample IDs (union of all feedback samples)
    """

    task_name: str
    numeric_feedbacks: List[NumericFeedback]
    textual_feedbacks: List[TextualFeedback]
    aggregated_from_samples: List[str]


class TextGradient(Typed):
    """Suggested improvement direction for prompt.

    Attributes:
        task_name: Name of the task (or combined task identifier)
        gradient_text: Text describing how to improve the prompt
        based_on_feedbacks: IDs of feedback objects this gradient was computed from
        gradient_prompt: The prompt sent to LLM to generate this gradient
    """

    task_name: str
    gradient_text: str
    based_on_feedbacks: List[str]
    gradient_prompt: Optional[str]


class OptimizerResult(Typed):
    """Result from prompt optimizer including LLM interaction details.

    Attributes:
        new_prompt: The updated prompt template (PromptTemplate instance)
        meta_prompt: The meta-prompt sent to the optimizer LLM
        raw_response: The raw response from the optimizer LLM
    """

    new_prompt: "PromptTemplate"  # String annotation: avoids circular import with prompt_template
    meta_prompt: str
    raw_response: str


# ---------------------------------------------------------------------------
# Typed metric output classes
# ---------------------------------------------------------------------------


class StepMetricResult(Typed):
    """Metric values for every task at a single evaluation step.

    Attributes:
        step: The optimisation step number.
        split: Dataset split this evaluation was run on (e.g. "eval").
        metric_name: Name of the metric (e.g. "accuracy", "f1").
        task_values: Mapping of task_name -> metric value (None when missing).
    """

    step: int
    split: str
    metric_name: str
    task_values: Dict[str, Optional[float]]


class AlgoMetricSeries(Typed):
    """Metric series across steps for one algorithm run.

    Attributes:
        algo_name: Name of the algorithm (directory basename).
        run_ctx: Reference to the full SingleRunContext for this run.
        split: Dataset split (e.g. "eval").
        metric_name: Name of the metric (e.g. "accuracy", "f1").
        steps: Ordered list of StepMetricResult, one per evaluated step.
    """

    algo_name: str
    run_ctx: Optional[SingleRunContext]
    split: str
    metric_name: str
    steps: List[StepMetricResult]


class TaskMetricResult(Typed):
    """
    Metrics computed for a single task at a single step.
    """

    task_name: str
    accuracy: Optional[float]
    f1: Optional[float]
    precision: Optional[float]
    recall: Optional[float]


class StepMultiMetricResult(Typed):
    """
    All task metrics for a single step.
    """

    algo_name: str
    step: int
    split: str
    task_metrics: List[TaskMetricResult]
