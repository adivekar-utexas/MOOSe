"""
Immutable data structures for prompt optimization framework.

All classes use Morphic's Typed pattern for immutability and validation.
"""

from typing import Any, Dict, List, Literal, Optional

from morphic import Typed


class Task(Typed):
    """Represents an evaluation task with name, description, and instruction.

    This is an immutable data container - once created, fields cannot be modified.
    """

    task_name: str
    task_description: str
    task_instruction: str

    def __str__(self) -> str:
        return f"Task name: {self.task_name}\nTask description: {self.task_description}\nTask instruction: {self.task_instruction}"

    def to_dict(self) -> Dict[str, str]:
        return {
            "task_name": self.task_name,
            "task_description": self.task_description,
            "task_instruction": self.task_instruction,
        }


class DatasetSample(Typed):
    """Single sample from dataset with inputs and ground truths.

    Attributes:
        sample_id: Unique identifier for this sample
        inputs: Dictionary of input features (pred_cols from dataset)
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
        task_outputs: Dictionary mapping task names to predicted values
        raw_response: Raw text response from LLM before parsing
    """

    sample_id: str
    task_outputs: Dict[str, Any]
    raw_response: str


class NumericFeedback(Typed):
    """Numeric loss/score for evaluation.

    Attributes:
        task_name: Name of the task this feedback is for
        metric_name: Name of the metric (e.g., "accuracy", "f1", "lce")
        value: Numeric value of the metric
        optimization_direction: Whether to maximize or minimize this metric
        aggregated_from_samples: List of sample IDs this feedback was computed from
    """

    task_name: str
    metric_name: str
    value: float
    optimization_direction: Literal["maximize", "minimize"]
    aggregated_from_samples: List[str]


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


class TextGradient(Typed):
    """Suggested improvement direction for prompt.

    Attributes:
        task_name: Name of the task (or combined task identifier)
        gradient_text: Text describing how to improve the prompt
        based_on_feedbacks: IDs of feedback objects this gradient was computed from
    """

    task_name: str
    gradient_text: str
    based_on_feedbacks: List[str]
    gradient_prompt: Optional[str]
