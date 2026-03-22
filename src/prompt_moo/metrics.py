"""
Metric classes for prompt optimization.

Each Metric subclass is the single source of truth for:
- ``_metric_name``: canonical string identifier (ClassVar)
- ``optimization_direction``: ``"maximize"`` or ``"minimize"`` (ClassVar)
- ``compute()``: classmethod that computes the metric from y_true/y_pred arrays
- ``to_score_str()``: formats the instance's ``value`` for trajectory display
- ``normalized_score``: direction-aware score (higher is always better)

Usage::

    from prompt_moo.metrics import Metric, Accuracy

    # Resolve by name (Registry lookup):
    metric_cls = Metric.of("accuracy").__class__
    value = metric_cls.compute(y_true=y_true, y_pred=y_pred)
    metric = metric_cls(value=value)
    print(metric.to_score_str())  # "70.8"

    # Or construct directly:
    metric = Accuracy(value=0.7083)
    print(metric.to_score_str())  # "70.8"
"""

from typing import Any, ClassVar, Dict, List, Literal

import numpy as np
import pandas as pd
from morphic import Registry, Typed
from sklearn.metrics import f1_score as sklearn_f1_score


class Metric(Typed, Registry):
    """Base metric class.

    Subclasses must declare ``_metric_name``, ``optimization_direction``,
    and ``aliases`` as ClassVars, and implement ``compute()`` and optionally
    override ``to_score_str()``.

    The ``name`` instance field is set automatically from the ClassVar
    ``_metric_name`` via ``pre_initialize`` so it appears in serialized
    output (``model_dump()``).

    Attributes:
        name: Canonical metric name (e.g. ``"accuracy"``).  Populated from
            the subclass ClassVar; callers should not set this explicitly.
        value: The computed metric score.
    """

    _allow_subclass_override: ClassVar[bool] = True

    _metric_name: ClassVar[str]
    optimization_direction: ClassVar[Literal["maximize", "minimize"]]

    name: str = ""
    value: float = 0.0

    @classmethod
    def pre_initialize(cls, data: Dict[str, Any]) -> None:
        """Populate ``name`` from the subclass ClassVar ``_metric_name``."""
        if data.get("name") is None or len(data.get("name", "")) == 0:
            data["name"] = cls._metric_name

    @classmethod
    def compute(cls, *, y_true: List[Any], y_pred: List[Any], **kwargs: Any) -> float:
        """Compute the metric from ground-truth and prediction arrays.

        Args:
            y_true: Ground-truth values.
            y_pred: Predicted values.
            **kwargs: Metric-specific parameters (e.g. ``num_classes`` for LCE).
                Subclasses that do not need extra params absorb them via **kwargs.

        Returns:
            Scalar metric value.

        Raises:
            NotImplementedError: If the subclass has not implemented this method.
        """
        raise NotImplementedError(f"{cls.__name__}.compute() is not implemented")

    def to_score_str(self) -> str:
        """Format ``self.value`` for trajectory display.

        Default: round to 3 decimal places.  Subclasses that produce
        [0, 1] scores override to show percentage with 1 decimal.
        """
        return str(round(self.value, 3))

    @property
    def normalized_score(self) -> float:
        """Return value oriented so that higher is always better."""
        if self.optimization_direction == "minimize":
            return -self.value
        return self.value


class Accuracy(Metric):
    """Exact-match accuracy (fraction correct).

    Values are in [0, 1].  ``to_score_str()`` formats as a percentage
    with 1 decimal place (e.g. 0.7083 -> ``"70.8"``).
    """

    _metric_name: ClassVar[str] = "accuracy"
    optimization_direction: ClassVar[Literal["maximize", "minimize"]] = "maximize"
    aliases: ClassVar[List[str]] = ["accuracy", "acc"]

    @classmethod
    def compute(cls, *, y_true: List[Any], y_pred: List[Any], **kwargs: Any) -> float:
        """Compute exact-match accuracy.

        Args:
            y_true: Ground-truth values.
            y_pred: Predicted values.

        Returns:
            Fraction of predictions that exactly match ground truth.

        Raises:
            ValueError: If y_true and y_pred have different lengths.
        """
        y_true_arr = np.array(y_true)
        y_pred_arr = np.array(y_pred)
        if len(y_true_arr) != len(y_pred_arr):
            raise ValueError("y_true and y_pred must have the same length")
        if len(y_true_arr) == 0:
            return 0.0
        return float((y_true_arr == y_pred_arr).mean())

    def to_score_str(self) -> str:
        """Format as percentage with 1 decimal (e.g. ``"70.8"``)."""
        return str(round(self.value * 100, 1))


class F1(Metric):
    """Macro-averaged F1 score.

    Values are in [0, 1].  ``to_score_str()`` formats as a percentage
    with 1 decimal place.  NaN values in inputs are filtered out.
    """

    _metric_name: ClassVar[str] = "f1"
    optimization_direction: ClassVar[Literal["maximize", "minimize"]] = "maximize"
    aliases: ClassVar[List[str]] = ["f1"]

    @classmethod
    def compute(cls, *, y_true: List[Any], y_pred: List[Any], **kwargs: Any) -> float:
        """Compute macro-averaged F1, filtering NaN values.

        Args:
            y_true: Ground-truth values (may contain NaN).
            y_pred: Predicted values (may contain NaN).

        Returns:
            Macro-averaged F1 score.
        """
        y_true_arr = np.array(y_true)
        y_pred_arr = np.array(y_pred)
        mask = ~pd.isna(y_true_arr) & ~pd.isna(y_pred_arr)
        y_true_arr = y_true_arr[mask]
        y_pred_arr = y_pred_arr[mask]
        if len(y_true_arr) == 0:
            return 0.0
        return float(
            sklearn_f1_score(y_true=y_true_arr, y_pred=y_pred_arr, average="macro")
        )

    def to_score_str(self) -> str:
        """Format as percentage with 1 decimal (e.g. ``"70.8"``)."""
        return str(round(self.value * 100, 1))


class Precision(Metric):
    """Macro-averaged precision.

    Values are in [0, 1].  ``to_score_str()`` formats as a percentage
    with 1 decimal place.  NaN values in inputs are filtered out.
    """

    _metric_name: ClassVar[str] = "precision"
    optimization_direction: ClassVar[Literal["maximize", "minimize"]] = "maximize"
    aliases: ClassVar[List[str]] = ["precision"]

    @classmethod
    def compute(cls, *, y_true: List[Any], y_pred: List[Any], **kwargs: Any) -> float:
        """Compute macro-averaged precision, filtering NaN values.

        Args:
            y_true: Ground-truth values (may contain NaN).
            y_pred: Predicted values (may contain NaN).

        Returns:
            Macro-averaged precision.
        """
        y_true_arr = np.array(y_true)
        y_pred_arr = np.array(y_pred)
        mask = ~pd.isna(y_true_arr) & ~pd.isna(y_pred_arr)
        y_true_arr = y_true_arr[mask]
        y_pred_arr = y_pred_arr[mask]
        if len(y_true_arr) == 0:
            return 0.0
        classes = np.unique(np.concatenate([y_true_arr, y_pred_arr]))
        precisions = []
        for c in classes:
            tp = np.sum((y_true_arr == c) & (y_pred_arr == c))
            fp = np.sum((y_true_arr != c) & (y_pred_arr == c))
            precisions.append(tp / (tp + fp) if (tp + fp) > 0 else 0.0)
        return float(np.mean(precisions))

    def to_score_str(self) -> str:
        """Format as percentage with 1 decimal (e.g. ``"85.6"``)."""
        return str(round(self.value * 100, 1))


class Recall(Metric):
    """Macro-averaged recall.

    Values are in [0, 1].  ``to_score_str()`` formats as a percentage
    with 1 decimal place.  NaN values in inputs are filtered out.
    """

    _metric_name: ClassVar[str] = "recall"
    optimization_direction: ClassVar[Literal["maximize", "minimize"]] = "maximize"
    aliases: ClassVar[List[str]] = ["recall"]

    @classmethod
    def compute(cls, *, y_true: List[Any], y_pred: List[Any], **kwargs: Any) -> float:
        """Compute macro-averaged recall, filtering NaN values.

        Args:
            y_true: Ground-truth values (may contain NaN).
            y_pred: Predicted values (may contain NaN).

        Returns:
            Macro-averaged recall.
        """
        y_true_arr = np.array(y_true)
        y_pred_arr = np.array(y_pred)
        mask = ~pd.isna(y_true_arr) & ~pd.isna(y_pred_arr)
        y_true_arr = y_true_arr[mask]
        y_pred_arr = y_pred_arr[mask]
        if len(y_true_arr) == 0:
            return 0.0
        classes = np.unique(np.concatenate([y_true_arr, y_pred_arr]))
        recalls = []
        for c in classes:
            tp = np.sum((y_true_arr == c) & (y_pred_arr == c))
            fn = np.sum((y_true_arr == c) & (y_pred_arr != c))
            recalls.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
        return float(np.mean(recalls))

    def to_score_str(self) -> str:
        """Format as percentage with 1 decimal (e.g. ``"12.5"``)."""
        return str(round(self.value * 100, 1))


class LCE(Metric):
    """Log cross-entropy loss for ordinal predictions.

    Normalizes predictions to probabilities by dividing by ``num_classes``
    (the number of ordinal classes in the task's scale, e.g. 5 for a 1-5
    scale, 4 for a 0-3 scale).

    ``num_classes`` is a required instance field with no default — callers
    must pass the dataset's per-task class count explicitly.

    Values are non-negative floats.  ``to_score_str()`` formats with
    3 decimal places (e.g. ``"0.342"``).
    """

    _metric_name: ClassVar[str] = "lce"
    optimization_direction: ClassVar[Literal["maximize", "minimize"]] = "minimize"
    aliases: ClassVar[List[str]] = ["lce", "ce"]

    num_classes: int

    @classmethod
    def compute(
        cls, *, y_true: List[Any], y_pred: List[Any], num_classes: int, **kwargs: Any
    ) -> float:
        """Compute mean log cross-entropy from ordinal predictions.

        Args:
            y_true: Ground-truth values (present for interface consistency;
                unused in the current implementation).
            y_pred: Predicted ordinal values.
            num_classes: Number of ordinal classes (e.g. 5 for a 1-5 scale).
                Used to normalize predictions to probabilities.

        Returns:
            Mean negative log probability.

        Raises:
            ValueError: If num_classes is less than 1.
        """
        if num_classes < 1:
            raise ValueError(
                f"LCE.compute requires num_classes >= 1, got {num_classes}"
            )
        losses = []
        for _gt, pred in zip(y_true, y_pred):
            prob = pred / num_classes
            losses.append(-np.log(prob + 1e-12))
        if len(losses) == 0:
            return 0.0
        return float(np.mean(losses))

    def to_score_str(self) -> str:
        """Format with 3 decimal places (e.g. ``"0.342"``)."""
        return str(round(self.value, 3))
