"""
Metric classes for prompt optimization.

Each Metric subclass is the single source of truth for:
- ``name``: canonical string identifier (instance field with subclass default)
- ``optimization_direction``: ``"maximize"`` or ``"minimize"`` (ClassVar)
- ``compute()``: classmethod that computes the metric from y_true/y_pred arrays
- ``display_score()``: formats the instance's ``value`` for display
- ``normalized_score``: direction-aware score (higher is always better)

Usage::

    from prompt_moo.metrics import Metric, Accuracy

    # Resolve by name (Registry lookup):
    metric_cls = Metric.get_subclass("accuracy")
    value = metric_cls.compute(y_true=y_true, y_pred=y_pred)
    metric = metric_cls(value=value)
    print(metric.display_score())  # "70.8"

    # Or construct directly:
    metric = Accuracy(value=0.7083)
    print(metric.display_score())  # "70.8"
"""

from typing import Any, ClassVar, List, Literal, Tuple

import numpy as np
import pandas as pd
from pydantic import ConfigDict
from morphic import Registry, Typed, validate, classproperty
from sklearn.metrics import f1_score as sklearn_f1_score


class Metric(Typed, Registry):
    """Base metric class.

    Subclasses must declare ``optimization_direction`` and
    ``display_score_range`` as ClassVars, optionally declare ``aliases``,
    override ``name`` and ``decimals`` with defaults, and implement
    ``compute()``.

    Attributes:
        name: Canonical metric name (e.g. ``"accuracy"``).  Mandatory on
            the base class; each subclass overrides with its own default.
        value: The computed metric score.
        decimals: Number of decimal places used by ``display_score()``.
            Mandatory on the base class; each subclass overrides with its
            own default.  For [0, 1] metrics displayed as percentages,
            this controls the decimal places *after* the percentage
            conversion (e.g. ``decimals=1`` formats 0.7083 as ``"70.8"``;
            ``decimals=0`` formats it as ``"71"``).  OPRO uses
            ``decimals=0`` to match the paper's integer-rounded 100-bucket
            scores.
    """

    _allow_subclass_override: ClassVar[bool] = True

    model_config = ConfigDict(
        ## Ignore extra params, useful for params some classes need and others don't.
        extra="ignore",
    )

    optimization_direction: ClassVar[Literal["maximize", "minimize"]]

    """Score range shown to the optimizer LLM after ``display_score()`` formatting.

    Must reflect the actual output of ``display_score()``.  Percentage
    metrics (Accuracy, F1) that multiply by 100 declare ``(0, 100)``.
    Raw-value metrics declare their natural range.  Use ``float('inf')``
    for unbounded upper limits.

    Mandatory on the base class (no default); each subclass must override.
    """
    display_score_range: ClassVar[Tuple[float, float]]

    name: str
    value: float = 0.0
    decimals: int

    @classmethod
    @validate
    def compute(
        cls,
        *,
        y_true: List[Any],
        y_pred: List[Any],
        **kwargs: Any,
    ) -> float:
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

    def display_score(self) -> str:
        """Format ``self.value`` for display.

        Default: round to ``self.decimals`` decimal places.  Subclasses
        that produce [0, 1] scores override to show percentage form.
        """
        rounded = round(self.value, self.decimals)
        if self.decimals == 0:
            return str(int(rounded))
        return str(rounded)

    @property
    def normalized_score(self) -> float:
        """Return value oriented so that higher is always better."""
        if self.optimization_direction == "minimize":
            return -self.value
        return self.value

    @classproperty
    def display_direction(cls) -> str:
        """Human-readable direction word: ``"higher"`` or ``"lower"``.

        Computed from ``optimization_direction``.  Access as an attribute
        (no parentheses): ``metric_cls.display_direction``.

        Returns:
            ``"higher"`` for maximize metrics, ``"lower"`` for minimize.
        """
        if cls.optimization_direction == "minimize":
            return "lower"
        return "higher"


class Accuracy(Metric):
    """Exact-match accuracy (fraction correct).

    Values are in [0, 1].  ``display_score()`` formats as a percentage
    (e.g. 0.7083 -> ``"70.8"`` at ``decimals=1``, ``"71"`` at ``decimals=0``).
    """

    aliases: ClassVar[List[str]] = ["acc"]

    optimization_direction: ClassVar[Literal["maximize", "minimize"]] = "maximize"
    display_score_range: ClassVar[Tuple[float, float]] = (0, 100)

    name: str = "accuracy"
    decimals: int = 1


    @classmethod
    @validate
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

    def display_score(self) -> str:
        """Format as percentage with ``self.decimals`` decimal places."""
        rounded = round(self.value * 100, self.decimals)
        if self.decimals == 0:
            return str(int(rounded))
        return str(rounded)


class F1(Metric):
    """Macro-averaged F1 score.

    Values are in [0, 1].  ``display_score()`` formats as a percentage.
    NaN values in inputs are filtered out.
    """

    optimization_direction: ClassVar[Literal["maximize", "minimize"]] = "maximize"
    display_score_range: ClassVar[Tuple[float, float]] = (0, 100)

    name: str = "f1"
    decimals: int = 1


    @classmethod
    @validate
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

    def display_score(self) -> str:
        """Format as percentage with ``self.decimals`` decimal places."""
        rounded = round(self.value * 100, self.decimals)
        if self.decimals == 0:
            return str(int(rounded))
        return str(rounded)


class Precision(Metric):
    """Macro-averaged precision.

    Values are in [0, 1].  ``display_score()`` formats as a percentage.
    NaN values in inputs are filtered out.
    """

    optimization_direction: ClassVar[Literal["maximize", "minimize"]] = "maximize"
    display_score_range: ClassVar[Tuple[float, float]] = (0, 100)

    name: str = "precision"
    decimals: int = 1


    @classmethod
    @validate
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

    def display_score(self) -> str:
        """Format as percentage with ``self.decimals`` decimal places."""
        rounded = round(self.value * 100, self.decimals)
        if self.decimals == 0:
            return str(int(rounded))
        return str(rounded)


class Recall(Metric):
    """Macro-averaged recall.

    Values are in [0, 1].  ``display_score()`` formats as a percentage.
    NaN values in inputs are filtered out.
    """

    optimization_direction: ClassVar[Literal["maximize", "minimize"]] = "maximize"
    display_score_range: ClassVar[Tuple[float, float]] = (0, 100)

    name: str = "recall"
    decimals: int = 1

    @classmethod
    @validate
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

    def display_score(self) -> str:
        """Format as percentage with ``self.decimals`` decimal places."""
        rounded = round(self.value * 100, self.decimals)
        if self.decimals == 0:
            return str(int(rounded))
        return str(rounded)


class LCE(Metric):
    """Log cross-entropy loss for ordinal predictions.

    Normalizes predictions to probabilities by dividing by ``num_classes``
    (the number of ordinal classes in the task's scale, e.g. 5 for a 1-5
    scale, 4 for a 0-3 scale).

    ``num_classes`` is a required instance field with no default — callers
    must pass the dataset's per-task class count explicitly.

    Values are non-negative floats.  ``display_score()`` formats with
    3 decimal places by default (e.g. ``"0.342"``).
    """

    aliases: ClassVar[List[str]] = ["ce"]

    optimization_direction: ClassVar[Literal["maximize", "minimize"]] = "minimize"
    display_score_range: ClassVar[Tuple[float, float]] = (0, float("inf"))

    name: str = "lce"
    decimals: int = 3
    num_classes: int

    @classmethod
    @validate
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
