"""
Task Output Specification: describes the valid output format for a single task.

Each ``TaskOutputSpec`` subclass knows:
- What values are valid (integers 1-5, labels "Cat"/"Dog", floats -1 to 1)
- How to render them in a JSON example (``format_str``)
- How to describe them in natural language (``description_str``)
- How many classes there are (``num_classes``, for metric computation)
- What noun to use for the output (``output_noun``: "score", "label", "value")

Usage::

    from prompt_moose.task_output_spec import TaskOutputSpec

    spec = TaskOutputSpec.ordinal_int(min_val=1, max_val=5)
    spec.format_str       # "1|2|3|4|5"
    spec.description_str  # "single integer between 1 and 5"
    spec.num_classes       # 5
    spec.output_noun       # "score"

    spec = TaskOutputSpec.categorical(labels=["harmful", "unharmful"])
    spec.format_str       # '"harmful"|"unharmful"'
    spec.description_str  # 'one of "harmful" or "unharmful"'
    spec.num_classes       # 2
    spec.output_noun       # "label"
"""

from abc import ABC
from typing import Callable, ClassVar, Dict, List, Literal, Optional

from morphic import Registry, Typed, validate
from pydantic import model_validator

#: How a typed decision model asks one criterion: one yes/no statement
#: (``noul``), an ordered level scale (``score``), or a closed set of labelled
#: options (``choice``). ``None`` means the task has no decision question.
DecisionQuestionType = Literal["choice", "score", "noul"]


class TaskOutputSpec(Typed, Registry, ABC):
    """Base class for task output format specifications.

    Subclasses define the valid values and how to present them to the LLM.

    Attributes:
        format_fn: Optional callable ``(TaskOutputSpec) -> str`` that
            overrides ``description_str`` when provided.  The callable
            receives the spec instance as its sole argument.
        output_noun_override: Optional override for ``output_noun``.
            When ``None``, the subclass default is used.
    """

    _allow_subclass_override: ClassVar[bool] = True

    format_fn: Optional[Callable] = None
    output_noun_override: Optional[str] = None
    #: Overrides the question type derived from this spec and the label mapping.
    #: ``noul`` asks one yes/no statement per criterion and requires two labels.
    question_type: Optional[DecisionQuestionType] = None

    @property
    def format_str(self) -> str:
        """Pipe-separated valid values for the JSON example line.

        Example: ``"1|2|3|4|5"`` or ``'"harmful"|"unharmful"'``.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement format_str"
        )

    @property
    def description_str(self) -> str:
        """Natural-language description for the instruction line.

        Example: ``"single integer between 1 and 5"`` or
        ``'one of "harmful" or "unharmful"'``.

        When ``_format_fn`` is set, it is called with ``self`` and its
        return value is used instead of the subclass default.
        """
        if self.format_fn is not None:
            return self.format_fn(self)
        return self._default_description_str()

    def _default_description_str(self) -> str:
        """Subclass-specific default description. Override in subclasses."""
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement _default_description_str"
        )

    @property
    def num_classes(self) -> int:
        """Number of discrete classes. 0 for continuous ranges."""
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement num_classes"
        )

    @property
    def output_noun(self) -> str:
        """Noun describing the output: "score", "label", or "value".

        Used in prompt text like "Output {output_noun} for the following tasks".
        """
        if self.output_noun_override is not None:
            return self.output_noun_override
        return self._default_output_noun()

    def _default_output_noun(self) -> str:
        """Subclass-specific default noun. Override in subclasses."""
        return "value"

    # ------------------------------------------------------------------
    # Factory classmethods
    # ------------------------------------------------------------------
    @classmethod
    def ordinal_int(
        cls,
        *,
        min_val: int,
        max_val: int,
        format_fn: Optional[Callable] = None,
        output_noun: Optional[str] = None,
        criteria: Optional[List[str]] = None,
        question_type: Optional[DecisionQuestionType] = None,
    ) -> "OrdinalIntOutputSpec":
        """Ordinal integer scale (e.g. 1-5 rating).

        Args:
            min_val: Minimum valid integer (inclusive).
            max_val: Maximum valid integer (inclusive).
            format_fn: Optional ``(spec) -> str`` to override description_str.
            output_noun: Optional override for output_noun (default: "score").
            criteria: Optional description per level, lowest first
                (length must equal ``max_val - min_val + 1``).
            question_type: Optional question-type override (``noul`` asks one
                yes/no statement and needs exactly two levels).
        """
        return OrdinalIntOutputSpec(
            min_val=min_val,
            max_val=max_val,
            format_fn=format_fn,
            output_noun_override=output_noun,
            criteria=criteria,
            question_type=question_type,
        )

    @classmethod
    def ordinal_str(
        cls,
        *,
        ordered_labels: List[str],
        format_fn: Optional[Callable] = None,
        output_noun: Optional[str] = None,
        criteria: Optional[List[str]] = None,
        question_type: Optional[DecisionQuestionType] = None,
    ) -> "OrdinalStrOutputSpec":
        """Ordinal string scale (e.g. "Low", "Medium", "High").

        Args:
            ordered_labels: Labels in ascending order.
            format_fn: Optional ``(spec) -> str`` to override description_str.
            output_noun: Optional override for output_noun (default: "rating").
            criteria: Optional description per label, in ``ordered_labels`` order.
            question_type: Optional question-type override.
        """
        return OrdinalStrOutputSpec(
            ordered_labels=ordered_labels,
            format_fn=format_fn,
            output_noun_override=output_noun,
            criteria=criteria,
            question_type=question_type,
        )

    @classmethod
    def categorical(
        cls,
        *,
        labels: List[str],
        format_fn: Optional[Callable] = None,
        output_noun: Optional[str] = None,
        criteria: Optional[Dict[str, str]] = None,
        question_type: Optional[DecisionQuestionType] = None,
    ) -> "CategoricalOutputSpec":
        """Unordered categorical labels (e.g. "Cat", "Dog", "Rabbit").

        Args:
            labels: Valid label strings (order in list = order in prompt).
            format_fn: Optional ``(spec) -> str`` to override description_str.
            output_noun: Optional override for output_noun (default: "label").
            criteria: Optional ``{label: description}`` for some or all labels.
            question_type: Optional question-type override (``noul`` needs
                exactly two labels).
        """
        return CategoricalOutputSpec(
            labels=labels,
            format_fn=format_fn,
            output_noun_override=output_noun,
            criteria=criteria,
            question_type=question_type,
        )

    @classmethod
    def binary(
        cls,
        *,
        true_label: str,
        false_label: str,
        format_fn: Optional[Callable] = None,
        output_noun: Optional[str] = None,
        question_type: Optional[DecisionQuestionType] = None,
    ) -> "BinaryOutputSpec":
        """Binary classification (e.g. "Y"/"N", "harmful"/"unharmful").

        Args:
            true_label: The positive/true label string.
            false_label: The negative/false label string.
            format_fn: Optional ``(spec) -> str`` to override description_str.
            output_noun: Optional override for output_noun (default: "label").
            question_type: Optional question-type override; ``noul`` is the
                natural encoding for a binary criterion.
        """
        return BinaryOutputSpec(
            true_label=true_label,
            false_label=false_label,
            format_fn=format_fn,
            output_noun_override=output_noun,
            question_type=question_type,
        )

    @classmethod
    def float_range(
        cls,
        *,
        min_val: float,
        max_val: float,
        format_fn: Optional[Callable] = None,
        output_noun: Optional[str] = None,
        question_type: Optional[DecisionQuestionType] = None,
    ) -> "FloatRangeOutputSpec":
        """Continuous float range (e.g. -1.0 to 1.0).

        Args:
            min_val: Minimum valid value (inclusive).
            max_val: Maximum valid value (inclusive).
            format_fn: Optional ``(spec) -> str`` to override description_str.
            output_noun: Optional override for output_noun (default: "value").
            question_type: Optional question-type override. A continuous range
                has no labels, so ``noul`` is rejected downstream.
        """
        return FloatRangeOutputSpec(
            min_val=min_val,
            max_val=max_val,
            format_fn=format_fn,
            output_noun_override=output_noun,
            question_type=question_type,
        )


# ---------------------------------------------------------------------------
# Concrete subclasses
# ---------------------------------------------------------------------------


def _check_level_criteria(*, criteria: Optional[List[str]], num_levels: int, spec_name: str) -> None:
    """Raise when per-level rubric descriptions do not cover every level exactly once."""
    if criteria is not None and len(criteria) != num_levels:
        raise ValueError(
            f"{spec_name}.criteria must have one description per level: "
            f"expected {num_levels}, received {len(criteria)} ({criteria!r})."
        )


class OrdinalIntOutputSpec(TaskOutputSpec):
    """Ordinal integer scale: 1, 2, 3, 4, 5.

    ``criteria`` optionally describes each level, lowest first. Decision
    models (e.g. JEV) use them as score-level rubrics; when absent, levels
    are labelled by their value.
    """

    aliases: ClassVar[List[str]] = ["ordinal_int", "ordinal-int", "int"]

    min_val: int
    max_val: int
    criteria: Optional[List[str]] = None

    @model_validator(mode="after")
    def check_criteria(self) -> "OrdinalIntOutputSpec":
        _check_level_criteria(criteria=self.criteria, num_levels=self.num_classes, spec_name=type(self).__name__)
        return self

    @property
    def format_str(self) -> str:
        return "|".join(str(v) for v in range(self.min_val, self.max_val + 1))

    def _default_description_str(self) -> str:
        return f"single integer between {self.min_val} and {self.max_val}"

    @property
    def num_classes(self) -> int:
        return self.max_val - self.min_val + 1

    def _default_output_noun(self) -> str:
        return "score"


class OrdinalStrOutputSpec(TaskOutputSpec):
    """Ordinal string scale: "Low", "Medium", "High".

    ``criteria`` optionally describes each label, in ``ordered_labels`` order.
    """

    aliases: ClassVar[List[str]] = ["ordinal_str", "ordinal-str"]

    ordered_labels: List[str]
    criteria: Optional[List[str]] = None

    @model_validator(mode="after")
    def check_criteria(self) -> "OrdinalStrOutputSpec":
        _check_level_criteria(criteria=self.criteria, num_levels=self.num_classes, spec_name=type(self).__name__)
        return self

    @property
    def format_str(self) -> str:
        return "|".join(f'"{label}"' for label in self.ordered_labels)

    def _default_description_str(self) -> str:
        quoted = [f'"{label}"' for label in self.ordered_labels]
        if len(quoted) <= 2:
            return "one of " + " or ".join(quoted)
        return "one of " + ", ".join(quoted[:-1]) + ", or " + quoted[-1]

    @property
    def num_classes(self) -> int:
        return len(self.ordered_labels)

    def _default_output_noun(self) -> str:
        return "rating"


class CategoricalOutputSpec(TaskOutputSpec):
    """Unordered categorical labels: "Cat", "Dog", "Rabbit".

    ``criteria`` optionally describes some or all labels (keys must be labels).
    """

    aliases: ClassVar[List[str]] = ["categorical", "multiclass"]

    labels: List[str]
    criteria: Optional[Dict[str, str]] = None

    @model_validator(mode="after")
    def check_criteria(self) -> "CategoricalOutputSpec":
        if self.criteria is not None:
            unknown: List[str] = [key for key in self.criteria if key not in self.labels]
            if len(unknown) > 0:
                raise ValueError(
                    f"{type(self).__name__}.criteria keys must be labels; unknown keys {unknown}. "
                    f"Available labels: {self.labels}."
                )
        return self

    @property
    def format_str(self) -> str:
        return "|".join(f'"{label}"' for label in self.labels)

    def _default_description_str(self) -> str:
        quoted = [f'"{label}"' for label in self.labels]
        if len(quoted) <= 2:
            return "one of " + " or ".join(quoted)
        return "one of " + ", ".join(quoted[:-1]) + ", or " + quoted[-1]

    @property
    def num_classes(self) -> int:
        return len(self.labels)

    def _default_output_noun(self) -> str:
        return "label"


class BinaryOutputSpec(TaskOutputSpec):
    """Binary classification: "harmful"/"unharmful", "Y"/"N"."""

    aliases: ClassVar[List[str]] = ["binary"]

    true_label: str
    false_label: str

    @property
    def format_str(self) -> str:
        return f'"{self.true_label}"|"{self.false_label}"'

    def _default_description_str(self) -> str:
        return f'"{self.true_label}" or "{self.false_label}"'

    @property
    def num_classes(self) -> int:
        return 2

    def _default_output_noun(self) -> str:
        return "label"


class FloatRangeOutputSpec(TaskOutputSpec):
    """Continuous float range: -1.0 to 1.0."""

    aliases: ClassVar[List[str]] = ["float_range", "float-range", "float", "continuous"]

    min_val: float
    max_val: float

    @property
    def format_str(self) -> str:
        return f"<{self.min_val} to {self.max_val}>"

    def _default_description_str(self) -> str:
        return f"decimal value between {self.min_val} and {self.max_val}"

    @property
    def num_classes(self) -> int:
        return 0

    def _default_output_noun(self) -> str:
        return "value"


# ---------------------------------------------------------------------------
# Frozen criteria labels (decision-model question shape)
# ---------------------------------------------------------------------------


class TaskCriteriaLabels(Typed):
    """The frozen, ordered criteria labels of one task and its decision question type.

    Labels map to ground-truth values, so the optimizer may only rewrite
    their descriptions. ``score`` labels are ordered lowest level first.
    A ``FloatRangeOutputSpec`` task has no labels (``labels == []``) and
    no question type.
    """

    question_type: Optional[DecisionQuestionType]
    labels: List[str]


@validate
def task_criteria_labels(*, spec: TaskOutputSpec, mapping: Optional[Dict[str, int]]) -> TaskCriteriaLabels:
    """Derive the frozen criteria labels of a task from its output spec and label mapping.

    A non-empty label mapping (e.g. WildGuard ``harmful: 0``) makes the task
    a ``choice`` over the mapping keys; otherwise the spec type decides. The
    spec's ``question_type`` overrides that derivation, which is how a binary
    criterion is asked as a ``noul`` yes/no statement instead of a two-option
    choice. The labels are unaffected by the override.

    Args:
        spec: The task's output spec.
        mapping: The task's label-to-code mapping, or None/empty when absent.

    Returns:
        The question type and the ordered labels.

    Raises:
        ValueError: When the spec type is unsupported, or when ``noul`` is
            requested for a task that does not have exactly two labels.
    """
    labels: List[str]
    derived: Optional[DecisionQuestionType]
    if mapping is not None and len(mapping) > 0:
        labels, derived = list(mapping.keys()), "choice"
    elif isinstance(spec, OrdinalIntOutputSpec):
        labels, derived = [str(v) for v in range(spec.min_val, spec.max_val + 1)], "score"
    elif isinstance(spec, OrdinalStrOutputSpec):
        labels, derived = list(spec.ordered_labels), "score"
    elif isinstance(spec, CategoricalOutputSpec):
        labels, derived = list(spec.labels), "choice"
    elif isinstance(spec, BinaryOutputSpec):
        labels, derived = [spec.true_label, spec.false_label], "choice"
    elif isinstance(spec, FloatRangeOutputSpec):
        labels, derived = [], None
    else:
        raise ValueError(
            f"Unsupported output spec {type(spec).__name__} for criteria labels. Supported: "
            f"OrdinalIntOutputSpec, OrdinalStrOutputSpec, CategoricalOutputSpec, BinaryOutputSpec, "
            f"FloatRangeOutputSpec."
        )
    question_type: Optional[DecisionQuestionType] = (
        spec.question_type if spec.question_type is not None else derived
    )
    if question_type == "noul" and len(labels) != 2:
        raise ValueError(
            f"A noul question needs exactly two labels, but this task's labels are {labels}. "
            f"Use a score or choice question, or declare a two-label spec."
        )
    return TaskCriteriaLabels(question_type=question_type, labels=labels)


@validate
def spec_criteria_seeds(*, spec: TaskOutputSpec, mapping: Optional[Dict[str, int]]) -> Dict[str, Optional[str]]:
    """Seed descriptions per frozen label from the spec's ``criteria`` (None where absent).

    A mapped label takes the ordinal rubric text of its code, when the spec
    is an ``OrdinalIntOutputSpec`` with criteria. Prompt-level criteria take
    precedence over these seeds (see ``resolve_task_criteria``).
    """
    labels: List[str] = task_criteria_labels(spec=spec, mapping=mapping).labels
    seeds: Dict[str, Optional[str]] = {label: None for label in labels}
    if mapping is not None and len(mapping) > 0:
        if isinstance(spec, OrdinalIntOutputSpec) and spec.criteria is not None:
            for label, code in mapping.items():
                index: int = code - spec.min_val
                if 0 <= index < len(spec.criteria):
                    seeds[label] = spec.criteria[index]
        return seeds
    if isinstance(spec, (OrdinalIntOutputSpec, OrdinalStrOutputSpec)) and spec.criteria is not None:
        return dict(zip(labels, spec.criteria))
    if isinstance(spec, CategoricalOutputSpec) and spec.criteria is not None:
        return {label: spec.criteria[label] if label in spec.criteria else None for label in labels}
    return seeds


@validate
def resolve_task_criteria(
    *,
    task_name: str,
    spec: TaskOutputSpec,
    mapping: Optional[Dict[str, int]],
    prompt_criteria: Dict[str, Optional[str]],
) -> Dict[str, Optional[str]]:
    """Descriptions per frozen label: prompt criteria first, then spec seeds, else None.

    Raises:
        ValueError: When ``prompt_criteria`` names a label outside the frozen set.
    """
    seeds: Dict[str, Optional[str]] = spec_criteria_seeds(spec=spec, mapping=mapping)
    unknown: List[str] = [label for label in prompt_criteria if label not in seeds]
    if len(unknown) > 0:
        raise ValueError(
            f"Task {task_name!r}: prompt criteria name unknown label(s) {unknown}. "
            f"Frozen labels: {list(seeds.keys())}."
        )
    return {
        label: prompt_criteria[label] if label in prompt_criteria and prompt_criteria[label] is not None else seed
        for label, seed in seeds.items()
    }


# ---------------------------------------------------------------------------
# Utility: derive output_noun for a collection of specs
# ---------------------------------------------------------------------------
def collective_output_noun(specs: Dict[str, TaskOutputSpec]) -> str:
    """Determine the collective noun for a set of task output specs.

    Returns "scores" if all tasks are ordinal (int or str), "labels" if all
    are categorical/binary, or "values" for mixed or continuous types.

    Args:
        specs: Mapping of task_name -> TaskOutputSpec.

    Returns:
        Plural noun string: "scores", "labels", or "values".
    """
    nouns = {spec.output_noun for spec in specs.values()}
    if len(nouns) == 1:
        noun = nouns.pop()
        return noun + "s"
    return "values"
