"""Structured optimizer contract for per-task instructions.

Every optimizer in scope (OPRO, GPO, TextGrad, EmoPrompt and the base
``LLMBasedOptimizer``) reads and writes instructions in the decision-model
question shape::

    {"instructions": {task: {"instructions": str, "criteria": {label: str | null}}}}

The criteria labels are frozen (they come from the task's output spec or
label mapping), so the optimizer may only rewrite their descriptions.
"""

import json
from typing import Dict, List, Optional, Union

from morphic import validate

from .data_structures import Task, TaskInstruction
from .prompt_template import PromptTemplate
from .types import _extract_json_substring, _parse_json_robust

_TASK_VALUE_KEYS: List[str] = ["instructions", "criteria"]

FROZEN_LABELS_NOTE: str = (
    "Keep these label keys exactly; rewrite only the descriptions. "
    "A description may be null when the instruction already covers it."
)


@validate
def render_current_instructions(*, prompt: PromptTemplate, tasks: List[Task]) -> str:
    """Render the current instructions of ``tasks`` as JSON in the target shape."""
    payload: Dict[str, Dict[str, Dict[str, object]]] = {
        "instructions": {
            task.task_name: prompt.instruction[task.task_name].model_dump() for task in tasks
        }
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


@validate
def render_output_schema(*, prompt: PromptTemplate, tasks: List[Task]) -> str:
    """Render the example output JSON block listing each task's exact frozen labels.

    The frozen-labels note is appended only when some task has labels.
    """
    payload: Dict[str, Dict[str, Dict[str, object]]] = {
        "instructions": {
            task.task_name: {
                "instructions": f"improved instruction for {task.task_name}",
                "criteria": {
                    label: f"one-line description of label {label}"
                    for label in prompt.task_labels(task.task_name)
                },
            }
            for task in tasks
        }
    }
    schema: str = json.dumps(payload, indent=2, ensure_ascii=False)
    has_labels: bool = any(len(prompt.task_labels(task.task_name)) > 0 for task in tasks)
    if has_labels:
        return f"{schema}\n{FROZEN_LABELS_NOTE}"
    return schema


@validate
def carry_instruction_criteria(
    *, prompt: PromptTemplate, instructions: Dict[str, Union[TaskInstruction, str]],
) -> Dict[str, TaskInstruction]:
    """Lift plain instruction strings to ``TaskInstruction`` with the prompt's current criteria.

    Compatibility-mode optimizers (GEPA, PE2, COPLE, EvoPrompt) only rewrite
    the instruction text; this keeps their criteria unchanged. Values that
    are already ``TaskInstruction`` pass through.

    Raises:
        ValueError: When a task is not in ``prompt.instruction``.
    """
    carried: Dict[str, TaskInstruction] = {}
    for task_name, value in instructions.items():
        task_name: str
        value: Union[TaskInstruction, str]
        if task_name not in prompt.instruction:
            raise ValueError(
                f"Cannot carry criteria for task {task_name!r}: not in the current prompt. "
                f"Available: {list(prompt.instruction.keys())}."
            )
        if isinstance(value, TaskInstruction):
            carried[task_name] = value
        else:
            carried[task_name] = TaskInstruction(
                instructions=value, criteria=dict(prompt.instruction[task_name].criteria),
            )
    return carried


def _select_task_values(*, parsed: Dict[str, object], task_names: List[str]) -> Dict[str, object]:
    """Locate the ``{task: value}`` mapping in the parsed response.

    Accepts the ``{"instructions": {...}}`` wrapper (or ``"instruction"``),
    bare task keys, and, for a single task, a bare ``{instructions, criteria}``
    object with or without the wrapper.
    """
    container: Dict[str, object] = parsed
    for wrapper_key in ("instructions", "instruction"):
        if wrapper_key in parsed and isinstance(parsed[wrapper_key], dict):
            container = parsed[wrapper_key]
            break
    if len(task_names) == 1 and task_names[0] not in container and "instructions" in container:
        return {task_names[0]: container}
    return container


def _parse_task_criteria(
    *, task_name: str, raw_criteria: object, current: TaskInstruction,
) -> Dict[str, Optional[str]]:
    """Validate the criteria of one task against its frozen labels, in frozen order."""
    if not isinstance(raw_criteria, dict):
        raise ValueError(
            f"Task {task_name!r}: 'criteria' must be an object of label -> description, "
            f"got {type(raw_criteria).__name__}: {raw_criteria!r}."
        )
    frozen_labels: List[str] = list(current.criteria.keys())
    unknown: List[str] = [label for label in raw_criteria if label not in current.criteria]
    if len(unknown) > 0:
        raise ValueError(
            f"Task {task_name!r}: criteria contain unknown label(s) {unknown}. "
            f"Keep these label keys exactly: {frozen_labels}."
        )
    criteria: Dict[str, Optional[str]] = {}
    for label in frozen_labels:
        label: str
        if label not in raw_criteria:
            criteria[label] = current.criteria[label]
            continue
        description: object = raw_criteria[label]
        if description is not None and not isinstance(description, str):
            raise ValueError(
                f"Task {task_name!r}: description of label {label!r} must be a string or null, "
                f"got {type(description).__name__}: {description!r}."
            )
        criteria[label] = description
    return criteria


def _parse_task_value(*, task_name: str, value: object, current: TaskInstruction) -> TaskInstruction:
    """Parse one task's value: a plain string or ``{instructions, criteria}``."""
    if isinstance(value, str):
        instructions: object = value
        criteria: Dict[str, Optional[str]] = dict(current.criteria)
    elif isinstance(value, dict):
        unexpected: List[str] = [key for key in value if key not in _TASK_VALUE_KEYS]
        if len(unexpected) > 0 or "instructions" not in value:
            raise ValueError(
                f"Task {task_name!r}: expected an object with keys {_TASK_VALUE_KEYS} "
                f"('criteria' optional), got keys {list(value.keys())}."
            )
        instructions = value["instructions"]
        if "criteria" in value:
            criteria = _parse_task_criteria(
                task_name=task_name, raw_criteria=value["criteria"], current=current,
            )
        else:
            criteria = dict(current.criteria)
    else:
        raise ValueError(
            f"Task {task_name!r}: expected a string or an object with keys {_TASK_VALUE_KEYS}, "
            f"got {type(value).__name__}: {value!r}."
        )
    if not isinstance(instructions, str) or len(instructions.strip()) == 0:
        raise ValueError(
            f"Task {task_name!r}: 'instructions' must be a non-empty string, got {instructions!r}."
        )
    return TaskInstruction(instructions=instructions.strip(), criteria=criteria)


@validate
def parse_structured_instructions(
    *, response: str, prompt: PromptTemplate, tasks: List[Task],
) -> Dict[str, TaskInstruction]:
    """Parse an optimizer response into one ``TaskInstruction`` per task.

    Criteria keys must belong to each task's frozen label set (the current
    prompt's criteria keys). Missing labels and a missing ``criteria`` object
    are carried over from the current prompt, and the frozen order is
    re-imposed. A plain-string task value is taken as ``instructions`` with
    the current criteria.

    Raises:
        ValueError: On malformed JSON, a missing or unexpected task, an
            unknown label, or a non-string description. SlowBurn validators
            retry on ``ValueError``.
    """
    if len(response.strip()) == 0:
        raise ValueError("Empty optimizer response.")
    task_names: List[str] = [task.task_name for task in tasks]
    parsed: object = _parse_json_robust(_extract_json_substring(response), raw_response=response)
    if not isinstance(parsed, dict):
        raise ValueError(f"Parsed JSON is not an object: {type(parsed).__name__}.\nResponse: {response}")
    task_values: Dict[str, object] = _select_task_values(parsed=parsed, task_names=task_names)
    missing: List[str] = [name for name in task_names if name not in task_values]
    unexpected: List[str] = [name for name in task_values if name not in task_names]
    if len(missing) > 0 or len(unexpected) > 0:
        raise ValueError(
            f"Optimizer response must contain exactly the tasks {task_names}; "
            f"missing: {missing}, unexpected: {unexpected}.\nResponse: {response}"
        )
    return {
        name: _parse_task_value(task_name=name, value=task_values[name], current=prompt.instruction[name])
        for name in task_names
    }
