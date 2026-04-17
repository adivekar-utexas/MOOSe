"""Build the deterministic teacher-forced JSON completion for a sample.

We feed the model the ground-truth scores as if it had already generated them,
then run a single forward pass with attention hooks to extract attention at
each score-token position. Determinism of the completion string is essential:
any inconsistency in whitespace or ordering would move the score-token offsets.

Format: we emit EXACTLY the JSON the task model would produce in the ideal
case, matching the output schema that `render_task_prompt` declares in its
"## Output format (follow this EXACTLY):" section.

Integer tasks:  {"fluency": 4, "relevance": 3, ...}
String tasks:   {"prompt_harm_label": "harmful", ...} (quoted values)

We hard-pin:
  - separators = (", ", ": ")     — standard json.dumps default but explicit here
  - task order follows template.tasks                — matches skeleton JSON example
  - integer values for numeric tasks; bare strings for string ground-truth tasks
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Sequence

from prompt_moo.data_structures import DatasetSample, Task


def _coerce(value: Any) -> Any:
    """Coerce a ground-truth scalar into its JSON-representable form.

    Numeric strings become ints (or floats), everything else stays a string.
    This matches how `_extract_numeric_outputs` parses the task model's output
    in src/prompt_moo/task_predictor.py:105-134, so the teacher-forced tokens
    will look exactly like the ones a successful prediction would produce.
    """
    if isinstance(value, bool):
        return str(value).lower()  # booleans only appear in rare datasets
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        s = value.strip()
        try:
            return int(s)
        except ValueError:
            pass
        try:
            return float(s)
        except ValueError:
            pass
        return s
    return str(value)


def build_forced_completion(
    *,
    tasks: Sequence[Task],
    sample: DatasetSample,
) -> str:
    """Return the JSON string a perfect task model would have emitted.

    Uses the ground-truth values from `sample.ground_truths`, preserving the
    task ordering from `tasks` (which flows from Dataset.tasks and matches the
    skeleton's output-format example).
    """
    payload: Dict[str, Any] = {}
    for task in tasks:
        if task.task_name not in sample.ground_truths:
            raise ValueError(
                f"Ground truth missing for task {task.task_name!r} in sample "
                f"{sample.sample_id!r}. Available: {list(sample.ground_truths)}"
            )
        payload[task.task_name] = _coerce(sample.ground_truths[task.task_name])
    # json.dumps default separators are (", ", ": "). Pin them explicitly.
    return json.dumps(payload, separators=(", ", ": "), ensure_ascii=False)


def key_offset_in_completion(completion: str, task_name: str) -> int:
    """Return the char index of the value's first character (after ': ')."""
    needle = f'"{task_name}": '
    idx = completion.find(needle)
    if idx < 0:
        raise ValueError(
            f"Task {task_name!r} not found in completion {completion!r}"
        )
    return idx + len(needle)
