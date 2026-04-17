"""Mode registry mapping decomposition-mode names to TextGrad task-strategy triples.

SINGLE_TASK is modeled as a distinct kind: instead of running one multi-task
TextGrad optimization, it runs four independent single-task optimizations and
reassembles the four optimized instructions into one multi-task PromptTemplate
at attention-extraction time.
"""

from dataclasses import dataclass
from typing import Dict, Literal


@dataclass(frozen=True)
class ModeSpec:
    name: str
    is_single_task: bool
    loss_task_strategy: Literal["separate_tasks", "combine_all_tasks"]
    gradient_task_strategy: Literal["separate_tasks", "combine_all_tasks"]
    optimizer_task_strategy: Literal["separate_tasks", "combine_all_tasks"]


MODES: Dict[str, ModeSpec] = {
    "SINGLE_TASK": ModeSpec(
        name="SINGLE_TASK",
        is_single_task=True,
        loss_task_strategy="separate_tasks",
        gradient_task_strategy="separate_tasks",
        optimizer_task_strategy="separate_tasks",
    ),
    "SSS": ModeSpec(
        name="SSS",
        is_single_task=False,
        loss_task_strategy="separate_tasks",
        gradient_task_strategy="separate_tasks",
        optimizer_task_strategy="separate_tasks",
    ),
    "SSC": ModeSpec(
        name="SSC",
        is_single_task=False,
        loss_task_strategy="separate_tasks",
        gradient_task_strategy="separate_tasks",
        optimizer_task_strategy="combine_all_tasks",
    ),
    "SCC": ModeSpec(
        name="SCC",
        is_single_task=False,
        loss_task_strategy="separate_tasks",
        gradient_task_strategy="combine_all_tasks",
        optimizer_task_strategy="combine_all_tasks",
    ),
    "CCC": ModeSpec(
        name="CCC",
        is_single_task=False,
        loss_task_strategy="combine_all_tasks",
        gradient_task_strategy="combine_all_tasks",
        optimizer_task_strategy="combine_all_tasks",
    ),
}


def resolve_modes(raw: str) -> list[ModeSpec]:
    """Parse a comma-separated mode list from the CLI."""
    names = [n.strip() for n in raw.split(",") if n.strip()]
    unknown = [n for n in names if n not in MODES]
    if unknown:
        raise ValueError(
            f"Unknown mode(s): {unknown}. Known: {sorted(MODES.keys())}"
        )
    return [MODES[n] for n in names]
