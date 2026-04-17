"""Rebuild a PromptTemplate from an optimized_prompts.json entry.

For multi-task modes the entry carries the skeleton and per-criterion
instructions directly. For SINGLE_TASK, four independent single-task runs each
optimized one criterion's instruction; we reassemble those four instructions
into one multi-task PromptTemplate that wraps them in the standard multi-task
skeleton (the same skeleton any of the multi-task modes would use, stored as
`reassembly_skeleton` by the artifact writer).

This is exactly the inference-time condition the attention analysis tests:
under SINGLE_TASK each criterion's instruction is highly specific but their
lengths are extremely asymmetric; the four-way combination lets us measure
attention routing in that length-extreme regime.
"""

from __future__ import annotations

from typing import Any, Dict, List

from prompt_moo.data_structures import Task
from prompt_moo.prompt_template import PromptTemplate


def rehydrate_template(
    *,
    artifact: Dict[str, Any],
    mode_name: str,
    tasks_src: List[Task],
) -> PromptTemplate:
    """Return the PromptTemplate for one mode.

    Args:
      artifact: the full parsed optimized_prompts.json dict.
      mode_name: one of the keys under artifact["modes"].
      tasks_src: the source Task objects (from the full dataset). We replace
        each Task's `task_instruction` with the optimized instruction so the
        `PromptTemplate` is self-consistent even though the task prompt does
        not actually reference `Task.task_instruction` at render time (it
        reads from `template.instruction`).
    """
    entry = artifact["modes"][mode_name]
    task_output_formats = dict(artifact.get("task_output_formats", {}))
    input_col_labels = dict(artifact.get("input_col_labels", {}))

    if entry.get("kind") == "single_task":
        skeleton = entry.get("reassembly_skeleton")
        per_task = entry.get("per_task", {})
        missing = [t.task_name for t in tasks_src if t.task_name not in per_task]
        if missing:
            raise ValueError(
                f"SINGLE_TASK artifact is missing per-task entries for {missing}"
            )
        instructions = {t.task_name: per_task[t.task_name]["instruction"]
                        for t in tasks_src}
    else:
        skeleton = entry["skeleton"]
        instructions = dict(entry["instructions"])
        missing = [t.task_name for t in tasks_src if t.task_name not in instructions]
        if missing:
            raise ValueError(
                f"Mode {mode_name!r} artifact is missing instructions for {missing}"
            )

    # Rebuild Task objects with the optimized instruction in place. PromptTemplate
    # does not actually use Task.task_instruction at render time (render_instructions
    # reads from `template.instruction`), but making them match keeps logging
    # and any downstream consumers coherent.
    updated_tasks = [
        Task(
            task_name=t.task_name,
            task_description=t.task_description,
            task_instruction=instructions[t.task_name],
            gt_col=t.gt_col,
        )
        for t in tasks_src
    ]
    return PromptTemplate(
        skeleton=skeleton,
        tasks=updated_tasks,
        instruction=instructions,
        input_col_labels=input_col_labels,
        task_output_formats=task_output_formats,
    )
