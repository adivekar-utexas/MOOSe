"""Permute the criterion order inside a rehydrated PromptTemplate.

The order of tasks in the template determines:
  - the order of criterion instruction lines in the `## Instructions:` block,
  - the JSON key order in the teacher-forced completion,
  - and consequently the position of each criterion's score token.

We build a new PromptTemplate whose `tasks` list is reordered to match the
requested permutation. All other fields (skeleton, instruction dict,
task_output_formats, input_col_labels) are copied verbatim.
"""

from __future__ import annotations

from typing import Sequence

from prompt_moo.data_structures import Task
from prompt_moo.prompt_template import PromptTemplate


def permute_template(
    template: PromptTemplate, order: Sequence[str],
) -> PromptTemplate:
    """Return a new PromptTemplate with tasks in the requested order.

    Args:
      template: an already-rehydrated PromptTemplate (from
        `phase2.prompt_reassembly.rehydrate_template`).
      order: desired criterion name order, e.g.
        `["consistency", "coherence", "relevance", "fluency"]`.
    """
    current = {t.task_name: t for t in template.tasks}
    missing = [name for name in order if name not in current]
    if missing:
        raise ValueError(
            f"Requested order contains criteria not in template: {missing!r}. "
            f"Available: {list(current.keys())!r}"
        )
    extra = [name for name in current if name not in order]
    if extra:
        raise ValueError(
            f"Requested order omits criteria present in template: {extra!r}. "
            f"Specify ALL criteria in the desired order."
        )
    new_tasks = [current[name] for name in order]
    return PromptTemplate(
        skeleton=template.skeleton,
        tasks=new_tasks,
        instruction=dict(template.instruction),
        input_col_labels=dict(template.input_col_labels),
        task_output_formats=dict(template.task_output_formats),
    )
