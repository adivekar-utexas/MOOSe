"""Tests for Phase 8 (criterion-order permutation)."""

from __future__ import annotations

import pytest

from prompt_moo.data_structures import Task
from prompt_moo.prompt_template import PromptTemplate

from expt.attention_attribution.phase8.permute import permute_template


def _make_template(order=("fluency", "relevance", "coherence", "consistency")):
    tasks = [
        Task(task_name=n, task_description=f"{n} desc",
             task_instruction=f"rate {n}", gt_col=n)
        for n in order
    ]
    return PromptTemplate(
        skeleton="skeleton",
        tasks=tasks,
        instruction={n: f"rate {n} instr" for n in order},
        input_col_labels={"machine_summary": "Summary"},
        task_output_formats={n: "1|2|3|4|5" for n in order},
    )


def test_permute_reorders_tasks():
    tmpl = _make_template()
    new_order = ["consistency", "coherence", "relevance", "fluency"]
    permuted = permute_template(tmpl, new_order)
    assert [t.task_name for t in permuted.tasks] == new_order


def test_permute_preserves_all_other_fields():
    tmpl = _make_template()
    new_order = ["consistency", "coherence", "relevance", "fluency"]
    permuted = permute_template(tmpl, new_order)
    assert permuted.skeleton == tmpl.skeleton
    assert permuted.instruction == tmpl.instruction
    assert permuted.input_col_labels == tmpl.input_col_labels
    assert permuted.task_output_formats == tmpl.task_output_formats


def test_permute_rejects_missing_criterion():
    tmpl = _make_template()
    with pytest.raises(ValueError, match="not in template"):
        permute_template(tmpl, ["consistency", "fluency", "nonexistent", "relevance"])


def test_permute_rejects_incomplete_order():
    tmpl = _make_template()
    with pytest.raises(ValueError, match="omits"):
        permute_template(tmpl, ["fluency", "relevance"])


def test_permute_render_reflects_new_order():
    tmpl = _make_template()
    new_order = ["consistency", "coherence", "relevance", "fluency"]
    permuted = permute_template(tmpl, new_order)
    rendered = permuted.render_instructions()
    # The consistency instruction line should appear before fluency's.
    cons_idx = rendered.index("- consistency:")
    flu_idx = rendered.index("- fluency:")
    assert cons_idx < flu_idx
