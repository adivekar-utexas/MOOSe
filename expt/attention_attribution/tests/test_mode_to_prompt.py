"""Tests for phase2.prompt_reassembly.rehydrate_template."""

from __future__ import annotations

import pytest

from prompt_moo.data_structures import Task

from expt.attention_attribution.phase2.prompt_reassembly import rehydrate_template


SKELETON = (
    "Evaluate the summary. Output JSON.\n"
    "Use the Instructions below to perform your evaluation. Output JSON with "
    "the requested scores. Do NOT include reasoning or explanations.\n"
)


def _tasks():
    return [
        Task(task_name="fluency", task_description="Rate fluency",
             task_instruction="Rate 1-5.", gt_col="fluency"),
        Task(task_name="coherence", task_description="Rate coherence",
             task_instruction="Rate 1-5.", gt_col="coherence"),
    ]


def test_rehydrate_multi_task():
    artifact = {
        "task_output_formats": {"fluency": "1|2|3|4|5", "coherence": "1|2|3|4|5"},
        "input_col_labels": {"machine_summary": "Summary", "text": "Source Text"},
        "modes": {
            "CCC": {
                "kind": "multi_task",
                "skeleton": SKELETON,
                "instructions": {
                    "fluency":   "OPT_FLUENCY",
                    "coherence": "OPT_COHERENCE",
                },
                "best_step": 7,
                "spearman": 0.5,
                "source_run_dir": "/some/run",
            }
        },
    }
    tmpl = rehydrate_template(artifact=artifact, mode_name="CCC", tasks_src=_tasks())
    assert tmpl.instruction == {"fluency": "OPT_FLUENCY", "coherence": "OPT_COHERENCE"}
    assert tmpl.skeleton == SKELETON
    assert tmpl.task_output_formats == {"fluency": "1|2|3|4|5", "coherence": "1|2|3|4|5"}
    # Tasks' task_instruction fields carry the optimized strings.
    assert tmpl.tasks[0].task_instruction == "OPT_FLUENCY"


def test_rehydrate_single_task_reassembles():
    artifact = {
        "task_output_formats": {"fluency": "1|2|3|4|5", "coherence": "1|2|3|4|5"},
        "input_col_labels": {"machine_summary": "Summary", "text": "Source Text"},
        "modes": {
            "SINGLE_TASK": {
                "kind": "single_task",
                "reassembly_skeleton": SKELETON,
                "per_task": {
                    "fluency":   {"instruction": "LONG_FLUENCY_" + "x" * 80, "best_step": 8, "spearman": 0.61},
                    "coherence": {"instruction": "SHORT",                      "best_step": 5, "spearman": 0.55},
                },
            }
        },
    }
    tmpl = rehydrate_template(artifact=artifact, mode_name="SINGLE_TASK", tasks_src=_tasks())
    assert tmpl.instruction["fluency"].startswith("LONG_FLUENCY_")
    assert tmpl.instruction["coherence"] == "SHORT"
    # All four criteria appear in the rendered instructions block.
    rendered = tmpl.render_instructions()
    assert "- fluency:" in rendered
    assert "- coherence:" in rendered


def test_missing_criterion_raises():
    artifact = {
        "task_output_formats": {},
        "input_col_labels": {},
        "modes": {
            "SSC": {"kind": "multi_task", "skeleton": SKELETON,
                    "instructions": {"fluency": "only one"}}
        },
    }
    with pytest.raises(ValueError, match="coherence"):
        rehydrate_template(artifact=artifact, mode_name="SSC", tasks_src=_tasks())
