"""Carried-forward scoring: step timeline, eval-parquet metrics and the family CSV.

The script scores the prompt carried forward at each step from the eval parquets a
run already holds, so these tests build a minimal run on disk and make no model
calls.
"""
import json
import math
from pathlib import Path

import pandas as pd
import pytest
import yaml

@pytest.fixture(scope="module")
def eval_carried_forward():
    """The script lives in expt/scripts, which is not an installed package."""
    import sys

    scripts = Path(__file__).resolve().parents[1] / "expt" / "scripts"
    sys.path.insert(0, str(scripts))
    import eval_carried_forward as module

    return module


def _prompt_document(prompt_id: str, instruction: str) -> dict:
    """Minimal portable prompt artifact whose stored ID matches its file name."""
    return {
        "prompt": {
            "prefix": "Static",
            "skeleton": "Return JSON",
            "evaluation_directive": "Return JSON.",
            "task_output_mappings": {},
            "task_output_formats": {"rating": "0|1"},
            "input_col_labels": {"text": "Text"},
            "initial_instruction": {
                prompt_id: {"rating": {"instructions": instruction, "criteria": {}}}
            },
        },
        "artifact": {"prompt_id": prompt_id, "created_at": "2026-01-01T00:00:00"},
    }


def _write_prompt(run: Path, prompt_id: str, instruction: str) -> str:
    directory = run / "prompts"
    directory.mkdir(parents=True, exist_ok=True)
    name = f"prompt_20260101000000_id_{prompt_id}.yaml"
    (directory / name).write_text(yaml.safe_dump(_prompt_document(prompt_id, instruction)))
    return f"prompts/{name}"


def _write_eval(run: Path, prompt_id: str, *, correct: int, total: int) -> None:
    directory = run / "evals"
    directory.mkdir(parents=True, exist_ok=True)
    truths = [1] * total
    predictions = [1] * correct + [0] * (total - correct)
    pd.DataFrame({"gt_rating": truths, "pred_rating": predictions}).to_parquet(
        directory / f"eval_prompt_id_{prompt_id}.parquet", engine="pyarrow", index=False
    )


def _write_logs(run: Path, rows: list) -> None:
    directory = run / "run_logs"
    directory.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(rows, start=1):
        pd.DataFrame([row]).to_parquet(directory / f"step_{index:04d}.parquet",
                                      engine="pyarrow", index=False)


def _build_run(tmp_path: Path) -> tuple:
    """One OPRO run: step 1 accepts a new prompt, step 2 rejects its candidate."""
    run = tmp_path / "outputs" / "pair" / "opro" / "dataset"
    run.mkdir(parents=True)
    initial = _write_prompt(run, "aaaaaa", "Initial instruction")
    accepted = _write_prompt(run, "bbbbbb", "Accepted instruction")
    rejected = _write_prompt(run, "cccccc", "Rejected instruction")
    _write_logs(run, [
        {"step": 1, "prompt_accepted": True,
         "old_prompt_artifact": initial, "new_prompt_artifact": accepted},
        {"step": 2, "prompt_accepted": False,
         "old_prompt_artifact": accepted, "new_prompt_artifact": rejected},
    ])
    _write_eval(run, "aaaaaa", correct=2, total=4)
    _write_eval(run, "bbbbbb", correct=4, total=4)
    return run, {"initial": "aaaaaa", "accepted": "bbbbbb", "rejected": "cccccc"}


def test_timeline_carries_the_accepted_prompt_forward(tmp_path, eval_carried_forward):
    run, ids = _build_run(tmp_path)

    timeline = eval_carried_forward.carried_forward_prompts(run)

    assert [entry["step"] for entry in timeline] == [0, 1, 2]
    assert [entry["prompt_id"] for entry in timeline] == [ids["initial"], ids["accepted"], ids["accepted"]]
    assert timeline[0]["prompt_accepted"] is None
    assert timeline[1]["prompt_accepted"] is True
    assert timeline[2]["prompt_accepted"] is False


def test_run_rows_scores_each_step_and_reports_deltas(tmp_path, eval_carried_forward):
    run, ids = _build_run(tmp_path)

    rows, missing = eval_carried_forward.run_rows("opro", "dataset", run)

    assert missing == []
    assert [row["prompt_id"] for row in rows] == [ids["initial"], ids["accepted"], ids["accepted"]]
    # 2 of 4 correct: class-1 F1 is 0.667, and macro F1 averages both classes.
    assert rows[0]["macro_f1"] == pytest.approx(1 / 3)
    assert rows[1]["macro_f1"] == pytest.approx(1.0)
    # Step 2 carries step 1's prompt forward, so its score and deltas are unchanged.
    assert rows[2]["macro_f1"] == pytest.approx(1.0)
    assert rows[1]["macro_f1_delta_initial"] == pytest.approx(2 / 3)
    assert rows[2]["macro_f1_delta_prev"] == pytest.approx(0.0)
    assert json.loads(rows[1]["performance"])["rating"]["valid_pairs"] == 4


def test_missing_eval_parquet_is_reported_not_scored(tmp_path, eval_carried_forward):
    run, ids = _build_run(tmp_path)
    (run / "evals" / f"eval_prompt_id_{ids['accepted']}.parquet").unlink()

    rows, missing = eval_carried_forward.run_rows("opro", "dataset", run)

    assert missing == [ids["accepted"]]
    assert math.isnan(rows[1]["macro_f1"])


def test_main_writes_the_family_csv(tmp_path, eval_carried_forward):
    run, ids = _build_run(tmp_path)
    family = run.parents[1]

    assert eval_carried_forward.main([str(family)]) == 0

    csv_path = family / eval_carried_forward.CSV_NAME
    frame = pd.read_csv(csv_path)
    assert list(frame.columns) == eval_carried_forward.COLUMNS
    assert frame["step"].tolist() == [0, 1, 2]
    assert frame["macro_f1"].tolist() == pytest.approx([1 / 3, 1.0, 1.0])


def test_run_without_acceptance_logs_is_skipped(tmp_path, eval_carried_forward):
    run, _ = _build_run(tmp_path)
    # A population ledger has several rows per step and no acceptance column.
    _write_logs(run, [
        {"step": 1, "prompt_accepted": None},
        {"step": 1, "prompt_accepted": None},
    ])
    family = run.parents[1]

    with pytest.raises(SystemExit) as exc:
        eval_carried_forward.main([str(family)])

    assert exc.value.code == 2


def test_unknown_family_is_a_usage_error(tmp_path, eval_carried_forward):
    with pytest.raises(SystemExit) as exc:
        eval_carried_forward.main([str(tmp_path / "missing")])

    assert exc.value.code == 2
