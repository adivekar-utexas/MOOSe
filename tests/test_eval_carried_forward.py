"""Offline selection and eval dispatch for the carried-forward script."""
import json
from unittest.mock import Mock

import pandas as pd
import pytest

import eval_carried_forward as script


def make_run(tmp_path):
    run = tmp_path / "run"
    (run / "prompts").mkdir(parents=True)
    (run / "run_logs").mkdir()
    references = {}
    for ident in ["aaaaaa", "bbbbbb", "cccccc"]:
        artifact = run / "prompts" / f"prompt_20261119000000_id_{ident}.json"
        artifact.write_text(json.dumps({"prompt_id": ident}), encoding="utf-8")
        references[ident] = str(artifact.relative_to(run))
    rows = [
        (3, True, "aaaaaa", "cccccc"),
        (1, True, "aaaaaa", "bbbbbb"),
        (2, False, "bbbbbb", "cccccc"),
    ]
    pd.DataFrame([
        {"step": step, "prompt_accepted": accepted,
         "old_prompt_artifact": references[old], "new_prompt_artifact": references[new]}
        for step, accepted, old, new in rows
    ]).to_parquet(run / "run_logs" / "step_0001.parquet", index=False)
    return run


def test_timeline_uses_acceptance_and_step_order(tmp_path):
    timeline = script.carried_forward_prompts(make_run(tmp_path))
    assert [(row["step"], row["prompt_id"]) for row in timeline] == [
        (1, "bbbbbb"), (2, "bbbbbb"), (3, "cccccc"),
    ]


@pytest.mark.parametrize("dry_run", [False, True])
def test_eval_dispatch_deduplicates_and_overrides_sampling(tmp_path, monkeypatch, dry_run):
    run = make_run(tmp_path)
    config = tmp_path / "main.yaml"
    config.write_text("name: opro\n", encoding="utf-8")
    evaluate = Mock(return_value=0)
    monkeypatch.setattr(script, "promptmoo_main", evaluate)
    argv = [str(run), "--config", str(config)]
    if dry_run:
        argv.append("--dry-run")
    assert script.main(argv) == 0
    report = json.loads((run / "carried_forward_prompts.json").read_text())
    assert report["prompt_ids"] == ["bbbbbb", "cccccc"]
    assert len(report["timeline"]) == 3
    if dry_run:
        evaluate.assert_not_called()
    else:
        evaluate.assert_called_once_with([
            "eval", str(config.resolve()), "--run.output-dir", str(run.resolve()),
            "--eval.prompts-to-eval", '["bbbbbb", "cccccc"]',
            "--eval.eval-size", "250", "--eval.seed", "42",
        ])


def test_population_ledger_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(script.ObservabilityManager, "read_run_logs", Mock(
        return_value=pd.DataFrame([{"step": 1, "child_prompt": "child", "survived": True}])
    ))
    with pytest.raises(ValueError, match="Expected GPO/OPRO"):
        script.carried_forward_prompts(tmp_path)


def test_missing_prompt_artifact_fails_before_evaluation(tmp_path):
    run = make_run(tmp_path)
    next((run / "prompts").glob("*_id_bbbbbb.json")).unlink()
    with pytest.raises(FileNotFoundError):
        script.carried_forward_prompts(run)
