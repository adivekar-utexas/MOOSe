"""Offline selection and eval dispatch for the carried-forward script."""
import json
from unittest.mock import Mock

import pandas as pd
import pytest
import yaml

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "expt" / "scripts"))
import eval_carried_forward as script


def make_run(tmp_path):
    run = tmp_path / "run"
    (run / "prompts").mkdir(parents=True)
    (run / "run_logs").mkdir()
    references = {}
    for ident in ["aaaaaa", "bbbbbb", "cccccc"]:
        artifact = run / "prompts" / f"prompt_20261119000000_id_{ident}.yaml"
        artifact.write_text(yaml.safe_dump({"prompt": {"initial_instruction": {ident: {}}},
                                            "artifact": {"prompt_id": ident}}), encoding="utf-8")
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
    eval_dir = run / "evals"
    eval_dir.mkdir()
    for ident in ["bbbbbb", "cccccc"]:
        pd.DataFrame({"prompt_id": [ident]}).to_parquet(
            eval_dir / f"eval_prompt_id_{ident}.parquet", index=False)
    return run


def test_timeline_uses_acceptance_and_step_order(tmp_path):
    timeline = script.carried_forward_prompts(make_run(tmp_path))
    assert [(row["step"], row["prompt_id"]) for row in timeline] == [
        (1, "bbbbbb"), (2, "bbbbbb"), (3, "cccccc"),
    ]


def test_eval_dispatch_deduplicates_and_overrides_sampling(tmp_path, monkeypatch):
    run = make_run(tmp_path)
    config = tmp_path / "main.yaml"
    config.write_text("name: opro\n", encoding="utf-8")
    evaluate = Mock(return_value=0)
    monkeypatch.setattr(script, "moose_main", evaluate)
    assert script.main([str(run), "--config", str(config)]) == 0
    report = json.loads((run / "carried_forward_prompts.json").read_text())
    assert report["prompt_ids"] == ["bbbbbb", "cccccc"]
    assert report["evaluated_prompt_ids"] == ["bbbbbb", "cccccc"]
    assert all(row["evaluated"] for row in report["timeline"])
    assert len(report["timeline"]) == 3
    evaluate.assert_called_once_with([
        "eval", str(config.resolve()), "--run.output-dir", str(run.resolve()),
        "--eval.prompts", '["bbbbbb", "cccccc"]',
        "--eval.size", "250", "--eval.seed", "42",
    ])


@pytest.mark.parametrize("flag", ["--map-only", "--dry-run"])
def test_map_only_writes_mapping_without_evaluation(tmp_path, monkeypatch, flag):
    run = make_run(tmp_path)
    evaluate = Mock(return_value=0)
    monkeypatch.setattr(script, "moose_main", evaluate)
    assert script.main([str(run), flag]) == 0
    report = json.loads((run / "carried_forward_prompts.json").read_text())
    assert report["prompt_ids"] == ["bbbbbb", "cccccc"]
    assert report["evaluated_prompt_ids"] == ["bbbbbb", "cccccc"]
    assert [row["prompt_id"] for row in report["timeline"]] == ["bbbbbb", "bbbbbb", "cccccc"]
    assert all(row["evaluated"] for row in report["timeline"])
    evaluate.assert_not_called()


def test_eval_requires_evidence_before_json_prompt_is_accepted(tmp_path, monkeypatch):
    run = make_run(tmp_path)
    for path in (run / "evals").glob("*.parquet"):
        path.unlink()
    config = tmp_path / "main.yaml"
    config.write_text("name: opro\n", encoding="utf-8")
    monkeypatch.setattr(script, "moose_main", Mock(return_value=0))
    with pytest.raises(SystemExit) as exc:
        script.main([str(run), "--config", str(config)])
    assert exc.value.code == 2


def test_population_ledger_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(script.ObservabilityManager, "read_run_logs", Mock(
        return_value=pd.DataFrame([{"step": 1, "child_prompt": "child", "survived": True}])
    ))
    with pytest.raises(ValueError, match="Expected GPO/OPRO"):
        script.carried_forward_prompts(tmp_path)


def test_missing_prompt_artifact_fails_before_evaluation(tmp_path):
    run = make_run(tmp_path)
    next((run / "prompts").glob("*_id_bbbbbb.yaml")).unlink()
    with pytest.raises(FileNotFoundError):
        script.carried_forward_prompts(run)
