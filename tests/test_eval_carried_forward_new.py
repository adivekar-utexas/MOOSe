"""Offline family scoring for the carried-forward script."""
import json
import math
from unittest.mock import Mock

import pandas as pd
import pytest
import yaml

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "expt" / "scripts"))
import eval_carried_forward as script

# (gt, pred) per prompt for one binary task; macro F1: aaaaaa=1.0, bbbbbb=0.4, cccccc=1/3.
PREDICTIONS = {
    "aaaaaa": ([0, 1, 0, 1], [0, 1, 0, 1]),
    "bbbbbb": ([0, 1, 0, 1], [0, 0, 0, 1]),
    "cccccc": ([0, 1, 0, 1], [1, 0, 0, 1]),
}


def make_run(run, json_artifacts=False):
    (run / "prompts").mkdir(parents=True)
    (run / "run_logs").mkdir()
    (run / "evals").mkdir()
    references = {}
    for ident, (gt, pred) in PREDICTIONS.items():
        if json_artifacts:
            artifact = run / "prompts" / f"prompt_20261119000000_id_{ident}.json"
            artifact.write_text(json.dumps({"prompt_id": ident}), encoding="utf-8")
        else:
            artifact = run / "prompts" / f"prompt_20261119000000_id_{ident}.yaml"
            artifact.write_text(yaml.safe_dump({"prompt": {"initial_instruction": {ident: {}}},
                                                "artifact": {"prompt_id": ident}}), encoding="utf-8")
        references[ident] = str(artifact.relative_to(run))
        pd.DataFrame({"prompt_id": ident, "gt_label": gt, "pred_label": pred}).to_parquet(
            script.eval_path(run, ident), index=False)
    rows = [(3, True, "bbbbbb", "cccccc"), (1, True, "aaaaaa", "bbbbbb"), (2, False, "bbbbbb", "cccccc")]
    pd.DataFrame([
        {"step": step, "prompt_accepted": accepted,
         "old_prompt_artifact": references[old], "new_prompt_artifact": references[new]}
        for step, accepted, old, new in rows
    ]).to_parquet(run / "run_logs" / "step_0001.parquet", index=False)
    return run


def test_timeline_starts_with_initial_prompt_and_follows_acceptance(tmp_path):
    timeline = script.carried_forward_prompts(make_run(tmp_path / "run"))
    assert [(row["step"], row["prompt_id"]) for row in timeline] == [
        (0, "aaaaaa"), (1, "bbbbbb"), (2, "bbbbbb"), (3, "cccccc"),
    ]


def test_legacy_json_artifacts_are_supported(tmp_path):
    timeline = script.carried_forward_prompts(make_run(tmp_path / "run", json_artifacts=True))
    assert [row["prompt_id"] for row in timeline] == ["aaaaaa", "bbbbbb", "bbbbbb", "cccccc"]


def test_family_csv_has_metrics_and_macro_f1_deltas(tmp_path):
    family = tmp_path / "fam"
    make_run(family / "opro" / "aafaq")
    emo = family / "emoprompt" / "aafaq" / "run_logs"
    emo.mkdir(parents=True)
    pd.DataFrame([{"step": 1, "child_prompt": "x"}, {"step": 1, "child_prompt": "y"}]).to_parquet(
        emo / "step_0001.parquet", index=False)

    assert script.main([str(family)]) == 0
    frame = pd.read_csv(family / script.CSV_NAME)
    assert list(frame.columns) == script.COLUMNS
    assert set(frame["algo"]) == {"opro"}
    assert frame["step"].tolist() == [0, 1, 2, 3]
    assert frame["macro_f1"].tolist() == pytest.approx([1.0, 0.4, 0.4, 1 / 3], abs=1e-6)
    assert math.isnan(frame["macro_f1_delta_prev"][0])
    assert frame["macro_f1_delta_prev"][1:].tolist() == pytest.approx([-0.6, 0.0, 1 / 3 - 0.4], abs=1e-6)
    assert frame["macro_f1_delta_initial"].tolist() == pytest.approx([0.0, -0.6, -0.6, 1 / 3 - 1], abs=1e-6)
    performance = json.loads(frame["performance"][1])
    assert performance["label"]["accuracy"] == pytest.approx(0.75)
    assert performance["label"]["f1"] == pytest.approx(0.4, abs=1e-6)


def test_missing_eval_parquet_yields_nan_metrics(tmp_path):
    family = tmp_path / "fam"
    run = make_run(family / "gpo" / "aafaq")
    script.eval_path(run, "cccccc").unlink()
    assert script.main([str(family)]) == 0
    frame = pd.read_csv(family / script.CSV_NAME)
    assert math.isnan(frame["macro_f1"].iloc[-1])
    assert frame["performance"].iloc[-1] == "{}"


def test_family_without_carried_forward_runs_fails(tmp_path, monkeypatch):
    run = tmp_path / "fam" / "emoprompt" / "aafaq"
    (run / "run_logs").mkdir(parents=True)
    monkeypatch.setattr(script.ObservabilityManager, "read_run_logs", Mock(
        return_value=pd.DataFrame([{"step": 1, "child_prompt": "child", "survived": True}])
    ))
    with pytest.raises(SystemExit) as exc:
        script.main([str(tmp_path / "fam")])
    assert exc.value.code == 2


def test_missing_prompt_artifact_fails(tmp_path):
    run = make_run(tmp_path / "run")
    next((run / "prompts").glob("*_id_bbbbbb.yaml")).unlink()
    with pytest.raises(FileNotFoundError):
        script.carried_forward_prompts(run)
