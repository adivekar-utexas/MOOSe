"""Offline standalone inference contracts and unchanged evaluation coverage."""
import json
import re
from pathlib import Path

import pandas as pd
import pytest
import yaml

from prompt_moose.cli import main
from prompt_moose.cli.infer import InferenceArgs, _InferenceConfig, _input_path, _sample_data
from prompt_moose.observability import ObservabilityManager
from prompt_moose.prompt_artifacts import read_saved_prompt, write_saved_prompt
from prompt_moose.runtime_config import DatasetConfig, LLMConfig
from tests.test_saved_prompt_evaluation import Pool, fixture_data


@pytest.fixture
def inference_run(tmp_path, monkeypatch):
    dataset, _, prompt = fixture_data(tmp_path)
    run = tmp_path / "run"
    observer = ObservabilityManager(output_dir=str(run), verbosity=0)
    saved = observer.save_prompt(prompt, step=0)
    ident = read_saved_prompt(run / saved)["prompt_id"]
    source = tmp_path / "inputs.csv"
    pd.DataFrame({"text": ["first", "second", "third"], "extra": [11, 12, 13]}).to_csv(source, index=False)
    dataset_path = tmp_path / "dataset.yaml"
    dataset_config = dataset.source.model_dump(mode="json")
    dataset_config["path"] = {"infer": "inputs.csv", "test": "does-not-exist.csv"}
    dataset_path.write_text(yaml.safe_dump({"dataset": dataset_config}), encoding="utf-8")
    config = tmp_path / "algo.yaml"
    config.write_text(yaml.safe_dump({"dataset": "dataset.yaml", "run": {"output_dir": str(run)},
        "train": {"task_llm": {"name": "fake", "temperature": 0.3, "max_tokens": 123}},
        "infer": {"task_llm": {"temperature": 0.4}}}), encoding="utf-8")
    pools = []
    models = []
    def build(self):
        pool = Pool()
        pool._prompt_suffix = "\nSUFFIX"
        pools.append(pool)
        models.append(self)
        return pool
    monkeypatch.setattr(LLMConfig, "build", build)
    return config, run, ident, source, pools, models


def test_infer_no_ground_truth_preserves_schema_and_overrides(inference_run):
    config, run, ident, source, pools, models = inference_run
    assert main(["infer", "--path", str(config), "--id", ident,
                 "--infer.task-llm.name", "other", "--infer.task-llm.temperature", "0.8"]) == 0
    files = list((run / "infer").glob("*.parquet"))
    assert len(files) == 1
    assert re.fullmatch(f"infer-{ident}__[0-9]{{14}}.parquet", files[0].name)
    output = pd.read_parquet(files[0])
    original = pd.read_csv(source)
    pd.testing.assert_frame_equal(output[original.columns], original)
    assert list(output.columns) == ["text", "extra", "pred_rating", "llm prompt", "raw_response"]
    assert output.pred_rating.tolist() == ["yes", "yes", "yes"]
    raw_responses = [json.loads(response) for response in output.raw_response]
    assert all(response["raw_output"] == '{"rating": 1}' for response in raw_responses)
    assert all(response["answers"][0]["choice"] == "yes" for response in raw_responses)
    assert all(response["answers"][0]["confidence"] == 1.0 for response in raw_responses)
    assert all(text in rendered for text, rendered in zip(output.text, output["llm prompt"]))
    assert all(rendered.endswith("SUFFIX") for rendered in output["llm prompt"])
    assert models[0].name == "other"
    assert models[0].temperature == 0.8
    assert models[0].max_tokens == 123
    assert pools[0].stopped
    metadata = json.loads(files[0].with_suffix(".json").read_text())
    assert metadata["prompt_id"] == ident
    assert metadata["row_count"] == 3
    assert len(metadata["input_sha256"]) == 64
    assert metadata["task_llm"]["name"] == "other"
    assert not (run / "evals").exists()


def test_infer_force_decisions_uses_decision_predictor(inference_run, monkeypatch):
    import prompt_moose.runtime_config as runtime_config
    from tests.test_saved_prompt_evaluation import DecisionPool

    monkeypatch.setattr(runtime_config, "_FORCED_DECISION_MODELS", set())
    config, run, ident, _, _, _ = inference_run
    pools = []
    def build(self):
        pool = DecisionPool()
        pool._moose_model_config = {"name": self.name}
        pools.append(pool)
        return pool
    monkeypatch.setattr(LLMConfig, "build", build)
    assert main(["infer", "--path", str(config), "--id", ident,
                 "--infer.task-llm.name", "openrouter/vendor/unlisted-decider", "--force-decisions"]) == 0
    assert len(pools[0].inputs) == 3 and pools[0].questions[0][0]["type"] == "choice"
    output = pd.read_parquet(next((run / "infer").glob("*.parquet")))
    assert output.pred_rating.tolist() == ["yes", "yes", "yes"]


def test_infer_without_label_mapping_keeps_numeric_predictions(inference_run):
    config, run, ident, _, _, _ = inference_run
    artifact = next((run / "prompts").glob(f"prompt_*_id_{ident}.yaml"))
    saved = read_saved_prompt(artifact)
    saved["task_output_mappings"] = {}
    write_saved_prompt(artifact, saved)
    assert main(["infer", "--path", str(config), "--id", ident]) == 0
    output = pd.read_parquet(next((run / "infer").glob("*.parquet")))
    assert output.pred_rating.tolist() == [1, 1, 1]


def test_file_precedence(inference_run, tmp_path):
    config, run, ident, source, _, _ = inference_run
    explicit = tmp_path / "explicit.parquet"
    pd.DataFrame({"text": ["explicit"], "untouched": [True]}).to_parquet(explicit)
    assert main(["infer", "--path", str(config), "--id", ident, "--data", str(explicit)]) == 0
    output = pd.read_parquet(next((run / "infer").glob("*.parquet")))
    assert output.text.tolist() == ["explicit"]
    root = tmp_path
    assert _input_path(explicit=None, dataset=DatasetConfig(path={"infer": None, "test": "test.csv"}), root=root) == root / "test.csv"
    assert _input_path(explicit=None, dataset=DatasetConfig(path={"infer": "infer.csv", "test": "test.csv"}), root=root) == root / "infer.csv"
    with pytest.raises(ValueError, match="requires --data"):
        _input_path(explicit=None, dataset=DatasetConfig(), root=root)


@pytest.mark.parametrize("size", [0, -1, 1.5, float("nan"), float("inf"), True])
def test_invalid_sizes(size):
    with pytest.raises(ValueError):
        InferenceArgs(infer_size=size)


@pytest.mark.parametrize("size,count", [(None, 10), (0.01, 1), (0.5, 5), (1, 10), (3, 3)])
def test_sizes_are_deterministic(size, count):
    data = pd.DataFrame({"text": range(10)})
    settings = InferenceArgs(infer_size=size)
    first = _sample_data(data, settings)
    assert len(first) == count
    pd.testing.assert_frame_equal(first, _sample_data(data, settings))
    assert settings.seed == 42


def test_oversize_fails():
    with pytest.raises(ValueError, match="requests 20 rows"):
        _sample_data(pd.DataFrame({"text": range(10)}), InferenceArgs(infer_size=20))


def test_llm_partial_override():
    config = _InferenceConfig(train={"task_llm": {"name": "original", "temperature": 0.2, "max_tokens": 777}},
                              dataset="dataset.yaml", run={}, infer={"task_llm": {"name": "new"}})
    assert config.infer.task_llm.name == "new"
    assert config.infer.task_llm.temperature == 0.2
    assert config.infer.task_llm.max_tokens == 777


def test_prediction_failure_is_loud_and_pool_stopped(inference_run, monkeypatch):
    config, run, ident, _, pools, _ = inference_run
    monkeypatch.setattr(Pool, "call_llm_batch", lambda self, **kwargs: type("Future", (), {"result": lambda self, **kwargs: ['{}'] * 3})())
    with pytest.raises(SystemExit):
        main(["infer", "--path", str(config), "--id", ident])
    assert pools[0].stopped
    assert not (run / "infer").exists()

def test_original_prompt_column_is_preserved(inference_run):
    config, run, ident, source, _, _ = inference_run
    original = pd.DataFrame({"text": ["input"], "prompt": ["original user prompt"]})
    original.to_csv(source, index=False)
    assert main(["infer", "--path", str(config), "--id", ident]) == 0
    output = pd.read_parquet(next((run / "infer").glob("*.parquet")))
    pd.testing.assert_frame_equal(output[original.columns], original)
    assert "input" in output["llm prompt"].iloc[0]
    metadata = json.loads(next((run / "infer").glob("*.json")).read_text())
    assert metadata["output_columns"] == ["pred_rating", "llm prompt", "raw_response"]


@pytest.mark.parametrize("column", ["llm prompt", "raw_response", "pred_rating"])
def test_output_column_collision_preserves_input(inference_run, column):
    config, run, ident, source, pools, _ = inference_run
    original = pd.DataFrame({"text": ["input"], column: ["original"]})
    original.to_csv(source, index=False)
    with pytest.raises(SystemExit):
        main(["infer", "--path", str(config), "--id", ident])
    assert len(pools) == 0
    pd.testing.assert_frame_equal(pd.read_csv(source), original)
    assert not (run / "infer").exists()


def test_metadata_excludes_environment_secrets(inference_run, monkeypatch):
    config, run, ident, _, _, _ = inference_run
    monkeypatch.setenv("MOOSE_API_KEY", "secret-not-for-artifacts")
    assert main(["infer", "--path", str(config), "--id", ident]) == 0
    metadata = next((run / "infer").glob("*.json")).read_text()
    assert "secret-not-for-artifacts" not in metadata
    assert "MOOSE_API_KEY" in metadata


def test_rejects_credential_url_before_model_creation(inference_run):
    config, run, ident, _, pools, _ = inference_run
    with pytest.raises(SystemExit):
        main(["infer", "--path", str(config), "--id", ident,
              "--infer.task-llm.api-base", "https://user:secret@example.com"])
    assert len(pools) == 0
    assert not (run / "infer").exists()


def test_decision_model_inference_uses_decision_predictor(inference_run, monkeypatch):
    from tests.test_saved_prompt_evaluation import DecisionPool
    config, run, ident, _, _, _ = inference_run
    pools = []
    def build(self):
        pool = DecisionPool(choice="no")
        pools.append(pool)
        return pool
    monkeypatch.setattr(LLMConfig, "build", build)
    assert main(["infer", "--path", str(config), "--id", ident]) == 0
    output = pd.read_parquet(next((run / "infer").glob("*.parquet")))
    assert output.pred_rating.tolist() == ["no", "no", "no"]
    responses = [json.loads(response) for response in output.raw_response]
    assert all(response["model"] == "jev-latest" for response in responses)
    assert all(response["answers"][0]["choice"] == "no" for response in responses)
    assert len(pools[0].inputs) == 3
    assert json.loads(output["llm prompt"].iloc[0])["input"] == "Text: first"
    assert pools[0].stopped
