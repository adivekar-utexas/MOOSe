import json
from pathlib import Path

import pytest
import yaml

from prompt_moo.cli import main
from prompt_moo.observability import ObservabilityManager
from prompt_moo.prompt_artifacts import prompt_artifact_path


@pytest.fixture
def saved_run(tmp_path):
    from tests.test_saved_prompt_evaluation import fixture_data
    _, _, prompt = fixture_data(tmp_path)
    run = tmp_path / "run"
    manager = ObservabilityManager(output_dir=str(run))
    manager.log_config({"algo_name": "OPRO"})
    for index in range(3):
        candidate = prompt.model_copy(update={"instruction": {t.task_name: f"Instruction {index}" for t in prompt.tasks}})
        manager.save_prompt(candidate, step=index, final=index > 0)
    manager.finalize()
    config = tmp_path / "algo.yaml"
    config.write_text(yaml.safe_dump({"run": {"output_dir": str(run)}}))
    return config, run, prompt


@pytest.mark.parametrize("ids,expected", [(["2", "0"], [2, 0]), (["best", "0", "1"], [1, 2, 0])])
def test_export_roundtrip(saved_run, tmp_path, ids, expected):
    from prompt_moo.cli.train import load_training_config
    from prompt_moo.config_generator import get_config_generator
    config, run, prompt = saved_run
    all_ids = list(json.loads((run / "run_summary.json").read_text())["prompts"])
    ids = [all_ids[int(i)] if i != "best" else i for i in ids]
    expected = [all_ids[i] for i in expected]
    destination = tmp_path / "nested" / "prompts.yaml"
    assert main(["export-prompt", "--cfg-path", str(config), "--ids", json.dumps(ids),
                 "--location", str(destination)]) == 0
    document = yaml.safe_load(destination.read_text())
    block = document["prompt"]
    assert list(block["initial_instruction"]) == expected
    for index, original in enumerate(expected):
        artifact = json.loads(prompt_artifact_path(run, original).read_text())
        assert block["initial_instruction"][original] == artifact["instruction"]
    for key in ("prefix", "skeleton", "task_output_formats", "task_output_mappings", "input_col_labels", "evaluation_directive"):
        assert block[key] == getattr(prompt, key)
    generator = get_config_generator("opro")()
    task = prompt.tasks[0]
    from tests.test_saved_prompt_evaluation import fixture_data
    ds, _, _ = fixture_data(tmp_path)
    ds_path = tmp_path / "dataset.yaml"
    ds_path.write_text(yaml.safe_dump({"dataset": ds.source.model_dump(mode="json"), "task_losses": {task.task_name: "accuracy"}}))
    algo = generator.algo_config(
        dataset_path="dataset.yaml", initial_prompt_path=str(destination)
    ).model_dump(mode="json")
    for role in generator.llm_roles:
        algo["train"][role + "_llm"]["name"] = "fake"
    algo_path = tmp_path / "retrain.yaml"
    algo_path.write_text(yaml.safe_dump(algo))
    _, loaded, _ = load_training_config(algo_path)
    assert loaded.config.train.cfg_prompt_ids == [expected[0]]
    _, selected, _ = load_training_config(algo_path, ["--train.cfg-prompt-ids", expected[-1]])
    assert selected.config.train.cfg_prompt_ids == [expected[-1]]


def test_export_protects_destination(saved_run, tmp_path):
    config, run, _ = saved_run
    ident = next(iter(json.loads((run / "run_summary.json").read_text())["prompts"]))
    destination = tmp_path / "prompts.yaml"
    destination.write_text("unchanged")
    args = ["export-prompt", "--cfg-path", str(config), "--ids", ident, "--location", str(destination)]
    with pytest.raises(SystemExit):
        main(args)
    assert destination.read_text() == "unchanged"
    assert main([*args, "--overwrite"]) == 0
    assert "prompt" in yaml.safe_load(destination.read_text())


@pytest.mark.parametrize("ids", [["99"], ["-1"], ["invalid"], ["0"], [0]])
def test_export_invalid_ids_leave_no_file(saved_run, tmp_path, ids):
    config, run, _ = saved_run
    ident = next(iter(json.loads((run / "run_summary.json").read_text())["prompts"]))
    destination = tmp_path / "out.yaml"
    with pytest.raises(SystemExit):
        main(["export-prompt", "--cfg-path", str(config), "--ids", json.dumps(ids), "--location", str(destination)])
    assert not destination.exists()


def test_export_rejects_different_shared_fields(saved_run, tmp_path):
    config, run, prompt = saved_run
    ids = list(json.loads((run / "run_summary.json").read_text())["prompts"])
    path = prompt_artifact_path(run, ids[2])
    artifact = json.loads(path.read_text())
    artifact["prefix"] = "Different prefix"
    path.write_text(json.dumps(artifact))
    destination = tmp_path / "out.yaml"
    with pytest.raises(SystemExit):
        main(["export-prompt", "--cfg-path", str(config), "--ids", json.dumps([ids[0], ids[2]]), "--location", str(destination)])
    assert not destination.exists()
