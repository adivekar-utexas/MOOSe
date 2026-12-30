"""Offline train/eval CLI contracts; no model or dataset downloads."""
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

import prompt_moose.algorithm
from prompt_moose.cli import main
from prompt_moose.config_generator import ALGORITHM_GENERATORS, get_config_generator
from prompt_moose.prompt_template import PromptTemplate
from prompt_moose.prompt_artifacts import prompt_artifact_path, read_saved_prompt


def stub_artifacts(run, ids):
    directory = Path(run) / "prompts"
    directory.mkdir(parents=True, exist_ok=True)
    for ident in ids:
        (directory / f"prompt_20261027230407_id_{ident}.yaml").write_text(
            yaml.safe_dump({"prompt": {"initial_instruction": {ident: {}}}, "artifact": {"prompt_id": ident}}))

from prompt_moose.runtime_config import DatasetConfig


def write_yaml(path, config):
    if set(config) == {"run"} and isinstance(config["run"], dict) and config["run"].get("output_dir"):
        gen = get_config_generator("opro")()
        write_yaml(path.parent / "eval-data.yaml", gen.dataset_config("file"))
        write_yaml(path.parent / "eval-prompt.yaml", gen.prompt_config())
        main_config = gen.algo_config(
            dataset_path="eval-data.yaml", initial_prompt_path="eval-prompt.yaml"
        ).model_dump(mode="json")
        main_config["run"].update(config["run"])
        for role in gen.llm_roles:
            main_config["train"][role + "_llm"]["name"] = "offline"
        config = main_config
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return str(path)


@pytest.fixture
def training_files(tmp_path):
    generator = get_config_generator("opro")()
    dataset = generator.dataset_config("file")
    dataset["dataset"]["setup"]["path"] = {"train": "train.csv", "test": "test.csv"}
    dataset_path = write_yaml(tmp_path / "data" / "dataset.yaml", dataset)
    prompt = generator.prompt_config()
    prompt_path = write_yaml(tmp_path / "prompt.yaml", prompt)
    algo = generator.algo_config(
        dataset_path="../data/dataset.yaml", initial_prompt_path="../prompt.yaml"
    ).model_dump(mode="json")
    for role in generator.llm_roles:
        algo["train"][role + "_llm"]["name"] = "openai/offline"
    algo_path = write_yaml(tmp_path / "config" / "algo.yaml", algo)
    return generator, dataset, dataset_path, prompt_path, algo, algo_path


@pytest.mark.parametrize("explicit_prompt", [False, True])
def test_public_load_training_config(training_files, monkeypatch, tmp_path, explicit_prompt):
    from prompt_moose.cli.train_eval import load_training_config
    from prompt_moose.runtime_config import LLMConfig

    generator, dataset, dataset_path, prompt_path, algo, algo_path = training_files
    algo["prompt"] = "../prompt.yaml"
    write_yaml(Path(algo_path), algo)
    build = Mock(side_effect=AssertionError("Loading config must not create model pools"))
    monkeypatch.setattr(LLMConfig, "build", build)
    loaded_generator, config, root = load_training_config(
        Path(algo_path), ["--run.output-dir", str(tmp_path / "run"), "--run.start-step", "2", "--run.verbosity", "0"],
    )
    assert isinstance(loaded_generator, type(generator))
    assert root == Path(algo_path).parent
    assert isinstance(config, __import__("prompt_moose.cli.common", fromlist=["RuntimeArgs"]).RuntimeArgs)
    assert config.dataset.task_losses == dataset["task_losses"]
    assert config.dataset.dataset.path["train"] == str(tmp_path / "data" / "train.csv")
    assert config.prompt_artifact is None
    assert config.prompt.prompt.initial_instruction == yaml.safe_load(Path(prompt_path).read_text())["prompt"]["initial_instruction"]
    assert config.config.run.output_dir == str(tmp_path / "run")
    assert config.config.run.start_step == 2
    assert config.config.run.verbosity == 0
    build.assert_not_called()
    pools = {role + "_model": Mock() for role in generator.llm_roles}
    _, context = loaded_generator.instantiate(config, llms=pools, base_dir=str(root))
    assert context.dataset.source.path["test"] == str(tmp_path / "data" / "test.csv")
    assert isinstance(context.initial_prompt, PromptTemplate)
    assert context.llms == pools


def install_training_mocks(monkeypatch, generator):
    from prompt_moose.runtime_config import LLMConfig

    pools = [Mock() for _ in generator.llm_roles]
    factory = Mock(side_effect=pools)
    monkeypatch.setattr(LLMConfig, "build", factory)
    algorithm = Mock()
    algorithm.train.return_value = {"output_dir": "outputs/offline-run"}
    build = Mock(return_value=algorithm)
    monkeypatch.setattr(type(generator), "build_algorithm", build)
    return algorithm, build, pools, factory


@pytest.mark.parametrize("artifact", [False, True])
def test_train_separated_yaml_and_json_prompt(training_files, monkeypatch, tmp_path, capsys, artifact):
    generator, dataset, dataset_path, prompt_path, _, algo_path = training_files
    algorithm, build, pools, _ = install_training_mocks(monkeypatch, generator)
    if artifact:
        from prompt_moose.algo_builder import AlgorithmBuilder

        prompt = AlgorithmBuilder(dataset=DatasetConfig(**dataset["dataset"]).build()).get_initial_prompt()
        prompt_path = str(tmp_path / "prompt.json")
        with open(prompt_path, "w", encoding="utf-8") as stream:
            json.dump(prompt.artifact(), stream)
        with pytest.raises(SystemExit) as exc:
            main(["train", algo_path, "--prompt", prompt_path])
        assert exc.value.code == 2
        build.assert_not_called()
        return
    assert main(["train", algo_path, "--prompt", prompt_path,
                 "--run.output-dir", "outputs/custom", "--run.start-step", "2"]) == 0
    config, context = build.call_args.args
    assert config.dataset.task_losses == dataset["task_losses"]
    assert context.dataset.source.path["train"] == str(tmp_path / "data" / "train.csv")
    assert isinstance(context.initial_prompt, PromptTemplate)
    algorithm.train.assert_called_once_with(dataset=context.dataset, initial_prompt=context.initial_prompt,
                                            output_dir="outputs/custom", start_step=2, resume=False)
    assert capsys.readouterr().out.strip() == "outputs/offline-run"
    for pool in pools:
        pool.stop.assert_called_once_with()


@pytest.fixture
def forced_decision_models(monkeypatch):
    """Isolate the process-wide ``--force-decisions`` registry per test."""
    import prompt_moose.runtime_config as runtime_config
    forced = set()
    monkeypatch.setattr(runtime_config, "_FORCED_DECISION_MODELS", forced)
    return forced


@pytest.mark.parametrize("flag", [True, False])
def test_train_force_decisions_routes_task_model_to_decision_predictor(
        training_files, monkeypatch, forced_decision_models, flag):
    from prompt_moose.runtime_config import is_decision_model
    from prompt_moose.task_predictor import resolve_task_predictor_name

    generator, _, _, _, algo, algo_path = training_files
    algo["train"]["task_llm"]["name"] = "openrouter/vendor/unlisted-decider"
    write_yaml(Path(algo_path), algo)
    algorithm, build, _, _ = install_training_mocks(monkeypatch, generator)
    assert main(["train", algo_path, *(["--force-decisions"] if flag else [])]) == 0
    algorithm.train.assert_called_once()
    assert is_decision_model(model_name="openrouter/vendor/unlisted-decider") is flag
    assert is_decision_model(model_name="openai/offline") is False
    pool = Mock(_moose_model_config={"name": "openrouter/vendor/unlisted-decider"})
    assert resolve_task_predictor_name(task_llm=pool) == ("decision" if flag else "standard")


def test_eval_force_decisions_requires_explicit_task_model(training_files, forced_decision_models):
    _, _, _, _, _, algo_path = training_files
    with pytest.raises(SystemExit) as exc:
        main(["eval", algo_path, "--force-decisions"])
    assert exc.value.code == 2
    assert forced_decision_models == set()


def test_train_steps_cli_replaces_yaml_without_mutating_file(training_files, monkeypatch):
    generator, _, _, _, algo, algo_path = training_files
    algo["train"]["steps"] = 19
    write_yaml(Path(algo_path), algo)
    original = Path(algo_path).read_bytes()
    algorithm, build, _, _ = install_training_mocks(monkeypatch, generator)
    assert main(["train", algo_path, "--train.steps", "6"]) == 0
    runtime, _ = build.call_args.args
    assert runtime.config.train.steps == 6
    assert runtime.config.run.start_step == 1
    algorithm.train.assert_called_once()
    assert Path(algo_path).read_bytes() == original


def test_train_config_relative_prompt_and_cleanup_on_error(training_files, monkeypatch):
    generator, _, dataset_path, _, algo, algo_path = training_files
    algo["prompt"] = "../prompt.yaml"
    write_yaml(Path(algo_path), algo)
    algorithm, _, pools, _ = install_training_mocks(monkeypatch, generator)
    algorithm.train.side_effect = RuntimeError("optimization failed")
    pools[0].stop.side_effect = RuntimeError("cleanup failed")
    with pytest.raises(RuntimeError, match="optimization failed"):
        main(["train", algo_path])
    for pool in pools:
        pool.stop.assert_called_once_with()


def test_train_pool_cleanup_on_constructor_failure(training_files, monkeypatch):
    generator, _, dataset_path, prompt_path, _, algo_path = training_files
    _, build, pools, _ = install_training_mocks(monkeypatch, generator)
    build.side_effect = ValueError("bad constructor")
    with pytest.raises(SystemExit) as exc:
        main(["train", algo_path])
    assert exc.value.code == 2
    for pool in pools:
        pool.stop.assert_called_once_with()


@pytest.mark.parametrize("flag", ["--resume", "-resume"])
def test_train_resume_flag_and_previous_result_guard(training_files, monkeypatch, tmp_path, capsys, flag):
    generator, _, _, _, _, algo_path = training_files
    algorithm, _, _, factory = install_training_mocks(monkeypatch, generator)
    run = tmp_path / "run"
    run.mkdir()
    (run / "run_summary.json").write_text(json.dumps({"config": {"algo_name": "OPRO"}}))
    with pytest.raises(SystemExit) as exc:
        main(["train", algo_path, "--run.output-dir", str(run)])
    assert exc.value.code == 2
    assert "DirectoryContainsPreviousResultException" in capsys.readouterr().err
    factory.assert_not_called()

    assert main(["train", algo_path, flag, "--run.output-dir", str(run)]) == 0
    assert algorithm.train.call_args.kwargs["resume"] is True

    algorithm.train.reset_mock()
    (run / "run_summary.json").write_text(json.dumps({"completed_at": "2026-11-29T00:00:00"}))
    assert main(["train", algo_path, flag, "--run.output-dir", str(run)]) == 0
    assert "completed run" in capsys.readouterr().err
    algorithm.train.assert_not_called()


def test_train_invalid_input_never_builds_pools(training_files, monkeypatch):
    generator, _, dataset_path, prompt_path, algo, algo_path = training_files
    _, _, _, factory = install_training_mocks(monkeypatch, generator)
    algo["train"]["typo"] = True
    write_yaml(Path(algo_path), algo)
    with pytest.raises(SystemExit) as exc:
        main(["train", algo_path])
    assert exc.value.code == 2
    factory.assert_not_called()


@pytest.mark.parametrize("metrics", [["[accuracy,mae]"], ['["accuracy", "mae"]'], ["accuracy", "mae"], ["accuracy,mae"]])
def test_eval_list_forms_and_default_split(tmp_path, monkeypatch, capsys, metrics):
    import prompt_moose.context_manager as module

    context = Mock()
    context.evaluate_prompt.return_value = {
        "prompt_id": "a00000", "path": "run/evals/eval_prompt_id_a00000.parquet",
        "metrics": {"rating": {
            "accuracy": {"value": 1.0, "direction": "maximize"},
            "mae": {"value": 0.0, "direction": "minimize"},
        }},
    }
    factory = Mock(return_value=context)
    monkeypatch.setattr(module, "SingleRunContext", Mock(of=factory))
    import pandas as pd
    dataset = Mock()
    dataset.test.return_value = pd.DataFrame({"text": list("abcde")})
    monkeypatch.setattr(DatasetConfig, "build", Mock(return_value=dataset))
    (tmp_path / "run_summary.json").write_text(json.dumps({"config": {
        "algo_name": "EmoPrompt", "evaluation_settings": {"dataset": {"name": "offline"}},
    }}))
    stub_artifacts(tmp_path, ["a00000"])
    monkeypatch.chdir(tmp_path.parent)
    algo_path = write_yaml(tmp_path / "algo.yaml", {"run": {"output_dir": tmp_path.name}})
    assert main(["eval", algo_path, "--eval.prompts", "a00000", "--eval.metrics", json.dumps(["accuracy", "mae"])]) == 0
    factory.assert_called_once_with("EmoPrompt", run_dir=tmp_path.name)
    call = context.evaluate_prompt.call_args
    assert call.args == ("a00000", ["accuracy", "mae"])
    assert call.kwargs["split"] == "test"
    assert call.kwargs["verbosity"] == 1
    assert call.kwargs["dataset"] is dataset
    pd.testing.assert_frame_equal(call.kwargs["evaluation_data"], dataset.test.return_value.sample(n=5, random_state=42))
    context.evaluate_prompt.assert_called_once()
    dataset.test.assert_called_once()
    assert call.kwargs["print_metrics"] is False
    output = capsys.readouterr().out.splitlines()
    assert [cell.strip() for cell in output[0].split("|")] == [
        "ID", "Task", "accuracy", "Direction", "mae", "Direction", "FilePath",
    ]
    assert [cell.strip() for cell in output[2].split("|")] == [
        "a00000", "rating", "100.0", "maximize", "0.0", "minimize", "run/evals/eval_prompt_id_a00000.parquet",
    ]


@pytest.mark.parametrize("size,count", [("0.01", 1), ("0.5", 2), ("1", 5), ("3", 3), ("3.0", 3), ("100", 5)])
def test_eval_explicit_options(tmp_path, monkeypatch, capsys, size, count):
    import prompt_moose.context_manager as module

    context = Mock()
    factory = Mock(return_value=context)
    monkeypatch.setattr(module, "SingleRunContext", Mock(of=factory))
    import pandas as pd
    dataset = Mock()
    dataset.test.return_value = pd.DataFrame({"text": list("abcde")})
    monkeypatch.setattr(DatasetConfig, "build", Mock(return_value=dataset))
    (tmp_path / "run_summary.json").write_text(json.dumps({"config": {
        "algo_name": "OPRO", "evaluation_settings": {"dataset": {"name": "offline"}},
    }}))
    algo_path = write_yaml(tmp_path / "algo.yaml", {"run": {"output_dir": str(tmp_path)}})
    stub_artifacts(tmp_path, ["a00007", "a00002"])
    context.evaluate_prompt.side_effect = [
        {"prompt_id": prompt_id, "path": f"eval_prompt_id_{prompt_id}.parquet",
         "metrics": {task: {"accuracy": {"value": value, "direction": "maximize"}}
                     for task, value in (("first", 0.5), ("second", None))}}
        for prompt_id in ("a00007", "a00002")
    ]
    main(["eval", algo_path, "--eval.prompts", '["a00007","a00002"]', "--eval.size", size, "--eval.seed", "13", "--run.verbosity", "0"])
    factory.assert_called_once_with("OPRO", run_dir=str(tmp_path))
    calls = context.evaluate_prompt.call_args_list
    assert [call.args for call in calls] == [("a00007", ["accuracy"]), ("a00002", ["accuracy"])]
    data = calls[0].kwargs["evaluation_data"]
    assert calls[1].kwargs["evaluation_data"] is data
    pd.testing.assert_frame_equal(data, dataset.test.return_value.sample(n=count, random_state=13))
    assert all(call.kwargs["split"] == "test" and call.kwargs["verbosity"] == 0
               and call.kwargs["print_metrics"] is False for call in calls)
    dataset.test.assert_called_once()
    rows = [[cell.strip() for cell in line.split("|")] for line in capsys.readouterr().out.splitlines()]
    assert rows[0] == ["ID", "Task", "accuracy", "Direction", "FilePath"]
    assert rows[2:] == [
        [str(prompt_id), task, value, "maximize", f"eval_prompt_id_{prompt_id}.parquet"]
        for prompt_id in ("a00007", "a00002") for task, value in (("first", "50.0"), ("second", "N/A"))
    ]


@pytest.mark.parametrize("size,yaml_size,expected_test_size,expected_rows,warns", [
    (None, None, 3, 3, False),
    ("250", None, None, 8, True),
    ("4", None, None, 4, False),
    ("0.5", None, None, 4, False),
    (None, 6, None, 6, False),
])
def test_eval_size_overrides_saved_test_size(tmp_path, monkeypatch, capsys, size, yaml_size,
                                             expected_test_size, expected_rows, warns):
    """An explicit eval.size (CLI or main YAML) samples the full test file, not the saved test_size."""
    import pandas as pd
    import prompt_moose.context_manager as module

    context = Mock()
    context.evaluate_prompt.return_value = {"prompt_id": "a00000", "path": "p.parquet", "metrics": {}}
    monkeypatch.setattr(module, "SingleRunContext", Mock(of=Mock(return_value=context)))
    full = pd.DataFrame({"text": [f"row {i}" for i in range(8)]})
    built = []

    def build(config):
        built.append(config.test_size)
        dataset = Mock()
        dataset.test.return_value = full if config.test_size is None else full.head(config.test_size)
        return dataset

    monkeypatch.setattr(DatasetConfig, "build", build)
    (tmp_path / "run_summary.json").write_text(json.dumps({"config": {
        "algo_name": "OPRO", "evaluation_settings": {"dataset": {"name": "offline", "test_size": 3}},
    }}))
    stub_artifacts(tmp_path, ["a00000"])
    algo_path = write_yaml(tmp_path / "algo.yaml", {"run": {"output_dir": str(tmp_path)}})
    if yaml_size is not None:
        algo = yaml.safe_load(Path(algo_path).read_text(encoding="utf-8"))
        algo.setdefault("eval", {})["size"] = yaml_size
        Path(algo_path).write_text(yaml.safe_dump(algo), encoding="utf-8")
    argv = ["eval", algo_path, "--eval.prompts", "a00000", "--run.verbosity", "0"]
    if size is not None:
        argv += ["--eval.size", size]
    assert main(argv) == 0
    assert built == [expected_test_size]
    assert len(context.evaluate_prompt.call_args.kwargs["evaluation_data"]) == expected_rows
    assert ("exceeds the 8 test rows" in capsys.readouterr().err) is warns


def _pareto_run(tmp_path, monkeypatch, scores, *, test_scores=None):
    import pandas as pd
    import prompt_moose.context_manager as module

    stub_artifacts(tmp_path, list(scores))
    (tmp_path / "run_summary.json").write_text(json.dumps({"config": {
        "algo_name": "OPRO", "evaluation_settings": {"dataset": {"name": "offline"}},
    }}))
    dataset = Mock()
    dataset.test.return_value = pd.DataFrame({"text": list("abcd")})
    dataset.val.return_value = pd.DataFrame({"text": list("wxyz")})
    monkeypatch.setattr(DatasetConfig, "build", Mock(return_value=dataset))
    context = Mock()

    def evaluate_prompt(ident, metrics, **kwargs):
        split = kwargs["split"]
        split_scores = test_scores if split == "test" and test_scores is not None else scores
        suffix = "" if split == "test" else f"_split_{split}"
        path = tmp_path / "evals" / f"eval_prompt_id_{ident}{suffix}.parquet"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"evidence")
        return {"prompt_id": ident, "path": str(path), "metrics": {
            task: {name: {"value": value[name], "direction": "maximize" if name == "accuracy" else "minimize"}
                   for name in metrics}
            for task, value in split_scores[ident].items()}}
    context.evaluate_prompt.side_effect = evaluate_prompt
    monkeypatch.setattr(module, "SingleRunContext", Mock(of=Mock(return_value=context)))
    return context, write_yaml(tmp_path / "algo.yaml", {"run": {"output_dir": str(tmp_path)}})


def test_eval_pareto_samples_groups_and_caches_evaluations(tmp_path, monkeypatch, capsys):
    import pandas as pd

    scores = {
        "a00001": {"first": {"accuracy": 0.9, "mae": 0.1}, "second": {"accuracy": 0.1, "mae": 0.9}},
        "a00002": {"first": {"accuracy": 0.1, "mae": 0.9}, "second": {"accuracy": 0.9, "mae": 0.1}},
        "a00003": {"first": {"accuracy": 0.5, "mae": 0.5}, "second": {"accuracy": 0.5, "mae": 0.5}},
        "a00004": {"first": {"accuracy": 0.2, "mae": 0.8}, "second": {"accuracy": 0.2, "mae": 0.8}},
    }
    context, algo_path = _pareto_run(tmp_path, monkeypatch, scores)
    argv = ["eval", algo_path, "--eval.pareto.pareto-sample-size", "2", "--eval.pareto.max-sampled-combinations", "1000",
            "--run.verbosity", "0"]
    assert main(argv) == 0
    # Every prompt is scored on validation for selection; the chosen group is then
    # scored once on test for reporting.
    assert {c.args[0] for c in context.evaluate_prompt.call_args_list} == set(scores)
    splits = {c.kwargs["split"] for c in context.evaluate_prompt.call_args_list}
    assert splits == {"val", "test"}
    frame = pd.read_parquet(tmp_path / "evals" / "pareto" / "pareto_sample_size_2_samples_1000.parquet")
    assert frame["sample_id"].tolist() == [1, 2, 3]
    groups = [tuple(p["id"] for p in value["prompts"]) for value in frame["prompt_ids"]]
    # a00004 is dominated by a00003, so only the front a00001..a00003 is sampled.
    assert set(groups) == {("a00001", "a00002"), ("a00001", "a00003"), ("a00002", "a00003")}
    by_group = dict(zip(groups, frame["hv"]))
    assert by_group[("a00001", "a00002")] == pytest.approx(0.9 * 0.1 * 2 - 0.1 * 0.1)
    assert by_group[("a00001", "a00003")] == pytest.approx(0.29)
    assert all(p["eval-path"].endswith(f"eval_prompt_id_{p['id']}_split_val.parquet")
               for value in frame["prompt_ids"] for p in value["prompts"])
    summary = json.loads((tmp_path / "evals" / "pareto" / "pareto_sample_size_2_samples_1000.json").read_text())
    assert summary["hv"] == pytest.approx(0.29)
    assert summary["selection_split"] == "val" and summary["report_split"] == "test"
    assert summary["test_hv"] == pytest.approx(0.29)
    assert [p["id"] for p in summary["test_prompts"]] == [p["id"] for p in summary["prompts"]]
    assert [p["id"] for p in summary["prompts"]] in (["a00001", "a00003"], ["a00002", "a00003"])
    assert summary["pool_size"] == 4 and summary["front_size"] == 3
    assert summary["pareto_front"] == [{"prompt_id": "a00001", "objectives": [0.9, 0.1]},
                                       {"prompt_id": "a00002", "objectives": [0.1, 0.9]},
                                       {"prompt_id": "a00003", "objectives": [0.5, 0.5]}]
    output = capsys.readouterr().out
    assert f"Pareto front ID (sample_id): {summary['best_sample_id']}" in output
    assert "Pareto front 3 of 4 evaluated prompts" in output
    assert "Validation hypervolume (selection): 0.29" in output
    cache = (tmp_path / "evals" / "prompts-eval.jsonl").read_text().splitlines()
    assert len(cache) == 6
    context.evaluate_prompt.reset_mock()
    assert main([*argv[:-2], "--eval.pareto.max-sampled-combinations", "2", "--run.verbosity", "0"]) == 0
    # Validation scores are reused from the cache; only a newly selected group needs
    # a test evaluation, because a smaller cap can pick a different group.
    assert all(call.kwargs["split"] == "test" for call in context.evaluate_prompt.call_args_list)
    frame = pd.read_parquet(tmp_path / "evals" / "pareto" / "pareto_sample_size_2_samples_2.parquet")
    assert frame["sample_id"].tolist() == [1, 2]
    context.evaluate_prompt.reset_mock()
    assert main([*argv[:-2], "--eval.seed", "7", "--run.verbosity", "0"]) == 0
    # A new seed resamples only the test split: validation is the run's fixed set and
    # stays cached, while the selected group is re-scored on test.
    calls = context.evaluate_prompt.call_args_list
    assert all(call.kwargs["split"] == "test" for call in calls)
    assert 1 <= len(calls) <= 2


def _log_training_val(run, prompt_id, rows, preds):
    """Training-time validation evidence, as ObservabilityManager writes it."""
    import pandas as pd

    from prompt_moose.context_manager import val_evidence_path

    path = Path(val_evidence_path(str(run), prompt_id))
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"prompt_id": prompt_id, "split": "val", "sample_id": f"val_sample{i}", "prompt": "p",
                   "inputs": {"text": text}, "raw_response": "r", "parser_error": None,
                   "gt_first": label, "pred_first": pred}
                  for i, ((text, label), pred) in enumerate(zip(rows, preds))]).to_parquet(path, index=False)


def _reuse_run(tmp_path, monkeypatch, *, val_size=2):
    import pandas as pd
    import prompt_moose.context_manager as module
    from prompt_moose.data_structures import Task
    from prompt_moose.task_output_spec import TaskOutputSpec

    ids = ["a00001", "a00002"]
    stub_artifacts(tmp_path, ids)
    (tmp_path / "run_summary.json").write_text(json.dumps({
        "config": {"algo_name": "OPRO", "val_size": val_size, "evaluation_settings": {
            "dataset": {"name": "offline"}, "task_model": {"name": "trained-model"}}},
        "validation_set": {"val_size": val_size},
    }))
    dataset = Mock()
    dataset.test.return_value = pd.DataFrame({"text": list("abcd"), "label": [0, 1, 0, 1]})
    dataset.val.return_value = pd.DataFrame({"text": list("wxyz"), "label": [1, 0, 1, 0]})
    dataset.input_cols = ["text"]
    dataset.tasks = [Task(task_name="first", task_description="d", gt_col="label")]
    dataset.task_output_specs = {"first": TaskOutputSpec.ordinal_int(min_val=0, max_val=1)}
    monkeypatch.setattr(DatasetConfig, "build", Mock(return_value=dataset))
    rows = [("w", 1), ("x", 0)]
    _log_training_val(tmp_path, "a00001", rows, [1, 0])
    _log_training_val(tmp_path, "a00002", rows, [1, 1])
    context = Mock()

    def evaluate_prompt(ident, metrics, **kwargs):
        path = tmp_path / "evals" / f"eval_prompt_id_{ident}_{kwargs['split']}.parquet"
        path.write_bytes(b"evidence")
        return {"prompt_id": ident, "path": str(path),
                "metrics": {"first": {name: {"value": 0.5, "direction": "maximize"} for name in metrics}}}
    context.evaluate_prompt.side_effect = evaluate_prompt
    monkeypatch.setattr(module, "SingleRunContext", Mock(of=Mock(return_value=context)))
    return context, write_yaml(tmp_path / "algo.yaml", {"run": {"output_dir": str(tmp_path)}})


@pytest.mark.parametrize("model_flags", [[], ["--eval.task-llm.name", "trained-model"]])
def test_eval_pareto_reuses_training_validation_predictions_for_same_model(
        tmp_path, monkeypatch, capsys, model_flags):
    context, algo_path = _reuse_run(tmp_path, monkeypatch)
    assert main(["eval", algo_path, "--eval.pareto.pareto-sample-size", "2", *model_flags]) == 0
    # Selection is scored from the logged predictions; only the reported group calls the model.
    assert {call.kwargs["split"] for call in context.evaluate_prompt.call_args_list} == {"test"}
    # a00002 is dominated, so the group size is clamped to the one-prompt front.
    summary = json.loads((tmp_path / "evals/pareto/pareto_sample_size_1_samples_10000.json").read_text())
    assert summary["validation_rows"] == 2
    accuracy = {p["prompt_id"]: p["objectives"][0] for p in summary["pareto_front"]}
    assert accuracy == {"a00001": 1.0}
    assert "reused training-time validation predictions for 2 of 2" in capsys.readouterr().err


def test_eval_pareto_reevaluates_validation_with_a_different_model(tmp_path, monkeypatch):
    context, algo_path = _reuse_run(tmp_path, monkeypatch)
    assert main(["eval", algo_path, "--eval.pareto.pareto-sample-size", "2",
                 "--eval.task-llm.name", "other-model"]) == 0
    val_calls = [call for call in context.evaluate_prompt.call_args_list if call.kwargs["split"] == "val"]
    assert len(val_calls) == 2
    assert all(len(call.kwargs["evaluation_data"]) == 2 for call in val_calls)


def test_eval_pareto_reevaluates_when_logged_rows_differ(tmp_path, monkeypatch):
    context, algo_path = _reuse_run(tmp_path, monkeypatch, val_size=3)
    assert main(["eval", algo_path, "--eval.pareto.pareto-sample-size", "2"]) == 0
    assert sum(call.kwargs["split"] == "val" for call in context.evaluate_prompt.call_args_list) == 2


def test_eval_pareto_recomputes_when_sample_contents_change(
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    scores = {"a00001": {"first": {"accuracy": 0.5}}}
    context, algo_path = _pareto_run(tmp_path, monkeypatch, scores)
    argv = ["eval", algo_path, "--eval.pareto.pareto-sample-size", "1"]
    assert main(argv) == 0
    dataset = context.evaluate_prompt.call_args.kwargs["dataset"]
    dataset.val.return_value.loc[0, "text"] = "changed without changing the index"
    context.evaluate_prompt.reset_mock()

    assert main(argv) == 0

    assert [call.kwargs["split"] for call in context.evaluate_prompt.call_args_list] == ["val"]


def test_eval_pareto_does_not_report_partial_group_hypervolume(
    *, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    scores = {ident: {"first": {"accuracy": 0.5}} for ident in ("a00001", "a00002")}
    test_scores = {"a00001": {"first": {"accuracy": 1.0}}, "a00002": {"first": {"accuracy": None}}}
    context, algo_path = _pareto_run(tmp_path, monkeypatch, scores, test_scores=test_scores)

    assert main(["eval", algo_path, "--eval.pareto.pareto-sample-size", "2"]) == 0

    summary_path: Path = tmp_path / "evals/pareto/pareto_sample_size_2_samples_10000.json"
    summary = json.loads(summary_path.read_text())
    assert summary["hv"] == pytest.approx(0.5)
    assert summary["test_hv"] is None
    assert [call.kwargs["split"] for call in context.evaluate_prompt.call_args_list] == [
        "val", "val", "test", "test",
    ]


def test_eval_explicit_prompt_ids_disable_pareto(tmp_path, monkeypatch, capsys):
    scores = {ident: {"first": {"accuracy": 0.5}} for ident in ("a00001", "a00002", "a00003")}
    context, algo_path = _pareto_run(tmp_path, monkeypatch, scores)
    assert main(["eval", algo_path, "--eval.prompts", "a00002", "--eval.pareto.pareto-sample-size", "2",
                 "--run.verbosity", "0"]) == 0
    assert [c.args[0] for c in context.evaluate_prompt.call_args_list] == ["a00002"]
    assert not (tmp_path / "evals" / "pareto").exists()
    assert not (tmp_path / "evals" / "prompts-eval.jsonl").exists()
    assert "eval.pareto is disabled" in capsys.readouterr().err


def test_eval_without_ids_or_pareto_defaults_to_best_macro(tmp_path, monkeypatch):
    from prompt_moose.cli.common import load_config_args

    context, algo_path = _pareto_run(tmp_path, monkeypatch, {"a00001": {"first": {"accuracy": 1.0}}})
    args = load_config_args(algo_path, [])[1].config
    assert args.eval.prompts is None and args.eval.pareto.pareto_sample_size is None
    (tmp_path / "best_macro.yaml").write_text(yaml.safe_dump({"prompt": {"initial_instruction": {
        "a00001": {"first": {"instructions": "instruction", "criteria": {}}}}}}))
    assert main(["eval", algo_path, "--run.verbosity", "0"]) == 0
    assert [c.args[0] for c in context.evaluate_prompt.call_args_list] == ["a00001"]


def test_eval_pareto_minimize_metric_reference_and_clamp(tmp_path, monkeypatch, capsys):
    import pandas as pd

    scores = {"a00001": {"first": {"accuracy": 1.0, "mae": 0.25}},
              "a00002": {"first": {"accuracy": 1.0, "mae": 0.5}}}
    _, algo_path = _pareto_run(tmp_path, monkeypatch, scores)
    assert main(["eval", algo_path, "--eval.pareto.pareto-sample-size", "5", "--eval.pareto.metrics", "mae",
                 "--eval.pareto.reference-point", "[-1]", "--run.verbosity", "0"]) == 0
    # Lower mae wins, so the front is a00001 alone and the group size clamps to 1.
    frame = pd.read_parquet(tmp_path / "evals" / "pareto" / "pareto_sample_size_1_samples_10000.parquet")
    assert frame["hv"].tolist() == [pytest.approx(0.75)]
    assert [p["id"] for p in frame["prompt_ids"].iloc[0]["prompts"]] == ["a00001"]
    assert frame["objectives"].iloc[0].tolist() == ["first:mae"]
    with pytest.raises(SystemExit) as exc:
        main(["eval", algo_path, "--eval.pareto.pareto-sample-size", "2", "--eval.pareto.reference-point", "[0,0]"])
    assert exc.value.code == 2
    assert "expected 1" in capsys.readouterr().err


def test_eval_pareto_metrics_fall_back_to_eval_metrics(tmp_path, monkeypatch):
    import pandas as pd
    from prompt_moose.cli.common import EvalArgs

    scores = {"a00001": {"first": {"accuracy": 1.0, "mae": 0.25}},
              "a00002": {"first": {"accuracy": 1.0, "mae": 0.5}}}
    _, algo_path = _pareto_run(tmp_path, monkeypatch, scores)
    assert main(["eval", algo_path, "--eval.pareto.pareto-sample-size", "2", "--eval.metrics", "mae",
                 "--eval.pareto.reference-point", "[-1]", "--run.verbosity", "0"]) == 0
    frame = pd.read_parquet(tmp_path / "evals" / "pareto" / "pareto_sample_size_1_samples_10000.parquet")
    assert frame["objectives"].iloc[0].tolist() == ["first:mae"]
    summary = json.loads((tmp_path / "evals" / "pareto" / "pareto_sample_size_1_samples_10000.json").read_text())
    assert summary["metrics"] == ["mae"]
    with pytest.raises(ValueError, match="fallback for a null eval.pareto.metrics"):
        EvalArgs(metrics=None)


@pytest.mark.parametrize("override", [["--eval.pareto.metrics", "nonsense"], ["--eval.pareto.pareto-sample-size", "0"],
                                      ["--eval.pareto.max-sampled-combinations", "0"]])
def test_eval_pareto_invalid_options(tmp_path, override):
    algo_path = write_yaml(tmp_path / "algo.yaml", {"run": {"output_dir": str(tmp_path)}})
    with pytest.raises((SystemExit, ValueError)):
        main(["eval", algo_path, *override])


def test_sample_combinations_distinct_and_deterministic():
    from prompt_moose.pareto_sampling import sample_combinations

    first = sample_combinations(30, 5, 200, seed=3)
    assert len(set(first)) == 200
    assert all(len(set(c)) == 5 and list(c) == sorted(c) and max(c) < 30 for c in first)
    assert first == sample_combinations(30, 5, 200, seed=3)
    assert len(sample_combinations(5, 2, 1000, seed=0)) == 10


def _brute_force_front(points):
    return [i for i, p in enumerate(points)
            if not any(all(q >= p) and any(q > p) for j, q in enumerate(points) if j != i)]


@pytest.mark.parametrize("seed", range(20))
def test_non_dominated_indices_matches_brute_force(seed):
    import numpy as np
    from prompt_moose.pareto_sampling import non_dominated_indices

    rng = np.random.default_rng(seed)
    # Coarse values force ties and duplicate vectors.
    points = rng.integers(0, 5, size=(int(rng.integers(1, 200)), int(rng.integers(1, 5)))).astype(float)
    front = non_dominated_indices(points)
    assert front == _brute_force_front(points)
    for i in front:
        assert not any(np.all(points[j] >= points[i]) and np.any(points[j] > points[i])
                       for j in range(len(points)))


def test_non_dominated_indices_edge_cases():
    import numpy as np
    from prompt_moose.pareto_sampling import non_dominated_indices

    assert non_dominated_indices(np.zeros((0, 2))) == []
    assert non_dominated_indices(np.array([[0.3, 0.7]])) == [0]
    trade_off = np.array([[0.9, 0.1], [0.5, 0.5], [0.1, 0.9]])
    assert non_dominated_indices(trade_off) == [0, 1, 2]
    assert non_dominated_indices(np.array([[0.5, 0.5], [0.5, 0.5], [0.4, 0.5]])) == [0, 1]
    assert non_dominated_indices(np.array([[0.5, 0.4], [0.5, 0.5]])) == [1]


def test_sample_pareto_groups_covers_whole_front_and_skips_dominated():
    from prompt_moose.pareto_sampling import sample_pareto_groups

    values = {"p1": (0.9, 0.1), "p2": (0.7, 0.6), "p3": (0.6, 0.7), "p4": (0.1, 0.9),
              "d1": (0.6, 0.6), "d2": (0.1, 0.1), "d3": (0.9, 0.05)}
    entries = [{"prompt_id": ident, "eval_path": f"{ident}.parquet",
                "metrics": {"first": {"accuracy": {"value": a}}, "second": {"accuracy": {"value": b}}}}
               for ident, (a, b) in values.items()]
    frame, info = sample_pareto_groups(entries, pareto_sample_size=2, max_sampled_combinations=1000,
                                       metrics=["accuracy"], reference_point=None, seed=0)
    front = ["p1", "p2", "p3", "p4"]
    assert [member["prompt_id"] for member in info["pareto_front"]] == front
    assert info["front_size"] == 4 and info["pool_size"] == 7
    groups = [{p["id"] for p in value["prompts"]} for value in frame["prompt_ids"]]
    assert len(groups) == 6
    assert set().union(*groups) == set(front)

@pytest.mark.parametrize("run", [None, {}, {"output_dir": ""}, {"output_dir": None}, {"output_dir": 123}])
def test_eval_requires_output_dir(tmp_path, run):
    algo_path = write_yaml(tmp_path / "algo.yaml", {"run": run})
    with pytest.raises(SystemExit) as exc:
        main(["eval", "--config-path", algo_path, "--ids", "0"])
    assert exc.value.code == 2


def test_eval_empty_test_split_never_builds_context(tmp_path, monkeypatch):
    import pandas as pd
    import prompt_moose.context_manager as module

    dataset = Mock()
    dataset.test.return_value = pd.DataFrame({"text": []})
    monkeypatch.setattr(DatasetConfig, "build", Mock(return_value=dataset))
    factory = Mock(side_effect=AssertionError("empty test split must fail before model calls"))
    monkeypatch.setattr(module, "SingleRunContext", Mock(of=factory))
    (tmp_path / "run_summary.json").write_text(json.dumps({"config": {
        "algo_name": "OPRO", "evaluation_settings": {"dataset": {"name": "offline"}},
    }}))
    algo_path = write_yaml(tmp_path / "algo.yaml", {"run": {"output_dir": str(tmp_path)}})
    with pytest.raises(SystemExit) as exc:
        main(["eval", algo_path, "--eval.prompts", "a00000", "--eval.size", "0.5"])
    assert exc.value.code == 2
    factory.assert_not_called()


@pytest.mark.parametrize("arguments", [
    ["train"], ["eval"], ["eval", "--config-path", "algo.yaml", "--id", "-1"],
    ["eval", "--dir", "run", "--ids", "0"],
    ["eval", "--file", "algo.yaml", "--ids", "0"],
    ["eval", "--config-path", "algo.yaml", "--id", "1", "--metrics", "[]"],
    ["eval", "--config-path", "algo.yaml", "--id", "1", "--batch-size", "0"],
    ["eval", "--config-path", "algo.yaml", "--id", "1", "--metrics", "[1]"],
    ["eval", "--config-path", "algo.yaml", "--id", "1", "--split", "test"],
    *[["eval", "--config-path", "algo.yaml", "--ids", "0", "--eval-size", size]
      for size in ("0", "-1", "1.5", "nan", "inf", "oops")],
    ["eval", "--config-path", "algo.yaml", "--ids"],
    ["eval", "--config-path", "algo.yaml", "--ids", "0", "--seed", "-1"],
])
def test_invalid_arguments(arguments):
    with pytest.raises(SystemExit) as exc:
        main(arguments)
    assert exc.value.code == 2


def test_actual_cli_train_then_eval_with_fake_pools(tmp_path, monkeypatch):
    import pandas as pd

    from prompt_moose import SingleRunContext, temp_config
    from prompt_moose.runtime_config import LLMConfig
    from tests.test_saved_prompt_evaluation import Pool, fixture_data

    dataset, _, prompt = fixture_data(tmp_path)
    generator = get_config_generator("opro")()
    dataset_path = write_yaml(tmp_path / "dataset.yaml", {
        "dataset": dataset.source.model_dump(mode="json"), "task_losses": {"rating": "accuracy"},
    })
    prompt_path = tmp_path / "initial.yaml"
    portable = {key: getattr(prompt, key) for key in (
        "prefix", "skeleton", "evaluation_directive", "task_output_formats",
        "task_output_mappings", "input_col_labels",
    )}
    portable["initial_instruction"] = {"a00000": {name: value.model_dump() for name, value in prompt.instruction.items()}}
    write_yaml(prompt_path, {"prompt": portable})
    algo = generator.algo_config(
        dataset_path="dataset.yaml", initial_prompt_path="initial.yaml"
    ).model_dump(mode="json")
    algo["train"].update(steps=1, batch_size=2, num_candidates=2, num_task_demonstrations=0)
    algo["run"].update(verbosity=0, substep_delay=0)
    for role in generator.llm_roles:
        algo["train"][role + "_llm"]["name"] = "fake"
    algo_path = write_yaml(tmp_path / "algo.yaml", algo)
    pools = []

    def build(config):
        pool = Pool(optimizer="optimizer" in config.api_key_name.lower())
        pool._moose_model_config = config.model_dump(mode="json")
        pools.append(pool)
        return pool

    for role in generator.llm_roles:
        algo["train"][role + "_llm"]["api_key_name"] = role.upper() + "_KEY"
    write_yaml(Path(algo_path), algo)
    monkeypatch.setattr(LLMConfig, "build", build)
    run = tmp_path / "run"
    with temp_config(substep_delay=0, batch_invocation_timeout=10):
        assert main(["train", algo_path, "--run.output-dir", str(run)]) == 0
    assert all(pool.stopped for pool in pools)
    assert not list(run.glob("eval_*")) and not list(run.glob("evals/*.parquet"))
    summary = json.loads((run / "run_summary.json").read_text())
    sources = {"main": str(Path(algo_path).resolve()), "dataset": str(Path(dataset_path).resolve()),
               "prompt": str(prompt_path.resolve())}
    assert summary["source_configs"] == sources
    guide = (run / "AGENTS.md").read_text()
    for path in [*sources.values(), str(run.resolve())]:
        assert path not in guide
    assert "`source_configs`" in guide
    assert "moose eval <main.yaml> --run.output-dir .\n" in guide
    assert "best_macro.yaml" in guide and "best_prompt" not in guide
    assert "moose infer <main.yaml> --id <id> --run.output-dir ." in guide
    assert "export-prompt" not in guide
    final_id = summary["final_prompt_ids"][0]
    best = yaml.safe_load((run / "best_macro.yaml").read_text(encoding="utf-8"))["prompt"]
    assert list(best["initial_instruction"]) == [str(final_id)]
    saved_final = read_saved_prompt(prompt_artifact_path(run, final_id))
    initial_id = read_saved_prompt(run / summary["config"]["initial_prompt_artifact"])["prompt_id"]
    assert best["initial_instruction"][str(final_id)] == saved_final["instruction"]
    algo["run"]["output_dir"] = str(run)
    write_yaml(Path(algo_path), algo)
    assert main(["eval", algo_path, "--eval.prompts", json.dumps(["best_macro", initial_id, final_id]),
                 "--eval.size", "0.5", "--eval.metrics", '["accuracy","mae"]', "--run.verbosity", "0"]) == 0
    assert all(pool.stopped for pool in pools)
    context = SingleRunContext(run_dir=str(run))
    frame = context.load_eval_prompt_data(initial_id)
    final_frame = context.load_eval_prompt_data(final_id)
    assert len(frame) == len(final_frame) == 1
    assert frame["inputs"].tolist() == final_frame["inputs"].tolist()
    assert set(frame["inputs"].apply(lambda value: value["text"])) <= {"heldout", "heldout2"}
    assert frame["rating_accuracy"].tolist() == [1]

    # Pareto selection on the run's validation set reuses the training-time predictions
    # logged for every saved prompt: only the reported group is predicted again.
    logged = sorted(p.name for p in (run / "evals" / "val").glob("val_prompt_*.parquet"))
    assert logged
    built_before = len(pools)
    assert main(["eval", algo_path, "--eval.pareto.pareto-sample-size", "2", "--run.verbosity", "0"]) == 0
    pareto = json.loads(next((run / "evals" / "pareto").glob("*.json")).read_text())
    assert pareto["validation_rows"] == summary["validation_set"]["val_size"]
    for prompt_id in (p.removeprefix("val_prompt_").removesuffix(".parquet") for p in logged):
        scored = context.load_eval_prompt_data(prompt_id, split="val")
        assert scored["sample_id"].tolist() == pd.read_parquet(
            run / "evals" / "val" / f"val_prompt_{prompt_id}.parquet")["sample_id"].tolist()
    # One task pool per test-reported prompt; none for validation selection.
    assert len(pools) - built_before == len(pareto["prompts"])



def test_generation_remains_independent(tmp_path, monkeypatch):
    import prompt_moose.cli.train as train_module
    import prompt_moose.cli.eval as eval_module

    monkeypatch.setattr(train_module, "train", Mock(side_effect=AssertionError("unexpected training")))
    monkeypatch.setattr(eval_module, "evaluate", Mock(side_effect=AssertionError("unexpected evaluation")))
    path = tmp_path / "prompt.yaml"
    assert main(["init", "prompt", "--path", str(path)]) == 0
    assert "prompt" in yaml.safe_load(path.read_text(encoding="utf-8"))

@pytest.mark.parametrize("selected", [None, [7]])
def test_minimal_train_resolves_references_and_ids(training_files, monkeypatch, tmp_path, selected):
    generator, _, _, prompt_path, algo, algo_path = training_files
    algo["prompt"] = "../prompt.yaml"
    algo["train"]["cfg_prompt_ids"] = [0]
    write_yaml(Path(algo_path), algo)
    prompt = yaml.safe_load(Path(prompt_path).read_text())
    prompt["prompt"]["initial_instruction"] = {
        0: {"target": {"instructions": "First instruction", "criteria": {}}},
        7: {"target": {"instructions": "Selected instruction", "criteria": {"1": "Positive."}}},
    }
    write_yaml(Path(prompt_path), prompt)
    algorithm, build, _, _ = install_training_mocks(monkeypatch, generator)
    args = ["train", algo_path, "--run.output-dir", str(tmp_path / "run")]
    if selected is not None:
        args.extend(["--train.cfg-prompt-ids", "7"])
    assert main(args) == 0
    _, context = build.call_args.args
    instruction = context.initial_prompt.instruction["target"]
    assert instruction.instructions == ("Selected instruction" if selected else "First instruction")
    assert instruction.criteria == ({"0": None, "1": "Positive."} if selected else {"0": None, "1": None})
    algorithm.train.assert_called_once()


def test_minimal_train_defaults_to_first_instruction(training_files, monkeypatch):
    generator, _, _, prompt_path, algo, algo_path = training_files
    algo["dataset"] = "../data/dataset.yaml"
    algo["prompt"] = "../prompt.yaml"
    algo["train"].pop("cfg_prompt_ids", None)
    write_yaml(Path(algo_path), algo)
    prompt = yaml.safe_load(Path(prompt_path).read_text())
    prompt["prompt"]["initial_instruction"] = {
        8: {"target": {"instructions": "First", "criteria": {"0": None, "1": None}}},
        0: {"target": {"instructions": "Second", "criteria": {"0": None, "1": None}}},
    }
    Path(prompt_path).write_text(yaml.safe_dump(prompt, sort_keys=False))
    _, build, _, _ = install_training_mocks(monkeypatch, generator)
    assert main(["train", algo_path]) == 0
    assert build.call_args.args[1].initial_prompt.instruction["target"].instructions == "First"


def test_train_rejects_plain_string_instructions_before_pools(training_files, monkeypatch, capsys):
    generator, _, _, prompt_path, _, algo_path = training_files
    prompt = yaml.safe_load(Path(prompt_path).read_text())
    prompt["prompt"]["initial_instruction"] = {0: {"target": "Plain string."}}
    Path(prompt_path).write_text(yaml.safe_dump(prompt, sort_keys=False))
    _, build, _, factory = install_training_mocks(monkeypatch, generator)
    with pytest.raises(SystemExit) as exc:
        main(["train", algo_path])
    assert exc.value.code == 2
    assert "Plain-string instructions are not supported" in capsys.readouterr().err
    factory.assert_not_called()
    build.assert_not_called()

@pytest.mark.parametrize("ids", [["true"], ["1.5"], ["[]"], ["0", "0"]])
def test_invalid_cli_prompt_ids_fail_before_pools(training_files, monkeypatch, ids):
    generator, _, dataset_path, prompt_path, _, algo_path = training_files
    _, _, _, factory = install_training_mocks(monkeypatch, generator)
    with pytest.raises(SystemExit) as exc:
        main(["train", algo_path, "--train.cfg-prompt-ids", json.dumps(ids)])
    assert exc.value.code == 2
    factory.assert_not_called()


def test_stored_task_losses_reference(training_files):
    from prompt_moose.cli.train import load_training_config
    _, dataset, dataset_path, _, algo, algo_path = training_files
    dataset["task_losses"] = {"target": "f1"}
    write_yaml(Path(dataset_path), dataset)
    _, config, _ = load_training_config(algo_path)
    assert config.dataset.task_losses == {"target": "f1"}

@pytest.mark.parametrize("best_ids", [["a00002"], ["a00002", "a00003"]])
def test_eval_best_expands_final_selection_and_deduplicates(tmp_path, monkeypatch, best_ids):
    from prompt_moose.cli.eval import evaluate
    selector = "final_front" if len(best_ids) > 1 else "best_macro"
    from prompt_moose.cli.common import load_config_args
    import pandas as pd
    import prompt_moose.context_manager as module
    run = tmp_path / "run"
    (run / "prompts").mkdir(parents=True)
    stub_artifacts(run, ["a00000", "a00001", "a00002", *best_ids])
    (run / "run_summary.json").write_text(json.dumps({"config": {
        "algo_name": "EmoPrompt" if len(best_ids) > 1 else "OPRO",
        "evaluation_settings": {"dataset": {"name": "offline"}},
    }}))
    (run / ("pareto-front.yaml" if len(best_ids) > 1 else "best_macro.yaml")).write_text(yaml.safe_dump({"members": [
        {"prompt_id": i} for i in best_ids]} if len(best_ids) > 1 else {"prompt": {
        "initial_instruction": {str(i): {"rating": {"instructions": "instruction", "criteria": {}}} for i in best_ids},
    }}))
    config = write_yaml(tmp_path / "algo.yaml", {"run": {"output_dir": str(run)}})
    dataset = Mock()
    dataset.test.return_value = pd.DataFrame({"text": ["a", "b"]})
    monkeypatch.setattr(DatasetConfig, "build", Mock(return_value=dataset))
    context = Mock()
    context.evaluate_prompt.side_effect = lambda ident, *a, **kw: {
        "prompt_id": ident, "metrics": {}, "path": str(ident),
    }
    monkeypatch.setattr(module, "SingleRunContext", Mock(of=Mock(return_value=context)))
    args = load_config_args(config, ["--eval.prompts", json.dumps([selector, "a00000", "a00001", "a00002"])])[1].config
    assert evaluate(args) == 0
    assert [c.args[0] for c in context.evaluate_prompt.call_args_list] == list(dict.fromkeys([*best_ids, "a00000", "a00001", "a00002"]))
    frames = [c.kwargs["evaluation_data"] for c in context.evaluate_prompt.call_args_list]
    assert all(frame is frames[0] for frame in frames)


def test_eval_best_missing_artifact_fails_before_dataset(tmp_path, monkeypatch):
    from prompt_moose.cli.eval import evaluate
    from prompt_moose.cli.common import load_config_args
    (tmp_path / "run_summary.json").write_text(json.dumps({"config": {"algo_name": "OPRO"}}))
    config = write_yaml(tmp_path / "algo.yaml", {"run": {"output_dir": str(tmp_path)}})
    build = Mock(side_effect=AssertionError("Must fail before dataset reconstruction"))
    monkeypatch.setattr(DatasetConfig, "build", build)
    with pytest.raises(ValueError, match="best_macro.yaml"):
        evaluate(load_config_args(config, ["--eval.prompts", "best_macro"])[1].config)
    build.assert_not_called()


@pytest.mark.parametrize("override", [None, ["--eval.task-llm.name", "openai/eval-model", "--eval.task-llm.max-tokens", "77"]])
def test_eval_task_llm_overrides_train_task_llm(tmp_path, monkeypatch, override):
    from prompt_moose.cli.common import load_config_args

    context, algo_path = _pareto_run(tmp_path, monkeypatch, {"a00001": {"first": {"accuracy": 1.0}}})
    argv = ["eval", algo_path, "--eval.prompts", "a00001", "--run.verbosity", "0", *(override or [])]
    assert main(argv) == 0
    config = context.evaluate_prompt.call_args.kwargs["model_config"]
    if override is None:
        assert config is None
        return
    train = load_config_args(algo_path, [])[1].config.train.task_llm
    assert config["name"] == "openai/eval-model" and config["max_tokens"] == 77
    assert config["api_key_name"] == train.api_key_name and config["temperature"] == train.temperature
