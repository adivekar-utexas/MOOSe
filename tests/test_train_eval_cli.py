"""Offline train/eval CLI contracts; no model or dataset downloads."""
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

import prompt_moo.algorithm
from prompt_moo.cli import main
from prompt_moo.config_generator import get_config_generator
from prompt_moo.prompt_template import PromptTemplate
from prompt_moo.runtime_config import DatasetConfig


def write_yaml(path, config):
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
    algo = generator.algo_config(dataset_path="missing.yaml", initial_prompt_path="missing-prompt.yaml")
    for role in generator.llm_roles:
        algo["algorithm"][role + "_llm"]["name"] = "openai/offline"
    algo_path = write_yaml(tmp_path / "config" / "algo.yaml", algo)
    return generator, dataset, dataset_path, prompt_path, algo, algo_path


@pytest.mark.parametrize("explicit_prompt", [False, True])
def test_public_load_training_config(training_files, monkeypatch, tmp_path, explicit_prompt):
    from prompt_moo.cli.train_eval import load_training_config
    from prompt_moo.runtime_config import LLMConfig

    generator, dataset, dataset_path, prompt_path, algo, algo_path = training_files
    algo["algorithm"]["initial_prompt"] = "../prompt.yaml"
    write_yaml(Path(algo_path), algo)
    build = Mock(side_effect=AssertionError("Loading config must not create model pools"))
    monkeypatch.setattr(LLMConfig, "build", build)
    loaded_generator, config, root = load_training_config(
        Path(dataset_path), Path(algo_path),
        initial_prompt_path=Path(prompt_path) if explicit_prompt else None,
        output_dir=tmp_path / "run", start_step=2, verbosity=0,
    )
    assert isinstance(loaded_generator, type(generator))
    assert root == Path(algo_path).parent
    assert config["config_version"] == 2
    assert config["task_losses"] == dataset["task_losses"]
    assert config["dataset"]["path"]["train"] == str(tmp_path / "data" / "train.csv")
    assert "initial_prompt" not in config["algorithm"]
    assert config["algorithm"]["prompt"] == yaml.safe_load(Path(prompt_path).read_text())["prompt"]
    assert config["run"]["output_dir"] == str(tmp_path / "run")
    assert config["run"]["start_step"] == 2
    assert config["run"]["verbosity"] == 0
    build.assert_not_called()
    pools = {role + "_model": Mock() for role in generator.llm_roles}
    _, context = loaded_generator.instantiate(config, llms=pools, base_dir=str(root))
    assert context.dataset.source.path["test"] == str(tmp_path / "data" / "test.csv")
    assert isinstance(context.initial_prompt, PromptTemplate)
    assert context.llms == pools


def install_training_mocks(monkeypatch, generator):
    from prompt_moo.runtime_config import LLMConfig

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
        from prompt_moo.algo_builder import AlgorithmBuilder

        prompt = AlgorithmBuilder(dataset=DatasetConfig(**dataset["dataset"]).build()).get_initial_prompt()
        prompt_path = str(tmp_path / "prompt.json")
        with open(prompt_path, "w", encoding="utf-8") as stream:
            json.dump(prompt.artifact(), stream)
    assert main(["train", "--dataset", dataset_path, "--algo", algo_path,
                 "--algo.initial_prompt", prompt_path, "--output-dir", "outputs/custom", "--start-step", "2"]) == 0
    config, context = build.call_args.args
    assert config["task_losses"] == dataset["task_losses"]
    assert context.dataset.source.path["train"] == str(tmp_path / "data" / "train.csv")
    assert isinstance(context.initial_prompt, PromptTemplate)
    algorithm.train.assert_called_once_with(dataset=context.dataset, initial_prompt=context.initial_prompt,
                                            output_dir="outputs/custom", start_step=2)
    assert capsys.readouterr().out.strip() == "outputs/offline-run"
    for pool in pools:
        pool.stop.assert_called_once_with()


def test_train_config_relative_prompt_and_cleanup_on_error(training_files, monkeypatch):
    generator, _, dataset_path, _, algo, algo_path = training_files
    algo["algorithm"]["initial_prompt"] = "../prompt.yaml"
    write_yaml(Path(algo_path), algo)
    algorithm, _, pools, _ = install_training_mocks(monkeypatch, generator)
    algorithm.train.side_effect = RuntimeError("optimization failed")
    pools[0].stop.side_effect = RuntimeError("cleanup failed")
    with pytest.raises(RuntimeError, match="optimization failed"):
        main(["train", "--dataset", dataset_path, "--algo", algo_path])
    for pool in pools:
        pool.stop.assert_called_once_with()


def test_train_pool_cleanup_on_constructor_failure(training_files, monkeypatch):
    generator, _, dataset_path, prompt_path, _, algo_path = training_files
    _, build, pools, _ = install_training_mocks(monkeypatch, generator)
    build.side_effect = ValueError("bad constructor")
    with pytest.raises(SystemExit) as exc:
        main(["train", "--dataset", dataset_path, "--algo", algo_path, "--algo.initial_prompt", prompt_path])
    assert exc.value.code == 2
    for pool in pools:
        pool.stop.assert_called_once_with()


def test_train_invalid_input_never_builds_pools(training_files, monkeypatch):
    generator, _, dataset_path, prompt_path, algo, algo_path = training_files
    _, _, _, factory = install_training_mocks(monkeypatch, generator)
    algo["algorithm"]["typo"] = True
    write_yaml(Path(algo_path), algo)
    with pytest.raises(SystemExit) as exc:
        main(["train", "--dataset", dataset_path, "--algo", algo_path, "--algo.initial_prompt", prompt_path])
    assert exc.value.code == 2
    factory.assert_not_called()


@pytest.mark.parametrize("metrics", [["[accuracy,mae]"], ['["accuracy", "mae"]'], ["accuracy", "mae"], ["accuracy,mae"]])
def test_eval_list_forms_and_default_split(tmp_path, monkeypatch, capsys, metrics):
    import prompt_moo.context_manager as module

    context = Mock()
    context.eval_prompt_path.return_value = "run/evals/eval_prompt_id_0.parquet"
    factory = Mock(return_value=context)
    monkeypatch.setattr(module, "SingleRunContext", Mock(of=factory))
    (tmp_path / "run_summary.json").write_text('{"config": {"algo_name": "EmoPrompt"}}')
    assert main(["eval", "--dir", str(tmp_path), "--id=0", "--metrics", *metrics]) == 0
    factory.assert_called_once_with("EmoPrompt", run_dir=str(tmp_path))
    context.evaluate_prompt.assert_called_once_with(0, ["accuracy", "mae"], split="test", batch_size=None, verbosity=1)
    assert "eval_prompt_id_0.parquet" in capsys.readouterr().out


def test_eval_explicit_options(tmp_path, monkeypatch):
    import prompt_moo.context_manager as module

    context = Mock()
    factory = Mock(return_value=context)
    monkeypatch.setattr(module, "SingleRunContext", Mock(of=factory))
    (tmp_path / "run_summary.json").write_text('{"config": {"algo_name": "OPRO"}}')
    main(["eval", "--dir", str(tmp_path), "--id", "7", "--split", "val", "--batch-size", "4", "--verbosity", "0"])
    factory.assert_called_once_with("OPRO", run_dir=str(tmp_path))
    context.evaluate_prompt.assert_called_once_with(7, ["accuracy"], split="val", batch_size=4, verbosity=0)


@pytest.mark.parametrize("arguments", [
    ["train"], ["eval"], ["eval", "--dir", "run", "--id", "-1"],
    ["eval", "--dir", "run", "--id", "1", "--metrics", "[]"],
    ["eval", "--dir", "run", "--id", "1", "--batch-size", "0"],
    ["eval", "--dir", "run", "--id", "1", "--metrics", "[1]"],
    ["eval", "--dir", "run", "--id", "1", "--split", "unknown"],
])
def test_invalid_arguments(arguments):
    with pytest.raises(SystemExit) as exc:
        main(arguments)
    assert exc.value.code == 2


def test_actual_cli_train_then_eval_with_fake_pools(tmp_path, monkeypatch):
    from prompt_moo import SingleRunContext, temp_config
    from prompt_moo.runtime_config import LLMConfig
    from tests.test_saved_prompt_evaluation import Pool, fixture_data

    dataset, _, prompt = fixture_data(tmp_path)
    generator = get_config_generator("opro")()
    dataset_path = write_yaml(tmp_path / "dataset.yaml", {
        "dataset": dataset.source.model_dump(mode="json"), "task_losses": {"rating": "accuracy"},
    })
    prompt_path = tmp_path / "initial.json"
    prompt_path.write_text(json.dumps(prompt.artifact()), encoding="utf-8")
    algo = generator.algo_config()
    algo["algorithm"].update(steps=1, batch_size=2, num_candidates=2, num_task_demonstrations=0)
    algo["run"].update(verbosity=0, substep_delay=0)
    for role in generator.llm_roles:
        algo["algorithm"][role + "_llm"]["name"] = "fake"
    algo_path = write_yaml(tmp_path / "algo.yaml", algo)
    pools = []

    def build(config):
        pool = Pool(optimizer="optimizer" in config.api_key_name.lower())
        pool._promptmoo_model_config = config.model_dump(mode="json")
        pools.append(pool)
        return pool

    for role in generator.llm_roles:
        algo["algorithm"][role + "_llm"]["api_key_name"] = role.upper() + "_KEY"
    write_yaml(Path(algo_path), algo)
    monkeypatch.setattr(LLMConfig, "build", build)
    run = tmp_path / "run"
    with temp_config(substep_delay=0, batch_invocation_timeout=10):
        assert main(["train", "--dataset", dataset_path, "--algo", algo_path,
                     "--algo.initial_prompt", str(prompt_path), "--output-dir", str(run)]) == 0
    assert all(pool.stopped for pool in pools)
    assert not list(run.glob("eval*"))
    assert main(["eval", "--dir", str(run), "--id", "0", "--metrics", "[accuracy,mae]", "--verbosity", "0"]) == 0
    assert all(pool.stopped for pool in pools)
    frame = SingleRunContext(run_dir=str(run)).load_eval_prompt_data(0)
    assert len(frame) == 2
    assert set(frame["inputs"].apply(lambda value: value["text"])) == {"heldout", "heldout2"}
    assert frame["rating_accuracy"].tolist() == [1, 1]


def test_generation_remains_independent(tmp_path, monkeypatch):
    import prompt_moo.cli.train_eval as module

    monkeypatch.setattr(module, "train", Mock(side_effect=AssertionError("unexpected training")))
    monkeypatch.setattr(module, "evaluate", Mock(side_effect=AssertionError("unexpected evaluation")))
    path = tmp_path / "prompt.yaml"
    assert main(["gen-prompt-config", "--opro", "--path", str(path)]) == 0
    assert "prompt" in yaml.safe_load(path.read_text(encoding="utf-8"))
