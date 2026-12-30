"""Native Morphic merging across file, inline JSON and leaf overrides."""
import json
import pytest
import yaml
import prompt_moose.algorithm
from prompt_moose.cli.common import load_config_args

def parsed(path, argv):
    return load_config_args(path, argv)[1]

from prompt_moose.config_generator import ALGORITHM_GENERATORS, get_config_generator


@pytest.fixture
def config_path(tmp_path):
    generator = get_config_generator("opro")()
    config = generator.algo_config(dataset_path="dataset.yaml", initial_prompt_path="prompt.yaml").model_dump(mode="json")
    for role in generator.llm_roles:
        config["train"][role + "_llm"]["name"] = "offline"
    for name, document in (("main", config), ("dataset", generator.dataset_config()), ("prompt", generator.prompt_config())):
        (tmp_path / (name + ".yaml")).write_text(yaml.safe_dump(document))
    return str(tmp_path / "main.yaml")


@pytest.mark.parametrize("spelling", ["task-llm.max-tokens"])
def test_native_nested_json_leaf_merge(config_path, spelling):
    args = parsed(config_path, ["--train", json.dumps({"steps": 9}),
                                     "--train." + spelling, "500"])
    assert args.config.train.steps == 9
    assert args.config.train.batch_size == 32
    assert args.config.train.task_llm.name == "offline"
    assert args.config.train.task_llm.max_tokens == 500
    assert args.config.train.optimizer_llm.name == "offline"
    assert args.config.train.steps == 9


@pytest.mark.parametrize("flag", ["--train.task_llm.max_tokens", "--eval.pareto.pareto_sample_size"])
def test_underscore_cli_flags_are_rejected(config_path, flag):
    with pytest.raises(SystemExit) as exc:
        parsed(config_path, [flag, "500"])
    assert exc.value.code == 2


def test_hyphenated_api_key_keeps_typed_model(config_path):
    from prompt_moose.runtime_config import LLMConfig

    args = parsed(config_path, ["--train.task-llm.api-key", "CUSTOM_KEY"])
    assert isinstance(args.config.train.task_llm, LLMConfig)
    assert args.config.train.task_llm.api_key_name == "CUSTOM_KEY"
    assert args.config.train.task_llm.name == "offline"


@pytest.mark.parametrize("value", ['["KEY_1","KEY_2"]', "KEY_1,KEY_2"])
def test_api_key_name_list_override(config_path, value):
    args = parsed(config_path, ["--train.task-llm.api-key-name", value,
                                "--eval.task-llm.api-key-name", "KEY_3"])
    assert args.config.train.task_llm.api_key_name == ["KEY_1", "KEY_2"]
    assert args.config.eval.task_llm.api_key_name == "KEY_3"


def test_api_key_name_list_from_yaml(tmp_path, config_path):
    config = yaml.safe_load(open(config_path, encoding="utf-8"))
    config["train"]["task_llm"]["api_key_name"] = ["KEY_1", "KEY_2"]
    (tmp_path / "main.yaml").write_text(yaml.safe_dump(config))
    args = parsed(str(tmp_path / "main.yaml"), [])
    assert args.config.train.task_llm.api_key_name == ["KEY_1", "KEY_2"]
    assert args.config.train.optimizer_llm.api_key_name == config["train"]["optimizer_llm"]["api_key_name"]


def _write_llm(path, **fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"llm": {"api_key_name": "LLM_KEY", **fields}}))


def test_llm_references_resolve_relative_to_main_yaml(tmp_path, config_path):
    _write_llm(tmp_path / "llm" / "task.yaml", name="file-task", max_tokens=77)
    _write_llm(tmp_path / "llm" / "other.yaml", name="file-other", temperature=0.3)
    config = yaml.safe_load(open(config_path, encoding="utf-8"))
    config["train"]["task_llm"] = "llm/task.yaml"
    config["eval"]["task_llm"] = {"max_tokens": 5}
    (tmp_path / "main.yaml").write_text(yaml.safe_dump(config))
    args = parsed(str(tmp_path / "main.yaml"), []).config
    assert (args.train.task_llm.name, args.train.task_llm.max_tokens) == ("file-task", 77)
    assert (args.eval.task_llm.name, args.eval.task_llm.max_tokens) == ("file-task", 5)
    args = parsed(str(tmp_path / "main.yaml"), [
        "--train.optimizer-llm", "llm/other.yaml", "--train.optimizer-llm.max-tokens", "9",
        "--eval.task-llm=llm/other.yaml"]).config
    assert (args.train.optimizer_llm.name, args.train.optimizer_llm.temperature) == ("file-other", 0.3)
    assert args.train.optimizer_llm.max_tokens == 9
    assert args.eval.task_llm.name == "file-other"


def test_llm_reference_requires_single_llm_mapping(tmp_path, config_path):
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump({"name": "flat"}))
    with pytest.raises(ValueError, match="only an `llm` mapping"):
        parsed(config_path, ["--train.task-llm", "bad.yaml"])


def test_eval_defaults_and_native_lists(config_path):
    args = parsed(config_path, ["--eval.prompts", '["0","best_macro"]'])
    assert args.config.eval.prompts == ["0", "best_macro"]
    assert args.config.eval.metrics == ["accuracy"]
    args = parsed(config_path, ["--eval.prompts", "0,best_macro",
                                    "--eval.metrics", '["accuracy","mae"]'])
    assert args.config.eval.prompts == ["0", "best_macro"]
    assert args.config.eval.metrics == ["accuracy", "mae"]


def test_eval_pareto_is_nested_under_eval(config_path):
    args = parsed(config_path, ["--eval.pareto.pareto-sample-size", "3",
                                "--eval.pareto.max-sampled-combinations", "1500",
                                "--eval.pareto.reference-point", "[0,0]"])
    assert args.config.eval.pareto.pareto_sample_size == 3
    assert args.config.eval.pareto.max_sampled_combinations == 1500
    assert args.config.eval.pareto.reference_point == [0.0, 0.0]
    assert args.config.eval.seed == 42
    with pytest.raises(SystemExit):
        parsed(config_path, ["--pareto.pareto-sample-size", "3"])


@pytest.mark.parametrize("override", [["--train.steps", "oops"], ["--train.typo", "3"],
                                      ["--run.start-step", "0"], ["--eval.metrics", "[]"]])
def test_invalid_overrides(config_path, override):
    with pytest.raises((ValueError, SystemExit)):
        parsed(config_path, [*override])


def test_repository_example_loads_without_model_pools(monkeypatch):
    from prompt_moose.runtime_config import LLMConfig
    def reject(self):
        raise AssertionError("parsing must not build model pools")
    monkeypatch.setattr(LLMConfig, "build", reject)
    path = str(__import__("pathlib").Path(__file__).parents[1] / "expt" / "configs" / "algo" / "opro.yaml")
    args = parsed(path, ["--train.steps", "3"])
    assert args.config.train.steps == 3
    assert args.config.train.task_llm.name == "openrouter/nace-ai/drex-v2.0"
    assert args.config.train.optimizer_llm.reasoning.value == "max"


@pytest.mark.parametrize("name", sorted({g.algo_name for g in ALGORITHM_GENERATORS.values()}))
def test_all_selected_algorithm_schemas_hydrate(tmp_path, name):
    generator = get_config_generator(name)()
    config = generator.algo_config(dataset_path="dataset.yaml", initial_prompt_path="prompt.yaml").model_dump(mode="json")
    for role in generator.llm_roles:
        config["train"][role + "_llm"]["name"] = "offline"
    for stem, document in (("main", config), ("dataset", generator.dataset_config()), ("prompt", generator.prompt_config())):
        (tmp_path / (stem + ".yaml")).write_text(yaml.safe_dump(document))
    if name == "emoprompt":
        prompt = generator.prompt_config()
        prompt["prompt"]["initial_instruction"] = {
            i: {"target": {"instructions": f"Instruction {i}", "criteria": {}}}
            for i in range(config["train"]["seed_population_size"] or config["train"]["population_size"])
        }
        (tmp_path / "prompt.yaml").write_text(yaml.safe_dump(prompt))
    args = parsed(str(tmp_path / "main.yaml"), ["--train.steps", "2"])
    assert args.config.train.steps == 2


def test_parser_is_inherited_and_canonical_fields():
    from morphic import Typed
    from prompt_moose.cli.common import ConfigArgs, DatasetArgs, TrainArgs, EvalArgs
    assert list(ConfigArgs.model_fields) == ["name", "train", "dataset", "prompt", "run", "eval", "infer"]
    for schema in (ConfigArgs, DatasetArgs, TrainArgs, EvalArgs):
        assert schema.parse_cli_args.__func__ is Typed.parse_cli_args.__func__
    assert not issubclass(TrainArgs, ConfigArgs)
    assert not issubclass(EvalArgs, ConfigArgs)


def test_generated_algo_config_is_typed_and_validated():
    from morphic import Typed
    from pydantic import ValidationError

    config = get_config_generator("opro")().algo_config()
    assert isinstance(config, Typed)
    assert config.train.steps > 0
    assert config.train.task_llm.name is None

    invalid = config.model_dump(mode="python")
    invalid["train"]["steps"] = 0
    with pytest.raises(ValidationError):
        type(config).model_validate(invalid)


@pytest.mark.parametrize("name", sorted({g.algo_name for g in ALGORITHM_GENERATORS.values()}))
def test_typed_configuration_reaches_real_algorithm_constructor(tmp_path, name):
    from unittest.mock import Mock
    from prompt_moose.cli.common import RuntimeArgs, TrainArgs, DatasetArgs
    generator = get_config_generator(name)()
    config = generator.algo_config(dataset_path="dataset.yaml", initial_prompt_path="prompt.yaml").model_dump(mode="json")
    for role in generator.llm_roles:
        config["train"][role + "_llm"]["name"] = "offline"
    prompt = generator.prompt_config()
    if name == "emoprompt":
        prompt["prompt"]["initial_instruction"] = {
            i: {"target": {"instructions": f"Instruction {i}", "criteria": {}}}
            for i in range(config["train"]["seed_population_size"] or config["train"]["population_size"])
        }
    for stem, document in (("main", config), ("dataset", generator.dataset_config()), ("prompt", prompt)):
        (tmp_path / (stem + ".yaml")).write_text(yaml.safe_dump(document))
    _, runtime, _ = load_config_args(tmp_path / "main.yaml")
    assert isinstance(runtime, RuntimeArgs)
    assert isinstance(runtime.config.train, TrainArgs)
    assert isinstance(runtime.dataset, DatasetArgs)
    pools = {role + "_model": Mock() for role in generator.llm_roles}
    algorithm, context = generator.instantiate(runtime, llms=pools)
    assert algorithm.steps == runtime.config.train.steps
    assert context.llms is pools
    assert context.dataset.source is runtime.dataset.dataset


def test_emoprompt_sampler_reference_and_seed_defaults(tmp_path):
    from unittest.mock import Mock
    generator = get_config_generator("emoprompt")()
    config = generator.algo_config(dataset_path="dataset.yaml", initial_prompt_path="prompt.yaml").model_dump(mode="json")
    assert "num_steps" not in config["train"] and config["train"]["seed_population_size"] is None
    for role in generator.llm_roles:
        config["train"][role + "_llm"]["name"] = "offline"
    prompt = generator.prompt_config()
    prompt["prompt"]["initial_instruction"] = {
        i: {"target": {"instructions": f"Instruction {i}", "criteria": {}}} for i in range(4)}
    for stem, document in (("main", config), ("dataset", generator.dataset_config()), ("prompt", prompt)):
        (tmp_path / (stem + ".yaml")).write_text(yaml.safe_dump(document))
    pools = {role + "_model": Mock() for role in generator.llm_roles}
    _, runtime, _ = load_config_args(tmp_path / "main.yaml", [
        "--train.population-size", "4", "--train.steps", "2", "--train.seed", "7"])
    algorithm, context = generator.instantiate(runtime, llms=pools)
    assert algorithm.steps == 2 and algorithm.seed == 7
    assert len(context.initial_prompts) == 4 and algorithm.reference_point is None
    _, runtime, _ = load_config_args(tmp_path / "main.yaml", [
        "--train.population-size", "4", "--train.seed-population-size", "2",
        "--train.cfg-prompt-ids", "[0,1]", "--train.reference-point", "[0.1]"])
    algorithm, context = generator.instantiate(runtime, llms=pools)
    assert len(context.initial_prompts) == 2 and algorithm.reference_point == [0.1]
    with pytest.raises((SystemExit, ValueError), match="seed"):
        load_config_args(tmp_path / "main.yaml", ["--train.seed", "-1"])


def test_emoprompt_default_reference_point_is_origin():
    import numpy as np
    from prompt_moose.algorithm.emoprompt import EmoPromptState
    assert EmoPromptState()._resolve_reference_point(np.array([[0.4, 0.7]])).tolist() == [0.0, 0.0]


@pytest.mark.parametrize("section", ["algo", "dataset", "prompt"])
def test_every_generated_parameter_has_a_comment(tmp_path, section):
    generator = get_config_generator("opro")()
    path = tmp_path / (section + ".yaml")
    generator.generate_section(section, filepath=path, echo=False)
    lines = path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        if line.strip() and not line.lstrip().startswith("#") and ":" in line:
            assert index > 0 and lines[index - 1].lstrip().startswith("#"), line
