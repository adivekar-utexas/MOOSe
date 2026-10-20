"""Typed command schemas and the lazy top-level dispatcher."""
from importlib import import_module
from unittest.mock import Mock

from morphic import Typed
import pytest

from prompt_moo.cli import COMMANDS, main
from prompt_moo.cli.eval import EvalConfigArgs
from prompt_moo.cli.train import TrainConfigArgs
from prompt_moo.cli.gen_algo_config import AlgoConfigArgs
from prompt_moo.cli.gen_prompt_config import PromptConfigArgs


@pytest.mark.parametrize("schema", [TrainConfigArgs, EvalConfigArgs, AlgoConfigArgs, PromptConfigArgs])
def test_command_schemas_are_typed(schema):
    assert issubclass(schema, Typed)


@pytest.mark.parametrize("command", COMMANDS)
def test_dispatch_passes_only_command_arguments(command, monkeypatch):
    module = import_module("prompt_moo.cli." + COMMANDS[command][0])
    handler = Mock(return_value=17)
    monkeypatch.setattr(module, "main", handler)
    assert main([command, "--help"]) == 17
    handler.assert_called_once_with(["--help"])


@pytest.mark.parametrize("command", [None, *COMMANDS])
def test_help_exits_successfully(command, capsys):
    with pytest.raises(SystemExit) as exc:
        main(([command] if command else []) + ["--help"])
    assert exc.value.code == 0
    assert "usage:" in capsys.readouterr().out


@pytest.mark.parametrize("arguments", [[], ["unknown"]])
def test_dispatch_errors(arguments):
    with pytest.raises(SystemExit) as exc:
        main(arguments)
    assert exc.value.code == 2


def test_train_typed_values_and_dotted_prompt():
    args = TrainConfigArgs.parse_cli_args([
        "train", "--dataset", "data.yaml", "--algo", "algo.yaml",
        "--algo.initial_prompt", "prompt.json", "--start-step", "3", "--verbosity", "0",
    ])
    assert (args.dataset, args.algo, args.initial_prompt) == ("data.yaml", "algo.yaml", "prompt.json")
    assert args.start_step == 3 and args.verbosity == 0


@pytest.mark.parametrize("option", ["--ids", "--id"])
@pytest.mark.parametrize("metrics", [["accuracy", "mae"], ["accuracy,mae"], ["[accuracy,mae]"], ['["accuracy", "mae"]']])
def test_eval_typed_space_lists(option, metrics):
    args = EvalConfigArgs.parse_cli_args([
        "eval", "--config-path", "algo.yaml", option, "7", "2", "--metrics", *metrics,
        "--eval-size", "3.0", "--seed", "0",
    ])
    assert args.prompt_ids == [7, 2]
    assert args.metrics == ["accuracy", "mae"]
    assert args.eval_size == 3 and args.seed == 0


@pytest.mark.parametrize("command,schema", [("gen-algo-cfg", AlgoConfigArgs)])
@pytest.mark.parametrize("flags", [[], ["--opro", "--gpo"], ["--textgrad", "--text-g"]])
def test_generation_requires_exactly_one_selector(command, schema, flags):
    with pytest.raises(ValueError):
        schema.parse_cli_args([*flags, "--path", "out.yaml"])


@pytest.mark.parametrize("arguments", [
    ["--dataset", "d", "--algo", "a", "--start-step", "0"],
    ["--dataset", "d", "--algo", "a", "--start-step", "1.5"],
    ["--dataset", "d", "--algo", "a", "--start-step", "3.0"],
    ["--dataset", "d", "--algo", "a", "--verbosity", "-1"],
])
def test_train_invalid_numbers_exit_two(arguments):
    with pytest.raises(SystemExit) as exc:
        main(["train", *arguments])
    assert exc.value.code == 2


def test_command_env_prefixes_match_dataset_policy(monkeypatch):
    from prompt_moo.cli.gen_data_config import DatasetConfigArgs

    monkeypatch.setenv("PROMPTMOO_GEN_DATASET_OVERWRITE", "true")
    assert not DatasetConfigArgs.parse_cli_args(["--hf", "--path", "out.yaml"]).overwrite
    monkeypatch.setenv("SEED", "99")
    monkeypatch.setenv("PROMPTMOO_EVAL_SEED", "13")
    args = EvalConfigArgs.parse_cli_args(["--config-path", "a", "--id", "0"])
    # Morphic's constructor defaults take priority over environment settings,
    # matching the existing dataset command rather than adding new env overrides.
    assert args.seed == 42
    args = EvalConfigArgs.parse_cli_args(["--config-path", "a", "--id", "0", "--seed", "7"])
    assert args.seed == 7
    args = TrainConfigArgs.parse_cli_args(["--algo", "algo.yaml"])
    assert args.dataset is None


@pytest.mark.parametrize("command", ["gen-dataset-config", "gen-prompt-config", "gen-algo-config"])
def test_old_generation_commands_are_removed(command):
    with pytest.raises(SystemExit) as exc:
        main([command, "--help"])
    assert exc.value.code == 2


def test_prompt_generation_requires_no_algorithm():
    args = PromptConfigArgs.parse_cli_args(["--path", "prompts.yaml"])
    assert args.path == "prompts.yaml"
    with pytest.raises(SystemExit):
        PromptConfigArgs.parse_cli_args(["--opro", "--path", "prompts.yaml"])


@pytest.mark.parametrize("values", [["0", "2"], ["0,2"], ["[0, 2]"]])
def test_train_prompt_id_override(values):
    args = TrainConfigArgs.parse_cli_args(["--algo", "a.yaml", "--cfg-prompt-ids", *values])
    assert args.cfg_prompt_ids == [0, 2]
