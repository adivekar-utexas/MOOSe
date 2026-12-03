"""Typed command schemas and the lazy top-level dispatcher."""
from importlib import import_module
from unittest.mock import Mock

from morphic import Typed
import pytest

from prompt_moose.cli import COMMANDS, main
from prompt_moose.cli.common import EvalArgs, TrainArgs
from prompt_moose.cli.init_expt import AlgoConfigArgs
from prompt_moose.cli.init_prompt import PromptConfigArgs


@pytest.mark.parametrize("schema", [TrainArgs, EvalArgs, AlgoConfigArgs, PromptConfigArgs])
def test_command_schemas_are_typed(schema):
    assert issubclass(schema, Typed)


@pytest.mark.parametrize("command", COMMANDS)
def test_dispatch_passes_only_command_arguments(command, monkeypatch):
    module = import_module("prompt_moose.cli." + COMMANDS[command][0])
    handler = Mock(return_value=17)
    monkeypatch.setattr(module, "main", handler)
    assert main([*command.split(), "--help"]) == 17
    handler.assert_called_once_with(["--help"])


@pytest.mark.parametrize("command", [None, "init", *COMMANDS])
def test_help_exits_successfully(command, capsys):
    with pytest.raises(SystemExit) as exc:
        main((command.split() if command else []) + ["--help"])
    assert exc.value.code == 0
    assert "usage:" in capsys.readouterr().out


@pytest.mark.parametrize("arguments", [[], ["unknown"], ["init"], ["init", "algo"]])
def test_dispatch_errors(arguments):
    with pytest.raises(SystemExit) as exc:
        main(arguments)
    assert exc.value.code == 2


@pytest.mark.parametrize("command,schema", [("init expt", AlgoConfigArgs)])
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


@pytest.mark.parametrize("command", ["gen-dataset-config", "gen-prompt-config", "gen-algo-config",
                                     "gen-dataset-cfg", "gen-prompt-cfg", "gen-algo-cfg"])
def test_old_generation_commands_are_removed(command):
    with pytest.raises(SystemExit) as exc:
        main([command, "--help"])
    assert exc.value.code == 2


def test_prompt_generation_requires_no_algorithm():
    args = PromptConfigArgs.parse_cli_args(["--path", "prompts.yaml"])
    assert args.path == "prompts.yaml"
    with pytest.raises(SystemExit):
        PromptConfigArgs.parse_cli_args(["--opro", "--path", "prompts.yaml"])
