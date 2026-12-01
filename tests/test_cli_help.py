"""Offline help contracts across the full registered command surface."""
from importlib import import_module
from pathlib import Path
from typing import Dict, Iterator, List
from unittest.mock import Mock
from uuid import uuid4
import shutil
import re

import pytest
import yaml

from prompt_moo.cli import COMMANDS, main
from prompt_moo.cli.common import ConfigArgs, RunArgs
from prompt_moo.cli.infer import InferCommandArgs
from prompt_moo.config import promptmoo_config
from prompt_moo.config_generator import ALGORITHM_GENERATORS, get_config_generator
from prompt_moo.runtime_config import DatasetConfig, LLMConfig


@pytest.fixture
def help_directory() -> Iterator[Path]:
    directory: Path = Path.cwd() / (".cli-help-test-" + uuid4().hex)
    directory.mkdir()
    try:
        yield directory
    finally:
        shutil.rmtree(directory)


@pytest.fixture
def offline_help(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    forbidden: Mock = Mock(side_effect=AssertionError("Help must not execute runtime work"))
    monkeypatch.setattr(LLMConfig, "build", forbidden)
    monkeypatch.setattr(DatasetConfig, "build", forbidden)
    for command, (module_name, _) in COMMANDS.items():
        module = import_module("prompt_moo.cli." + module_name)
        handler: str = {"train": "train", "eval": "evaluate", "infer": "infer"}.get(command, "generate")
        monkeypatch.setattr(module, handler, forbidden)
    configuration: Dict[str, object] = promptmoo_config.model_dump(mode="python")
    schemas: List[Dict[str, object]] = [dict(schema.model_config) for schema in
                                      (ConfigArgs, RunArgs, InferCommandArgs)]
    yield
    forbidden.assert_not_called()
    assert promptmoo_config.model_dump(mode="python") == configuration
    assert [dict(schema.model_config) for schema in (ConfigArgs, RunArgs, InferCommandArgs)] == schemas


@pytest.mark.parametrize("command", [None, "init", *COMMANDS])
@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_all_help_is_detailed_and_offline(
    *, command: str, flag: str, offline_help: None, capsys: pytest.CaptureFixture[str],
) -> None:
    arguments: List[str] = (command.split() if command is not None else []) + [flag]
    with pytest.raises(SystemExit) as result:
        main(arguments)
    assert result.value.code == 0
    output: str = capsys.readouterr().out
    assert "usage: promptmoo" in output
    assert "json" not in output.lower()
    assert all("_" not in flag for flag in re.findall(r"--[\w.-]+", output))
    assert "Examples:" in output
    assert "required" in output.lower()
    if command == "init":
        assert all(sub in output for sub in ("dataset", "prompt", "expt"))
    elif command is not None:
        assert COMMANDS[command][1] in output
        assert "Arguments:" in output
        assert "--help" in output
    if command == "train":
        assert "--train.steps 6 replaces YAML train.steps, running 6 optimization steps" in output
    if command == "infer":
        assert "--infer.task-llm.max-tokens" in output
        assert "--infer.infer-size" in output
        assert "--overrides" not in output


@pytest.mark.parametrize("command", ["train", "eval"])
@pytest.mark.parametrize("algorithm", sorted(ALGORITHM_GENERATORS))
def test_config_help_exposes_dynamic_fields_without_loading_references(
    *, command: str, algorithm: str, help_directory: Path, offline_help: None,
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path: Path = help_directory / "main.yaml"
    content: str = yaml.safe_dump({"name": algorithm, "dataset": "missing-data.yaml",
                                  "prompt": "missing-prompt.yaml", "train": {"steps": 999}})
    config_path.write_text(content, encoding="utf-8")
    generator = get_config_generator(algorithm)()
    monkeypatch.setattr(type(generator), "instantiate", Mock(side_effect=AssertionError("No models")))
    with pytest.raises(SystemExit) as result:
        main([command, str(config_path), "--train.steps", "6", "--help"])
    assert result.value.code == 0
    output: str = capsys.readouterr().out
    for parameter in generator.runtime_params():
        if parameter.key.startswith("algorithm."):
            key: str = parameter.key.removeprefix("algorithm.")
            if "." not in key and key not in ("name", "prompt"):
                assert "--train." + key.replace("_", "-") in output
    assert config_path.read_text(encoding="utf-8") == content
    assert list(help_directory.iterdir()) == [config_path]


@pytest.mark.parametrize("command", ["train", "eval"])
def test_help_algorithm_specific_options_do_not_leak(
    *, command: str, help_directory: Path, capsys: pytest.CaptureFixture[str], offline_help: None,
) -> None:
    outputs: Dict[str, str] = {}
    for algorithm in ("gpo", "opro"):
        config_path: Path = help_directory / (algorithm + ".yaml")
        config_path.write_text(yaml.safe_dump({"name": algorithm}), encoding="utf-8")
        with pytest.raises(SystemExit) as result:
            main([command, str(config_path), "--help"])
        assert result.value.code == 0
        outputs[algorithm] = capsys.readouterr().out
    assert "--train.warmup-steps" in outputs["gpo"]
    assert "--train.warmup-steps" not in outputs["opro"]
