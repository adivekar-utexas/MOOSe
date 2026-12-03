"""Core prompt-library generation, selection, and runtime compatibility."""
from unittest.mock import Mock

import pandas as pd
import pytest
import yaml

import prompt_moose.algorithm
from prompt_moose.config_generator import (
    _CommentingYamlEmitter,
    _flatten,
    _select_instruction_maps,
    generate_prompt_config,
    get_config_generator,
    prompt_config,
)


@pytest.mark.parametrize("name", ["opro", "gpo", "textgrad", "emoprompt"])
def test_algorithm_independent_prompt_generation(tmp_path, name):
    generator = get_config_generator(name)()
    expected = prompt_config()
    assert generator.prompt_config() == expected
    assert "initial_instructions" not in expected["prompt"]
    assert expected["prompt"]["initial_instruction"] == {0: {"target": {
        "instructions": "<Enter your instruction here for target>", "criteria": {"0": None, "1": None}}}}
    direct = tmp_path / "direct.yaml"
    section = tmp_path / "section.yaml"
    generate_prompt_config(direct, echo=False)
    generator.generate_section("prompt", filepath=section, echo=False)
    assert direct.read_text() == section.read_text()
    assert yaml.safe_load(direct.read_text()) == expected
    with pytest.raises(FileExistsError):
        generate_prompt_config(direct, echo=False)
    generate_prompt_config(direct, overwrite=True, echo=False)


def entry(text):
    return {"target": {"instructions": text, "criteria": {"0": None, "1": None}}}


def selection(name="opro", ids=None, size=2):
    return {"prompt": {"initial_instruction": {9: entry("first"), 2: entry("second")}},
            "cfg_prompt_ids": ids, "seed_population_size": size}


@pytest.mark.parametrize("name", ["opro", "gpo", "textgrad"])
def test_single_selection_uses_file_order(name):
    config = selection(name)
    assert _select_instruction_maps(config, ["target"], name) == [entry("first")]
    assert config["cfg_prompt_ids"] == [9]
    config["cfg_prompt_ids"] = [2]
    assert _select_instruction_maps(config, ["target"], name) == [entry("second")]
    config["cfg_prompt_ids"] = [9, 2]
    with pytest.raises(ValueError, match="exactly one"):
        _select_instruction_maps(config, ["target"], name)


def test_population_selection_never_repeats():
    config = selection()
    assert _select_instruction_maps(config, ["target"], "emoprompt") == [entry("first"), entry("second")]
    assert config["cfg_prompt_ids"] == [9, 2]
    for ids, size in [(None, 3), ([9], 2), ([9, 2], 1), ([9, 9], 2)]:
        with pytest.raises(ValueError, match="exactly|distinct"):
            _select_instruction_maps(selection(ids=ids, size=size), ["target"], "emoprompt")


@pytest.mark.parametrize("ids", [[], [100], [-1], [True], ["9"], "9"])
def test_invalid_selected_ids(ids):
    with pytest.raises(ValueError, match="cfg_prompt_ids"):
        _select_instruction_maps(selection(ids=ids), ["target"], "opro")


@pytest.mark.parametrize("library", [
    {}, [], {-1: entry("x")}, {True: entry("x")}, {"0": entry("x")}, {0: "x"},
    {0: {"other": entry("x")["target"]}},
    # Plain strings and missing criteria are rejected; only the structured schema is accepted.
    {0: {"target": "x"}}, {0: {"target": {"instructions": "x"}}},
    {0: {"target": {"instructions": "", "criteria": {}}}},
    {0: {"target": {"instructions": "x", "criteria": {"0": 1}}}},
])
def test_invalid_library(library):
    config = selection()
    config["prompt"]["initial_instruction"] = library
    with pytest.raises(ValueError, match="initial_instruction"):
        _select_instruction_maps(config, ["target"], "opro")


def test_partial_and_null_criteria_are_accepted():
    config = selection()
    config["prompt"]["initial_instruction"] = {0: {"target": {"instructions": "x", "criteria": {"1": "Yes."}}},
                                               1: {"target": {"instructions": "y", "criteria": {}}}}
    assert _select_instruction_maps(config, ["target"], "opro") == [
        {"target": {"instructions": "x", "criteria": {"1": "Yes."}}}]


def test_conflicting_and_legacy_instruction_fields():
    config = selection()
    config["prompt"]["initial_instructions"] = [{"target": "legacy"}]
    with pytest.raises(ValueError, match="only one"):
        _select_instruction_maps(config, ["target"], "opro")
    del config["prompt"]["initial_instruction"]
    assert _select_instruction_maps(config, ["target"], "opro") == [{"target": "legacy"}]


def test_cli_prompt_yaml_rejects_plain_string_instructions(tmp_path):
    from prompt_moose.cli.common import PromptArgs, yaml_schema
    path = tmp_path / "prompt.yaml"
    document = prompt_config()
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    assert yaml_schema(PromptArgs, path).parse_cli_args([]).prompt.initial_instruction == document["prompt"]["initial_instruction"]
    document["prompt"]["initial_instruction"] = {0: {"target": "Plain string."}}
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(ValueError, match="Plain-string instructions are not supported"):
        yaml_schema(PromptArgs, path).parse_cli_args([])
    del document["prompt"]["initial_instruction"]
    document["prompt"]["initial_instructions"] = [{"target": {"instructions": "x", "criteria": {}}}]
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(ValueError):
        yaml_schema(PromptArgs, path).parse_cli_args([])


@pytest.mark.parametrize("name", ["opro", "gpo", "textgrad", "emoprompt"])
def test_runtime_resolves_library_without_leaking_to_prompt(tmp_path, monkeypatch, name):
    generator = get_config_generator(name)()
    config = generator.runtime_config().model_dump()
    config["algorithm"]["prompt"].pop("initial_instructions")
    config["algorithm"]["prompt"]["initial_instruction"] = selection()["prompt"]["initial_instruction"]
    if name == "emoprompt":
        config["algorithm"]["seed_population_size"] = 2
    for role in generator.llm_roles:
        config["algorithm"][role + "_llm"].update(name="openai/mock", api_key_name="MOCK_KEY")
    frame = pd.DataFrame({"input": ["x"] * 5, "target": [0, 1, 0, 1, 0]})
    for split in ("train", "test"):
        path = tmp_path / (split + ".csv")
        frame.to_csv(path, index=False)
        config["dataset"]["path"][split] = str(path)
    config["dataset"]["format"] = "csv"
    parsed = yaml.safe_load(_CommentingYamlEmitter(generator, config).render())
    assert list(parsed["algorithm"]["prompt"]["initial_instruction"]) == [9, 2]
    assert "initial_instructions" not in parsed["algorithm"]["prompt"]
    assert "algorithm.prompt.initial_instruction" in _flatten(parsed)
    parsed = generator.validate_runtime(generator.from_values(parsed)).model_dump()
    assert parsed["algorithm"]["cfg_prompt_ids"] == ([9, 2] if name == "emoprompt" else [9])
    # GPO's legacy builder has an unrelated _training_kwargs signature mismatch.
    if name == "gpo":
        monkeypatch.setattr(type(generator), "build_algorithm", Mock(return_value=Mock()))
    _, context = generator.instantiate(generator.from_values(parsed), llms={role + "_model": Mock() for role in generator.llm_roles})
    assert context.initial_prompt.instruction["target"].instructions == "first"
    assert context.initial_prompt.instruction["target"].criteria == {"0": None, "1": None}
    if name == "emoprompt":
        assert [p.instruction["target"].instructions for p in context.initial_prompts] == ["first", "second"]
    assert "initial_instructions" not in parsed["algorithm"]["prompt"]


def test_legacy_runtime_validation_and_id_override():
    generator = get_config_generator("opro")()
    config = generator.runtime_config().model_dump()
    for role in generator.llm_roles:
        config["algorithm"][role + "_llm"].update(name="openai/mock", api_key_name="MOCK_KEY")
    config["algorithm"]["prompt"]["initial_instructions"] = [{"target": "legacy"}]
    config = generator.validate_runtime(generator.from_values(config)).model_dump()
    assert "initial_instruction" not in config["algorithm"]["prompt"]
    config = generator.apply_runtime_overrides(generator.from_values(config), {"algorithm.cfg_prompt_ids": "[2]"})
    config = config.model_dump()
    assert config["algorithm"]["cfg_prompt_ids"] == [2]
    assert generator.algo_config().train.cfg_prompt_ids is None
