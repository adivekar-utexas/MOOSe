"""Core prompt-library generation, selection, and runtime compatibility."""
from unittest.mock import Mock

import pandas as pd
import pytest
import yaml

import prompt_moo.algorithm
from prompt_moo.config_generator import (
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
    assert expected["prompt"]["initial_instruction"] == {0: {"target": "<Enter your instruction here for target>"}}
    direct = tmp_path / "direct.yaml"
    section = tmp_path / "section.yaml"
    generate_prompt_config(direct, echo=False)
    generator.generate_section("prompt", filepath=section, echo=False)
    assert direct.read_text() == section.read_text()
    assert yaml.safe_load(direct.read_text()) == expected
    with pytest.raises(FileExistsError):
        generate_prompt_config(direct, echo=False)
    generate_prompt_config(direct, overwrite=True, echo=False)


def selection(name="opro", ids=None, size=2):
    return {"prompt": {"initial_instruction": {9: {"target": "first"}, 2: {"target": "second"}}},
            "cfg_prompt_ids": ids, "seed_population_size": size}


@pytest.mark.parametrize("name", ["opro", "gpo", "textgrad"])
def test_single_selection_uses_file_order(name):
    config = selection(name)
    assert _select_instruction_maps(config, ["target"], name) == [{"target": "first"}]
    assert config["cfg_prompt_ids"] == [9]
    config["cfg_prompt_ids"] = [2]
    assert _select_instruction_maps(config, ["target"], name) == [{"target": "second"}]
    config["cfg_prompt_ids"] = [9, 2]
    with pytest.raises(ValueError, match="exactly one"):
        _select_instruction_maps(config, ["target"], name)


def test_population_selection_never_repeats():
    config = selection()
    assert _select_instruction_maps(config, ["target"], "emoprompt") == [{"target": "first"}, {"target": "second"}]
    assert config["cfg_prompt_ids"] == [9, 2]
    for ids, size in [(None, 3), ([9], 2), ([9, 2], 1), ([9, 9], 2)]:
        with pytest.raises(ValueError, match="exactly|distinct"):
            _select_instruction_maps(selection(ids=ids, size=size), ["target"], "emoprompt")


@pytest.mark.parametrize("ids", [[], [100], [-1], [True], ["9"], "9"])
def test_invalid_selected_ids(ids):
    with pytest.raises(ValueError, match="cfg_prompt_ids"):
        _select_instruction_maps(selection(ids=ids), ["target"], "opro")


@pytest.mark.parametrize("library", [{}, [], {-1: {"target": "x"}}, {True: {"target": "x"}},
                                      {"0": {"target": "x"}}, {0: "x"}, {0: {"other": "x"}}])
def test_invalid_library(library):
    config = selection()
    config["prompt"]["initial_instruction"] = library
    with pytest.raises(ValueError, match="initial_instruction"):
        _select_instruction_maps(config, ["target"], "opro")


def test_conflicting_and_legacy_instruction_fields():
    config = selection()
    config["prompt"]["initial_instructions"] = [{"target": "legacy"}]
    with pytest.raises(ValueError, match="only one"):
        _select_instruction_maps(config, ["target"], "opro")
    del config["prompt"]["initial_instruction"]
    assert _select_instruction_maps(config, ["target"], "opro") == [{"target": "legacy"}]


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
