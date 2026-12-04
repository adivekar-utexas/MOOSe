"""Validation contracts for generated configuration and constructor models."""
from unittest.mock import Mock

import pytest
from morphic import Typed

from prompt_moose.config_generator import (
    GeneratedConfig, RunConfigContext, TaskLosses, TemperatureKwargs, TrainingKwargs,
    get_config_generator,
)
from prompt_moose.data_structures import Task


@pytest.mark.parametrize("name", ["opro", "gpo", "textgrad", "emoprompt"])
def test_generated_configs_are_nested_validated_models(name: str) -> None:
    generator = get_config_generator(name)()
    config = generator.default_config()
    runtime = generator.runtime_config()
    assert isinstance(config, Typed)
    assert isinstance(config.run, Typed)
    assert isinstance(runtime.algorithm, Typed)
    assert runtime.algorithm.name == name
    changed = generator.apply_overrides(config, {"run.steps": "12"})
    assert changed.run.steps == 12
    assert config.run.steps != changed.run.steps
    with pytest.raises(ValueError):
        generator.apply_overrides(config, {"run.steps": 0})
    with pytest.raises(ValueError):
        type(runtime)(**{**runtime.model_dump(), "unknown": True})
    with pytest.raises(ValueError, match="Unknown parameter") as error:
        generator.apply_overrides(config, {"run.stp": 1})
    assert "did you mean" not in str(error.value)


@pytest.mark.parametrize("name", ["opro", "gpo", "textgrad", "emoprompt"])
def test_helper_models_validate_and_preserve_selected_roles(name: str) -> None:
    generator = get_config_generator(name)()
    task: Task = Task(task_name="target", task_description="Predict target", gt_col="target")
    context: RunConfigContext = RunConfigContext(
        builder=Mock(), llms={}, tasks=[task], dataset=Mock(),
    )
    config = generator.default_config()
    training: TrainingKwargs = generator._training_kwargs(config, context)
    temperatures: TemperatureKwargs = generator._temperature_kwargs(config, ("task", "optimizer"))
    losses: TaskLosses = generator._resolve_task_losses(config, context)
    assert training.tasks == [task]
    assert set(temperatures.model_dump(exclude_unset=True)) == {
        "task_llm_temperature", "optimizer_llm_temperature",
    }
    assert losses.losses == {"target": "accuracy"}
    with pytest.raises(ValueError):
        TemperatureKwargs(task_llm_temperature=3)
    with pytest.raises(ValueError):
        TaskLosses(losses={"target": 42})
    with pytest.raises(ValueError):
        TrainingKwargs(**{**training.model_dump(), "batch_size": 0})


def test_task_loss_resolution_does_not_swallow_builder_errors() -> None:
    generator = get_config_generator("opro")()
    task: Task = Task(task_name="missing", task_description="Predict missing", gt_col="missing")
    builder: Mock = Mock()
    builder.get_task_losses.side_effect = RuntimeError("broken dataset losses")
    context: RunConfigContext = RunConfigContext(builder=builder, llms={}, tasks=[task], dataset=Mock())
    with pytest.raises(RuntimeError, match="broken dataset losses"):
        generator._resolve_task_losses(generator.default_config(), context)
    builder.get_task_losses.side_effect = None
    builder.get_task_losses.return_value = {}
    with pytest.raises(ValueError, match="No loss configured.*missing"):
        generator._resolve_task_losses(generator.default_config(), context)


@pytest.mark.parametrize("name", ["opro", "gpo", "textgrad", "emoprompt"])
def test_generation_and_override_boundaries_keep_models(name):
    generator = get_config_generator(name)()
    for config in (generator.default_config(), generator.runtime_config(), generator.algo_config()):
        assert isinstance(config, GeneratedConfig)
    original = generator.runtime_config()
    changed = generator.apply_runtime_overrides(original, {"algorithm.steps": "12"})
    assert isinstance(changed, GeneratedConfig)
    assert isinstance(changed.algorithm, GeneratedConfig)
    assert changed.algorithm.steps == 12
    assert original.algorithm.steps != changed.algorithm.steps
    with pytest.raises(ValueError):
        generator.apply_runtime_overrides(original, {"algorithm.steps": 0})
    restored = generator.from_values(changed.model_dump())
    assert isinstance(restored, GeneratedConfig)
    assert restored.model_dump() == changed.model_dump()


def test_generator_config_annotations_exclude_mapping_fallbacks():
    import ast
    import inspect
    from prompt_moose import config_generator

    module = ast.parse(inspect.getsource(config_generator))
    for node in ast.walk(module):
        if isinstance(node, ast.arg) and node.arg == "config":
            assert node.annotation is not None
            assert ast.unparse(node.annotation) == "Union[GeneratedConfig, common.RuntimeArgs]"
