"""Content identity, collision handling and strict persisted reference contracts."""
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

import pytest

from prompt_moose.observability import ObservabilityManager
from prompt_moose.prompt_artifacts import (canonical_prompt_content, prompt_artifact_path, read_saved_prompt,
                                         write_saved_prompt)
from prompt_moose.cli._prompt_selection import parse_prompt_ids, resolve_prompt_ids
from prompt_moose.prompt_template import PromptTemplate
from tests.test_saved_prompt_evaluation import fixture_data

# The migration helper lives in expt/scripts and is not an installed module.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "expt" / "scripts"))


@pytest.fixture
def saved(tmp_path):
    _, _, prompt = fixture_data(tmp_path)
    observer = ObservabilityManager(output_dir=str(tmp_path / "run"), verbosity=0)
    observer.log_config({"algo_name": "OPRO"})
    return observer, prompt


def test_deterministic_identity_and_all_references(saved, monkeypatch):
    observer, prompt = saved
    now = datetime(2026, 10, 27, 23, 59, 58)
    clock = Mock()
    clock.now.return_value = now
    monkeypatch.setattr("prompt_moose.observability.datetime", clock)
    ident = hashlib.sha256(canonical_prompt_content(prompt).encode("utf-8")).hexdigest()[:6]
    path = observer.save_prompt(prompt, step=0)
    assert Path(path).name == f"prompt_20261027235958_id_{ident}.yaml"
    clock.now.return_value = datetime(2026, 10, 28)
    assert observer.save_prompt(prompt.model_copy(deep=True), step=5, final=True) == path
    observer.finalize()
    artifact = read_saved_prompt(Path(observer.output_dir) / path)
    assert artifact["prompt_id"] == ident
    assert artifact["created_at"] == now.isoformat()
    assert artifact["generation_step"] == 0
    assert artifact["is_final"]
    assert PromptTemplate.from_artifact(artifact).artifact() == prompt.artifact()
    summary = json.loads(Path(observer.summary_path).read_text())
    assert summary["config"]["initial_prompt_artifact"] == path
    assert summary["final_prompt_ids"] == [ident]
    assert summary["prompts"][ident]["path"] == path
    assert resolve_prompt_ids(observer.output_dir, ["best_macro", ident]) == [ident]
    assert prompt_artifact_path(observer.output_dir, ident) == Path(observer.output_dir) / path
    assert len(list((Path(observer.output_dir) / "prompts").glob("*.yaml"))) == 1


@pytest.mark.parametrize("field,value", [
    ("prefix", "changed"), ("skeleton", "changed"),
    ("evaluation_directive", "changed"), ("instruction", {"rating": "changed"}),
    ("input_col_labels", {"text": "changed"}),
    ("task_output_formats", {"rating": "1|0"}),
    ("task_output_mappings", {"rating": {"yes": 0, "no": 1}}),
])
def test_complete_content_changes_identity(saved, field, value):
    observer, prompt = saved
    first = observer.save_prompt(prompt, step=0)
    changed = PromptTemplate(**{**prompt.model_dump(), field: value})
    second = observer.save_prompt(changed, step=1)
    assert first != second
    assert observer.save_prompt(changed, step=9) == second


def test_task_metadata_changes_identity(saved):
    observer, prompt = saved
    changed = prompt.model_copy(deep=True)
    changed = changed.model_copy(update={"tasks": [prompt.tasks[0].model_copy(update={"task_description": "Different task description"})]})
    assert observer.save_prompt(prompt, step=0) != observer.save_prompt(changed, step=1)


def test_collision_uses_incrementing_salt_and_reuses_file(saved, monkeypatch):
    observer, prompt = saved
    seen = []
    def digest(content):
        seen.append(content)
        # Two occupied candidates force salt 2 for the third distinct prompt.
        value = "cccccc" if content.endswith(b"\n2") else "bbbbbb" if content.endswith(b"\n1") else "aaaaaa"
        return Mock(hexdigest=lambda: value + "0" * 58)
    monkeypatch.setattr("prompt_moose.observability.hashlib.sha256", digest)
    paths = [observer.save_prompt(prompt.model_copy(update={"prefix": str(i)}), step=i) for i in range(3)]
    assert [Path(p).stem[-6:] for p in paths] == ["aaaaaa", "bbbbbb", "cccccc"]
    assert observer.save_prompt(prompt.model_copy(update={"prefix": "2"}), step=9) == paths[2]
    assert seen[-1].endswith(b"\n2")


@pytest.mark.parametrize("ident", [0, 1, True, "0", "123", "ABCDEF", "../abc", None])
def test_reject_legacy_and_invalid_ids(ident):
    with pytest.raises(ValueError, match="legacy integer IDs are unsupported"):
        parse_prompt_ids([ident])


def test_legacy_files_rejected(saved):
    observer, prompt = saved
    directory = Path(observer.output_dir) / "prompts"
    (directory / "prompt_id_0.json").write_text("{}")
    with pytest.raises(ValueError, match="Legacy integer-ID"):
        observer.save_prompt(prompt, step=0)
    with pytest.raises(ValueError, match="Legacy integer-ID"):
        prompt_artifact_path(observer.output_dir, "abcdef")


def test_identity_mismatch_rejected(saved):
    observer, prompt = saved
    path = Path(observer.output_dir) / observer.save_prompt(prompt, step=0)
    saved_prompt = read_saved_prompt(path)
    ident = saved_prompt["prompt_id"]
    saved_prompt["prompt_id"] = "abcdef" if ident != "abcdef" else "fedcba"
    write_saved_prompt(path, saved_prompt)
    with pytest.raises(ValueError, match="does not match"):
        prompt_artifact_path(observer.output_dir, ident)


def test_fixed_selector_cannot_register_extra_algorithms():
    import prompt_moose.config_generator as config
    assert not hasattr(config, "register_config_generator")
    with pytest.raises(TypeError):
        config.ALGORITHM_GENERATORS["extra"] = object
    for name in ("pe2", "gepa", "cople", "evo_prompt"):
        with pytest.raises(KeyError, match="Unknown algorithm"):
            config.get_config_generator(name)


def test_canonical_key_order_and_run_independence(saved, tmp_path):
    observer, prompt = saved
    first_path = Path(observer.output_dir) / observer.save_prompt(prompt, step=0)
    first_id = read_saved_prompt(first_path)["prompt_id"]
    other = ObservabilityManager(output_dir=str(tmp_path / "second"), verbosity=0)
    payload = prompt.artifact()
    reordered = PromptTemplate.from_artifact(dict(reversed(list(payload.items()))))
    second_path = Path(other.output_dir) / other.save_prompt(reordered, step=10)
    assert read_saved_prompt(second_path)["prompt_id"] == first_id


def test_each_distinct_prompt_gets_its_own_local_save_time(saved, monkeypatch):
    observer, prompt = saved
    clock = Mock()
    clock.now.side_effect = [datetime(2026, 1, 1, 9), datetime(2026, 1, 1, 10)]
    monkeypatch.setattr("prompt_moose.observability.datetime", clock)
    first = observer.save_prompt(prompt, step=0)
    second = observer.save_prompt(prompt.model_copy(update={"prefix": "New"}), step=1)
    assert Path(first).name.startswith("prompt_20260101090000_id_")
    assert Path(second).name.startswith("prompt_20260101100000_id_")


def test_legacy_artifact_content_and_context_rejected(saved):
    from prompt_moose.context_manager import SingleRunContext
    observer, prompt = saved
    with pytest.raises(ValueError, match="legacy integer"):
        PromptTemplate.from_artifact({**prompt.artifact(), "prompt_id": 0})
    context = SingleRunContext(run_dir=observer.output_dir)
    with pytest.raises(ValueError, match="legacy integer"):
        context.evaluate_prompt(0)
    with pytest.raises(ValueError, match="legacy integer"):
        context.load_eval_prompt_data(0)


@pytest.mark.parametrize("selector", ["opro", "textgrad", "text-g", "tg", "gpo", "emoprompt", "emo_prompt"])
def test_fixed_selector_cli_flags(selector):
    from prompt_moose.cli._generation import AlgorithmConfigArgs
    from prompt_moose.config_generator import get_config_generator
    # CLI selectors are kebab-case: emo_prompt is selected with --emo-prompt.
    args = AlgorithmConfigArgs.parse_cli_args(["--" + selector.replace("_", "-"), "--path", "unused.yaml"])
    assert args.selected_algorithms() == [selector]
    assert isinstance(args.generator(), get_config_generator(selector))


def test_dedup_survives_manager_reconstruction(saved):
    observer, prompt = saved
    path = observer.save_prompt(prompt, step=0)
    reopened = ObservabilityManager(output_dir=observer.output_dir, verbosity=0)
    assert reopened.save_prompt(prompt, step=2, final=True) == path
    artifact = read_saved_prompt(Path(observer.output_dir) / path)
    assert artifact["generation_step"] == 0
    assert artifact["is_final"]


def test_saved_prompt_yaml_is_a_reusable_prompt_config(saved, tmp_path):
    import yaml
    from prompt_moose.cli.common import PromptArgs, yaml_schema
    from prompt_moose.config_generator import validate_instruction_library
    observer, prompt = saved
    multiline = prompt.with_instructions({t.task_name: {"instructions": "Line one\nLine two: ok", "criteria": {}}
                                          for t in prompt.tasks})
    path = Path(observer.output_dir) / observer.save_prompt(multiline, step=0)
    ident = read_saved_prompt(path)["prompt_id"]
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert list(document["prompt"]["initial_instruction"]) == [ident]
    assert "Line one\n" in path.read_text(encoding="utf-8")
    loaded = yaml_schema(PromptArgs, path).parse_cli_args([])
    validate_instruction_library(loaded.prompt.initial_instruction, label="prompt.initial_instruction",
                                 task_names=[t.task_name for t in prompt.tasks])
    assert loaded.prompt.prefix == prompt.prefix
    assert PromptTemplate.load_artifact(str(path)).artifact() == multiline.artifact()


def test_json_runs_are_rejected_and_migrated(saved, tmp_path):
    import pandas as pd
    from migrate_prompts_to_yaml import migrate
    observer, prompt = saved
    path = Path(observer.output_dir) / observer.save_prompt(prompt, step=0, final=True)
    observer.log_step_start(1)
    observer.record(key="new_prompt", value=prompt)
    observer.log_step_end(1)
    observer.finalize()
    ident = read_saved_prompt(path)["prompt_id"]
    run = Path(observer.output_dir)
    # Recreate the legacy JSON layout written before prompts were saved as YAML.
    legacy = path.with_suffix(".json")
    legacy.write_text(json.dumps(read_saved_prompt(path)), encoding="utf-8")
    path.unlink()
    import yaml
    best = yaml.safe_load((run / "best_macro.yaml").read_text(encoding="utf-8"))
    (run / "best_prompt.json").write_text(json.dumps(best), encoding="utf-8")
    (run / "best_macro.yaml").unlink()
    summary = json.loads((run / "run_summary.json").read_text())
    summary["prompts"][ident]["path"] = str(legacy.relative_to(run))
    summary.pop("best_macro_artifact")
    summary["best_prompt_artifact"] = "best_prompt.json"
    (run / "run_summary.json").write_text(json.dumps(summary))
    log = run / "run_logs" / "step_0001.parquet"
    frame = pd.read_parquet(log)
    frame["new_prompt_artifact"] = str(legacy.relative_to(run))
    frame.to_parquet(log, index=False)
    with pytest.raises(ValueError, match="migrate_prompts_to_yaml"):
        prompt_artifact_path(run, ident)
    assert migrate(run) == 1
    assert prompt_artifact_path(run, ident) == path
    assert not legacy.exists() and not (run / "best_prompt.json").exists() and (run / "best_macro.yaml").is_file()
    summary = json.loads((run / "run_summary.json").read_text())
    assert summary["prompts"][ident]["path"].endswith(".yaml")
    assert summary["best_macro_artifact"] == "best_macro.yaml" and "best_prompt_artifact" not in summary
    assert pd.read_parquet(log)["new_prompt_artifact"].iloc[0] == str(path.relative_to(run))
    assert resolve_prompt_ids(run, ["best_macro"]) == [ident]
    with pytest.raises(ValueError, match="final_front requires a completed EmoPrompt run.*use best_macro"):
        resolve_prompt_ids(run, ["final_front"])


def test_migration_without_arguments_converts_every_default_family_run(saved, tmp_path, monkeypatch, capsys):
    import shutil
    import migrate_prompts_to_yaml as module
    observer, prompt = saved
    path = Path(observer.output_dir) / observer.save_prompt(prompt, step=0, final=True)
    observer.finalize()
    legacy = path.with_suffix(".json")
    legacy.write_text(json.dumps(read_saved_prompt(path)), encoding="utf-8")
    path.unlink()
    roots = (tmp_path / "outputs" / "deepseek-decisions", tmp_path / "outputs" / "decisions")
    runs = [root / algorithm / dataset for root in roots
            for algorithm, dataset in (("opro", "aafaq"), ("emoprompt", "wildguard"))]
    for run in runs:
        shutil.copytree(observer.output_dir, run)
    monkeypatch.setattr(module, "DEFAULT_ROOTS", roots)
    assert module.main([]) == 0
    for run in runs:
        assert not any((run / "prompts").glob("*.json"))
        assert (run / "prompts" / path.name).is_file()
    assert "Converted 4 prompt file(s) in 4 run(s)" in capsys.readouterr().out
    assert module.main([]) == 0
    assert "Converted 0 prompt file(s) in 4 run(s)" in capsys.readouterr().out


def test_previously_migrated_best_prompt_and_emoprompt_front_are_renamed(saved):
    import yaml
    from migrate_prompts_to_yaml import migrate
    observer, prompt = saved
    ident = read_saved_prompt(Path(observer.output_dir) / observer.save_prompt(prompt, step=0, final=True))["prompt_id"]
    observer.finalize()
    run = Path(observer.output_dir)
    (run / "best_macro.yaml").rename(run / "best_prompt.yaml")
    manifest = {"algorithm": "EmoPrompt", "step": 1, "members": [{"prompt_id": ident, "member_id": 0}]}
    (run / "Pareto-Front.json").write_text(json.dumps(manifest), encoding="utf-8")
    summary = json.loads((run / "run_summary.json").read_text())
    summary.pop("best_macro_artifact")
    summary.update(best_prompt_artifact="best_prompt.yaml", pareto_front_artifact="Pareto-Front.json")
    (run / "run_summary.json").write_text(json.dumps(summary))
    assert migrate(run) == 0
    assert not (run / "best_prompt.yaml").exists() and not (run / "Pareto-Front.json").exists()
    assert yaml.safe_load((run / "pareto-front.yaml").read_text(encoding="utf-8")) == manifest
    summary = json.loads((run / "run_summary.json").read_text())
    assert summary["pareto_front_artifact"] == "pareto-front.yaml"
    assert summary["best_macro_artifact"] == "best_macro.yaml"
    assert resolve_prompt_ids(run, ["final_front"]) == [ident]
