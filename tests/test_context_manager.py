"""Tests for the morphic-native ``SingleRunContext.of(...)`` construction."""

import json

import pytest

from prompt_moose.context_manager import SingleRunContext


def _write_summary(run_dir, algo_name):
    summary_path = run_dir / "run_summary.json"
    summary_path.write_text(
        json.dumps({"config": {"algo_name": algo_name}})
    )
    return summary_path


def test_direct_context_infers_metadata_from_run_dir(tmp_path):
    config = {"algo_name": "OPRO", "evaluation_settings": {"dataset": {"name": "saved"}}}
    (tmp_path / "run_summary.json").write_text(json.dumps({"config": config}))
    ctx = SingleRunContext(run_dir=str(tmp_path))
    assert ctx.algo_name == "OPRO"
    assert ctx.dataset_config == {"name": "saved"}
    assert ctx.eval_prompt_path("a5defc") == str(tmp_path / "evals" / "eval_prompt_id_a5defc.parquet")


def test_of_derives_all_paths_from_run_dir(tmp_path):
    run_dir = tmp_path / "GPO_run"
    run_dir.mkdir()

    ctx = SingleRunContext.of(
        "GPO",
        run_dir=str(run_dir),
        dataset_config={"tasks": ["a", "b"]},
    )

    assert type(ctx).__name__ == "GPOSingleRunContext"
    assert ctx.algo_name == "GPO"
    assert ctx.run_dir == str(run_dir)
    assert ctx.dataset_config == {"tasks": ["a", "b"]}
    assert ctx.prompts_dir == str(run_dir / "prompts")
    assert ctx.logs_path == str(run_dir / "run_logs")
    assert ctx.summary_path == str(run_dir / "run_summary.json")
    assert ctx.steps_jsonl_path == str(run_dir / "steps_summary.jsonl")
    assert ctx.agents_md_path == str(run_dir / "AGENTS.md")


def test_of_matching_summary(tmp_path):
    run_dir = tmp_path / "GPO_run"
    run_dir.mkdir()
    _write_summary(run_dir, "GPO")

    ctx = SingleRunContext.of(
        "GPO",
        run_dir=str(run_dir),
        dataset_config={},
    )

    assert ctx.algo_name == "GPO"
    assert type(ctx).__name__ == "GPOSingleRunContext"


def test_of_mismatched_summary_raises(tmp_path):
    run_dir = tmp_path / "GPO_run"
    run_dir.mkdir()
    _write_summary(run_dir, "OPRO")

    with pytest.raises(ValueError, match="algo_name mismatch"):
        SingleRunContext.of(
            "GPO",
            run_dir=str(run_dir),
            dataset_config={},
        )


def test_of_missing_summary_skips_check(tmp_path):
    run_dir = tmp_path / "GPO_run"
    run_dir.mkdir()

    ctx = SingleRunContext.of(
        "GPO",
        run_dir=str(run_dir),
        dataset_config={},
    )

    assert ctx.algo_name == "GPO"


def test_of_legacy_spelling_matches_normalized(tmp_path):
    run_dir = tmp_path / "EmoPrompt_run"
    run_dir.mkdir()
    _write_summary(run_dir, "EmoPrompt")

    ctx = SingleRunContext.of(
        "emo_prompt",
        run_dir=str(run_dir),
        dataset_config={},
    )

    assert type(ctx).__name__ == "EmoPromptSingleRunContext"
    assert ctx.algo_name == "EmoPrompt"


def test_of_unknown_registry_key_raises(tmp_path):
    run_dir = tmp_path / "mystery_run"
    run_dir.mkdir()

    with pytest.raises(KeyError):
        SingleRunContext.of(
            "NoSuchAlgo",
            run_dir=str(run_dir),
            dataset_config={},
        )


def test_of_base_class_without_algo_name_defaults_unknown(tmp_path):
    run_dir = tmp_path / "mystery_run"
    run_dir.mkdir()

    ctx = SingleRunContext.of(
        run_dir=str(run_dir),
        dataset_config={},
    )

    assert ctx.algo_name == "unknown"
    assert type(ctx) is SingleRunContext


def test_explicit_algo_name_overrides_class_default(tmp_path):
    run_dir = tmp_path / "GPO_run"
    run_dir.mkdir()

    ctx = SingleRunContext.of(
        "GPO",
        algo_name="CustomAlgo",
        run_dir=str(run_dir),
        dataset_config={},
    )

    assert ctx.algo_name == "CustomAlgo"
    assert type(ctx).__name__ == "GPOSingleRunContext"
