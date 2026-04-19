"""Tests for Phase 5 (neutral-filler padding)."""

from __future__ import annotations

from typing import List

import pytest

from expt.attention_attribution.phase5.artifact_mutator import (
    build_padded_artifact,
)
from expt.attention_attribution.phase5.length_stats import (
    iter_mode_criterion_instructions,
    measure_instruction_lengths,
    pick_per_mode_target,
    pick_target,
)
from expt.attention_attribution.phase5.padder import (
    DEFAULT_FILLER,
    pad_mode_to_uniform_length,
    pad_to_length,
)


class _FakeTokenizer:
    """Word-level tokenizer with decode that reconstructs text from token ids."""

    def __init__(self) -> None:
        self._last_tokens: List[str] = []

    def __call__(self, text: str, **kwargs):
        tokens = text.split()
        self._last_tokens = tokens
        return {"input_ids": list(range(len(tokens)))}

    def decode(self, ids):
        return " ".join(
            self._last_tokens[i] for i in ids if i < len(self._last_tokens)
        )


def _make_artifact():
    return {
        "dataset": "SummEval",
        "modes": {
            "CCC": {
                "kind": "multi_task",
                "skeleton": "sk",
                "instructions": {
                    "fluency": "rate fluency " + " ".join(["w"] * 10),
                    "relevance": "short",
                    "coherence": "coherence rubric " + " ".join(["w"] * 20),
                    "consistency": "consistency word " + " ".join(["w"] * 5),
                },
                "best_step": 5, "spearman": 0.5,
            },
            "SINGLE_TASK": {
                "kind": "single_task",
                "reassembly_skeleton": "sk",
                "per_task": {
                    "fluency": {"instruction": "a b c d e", "best_step": 1, "spearman": 0.1},
                    "relevance": {"instruction": "x " * 30, "best_step": 1, "spearman": 0.1},
                    "coherence": {"instruction": "y " * 8, "best_step": 1, "spearman": 0.1},
                    "consistency": {"instruction": "z " * 3, "best_step": 1, "spearman": 0.1},
                },
            },
        },
    }


# --- padder ---------------------------------------------------------------

def test_pad_to_length_pads_short_instruction():
    tok = _FakeTokenizer()
    result = pad_to_length(
        "rate fluency", target_tokens=10, tokenizer=tok, filler=" extra word",
    )
    assert result.n_tokens == 10
    assert result.n_tokens_original == 2
    assert result.n_filler_tokens == 8
    assert not result.truncated


def test_pad_to_length_noop_at_exact_target():
    tok = _FakeTokenizer()
    original = "one two three"
    result = pad_to_length(original, target_tokens=3, tokenizer=tok,
                            filler=DEFAULT_FILLER)
    assert result.text == original
    assert result.n_tokens == 3
    assert result.n_filler_tokens == 0
    assert not result.truncated


def test_pad_to_length_truncates_longer_than_target():
    tok = _FakeTokenizer()
    result = pad_to_length(
        "one two three four five", target_tokens=3, tokenizer=tok,
        filler=DEFAULT_FILLER,
    )
    assert result.n_tokens == 3
    assert result.n_tokens_original == 5
    assert result.truncated


def test_pad_to_length_preserves_original_content_when_padding():
    tok = _FakeTokenizer()
    original = "rate fluency carefully"
    result = pad_to_length(
        original, target_tokens=15, tokenizer=tok,
        filler=" follow the rubric",
    )
    # The original words must appear at the start of the padded text — verbatim.
    assert result.text.startswith(original)


def test_pad_to_length_rejects_empty_filler():
    tok = _FakeTokenizer()
    with pytest.raises(ValueError, match="non-empty"):
        pad_to_length("short", target_tokens=5, tokenizer=tok, filler="")


def test_pad_mode_to_uniform_length():
    tok = _FakeTokenizer()
    instructions = {
        "a": "x " * 2, "b": "y " * 3, "c": "z " * 5,
    }
    results = pad_mode_to_uniform_length(
        mode_instructions=instructions, tokenizer=tok,
        target_tokens=10, filler=" filler word",
    )
    for criterion, r in results.items():
        assert r.n_tokens == 10


# --- length_stats target strategies --------------------------------------

def test_pick_per_mode_target_uses_mode_local_max():
    art = _make_artifact()
    tok = _FakeTokenizer()
    lengths = measure_instruction_lengths(art, tok)
    per_mode = pick_per_mode_target(lengths)
    # CCC's max is coherence (22 tokens).
    assert per_mode["CCC"] == max(lengths["CCC"].values())
    assert per_mode["SINGLE_TASK"] == max(lengths["SINGLE_TASK"].values())


def test_pick_target_global_max():
    lengths = {"A": {"x": 5, "y": 10}, "B": {"x": 30, "y": 15}}
    assert pick_target(lengths, "global-max") == 30


def test_pick_target_fixed_int():
    lengths = {"A": {"x": 5}}
    assert pick_target(lengths, "42") == 42


def test_pick_target_median_legacy():
    lengths = {"A": {"x": 5, "y": 10, "z": 15}}
    assert pick_target(lengths, "median") == 10


def test_pick_target_rejects_unknown():
    with pytest.raises(ValueError):
        pick_target({"A": {"x": 5}}, "nonsense-strategy")


# --- artifact_mutator ----------------------------------------------------

def test_build_padded_artifact_preserves_non_instruction_fields():
    art = _make_artifact()
    rewrites = {}
    for mode, crit, instr in iter_mode_criterion_instructions(art):
        rewrites[(mode, crit)] = f"PADDED[{mode}/{crit}]"
    per_mode_targets = {"CCC": 100, "SINGLE_TASK": 200}
    lengths = {"CCC": {c: 5 for c in ["fluency", "relevance", "coherence", "consistency"]},
               "SINGLE_TASK": {c: 5 for c in ["fluency", "relevance", "coherence", "consistency"]}}
    new_art = build_padded_artifact(
        original_artifact=art, padded_instructions=rewrites,
        per_mode_targets=per_mode_targets, original_lengths=lengths,
        tokenizer_model_id="Qwen/Qwen3-8B", filler_text="FILLER",
        target_strategy="per-mode-max",
    )
    assert new_art["dataset"] == art["dataset"]
    assert new_art["modes"]["CCC"]["best_step"] == 5
    assert new_art["modes"]["CCC"]["instructions"]["fluency"] == "PADDED[CCC/fluency]"
    assert new_art["modes"]["SINGLE_TASK"]["per_task"]["consistency"]["instruction"] \
        == "PADDED[SINGLE_TASK/consistency]"
    meta = new_art["_normalized_meta"]
    assert meta["method"] == "neutral_filler_padding"
    assert meta["target_strategy"] == "per-mode-max"
    assert meta["per_mode_targets"]["CCC"] == 100
    assert "filler_sha256_12" in meta
    # Deep copy semantics: original untouched.
    assert art["modes"]["CCC"]["instructions"]["fluency"] != "PADDED[CCC/fluency]"


def test_build_padded_artifact_rejects_missing_rewrite():
    art = _make_artifact()
    partial = {("CCC", "fluency"): "new"}
    with pytest.raises(ValueError, match="Missing padded"):
        build_padded_artifact(
            original_artifact=art, padded_instructions=partial,
            per_mode_targets={"CCC": 10, "SINGLE_TASK": 10},
            original_lengths={},
            tokenizer_model_id="qwen", filler_text="f",
            target_strategy="per-mode-max",
        )
