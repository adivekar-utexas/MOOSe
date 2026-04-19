"""Tests for Phase 5 (length-normalized Condition 3).

Uses a stub tokenizer and stub LLM client so no network/GPU is needed.
"""

from __future__ import annotations

import json
from typing import List

import pytest

from expt.attention_attribution.phase5.artifact_mutator import (
    build_normalized_artifact,
)
from expt.attention_attribution.phase5.length_stats import (
    iter_mode_criterion_instructions,
    measure_instruction_lengths,
    pick_target,
)
from expt.attention_attribution.phase5.rewriter import (
    RewriteResult,
    keyword_overlap,
    rewrite_to_length,
)


class _FakeTokenizer:
    """Word-level tokenizer; `len(tokens) == n_tokens`."""

    def __call__(self, text: str, **kwargs):
        tokens = text.split()
        return {"input_ids": list(range(len(tokens)))}


def _make_artifact():
    return {
        "dataset": "SummEval",
        "modes": {
            "CCC": {
                "kind": "multi_task",
                "skeleton": "sk",
                "instructions": {
                    "fluency": "rate fluency " + " ".join(["w"] * 10),  # ~12 tokens
                    "relevance": "short",  # 1 token
                    "coherence": "coherence rubric " + " ".join(["w"] * 20),
                    "consistency": "consistency word " + " ".join(["w"] * 5),
                },
                "best_step": 5,
                "spearman": 0.5,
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


# --- length stats ---------------------------------------------------------

def test_iter_mode_criterion_instructions_covers_all():
    art = _make_artifact()
    pairs = iter_mode_criterion_instructions(art)
    names = [(m, c) for m, c, _ in pairs]
    assert ("CCC", "fluency") in names
    assert ("SINGLE_TASK", "relevance") in names
    assert len(pairs) == 8  # 4 CCC + 4 SINGLE_TASK


def test_measure_instruction_lengths_uses_tokenizer():
    art = _make_artifact()
    tok = _FakeTokenizer()
    lengths = measure_instruction_lengths(art, tok)
    assert lengths["CCC"]["relevance"] == 1
    assert lengths["CCC"]["fluency"] == 12  # "rate fluency " + 10 "w"


def test_pick_target_median_and_int():
    lengths = {"CCC": {"a": 5, "b": 10, "c": 15}}
    assert pick_target(lengths, "median") == 10
    assert pick_target(lengths, "42") == 42
    with pytest.raises(ValueError):
        pick_target(lengths, "nonsense")


# --- rewriter -------------------------------------------------------------

def test_keyword_overlap_trivial():
    assert keyword_overlap("rate the summary fluency", "rate fluency summary") >= 0.8
    assert keyword_overlap("rate fluency", "totally unrelated bananas") < 0.5


def test_rewrite_to_length_succeeds_first_try():
    tok = _FakeTokenizer()
    target = 5

    def client(*, prompt: str) -> str:
        # Return exactly 5-token rewrite that shares words with the original.
        return "rate summary fluency quality properly"

    result = rewrite_to_length(
        "rate the summary for fluency",
        target_tokens=target, tokenizer=tok, llm_client=client,
        tolerance=1, max_retries=0, min_keyword_overlap=0.4,
    )
    assert isinstance(result, RewriteResult)
    assert result.n_tokens == 5
    assert result.retries_used == 0


def test_rewrite_to_length_retries_on_length_miss():
    tok = _FakeTokenizer()
    calls: List[int] = []

    def client(*, prompt: str) -> str:
        calls.append(1)
        if len(calls) == 1:
            # first attempt: too short
            return "rate fluency"
        # second attempt: correct length AND high overlap with original
        return "rate summary fluency quality properly"

    result = rewrite_to_length(
        "rate the summary for fluency",
        target_tokens=5, tokenizer=tok, llm_client=client,
        tolerance=0, max_retries=2, min_keyword_overlap=0.4,
    )
    assert result.retries_used == 1
    assert result.n_tokens == 5


def test_rewrite_to_length_rejects_meaning_loss():
    tok = _FakeTokenizer()

    def client(*, prompt: str) -> str:
        # Hits length but shares almost no content words.
        return "banana kangaroo purple opaque flashlight"

    with pytest.raises(RuntimeError, match="content-word overlap"):
        rewrite_to_length(
            "rate the summary for fluency quality",
            target_tokens=5, tokenizer=tok, llm_client=client,
            tolerance=1, max_retries=0, min_keyword_overlap=0.5,
        )


def test_rewrite_to_length_strips_preamble():
    tok = _FakeTokenizer()

    def client(*, prompt: str) -> str:
        return "Here's the rewritten instruction: rate summary fluency quality properly"

    result = rewrite_to_length(
        "rate the summary for fluency quality",
        target_tokens=5, tokenizer=tok, llm_client=client,
        tolerance=1, max_retries=0, min_keyword_overlap=0.4,
    )
    assert "Here's" not in result.text
    assert result.n_tokens == 5


# --- artifact_mutator ----------------------------------------------------

def test_build_normalized_artifact_preserves_other_fields():
    art = _make_artifact()
    rewrites = {}
    pairs = iter_mode_criterion_instructions(art)
    for mode, crit, _ in pairs:
        rewrites[(mode, crit)] = f"REWRITE[{mode}/{crit}]"
    new_art = build_normalized_artifact(
        original_artifact=art, rewrites=rewrites,
        tokenizer_model_id="Qwen/Qwen3-8B",
        target_tokens=10, tolerance=5,
    )
    assert new_art["dataset"] == art["dataset"]
    assert new_art["modes"]["CCC"]["best_step"] == 5
    assert new_art["modes"]["CCC"]["instructions"]["fluency"] == "REWRITE[CCC/fluency]"
    assert new_art["modes"]["SINGLE_TASK"]["per_task"]["relevance"]["instruction"] == \
        "REWRITE[SINGLE_TASK/relevance]"
    assert new_art["_normalized_meta"]["target_tokens"] == 10
    # Deep-copy semantics: original untouched.
    assert art["modes"]["CCC"]["instructions"]["fluency"] != "REWRITE[CCC/fluency]"


def test_build_normalized_artifact_rejects_missing_rewrite():
    art = _make_artifact()
    partial = {("CCC", "fluency"): "new"}
    with pytest.raises(ValueError, match="Missing rewrites"):
        build_normalized_artifact(
            original_artifact=art, rewrites=partial,
            tokenizer_model_id="qwen", target_tokens=10, tolerance=5,
        )
