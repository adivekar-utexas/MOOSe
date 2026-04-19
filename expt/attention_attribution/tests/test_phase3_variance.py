"""Tests for per-sample variance bands (phase3/variance.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from expt.attention_attribution.phase3.variance import (
    compute_variance_bands,
    summarize_offdiagonal_stability,
)


CRITERIA = ["fluency", "relevance", "coherence", "consistency"]


def _long_row(mode, sample, target, span, attn_mass, layer=0):
    return {
        "mode": mode, "sample_id": sample, "target_criterion": target,
        "layer": layer, "span_name": span, "attn_mass": attn_mass,
        "span_n_tokens": 10,
    }


def _synthesize_consistent_routing(n_samples: int = 3) -> pd.DataFrame:
    """Every sample has the same diagonal-ish routing → low std."""
    rows = []
    for s in range(n_samples):
        for tgt in CRITERIA:
            for src in CRITERIA:
                mass = 0.8 if src == tgt else 0.067
                rows.append(_long_row("CLEAN", f"s{s}", tgt, f"instr:{src}", mass))
    return pd.DataFrame(rows)


def _synthesize_noisy_routing() -> pd.DataFrame:
    """Two samples with wildly different routing → high std."""
    rows = []
    # Sample 0: diagonal
    for tgt in CRITERIA:
        for src in CRITERIA:
            mass = 0.8 if src == tgt else 0.067
            rows.append(_long_row("NOISY", "s0", tgt, f"instr:{src}", mass))
    # Sample 1: anti-diagonal (all mass on fluency column)
    for tgt in CRITERIA:
        for src in CRITERIA:
            mass = 0.8 if src == "fluency" else 0.067
            rows.append(_long_row("NOISY", "s1", tgt, f"instr:{src}", mass))
    return pd.DataFrame(rows)


def test_variance_bands_low_on_consistent_routing():
    df = _synthesize_consistent_routing()
    mean_mat, std_mat, cv_mat = compute_variance_bands(df, CRITERIA)
    # With identical samples, std should be ~0 everywhere.
    for idx, row in std_mat.iterrows():
        for val in row:
            assert val == pytest.approx(0.0, abs=1e-8)


def test_variance_bands_high_on_noisy_routing():
    df = _synthesize_noisy_routing()
    _, std_mat, _ = compute_variance_bands(df, CRITERIA)
    # The two samples disagree on every (target, attended) cell → non-zero std.
    # Max std should be substantial (>0.3 given the opposite patterns).
    assert float(std_mat.max().max()) > 0.3


def test_summarize_identifies_diagonal_dominance():
    df = _synthesize_consistent_routing()
    mean_mat, std_mat, _ = compute_variance_bands(df, CRITERIA)
    summary = summarize_offdiagonal_stability(mean_mat, std_mat, CRITERIA)
    # All four targets should have diagonal as dominant attended criterion.
    assert summary["dominant_is_diagonal"].all()
    for _, row in summary.iterrows():
        assert row["dominant_attended"] == row["target_criterion"]
        assert row["dominant_mean"] == pytest.approx(0.8 / (0.8 + 3 * 0.067),
                                                     rel=1e-4)


def test_summarize_flags_non_diagonal_dominance():
    # Synthesize a routing matrix where fluency column dominates all rows.
    rows = []
    for s in range(3):
        for tgt in CRITERIA:
            for src in CRITERIA:
                mass = 0.8 if src == "fluency" else 0.067
                rows.append(_long_row("BAD", f"s{s}", tgt, f"instr:{src}", mass))
    df = pd.DataFrame(rows)
    mean_mat, std_mat, _ = compute_variance_bands(df, CRITERIA)
    summary = summarize_offdiagonal_stability(mean_mat, std_mat, CRITERIA)
    # Only fluency row's dominant is the diagonal; others attracted off-diag.
    fluency_row = summary[summary["target_criterion"] == "fluency"].iloc[0]
    assert fluency_row["dominant_is_diagonal"]
    for criterion in ["relevance", "coherence", "consistency"]:
        row = summary[summary["target_criterion"] == criterion].iloc[0]
        assert not row["dominant_is_diagonal"]
        assert row["dominant_attended"] == "fluency"


def test_variance_bands_shape():
    df = _synthesize_consistent_routing()
    mean_mat, std_mat, cv_mat = compute_variance_bands(df, CRITERIA)
    # Shapes: (n_modes * n_criteria) rows × n_criteria cols.
    assert mean_mat.shape == (4, 4)
    assert std_mat.shape == (4, 4)
    assert cv_mat.shape == (4, 4)
