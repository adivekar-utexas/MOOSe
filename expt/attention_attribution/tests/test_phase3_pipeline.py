"""End-to-end integration test for phase3: synthetic attention parquet ->
routing matrix + plots.

Builds a fake per-mode parquet whose attention is deliberately concentrated
on the target criterion for mode CLEAN and spread uniformly for mode DIFFUSE.
Verifies that the routing matrix, leakage, and entropy all reflect that.
"""

from __future__ import annotations

import os

import pandas as pd
import pytest

from expt.attention_attribution.phase3.aggregate import aggregate_heads
from expt.attention_attribution.phase3.metrics import (
    compute_entropy,
    compute_leakage,
)
from expt.attention_attribution.phase3.plots import (
    save_leakage_by_layer,
    save_length_vs_mass_scatter,
    save_routing_heatmap,
)
from expt.attention_attribution.phase3.routing_matrix import build_routing_matrix


_CRITERIA = ["fluency", "relevance", "coherence", "consistency"]


def _synthesize_clean(n_samples: int = 3) -> pd.DataFrame:
    """Each criterion's score attends ~100% to its own instruction."""
    rows = []
    for s in range(n_samples):
        for layer in [0, 10, 20, 31]:
            for head in range(2):
                for tgt in _CRITERIA:
                    for src in _CRITERIA:
                        mass = 0.99 if src == tgt else 0.0033
                        rows.append({
                            "mode": "CLEAN",
                            "sample_id": f"s{s}",
                            "target_criterion": tgt,
                            "layer": layer,
                            "head": head,
                            "span_name": f"instr:{src}",
                            "attn_mass": mass,
                            "span_n_tokens": 50 + (_CRITERIA.index(src) * 100),
                        })
                    # Add some non-instruction span mass to realistic levels
                    rows.append({
                        "mode": "CLEAN", "sample_id": f"s{s}",
                        "target_criterion": tgt, "layer": layer, "head": head,
                        "span_name": "skeleton", "attn_mass": 0.1,
                        "span_n_tokens": 30,
                    })
    return pd.DataFrame(rows)


def _synthesize_diffuse(n_samples: int = 3) -> pd.DataFrame:
    """Uniform 0.25 per instruction span — max entropy, 0.75 leakage."""
    rows = []
    for s in range(n_samples):
        for layer in [0, 10, 20, 31]:
            for head in range(2):
                for tgt in _CRITERIA:
                    for src in _CRITERIA:
                        rows.append({
                            "mode": "DIFFUSE",
                            "sample_id": f"s{s}",
                            "target_criterion": tgt,
                            "layer": layer, "head": head,
                            "span_name": f"instr:{src}",
                            "attn_mass": 0.25,
                            "span_n_tokens": 50 + (_CRITERIA.index(src) * 100),
                        })
                    rows.append({
                        "mode": "DIFFUSE", "sample_id": f"s{s}",
                        "target_criterion": tgt, "layer": layer, "head": head,
                        "span_name": "skeleton", "attn_mass": 0.1,
                        "span_n_tokens": 30,
                    })
    return pd.DataFrame(rows)


def test_clean_mode_routing_matrix_is_diagonal():
    agg = aggregate_heads(_synthesize_clean(), how="max")
    matrix = build_routing_matrix(agg, criteria=_CRITERIA)
    # Diagonal near 1; off-diagonal near 0.
    for c in _CRITERIA:
        assert matrix.loc[c, c] == pytest.approx(0.99 / (0.99 + 3 * 0.0033), rel=1e-3)
    for r in _CRITERIA:
        for c in _CRITERIA:
            if r != c:
                assert matrix.loc[r, c] < 0.01


def test_diffuse_mode_routing_matrix_is_uniform():
    agg = aggregate_heads(_synthesize_diffuse(), how="max")
    matrix = build_routing_matrix(agg, criteria=_CRITERIA)
    for r in _CRITERIA:
        for c in _CRITERIA:
            assert matrix.loc[r, c] == pytest.approx(0.25, rel=1e-6)


def test_leakage_clean_low_diffuse_high():
    clean = aggregate_heads(_synthesize_clean(), how="max")
    diff = aggregate_heads(_synthesize_diffuse(), how="max")
    lk_clean = compute_leakage(clean, criteria=_CRITERIA)
    lk_diff = compute_leakage(diff, criteria=_CRITERIA)
    assert lk_clean["leakage"].mean() < 0.05
    assert lk_diff["leakage"].mean() == pytest.approx(0.75, rel=1e-3)


def test_entropy_clean_low_diffuse_max():
    clean = aggregate_heads(_synthesize_clean(), how="max")
    diff = aggregate_heads(_synthesize_diffuse(), how="max")
    e_clean = compute_entropy(clean, criteria=_CRITERIA)
    e_diff = compute_entropy(diff, criteria=_CRITERIA)
    assert e_clean["entropy"].mean() < 0.3  # close to 0 bits
    assert e_diff["entropy"].mean() == pytest.approx(2.0, rel=1e-4)  # log2(4) == 2


def test_plots_produce_files(tmp_path):
    clean = aggregate_heads(_synthesize_clean(), how="max")
    matrix = build_routing_matrix(clean, criteria=_CRITERIA)
    heat = save_routing_heatmap(matrix, title="CLEAN",
                                path=str(tmp_path / "clean.png"))
    assert os.path.exists(heat)
    lk = compute_leakage(clean, criteria=_CRITERIA)
    plot = save_leakage_by_layer(lk, criteria=_CRITERIA, mode="CLEAN",
                                  path=str(tmp_path / "clean_leak.png"))
    assert os.path.exists(plot)
    scatter = save_length_vs_mass_scatter(
        clean, criteria=_CRITERIA, modes=["CLEAN"],
        path=str(tmp_path / "clean_scatter.png"),
    )
    assert os.path.exists(scatter)
