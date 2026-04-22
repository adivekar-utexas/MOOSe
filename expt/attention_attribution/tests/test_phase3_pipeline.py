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
    save_parallel_coordinates_plot,
    save_routing_heatmap,
    save_routing_heatmap_pair,
)
from expt.attention_attribution.phase3.routing_matrix import (
    build_density_normalized_routing_matrix,
    build_routing_matrix,
)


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


def test_density_normalized_is_uniform_under_uniform_per_token_attention():
    # Construct rows where mass is exactly proportional to span length (i.e.
    # per-token attention is constant). The mass-normalized matrix should
    # reflect the length ratio; the density-normalized matrix should be
    # uniform at 0.25.
    rows = []
    per_token = 0.01
    span_lens = {"fluency": 10, "relevance": 100, "coherence": 10, "consistency": 10}
    for s in range(3):
        for tgt in _CRITERIA:
            for src in _CRITERIA:
                rows.append({
                    "mode": "UNIFORM_PT",
                    "sample_id": f"s{s}",
                    "target_criterion": tgt,
                    "layer": 0, "head": 0,
                    "span_name": f"instr:{src}",
                    "attn_mass": per_token * span_lens[src],
                    "span_n_tokens": span_lens[src],
                })
    agg = aggregate_heads(pd.DataFrame(rows), how="max")
    mass_mat = build_routing_matrix(agg, criteria=_CRITERIA)
    dens_mat = build_density_normalized_routing_matrix(agg, criteria=_CRITERIA)
    # Mass-normalized: relevance column (10x longer) dominates every row.
    for r in _CRITERIA:
        assert mass_mat.loc[r, "relevance"] > 0.5
    # Density-normalized: every cell is 0.25 (no per-token bias).
    for r in _CRITERIA:
        for c in _CRITERIA:
            assert dens_mat.loc[r, c] == pytest.approx(0.25, rel=1e-6)


def test_density_normalized_flags_genuine_per_token_bias():
    # Long span actually has HIGHER per-token attention than short spans.
    # Density-normalized matrix should put more weight on the long span.
    rows = []
    span_lens = {"fluency": 10, "relevance": 100, "coherence": 10, "consistency": 10}
    per_token_by_src = {"fluency": 0.01, "relevance": 0.03,
                         "coherence": 0.01, "consistency": 0.01}
    for s in range(3):
        for tgt in _CRITERIA:
            for src in _CRITERIA:
                rows.append({
                    "mode": "BIASED_PT",
                    "sample_id": f"s{s}",
                    "target_criterion": tgt,
                    "layer": 0, "head": 0,
                    "span_name": f"instr:{src}",
                    "attn_mass": per_token_by_src[src] * span_lens[src],
                    "span_n_tokens": span_lens[src],
                })
    agg = aggregate_heads(pd.DataFrame(rows), how="max")
    dens_mat = build_density_normalized_routing_matrix(agg, criteria=_CRITERIA)
    # Densities: 0.01, 0.03, 0.01, 0.01 -> sum 0.06. Relevance fraction = 0.5.
    for r in _CRITERIA:
        assert dens_mat.loc[r, "relevance"] == pytest.approx(0.5, rel=1e-6)
        for c in ("fluency", "coherence", "consistency"):
            assert dens_mat.loc[r, c] == pytest.approx(0.01 / 0.06, rel=1e-6)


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
    dens_mat = build_density_normalized_routing_matrix(clean, criteria=_CRITERIA)
    pair = save_routing_heatmap_pair(
        matrix, dens_mat, mode="CLEAN",
        path=str(tmp_path / "clean_pair.png"),
    )
    assert os.path.exists(pair)
    # Parallel coordinates needs at least 2 modes to render meaningfully; we
    # provide the clean mode twice with different labels just to exercise the
    # multi-mode path.
    both = pd.concat([clean, _synthesize_diffuse()], ignore_index=True)
    both_agg = aggregate_heads(both, how="max")
    pc = save_parallel_coordinates_plot(
        both_agg, criteria=_CRITERIA, modes=["CLEAN", "DIFFUSE"],
        path=str(tmp_path / "parallel.png"),
    )
    assert os.path.exists(pc)
