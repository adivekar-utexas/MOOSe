"""Per-sample variance of the 4x4 routing matrix.

Phase 3's primary routing matrix is sample-averaged — it hides whether the
pattern (especially SINGLE_TASK's consistency-column dominance) is uniform
across samples or driven by outliers. This module computes:

  - Per-(target_criterion, attended_criterion) mean across samples.
  - Per-cell standard deviation across samples.
  - Coefficient of variation = std/mean (or NaN when mean≈0).

A low std/CV on the dominant off-diagonal entries strengthens the claim
that length-driven routing is a stable, reproducible property of the
model — not a handful of unlucky samples.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import pandas as pd


def _per_sample_routing_matrix(
    df: pd.DataFrame, criteria: Sequence[str],
) -> pd.DataFrame:
    """Compute per-sample routing fractions: one (target, attended) row per sample.

    Returns a long-format DataFrame with columns:
      mode, sample_id, target_criterion, attended, fraction
    where `fraction` is the sample-local normalized attention to each
    instruction span (summed across layers, as in phase3.routing_matrix).
    """
    instr_spans = {f"instr:{c}": c for c in criteria}
    sub = df[df["span_name"].isin(instr_spans.keys())].copy()

    # Collapse layer axis (sum — same as the default in
    # phase3.routing_matrix.build_routing_matrix).
    per_sample = sub.groupby(
        ["mode", "sample_id", "target_criterion", "span_name"],
        as_index=False, sort=False,
    ).agg(attn_mass=("attn_mass", "sum"))

    # Normalize per (mode, sample, target) so spans sum to 1.
    totals = per_sample.groupby(
        ["mode", "sample_id", "target_criterion"], as_index=False, sort=False,
    ).agg(total=("attn_mass", "sum"))
    per_sample = per_sample.merge(
        totals, on=["mode", "sample_id", "target_criterion"], how="left",
    )
    per_sample["fraction"] = np.where(
        per_sample["total"] > 0,
        per_sample["attn_mass"] / per_sample["total"],
        np.nan,
    )
    per_sample["attended"] = per_sample["span_name"].str.replace(
        "instr:", "", regex=False,
    )
    return per_sample[[
        "mode", "sample_id", "target_criterion", "attended", "fraction",
    ]]


def compute_variance_bands(
    df: pd.DataFrame, criteria: Sequence[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (mean_matrix, std_matrix, cv_matrix) pivoted per mode.

    Each returned DataFrame has a MultiIndex: (mode, target_criterion) rows
    × attended columns. Values are fractions [0, 1].

    The pipeline assumes `df` was already head-aggregated (e.g. via
    phase3.aggregate.aggregate_heads).
    """
    per_sample = _per_sample_routing_matrix(df, criteria)

    def _pivot(agg_func: str) -> pd.DataFrame:
        agg = per_sample.groupby(
            ["mode", "target_criterion", "attended"], as_index=False, sort=False,
        ).agg(value=("fraction", agg_func))
        p = agg.pivot(
            index=["mode", "target_criterion"], columns="attended",
            values="value",
        )
        # Enforce canonical column order.
        p = p.reindex(columns=list(criteria))
        return p

    mean_mat = _pivot("mean")
    std_mat = _pivot("std")
    cv_mat = std_mat / mean_mat
    cv_mat = cv_mat.replace([np.inf, -np.inf], np.nan)
    return mean_mat, std_mat, cv_mat


def summarize_offdiagonal_stability(
    mean_mat: pd.DataFrame, std_mat: pd.DataFrame, criteria: Sequence[str],
) -> pd.DataFrame:
    """For each (mode, target), report the dominant attended criterion + its std.

    Columns: mode, target_criterion, dominant_attended, dominant_mean,
             dominant_std, diagonal_mean, diagonal_std, dominant_is_diagonal.
    """
    rows = []
    for (mode, target), mean_row in mean_mat.iterrows():
        dom = mean_row.idxmax()
        dom_mean = mean_row[dom]
        dom_std = std_mat.loc[(mode, target), dom]
        diag_mean = mean_row.get(target, np.nan)
        diag_std = std_mat.loc[(mode, target), target] if target in std_mat.columns else np.nan
        rows.append({
            "mode": mode, "target_criterion": target,
            "dominant_attended": dom, "dominant_mean": float(dom_mean),
            "dominant_std": float(dom_std) if dom_std is not None else np.nan,
            "diagonal_mean": float(diag_mean) if not pd.isna(diag_mean) else np.nan,
            "diagonal_std": float(diag_std) if not pd.isna(diag_std) else np.nan,
            "dominant_is_diagonal": bool(dom == target),
        })
    return pd.DataFrame(rows)
