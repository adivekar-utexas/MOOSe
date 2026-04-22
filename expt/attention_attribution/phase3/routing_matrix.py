"""4x4 attention routing matrix per mode.

Rows = criterion whose score token is being generated.
Cols = criterion's instruction span being attended to.
Values = mean fraction of instruction attention across samples (and layers,
by default) — i.e. how much of the total attention-to-instruction mass each
target criterion allocates to each instruction span.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def _instr_span_name(c: str) -> str:
    return f"instr:{c}"


def build_routing_matrix(
    df: pd.DataFrame,
    *,
    criteria: Sequence[str],
    head_agg_already_applied: bool = True,
    layer_agg: str = "sum",
) -> pd.DataFrame:
    """Compute the 4x4 routing matrix for one mode.

    Args:
      df: long-format attention rows for a single mode. Heads should already
        be aggregated (via phase3.aggregate.aggregate_heads). Layers are
        collapsed per `layer_agg`.
      criteria: ordered list, e.g. ["fluency", "relevance", "coherence",
        "consistency"].
      layer_agg: "sum" (default) or "mean".
    """
    if not head_agg_already_applied and "head" in df.columns:
        raise ValueError("Aggregate heads first via phase3.aggregate.aggregate_heads")

    sub = df[df["span_name"].isin([_instr_span_name(c) for c in criteria])].copy()

    # Collapse across layers first so each (sample, target, instr_span)
    # has a single mass value.
    if "layer" in sub.columns:
        if layer_agg == "sum":
            sub = sub.groupby(
                ["mode", "sample_id", "target_criterion", "span_name"],
                as_index=False,
            ).agg(attn_mass=("attn_mass", "sum"),
                  span_n_tokens=("span_n_tokens", "first"))
        elif layer_agg == "mean":
            sub = sub.groupby(
                ["mode", "sample_id", "target_criterion", "span_name"],
                as_index=False,
            ).agg(attn_mass=("attn_mass", "mean"),
                  span_n_tokens=("span_n_tokens", "first"))
        else:
            raise ValueError(f"Unknown layer_agg: {layer_agg}")

    # Normalize each (sample, target) row so per-instr-span values sum to 1.
    totals = sub.groupby(
        ["mode", "sample_id", "target_criterion"], as_index=False
    ).agg(total=("attn_mass", "sum"))
    sub = sub.merge(totals, on=["mode", "sample_id", "target_criterion"],
                    how="left")
    sub["fraction"] = np.where(sub["total"] > 0,
                               sub["attn_mass"] / sub["total"], np.nan)

    # Average the per-sample fractions across samples for the final 4x4.
    pivot = (
        sub.groupby(["target_criterion", "span_name"], as_index=False)
        .agg(fraction=("fraction", "mean"))
    )
    # Map span_name "instr:<c>" -> <c>
    pivot["attended"] = pivot["span_name"].str.replace("instr:", "", regex=False)
    matrix = pivot.pivot(index="target_criterion", columns="attended",
                         values="fraction")
    # Reorder axes to canonical criterion order.
    matrix = matrix.reindex(index=list(criteria), columns=list(criteria))
    return matrix


def build_density_normalized_routing_matrix(
    df: pd.DataFrame,
    *,
    criteria: Sequence[str],
    head_agg_already_applied: bool = True,
    layer_agg: str = "sum",
) -> pd.DataFrame:
    """Length-normalized 4x4 routing matrix.

    Removes the mechanical length bias in ``build_routing_matrix`` by dividing
    each span's attention mass by its token count *before* the per-row
    normalization step. Cells answer: "of the total per-token attention
    density summed across all four instruction spans, what fraction did this
    span contribute?"

    Under uniform per-token attention, every cell is 1/|criteria| — i.e. a
    uniform matrix signals **no per-token bias**, regardless of whether spans
    have very different lengths. A cell significantly above 1/|criteria|
    indicates per-token attention is genuinely higher inside that span
    (content/position bias), not a mechanical artifact of length.
    """
    if not head_agg_already_applied and "head" in df.columns:
        raise ValueError("Aggregate heads first via phase3.aggregate.aggregate_heads")

    sub = df[df["span_name"].isin([_instr_span_name(c) for c in criteria])].copy()

    if "layer" in sub.columns:
        if layer_agg == "sum":
            sub = sub.groupby(
                ["mode", "sample_id", "target_criterion", "span_name"],
                as_index=False,
            ).agg(attn_mass=("attn_mass", "sum"),
                  span_n_tokens=("span_n_tokens", "first"))
        elif layer_agg == "mean":
            sub = sub.groupby(
                ["mode", "sample_id", "target_criterion", "span_name"],
                as_index=False,
            ).agg(attn_mass=("attn_mass", "mean"),
                  span_n_tokens=("span_n_tokens", "first"))
        else:
            raise ValueError(f"Unknown layer_agg: {layer_agg}")

    # Per-token density: divide span mass by span length.
    sub["density"] = np.where(
        sub["span_n_tokens"] > 0,
        sub["attn_mass"] / sub["span_n_tokens"],
        np.nan,
    )

    # Normalize each (sample, target) row so per-instr-span densities sum to 1.
    totals = sub.groupby(
        ["mode", "sample_id", "target_criterion"], as_index=False
    ).agg(total=("density", "sum"))
    sub = sub.merge(totals, on=["mode", "sample_id", "target_criterion"],
                    how="left")
    sub["fraction"] = np.where(sub["total"] > 0,
                               sub["density"] / sub["total"], np.nan)

    pivot = (
        sub.groupby(["target_criterion", "span_name"], as_index=False)
        .agg(fraction=("fraction", "mean"))
    )
    pivot["attended"] = pivot["span_name"].str.replace("instr:", "", regex=False)
    matrix = pivot.pivot(index="target_criterion", columns="attended",
                         values="fraction")
    matrix = matrix.reindex(index=list(criteria), columns=list(criteria))
    return matrix
