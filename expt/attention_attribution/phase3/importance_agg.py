"""Importance-weighted head aggregation for Phase 3.

Consumes `head_importance.json` from Phase 4 and produces a DataFrame with
the same columns as `phase3.aggregate.aggregate_heads` but with per-head
attention weighted by each head's importance score.

Two aggregation modes:
  - `top_k=None` (default) — every head contributes, weighted by its score
    (normalized per-layer so scores become probabilities summing to 1).
  - `top_k=K` — restrict to the K heads with the highest scores; other
    heads get weight 0 and are excluded from the mean.

Importance-weighted mean is the right default per the experiment doc's
Option 3: "weight heads by importance … the most principled approach."

This module is ADDITIVE — it does not modify `phase3/aggregate.py`.
"""

from __future__ import annotations

import json
from typing import Dict, Optional, Set, Tuple

import pandas as pd


def _load_importance(
    importance_json_path: str,
) -> Tuple[Dict[int, Dict[int, float]], str, str]:
    with open(importance_json_path) as f:
        payload = json.load(f)
    per_head = payload.get("per_head", [])
    scores: Dict[int, Dict[int, float]] = {}
    for row in per_head:
        layer = int(row["layer"])
        head = int(row["head"])
        scores.setdefault(layer, {})[head] = float(row["score"])
    return scores, payload.get("model_id", ""), payload.get("mode", "")


def _select_top_k_pairs(
    scores: Dict[int, Dict[int, float]], top_k: Optional[int]
) -> Set[Tuple[int, int]]:
    """Global top-K (layer, head) pairs by score. None → all pairs."""
    all_pairs = [(l, h, s) for l, hs in scores.items() for h, s in hs.items()]
    if top_k is None:
        return {(l, h) for l, h, _ in all_pairs}
    all_pairs.sort(key=lambda t: t[2], reverse=True)
    return {(l, h) for l, h, _ in all_pairs[:top_k]}


def aggregate_heads_weighted(
    df: pd.DataFrame,
    importance_json_path: str,
    top_k: Optional[int] = None,
) -> pd.DataFrame:
    """Return a DataFrame with the same columns as `aggregate_heads` output.

    Columns: (mode, sample_id, target_criterion, layer, span_name, attn_mass,
    span_n_tokens). `attn_mass` is the importance-weighted mean across heads.
    Heads absent from the importance JSON get weight 0.
    """
    scores, _, _ = _load_importance(importance_json_path)
    allowed = _select_top_k_pairs(scores, top_k)

    # Build a (layer, head) -> weight mapping.
    weight_map: Dict[Tuple[int, int], float] = {}
    for layer, heads in scores.items():
        for head, score in heads.items():
            if (layer, head) not in allowed:
                continue
            weight_map[(layer, head)] = score

    if not weight_map:
        raise ValueError(
            "No (layer, head) pairs selected — check the importance JSON "
            "and top_k."
        )

    work = df.copy()
    work["__weight"] = [
        weight_map.get((int(l), int(h)), 0.0)
        for l, h in zip(work["layer"], work["head"])
    ]
    # Multiply attention by weight, sum per-layer, then normalize by the
    # sum of weights FOR HEADS PRESENT in that layer's weight_map. We don't
    # require all heads to be weighted — only weighted heads contribute.
    work["__weighted_mass"] = work["attn_mass"] * work["__weight"]

    group_keys = ["mode", "sample_id", "target_criterion", "layer", "span_name"]

    # Total weighted mass per (mode, sample, criterion, layer, span).
    summed = work.groupby(group_keys, sort=False, as_index=False).agg(
        weighted_sum=("__weighted_mass", "sum"),
        weight_sum=("__weight", "sum"),
        span_n_tokens=("span_n_tokens", "first"),
    )
    # Normalize — rows where no head had positive weight (weight_sum == 0)
    # get attn_mass = 0 (not NaN, since downstream code happily handles 0).
    summed["attn_mass"] = [
        (ws / w) if w > 0 else 0.0
        for ws, w in zip(summed["weighted_sum"], summed["weight_sum"])
    ]
    return summed[group_keys + ["attn_mass", "span_n_tokens"]]
