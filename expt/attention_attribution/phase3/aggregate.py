"""Aggregation primitives for the per-mode attention parquet.

Input dataframe columns (produced by phase2.extractor.extract_sample):
  mode, sample_id, target_criterion, layer, head, span_name,
  attn_mass, span_n_tokens
"""

from __future__ import annotations

from typing import List, Literal

import numpy as np
import pandas as pd


HeadAgg = Literal["mean", "max"]


def aggregate_heads(df: pd.DataFrame, how: HeadAgg = "max") -> pd.DataFrame:
    """Collapse the `head` axis with mean or max.

    Returns a DataFrame with columns (mode, sample_id, target_criterion,
    layer, span_name, attn_mass, span_n_tokens).
    """
    group = df.groupby(
        ["mode", "sample_id", "target_criterion", "layer", "span_name"],
        sort=False,
        as_index=False,
    )
    if how == "mean":
        out = group.agg(attn_mass=("attn_mass", "mean"),
                        span_n_tokens=("span_n_tokens", "first"))
    elif how == "max":
        out = group.agg(attn_mass=("attn_mass", "max"),
                        span_n_tokens=("span_n_tokens", "first"))
    else:
        raise ValueError(f"Unknown head aggregation: {how}")
    return out


def aggregate_layers_sum(df: pd.DataFrame) -> pd.DataFrame:
    """Sum attention mass across layers, preserving span_n_tokens from first."""
    group = df.groupby(
        ["mode", "sample_id", "target_criterion", "span_name"],
        sort=False,
        as_index=False,
    )
    return group.agg(
        attn_mass=("attn_mass", "sum"),
        span_n_tokens=("span_n_tokens", "first"),
    )


def aggregate_samples_mean(df: pd.DataFrame, by: List[str]) -> pd.DataFrame:
    group = df.groupby(by, sort=False, as_index=False)
    return group.agg(
        attn_mass=("attn_mass", "mean"),
        span_n_tokens=("span_n_tokens", "mean"),
    )
