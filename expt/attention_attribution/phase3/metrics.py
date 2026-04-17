"""Leakage and attention-entropy metrics.

Both metrics are computed over the four criterion-instruction spans
(`instr:fluency` .. `instr:consistency`) only. Non-instruction spans are used
for the routing-matrix scatter plots but not for leakage / entropy.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
import pandas as pd
from scipy.stats import entropy as scipy_entropy


def _instr_span_name(criterion: str) -> str:
    return f"instr:{criterion}"


def _restrict_to_instruction_spans(
    df: pd.DataFrame, criteria: Sequence[str]
) -> pd.DataFrame:
    want = {_instr_span_name(c) for c in criteria}
    return df[df["span_name"].isin(want)].copy()


def compute_leakage(df: pd.DataFrame, criteria: Sequence[str]) -> pd.DataFrame:
    """Per-(mode, sample_id, target_criterion, layer) leakage fraction.

    Leakage = 1 - target_instruction_mass / total_instruction_mass.
    A sample whose total_instruction_mass is zero is assigned NaN.
    """
    sub = _restrict_to_instruction_spans(df, criteria)
    totals = sub.groupby(
        ["mode", "sample_id", "target_criterion", "layer"], as_index=False
    ).agg(total_mass=("attn_mass", "sum"))
    sub = sub.merge(
        totals, on=["mode", "sample_id", "target_criterion", "layer"], how="left"
    )
    target_mass = sub[sub["span_name"] == "instr:" + sub["target_criterion"]]
    target_mass = target_mass.rename(columns={"attn_mass": "target_mass"})[
        ["mode", "sample_id", "target_criterion", "layer", "target_mass"]
    ]
    merged = totals.merge(
        target_mass,
        on=["mode", "sample_id", "target_criterion", "layer"],
        how="left",
    )
    merged["leakage"] = np.where(
        merged["total_mass"] > 0,
        1.0 - merged["target_mass"] / merged["total_mass"],
        np.nan,
    )
    return merged


def compute_entropy(
    df: pd.DataFrame, criteria: Sequence[str]
) -> pd.DataFrame:
    """Entropy of the attention distribution across the four instruction spans.

    Returns per-(mode, sample_id, target_criterion, layer) entropy in bits.
    Max (uniform over 4 bins) is log2(4) = 2.0.
    """
    sub = _restrict_to_instruction_spans(df, criteria)
    results = []
    grouped = sub.groupby(["mode", "sample_id", "target_criterion", "layer"])
    for key, g in grouped:
        mass = g.set_index("span_name")["attn_mass"].reindex(
            [_instr_span_name(c) for c in criteria], fill_value=0.0
        )
        total = float(mass.sum())
        if total <= 0:
            ent = float("nan")
        else:
            p = (mass / total).to_numpy()
            # Replace zeros with a tiny epsilon to avoid log(0); scipy_entropy
            # handles 0 * log(0) = 0 but with a warning.
            ent = float(scipy_entropy(p, base=2))
        mode, sample_id, target, layer = key
        results.append({
            "mode": mode, "sample_id": sample_id, "target_criterion": target,
            "layer": layer, "entropy": ent,
        })
    return pd.DataFrame(results)
