"""Plotting utilities for the routing matrix, leakage-by-layer, and
length-vs-mass scatter."""

from __future__ import annotations

import os
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def save_routing_heatmap(
    matrix: pd.DataFrame,
    *,
    title: str,
    path: str,
    dpi: int = 150,
) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        matrix.astype(float), annot=True, fmt=".2f",
        cmap="YlGn", vmin=0.0, vmax=1.0,
        cbar_kws={"label": "fraction of instruction attention"},
        ax=ax,
    )
    ax.set_xlabel("Attended criterion instruction")
    ax.set_ylabel("Scoring criterion")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def save_leakage_by_layer(
    df: pd.DataFrame,
    *,
    criteria: Sequence[str],
    mode: str,
    path: str,
    dpi: int = 150,
) -> str:
    """Line plot: mean leakage per layer, one line per criterion, one mode."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sub = df[df["mode"] == mode].copy()
    grouped = sub.groupby(["target_criterion", "layer"], as_index=False).agg(
        leakage=("leakage", "mean")
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    for c in criteria:
        cdata = grouped[grouped["target_criterion"] == c]
        ax.plot(cdata["layer"], cdata["leakage"], marker="o", label=c)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean attention leakage")
    ax.set_title(f"{mode}: leakage per criterion by layer")
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def save_length_vs_mass_scatter(
    df: pd.DataFrame,
    *,
    criteria: Sequence[str],
    modes: Iterable[str],
    path: str,
    dpi: int = 150,
) -> str:
    """Total attention mass vs instruction-span token count, per mode.

    One subplot per mode; one point per (sample, criterion).
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    modes = list(modes)
    sub = df[df["span_name"].isin([f"instr:{c}" for c in criteria])].copy()
    # Sum across layers and target_criteria so each (sample, instr_span) has
    # one mass value. We visualize raw mass here (not fractional).
    sub = sub.groupby(
        ["mode", "sample_id", "span_name"], as_index=False
    ).agg(attn_mass=("attn_mass", "sum"),
          span_n_tokens=("span_n_tokens", "first"))
    fig, axes = plt.subplots(1, len(modes), figsize=(4 * len(modes), 4),
                             sharey=True)
    if len(modes) == 1:
        axes = [axes]
    for ax, mode in zip(axes, modes):
        m = sub[sub["mode"] == mode]
        ax.scatter(m["span_n_tokens"], m["attn_mass"], alpha=0.4, s=12)
        ax.set_title(mode)
        ax.set_xlabel("Instruction span length (tokens)")
    axes[0].set_ylabel("Total attention mass (summed over layers, heads)")
    fig.suptitle("Instruction length vs. attention mass")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path
