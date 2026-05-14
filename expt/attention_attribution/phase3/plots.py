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


def save_routing_heatmap_pair(
    mass_matrix: pd.DataFrame,
    density_matrix: pd.DataFrame,
    *,
    mode: str,
    path: str,
    dpi: int = 150,
) -> str:
    """Side-by-side heatmaps: mass-normalized vs density-normalized routing.

    Under uniform per-token attention, the right panel (density-normalized) is
    ~uniform at 1/K regardless of span-length variation. Deviations there
    indicate genuine per-token content/position bias, not mechanical length.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.heatmap(
        mass_matrix.astype(float), annot=True, fmt=".2f",
        cmap="YlGn", vmin=0.0, vmax=1.0,
        cbar_kws={"label": "fraction of instruction attention"},
        ax=axes[0],
    )
    axes[0].set_xlabel("Attended criterion")
    axes[0].set_ylabel("Scoring criterion")
    axes[0].set_title("Mass-normalized (original)")

    sns.heatmap(
        density_matrix.astype(float), annot=True, fmt=".2f",
        cmap="YlGn", vmin=0.0, vmax=1.0,
        cbar_kws={"label": "fraction of per-token attention density"},
        ax=axes[1],
    )
    axes[1].set_xlabel("Attended criterion")
    axes[1].set_ylabel("")
    axes[1].set_title("Density-normalized (length-controlled)")

    fig.suptitle(f"Routing matrix — {mode}", y=1.02)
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


def save_parallel_coordinates_plot(
    df: pd.DataFrame,
    *,
    criteria: Sequence[str],
    modes: Sequence[str],
    path: str,
    dpi: int = 150,
) -> str:
    """Parallel coordinates across four attention metrics.

    One line per (mode, criterion-instruction-span):
      axis 1 — instruction length (tokens, log-scaled)
      axis 2 — total attention mass (summed over samples × layers × target rows)
      axis 3 — per-token density (mass / length — length-controlled)
      axis 4 — self-diagonal fraction (routing-matrix diagonal for this criterion)

    Colored by mode. Marker shape encodes criterion. Each axis is min-max
    normalized so they share the 0-1 visual range; actual (min, max) in raw
    units are printed in the tick labels.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    modes = list(modes)
    sub = df[df["span_name"].isin([f"instr:{c}" for c in criteria])].copy()
    sub["attended"] = sub["span_name"].str.replace("instr:", "", regex=False)

    # (mode, sample, target, attended) — sum layers.
    per_cell = sub.groupby(
        ["mode", "sample_id", "target_criterion", "attended"],
        as_index=False,
    ).agg(attn_mass=("attn_mass", "sum"),
          span_n_tokens=("span_n_tokens", "first"))

    # Total mass per (mode, sample, attended): sum across target rows.
    per_attended = per_cell.groupby(
        ["mode", "sample_id", "attended"], as_index=False
    ).agg(total_mass=("attn_mass", "sum"),
          span_n_tokens=("span_n_tokens", "first"))
    per_attended["density"] = per_attended["total_mass"] / per_attended["span_n_tokens"]

    # Row-fraction diagonal per sample (match routing_matrix.py semantics).
    row_totals = per_cell.groupby(
        ["mode", "sample_id", "target_criterion"], as_index=False
    ).agg(row_total=("attn_mass", "sum"))
    diag = per_cell[per_cell["target_criterion"] == per_cell["attended"]].merge(
        row_totals, on=["mode", "sample_id", "target_criterion"], how="left"
    )
    diag["diag_frac"] = np.where(diag["row_total"] > 0,
                                  diag["attn_mass"] / diag["row_total"], np.nan)

    # Average across samples for one point per (mode, attended).
    agg_main = per_attended.groupby(["mode", "attended"], as_index=False).agg(
        span_n_tokens=("span_n_tokens", "mean"),
        total_mass=("total_mass", "mean"),
        density=("density", "mean"),
    )
    agg_diag = diag.groupby(["mode", "attended"], as_index=False).agg(
        diag_frac=("diag_frac", "mean"),
    )
    plot_df = agg_main.merge(agg_diag, on=["mode", "attended"], how="left")

    axes_defs = [
        ("Length (tokens)", "span_n_tokens", "log"),
        ("Total mass", "total_mass", "linear"),
        ("Per-token density", "density", "linear"),
        ("Self-diagonal fraction", "diag_frac", "linear"),
    ]
    n_axes = len(axes_defs)
    x_positions = list(range(n_axes))

    # Normalize each axis to [0, 1] for plotting; remember raw (min, max).
    norm = pd.DataFrame({"mode": plot_df["mode"], "attended": plot_df["attended"]})
    raw_ranges = {}
    for label, col, scale in axes_defs:
        v = plot_df[col].to_numpy(dtype=float)
        raw_min, raw_max = float(np.nanmin(v)), float(np.nanmax(v))
        raw_ranges[col] = (raw_min, raw_max)
        if scale == "log":
            v = np.log10(np.clip(v, 1e-12, None))
            lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
        else:
            lo, hi = raw_min, raw_max
        norm[col] = (v - lo) / (hi - lo) if hi > lo else 0.5

    fig, ax = plt.subplots(figsize=(11, 5.5))
    cmap = plt.get_cmap("tab10")
    _MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "p"]
    if len(criteria) > len(_MARKERS):
        raise ValueError(
            f"Need at least {len(criteria)} markers for criteria={criteria}; "
            f"only {len(_MARKERS)} defined. Extend `_MARKERS` in plots.py."
        )
    criterion_markers = {c: _MARKERS[i] for i, c in enumerate(criteria)}

    for i, mode in enumerate(modes):
        color = cmap(i % 10)
        mode_rows = norm[norm["mode"] == mode]
        for _, row in mode_rows.iterrows():
            ys = [row[col] for _, col, _ in axes_defs]
            ax.plot(x_positions, ys, color=color, alpha=0.7, linewidth=1.6)
            marker = criterion_markers.get(row["attended"], "o")
            ax.scatter(x_positions, ys, color=color, marker=marker, s=55,
                       edgecolor="white", linewidths=0.6, zorder=3)

    for x in x_positions:
        ax.axvline(x, color="lightgray", linewidth=0.8)

    tick_labels = []
    for label, col, scale in axes_defs:
        lo, hi = raw_ranges[col]
        if scale == "log":
            tick_labels.append(f"{label}\n[{lo:.0f}, {hi:.0f}]")
        elif hi < 1:
            tick_labels.append(f"{label}\n[{lo:.3f}, {hi:.3f}]")
        else:
            tick_labels.append(f"{label}\n[{lo:.2f}, {hi:.2f}]")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(tick_labels)
    ax.set_yticks([])
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(-0.3, n_axes - 0.7)

    # Legend: modes (colors) + criteria (markers).
    mode_handles = [
        plt.Line2D([], [], color=cmap(i % 10), linewidth=2, label=m)
        for i, m in enumerate(modes)
    ]
    crit_handles = [
        plt.Line2D([], [], color="gray", marker=criterion_markers[c],
                   linestyle="", markersize=8, label=c)
        for c in criteria
    ]
    leg1 = ax.legend(handles=mode_handles, title="Mode", loc="upper left",
                     bbox_to_anchor=(1.01, 1.0))
    ax.add_artist(leg1)
    ax.legend(handles=crit_handles, title="Criterion", loc="upper left",
              bbox_to_anchor=(1.01, 0.55))

    ax.set_title("Attention metrics — parallel coordinates")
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
