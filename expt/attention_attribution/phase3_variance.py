"""Phase 3 variance CLI: per-sample variance bands on the routing matrix.

Answers the question: *is the routing pattern (esp. SINGLE_TASK's
consistency-column dominance) uniform across samples, or outlier-driven?*

Usage:
  python -m expt.attention_attribution.phase3_variance \\
      --phase2-dir <attn> --modes SINGLE_TASK,SSS,SSC,SCC,CCC \\
      --head-agg max --output-dir <figures>/variance

Produces:
  - `routing_mean.csv`   — mean fraction per (mode, target, attended).
  - `routing_std.csv`    — std across samples.
  - `routing_cv.csv`     — coefficient of variation (std / mean).
  - `dominant_stability.csv` — for each (mode, target), the dominant
    attended criterion and its mean ± std. If `dominant_is_diagonal`
    is False, routing is broken for that (mode, target).
  - `<mode>_routing_std.png` — heatmap of the std matrix per mode.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from expt.attention_attribution.phase3.aggregate import aggregate_heads
from expt.attention_attribution.phase3.variance import (
    compute_variance_bands,
    summarize_offdiagonal_stability,
)


_SAFE_RE = re.compile(r"[^A-Za-z0-9_.-]")
_CRITERIA_ORDER = ["fluency", "relevance", "coherence", "consistency"]


def _safe(s: str) -> str:
    return _SAFE_RE.sub("_", s)


def _parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 3 variance: per-sample spread.")
    p.add_argument("--phase2-dir", required=True)
    p.add_argument("--modes", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--head-agg", choices=["mean", "max"], default="max")
    p.add_argument("--figure-dpi", type=int, default=150)
    args = p.parse_args(argv)
    args.modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    return args


def _load(phase2_dir: str, mode: str) -> pd.DataFrame:
    path = os.path.join(phase2_dir, f"{_safe(mode)}.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}.")
    return pd.read_parquet(path, engine="pyarrow")


def _save_std_heatmap(std_sub: pd.DataFrame, mode: str, path: str, dpi: int) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        std_sub.astype(float), annot=True, fmt=".3f",
        cmap="Reds", vmin=0.0,
        cbar_kws={"label": "std across samples"}, ax=ax,
    )
    ax.set_xlabel("Attended criterion instruction")
    ax.set_ylabel("Scoring criterion")
    ax.set_title(f"Routing std across samples — {mode}")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main(argv: List[str] | None = None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])
    os.makedirs(args.output_dir, exist_ok=True)

    combined: List[pd.DataFrame] = []
    for m in args.modes:
        df = _load(args.phase2_dir, m)
        df = aggregate_heads(df, how=args.head_agg)
        combined.append(df)
        print(f"[{m}] {len(df)} rows after head-aggregation.")
    if not combined:
        print("No modes to analyze.", file=sys.stderr)
        return 1
    all_df = pd.concat(combined, ignore_index=True)

    mean_mat, std_mat, cv_mat = compute_variance_bands(
        all_df, criteria=_CRITERIA_ORDER,
    )
    mean_mat.to_csv(os.path.join(args.output_dir, "routing_mean.csv"))
    std_mat.to_csv(os.path.join(args.output_dir, "routing_std.csv"))
    cv_mat.to_csv(os.path.join(args.output_dir, "routing_cv.csv"))

    stability = summarize_offdiagonal_stability(
        mean_mat, std_mat, criteria=_CRITERIA_ORDER,
    )
    stability_path = os.path.join(args.output_dir, "dominant_stability.csv")
    stability.to_csv(stability_path, index=False)
    print("\nDominant attended criterion per (mode, target):")
    for _, row in stability.iterrows():
        marker = "✓" if row["dominant_is_diagonal"] else "✗"
        print(f"  {marker} [{row['mode']}/{row['target_criterion']}] "
              f"→ {row['dominant_attended']} "
              f"({row['dominant_mean']:.3f} ± {row['dominant_std']:.3f}), "
              f"diag={row['diagonal_mean']:.3f} ± {row['diagonal_std']:.3f}")

    for mode in args.modes:
        if mode not in std_mat.index.get_level_values("mode"):
            continue
        std_sub = std_mat.xs(mode, level="mode")
        _save_std_heatmap(
            std_sub, mode,
            os.path.join(args.output_dir, f"{_safe(mode)}_routing_std.png"),
            dpi=args.figure_dpi,
        )
    print(f"\nWrote variance outputs -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
