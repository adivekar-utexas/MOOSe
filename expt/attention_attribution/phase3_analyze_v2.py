"""Phase 3 CLI v2: adds importance-weighted head aggregation.

Same surface as `phase3_analyze.py` plus:
  --head-agg importance        — use per-head importance scores from Phase 4
  --importance-json PATH       — required when `--head-agg importance`
  --top-k K                    — restrict to top-K heads (optional)

For `--head-agg mean|max` this CLI is functionally identical to the v1 —
both delegate to `phase3.aggregate.aggregate_heads`. The v1 CLI is kept
untouched so old invocations remain byte-reproducible.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Dict, List

import pandas as pd

from expt.attention_attribution.phase3.aggregate import aggregate_heads
from expt.attention_attribution.phase3.importance_agg import (
    aggregate_heads_weighted,
)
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


_SAFE_RE = re.compile(r"[^A-Za-z0-9_.-]")


def _safe(s: str) -> str:
    return _SAFE_RE.sub("_", s)


def _derive_criteria(per_mode: Dict[str, pd.DataFrame]) -> List[str]:
    """Derive the criterion ordering from the parquets (dataset-agnostic)."""
    df = next(iter(per_mode.values()))
    seen: List[str] = []
    for c in df["target_criterion"]:
        if c not in seen:
            seen.append(c)
    return seen


def _parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 3 v2: aggregation/plots with importance weighting."
    )
    p.add_argument("--phase2-dir", required=True)
    p.add_argument("--modes", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--head-agg", choices=["mean", "max", "importance"],
                   default="max")
    p.add_argument("--importance-json", default=None,
                   help="Required when --head-agg importance.")
    p.add_argument("--top-k", type=int, default=None,
                   help="If set with --head-agg importance, restrict to top-K "
                        "(layer, head) pairs.")
    p.add_argument("--figure-dpi", type=int, default=150)
    args = p.parse_args(argv)
    if args.head_agg == "importance" and not args.importance_json:
        p.error("--importance-json is required when --head-agg importance.")
    args.modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    return args


def _load_mode_parquet(phase2_dir: str, mode: str) -> pd.DataFrame:
    path = os.path.join(phase2_dir, f"{_safe(mode)}.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}. Did phase2_extract finish?")
    return pd.read_parquet(path, engine="pyarrow")


def _aggregate(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if args.head_agg == "importance":
        return aggregate_heads_weighted(
            df, args.importance_json, top_k=args.top_k,
        )
    return aggregate_heads(df, how=args.head_agg)


def main(argv: List[str] | None = None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])
    os.makedirs(args.output_dir, exist_ok=True)

    per_mode: Dict[str, pd.DataFrame] = {}
    for m in args.modes:
        per_mode[m] = _load_mode_parquet(args.phase2_dir, m)
        print(f"{m}: {len(per_mode[m])} rows")

    criteria_order = _derive_criteria(per_mode)
    print(f"Criteria order: {criteria_order}")

    results: Dict[str, Dict] = {}

    head_agg_by_mode = {m: _aggregate(df, args) for m, df in per_mode.items()}

    # --- 4x4 routing matrix per mode ---
    for m, agg in head_agg_by_mode.items():
        matrix = build_routing_matrix(agg, criteria=criteria_order)
        matrix_path = os.path.join(args.output_dir, f"{_safe(m)}_routing.csv")
        matrix.to_csv(matrix_path)
        heatmap_path = os.path.join(args.output_dir, f"{_safe(m)}_routing.png")
        save_routing_heatmap(
            matrix, title=f"Routing matrix — {m} ({args.head_agg})",
            path=heatmap_path, dpi=args.figure_dpi,
        )
        results.setdefault(m, {})["routing_matrix_csv"] = matrix_path
        results[m]["routing_matrix_png"] = heatmap_path
        try:
            diag = float(
                sum(matrix.loc[c, c] for c in criteria_order
                    if c in matrix.index and c in matrix.columns)
                / len(criteria_order)
            )
        except (ValueError, KeyError):
            diag = None
        results[m]["diagonal_mean"] = diag
        print(f"[{m}] routing saved ({heatmap_path}); mean diagonal = {diag}")

    # --- leakage ---
    combined_leakage: List[pd.DataFrame] = []
    for m, agg in head_agg_by_mode.items():
        lk = compute_leakage(agg, criteria=criteria_order)
        combined_leakage.append(lk)
        plot_path = os.path.join(args.output_dir, f"{_safe(m)}_leakage_by_layer.png")
        save_leakage_by_layer(
            lk, criteria=criteria_order, mode=m, path=plot_path,
            dpi=args.figure_dpi,
        )
        results.setdefault(m, {})["leakage_plot"] = plot_path
        mean_leak = float(lk["leakage"].dropna().mean()) if len(lk) else None
        results[m]["mean_leakage"] = mean_leak
        print(f"[{m}] mean leakage = {mean_leak}")

    if combined_leakage:
        pd.concat(combined_leakage, ignore_index=True).to_csv(
            os.path.join(args.output_dir, "leakage.csv"), index=False
        )

    # --- entropy ---
    entropies = []
    for m, agg in head_agg_by_mode.items():
        e = compute_entropy(agg, criteria=criteria_order)
        entropies.append(e)
        mean_ent = float(e["entropy"].dropna().mean()) if len(e) else None
        results.setdefault(m, {})["mean_entropy_bits"] = mean_ent
        print(f"[{m}] mean entropy = {mean_ent}")
    if entropies:
        pd.concat(entropies, ignore_index=True).to_csv(
            os.path.join(args.output_dir, "entropy.csv"), index=False
        )

    # --- length-vs-mass scatter ---
    combined_raw = pd.concat([df for df in head_agg_by_mode.values()],
                             ignore_index=True)
    scatter_path = os.path.join(args.output_dir, "length_vs_mass.png")
    save_length_vs_mass_scatter(
        combined_raw, criteria=criteria_order, modes=args.modes,
        path=scatter_path, dpi=args.figure_dpi,
    )
    results["_meta"] = {
        "length_vs_mass_png": scatter_path,
        "head_agg": args.head_agg,
        "modes": list(args.modes),
        "importance_json": args.importance_json,
        "top_k": args.top_k,
    }

    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"Wrote summary -> {args.output_dir}/results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
