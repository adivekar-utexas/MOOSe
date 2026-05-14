"""Phase 3 CLI: aggregate per-mode attention parquets into routing matrices + plots.

Usage:
  python -m expt.attention_attribution.phase3_analyze \\
      --phase2-dir expt/attention_attribution/attn \\
      --modes SINGLE_TASK,SSS,SSC,SCC,CCC --head-agg max \\
      --output-dir expt/attention_attribution/figures
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Dict, List

import pandas as pd

from expt.attention_attribution.config import Phase3Config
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


_SAFE_RE = re.compile(r"[^A-Za-z0-9_.-]")


def _safe(s: str) -> str:
    return _SAFE_RE.sub("_", s)


def _parse_args(argv: List[str]) -> Phase3Config:
    p = argparse.ArgumentParser(description="Phase 3: aggregation and plots.")
    p.add_argument("--phase2-dir", required=True)
    p.add_argument("--modes", required=True,
                   help="Comma-separated modes; each must have a <mode>.parquet "
                        "under --phase2-dir")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--head-agg", choices=["mean", "max"], default="max")
    p.add_argument("--figure-dpi", type=int, default=150)
    args = p.parse_args(argv)
    return Phase3Config(
        phase2_dir=args.phase2_dir,
        output_dir=args.output_dir,
        modes=[m.strip() for m in args.modes.split(",") if m.strip()],
        head_agg=args.head_agg,
        figure_dpi=args.figure_dpi,
    )


def _derive_criteria(per_mode: Dict[str, pd.DataFrame]) -> List[str]:
    """Derive the criterion ordering from the parquets.

    Preserves order of first appearance in the `target_criterion` column of
    the first mode's parquet. Works for any dataset (SummEval=4, WildGuard=3).
    """
    df = next(iter(per_mode.values()))
    seen: List[str] = []
    for c in df["target_criterion"]:
        if c not in seen:
            seen.append(c)
    return seen


def _load_mode_parquet(phase2_dir: str, mode: str) -> pd.DataFrame:
    path = os.path.join(phase2_dir, f"{_safe(mode)}.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}. Did phase2_extract finish?")
    return pd.read_parquet(path, engine="pyarrow")


def main(argv: List[str] | None = None) -> int:
    cfg = _parse_args(argv if argv is not None else sys.argv[1:])
    os.makedirs(cfg.output_dir, exist_ok=True)

    per_mode: Dict[str, pd.DataFrame] = {}
    for m in cfg.modes:
        per_mode[m] = _load_mode_parquet(cfg.phase2_dir, m)
        print(f"{m}: {len(per_mode[m])} rows")

    criteria_order = _derive_criteria(per_mode)
    print(f"Criteria order: {criteria_order}")

    results: Dict[str, Dict] = {}

    # --- head-aggregate each mode once; reuse for matrix, leakage, entropy ---
    head_agg_by_mode = {m: aggregate_heads(df, how=cfg.head_agg)
                        for m, df in per_mode.items()}

    # --- 4x4 routing matrix per mode (both mass- and density-normalized) ---
    for m, agg in head_agg_by_mode.items():
        matrix = build_routing_matrix(agg, criteria=criteria_order)
        matrix_path = os.path.join(cfg.output_dir, f"{_safe(m)}_routing.csv")
        matrix.to_csv(matrix_path)
        heatmap_path = os.path.join(cfg.output_dir, f"{_safe(m)}_routing.png")
        save_routing_heatmap(
            matrix, title=f"Routing matrix — {m}",
            path=heatmap_path, dpi=cfg.figure_dpi,
        )
        results.setdefault(m, {})["routing_matrix_csv"] = matrix_path
        results[m]["routing_matrix_png"] = heatmap_path

        density_matrix = build_density_normalized_routing_matrix(
            agg, criteria=criteria_order,
        )
        density_csv = os.path.join(cfg.output_dir, f"{_safe(m)}_routing_density.csv")
        density_matrix.to_csv(density_csv)
        pair_png = os.path.join(cfg.output_dir, f"{_safe(m)}_routing_pair.png")
        save_routing_heatmap_pair(
            matrix, density_matrix, mode=m, path=pair_png, dpi=cfg.figure_dpi,
        )
        results[m]["routing_matrix_density_csv"] = density_csv
        results[m]["routing_matrix_pair_png"] = pair_png

        # Diagonal means as headline numbers (ideal = 1.0 for mass; = 0.25
        # for density under pure per-token uniformity).
        try:
            diag = float(
                sum(matrix.loc[c, c] for c in criteria_order
                    if c in matrix.index and c in matrix.columns) / len(criteria_order)
            )
        except (ValueError, KeyError):
            diag = None
        results[m]["diagonal_mean"] = diag
        try:
            diag_density = float(
                sum(density_matrix.loc[c, c] for c in criteria_order
                    if c in density_matrix.index and c in density_matrix.columns)
                / len(criteria_order)
            )
        except (ValueError, KeyError):
            diag_density = None
        results[m]["diagonal_mean_density"] = diag_density
        print(f"[{m}] routing saved ({heatmap_path}); "
              f"mass diag = {diag}, density diag = {diag_density}")

    # --- leakage per (mode, target, layer), plot per mode ---
    combined_leakage: List[pd.DataFrame] = []
    for m, agg in head_agg_by_mode.items():
        # drop span_n_tokens for leakage/entropy (not needed) — metrics
        # functions tolerate it anyway.
        lk = compute_leakage(agg, criteria=criteria_order)
        combined_leakage.append(lk)
        plot_path = os.path.join(cfg.output_dir, f"{_safe(m)}_leakage_by_layer.png")
        save_leakage_by_layer(
            lk, criteria=criteria_order, mode=m, path=plot_path,
            dpi=cfg.figure_dpi,
        )
        results.setdefault(m, {})["leakage_plot"] = plot_path
        mean_leak = float(lk["leakage"].dropna().mean()) if len(lk) else None
        results[m]["mean_leakage"] = mean_leak
        print(f"[{m}] mean leakage = {mean_leak}")

    if combined_leakage:
        pd.concat(combined_leakage, ignore_index=True).to_csv(
            os.path.join(cfg.output_dir, "leakage.csv"), index=False
        )

    # --- entropy table ---
    entropies = []
    for m, agg in head_agg_by_mode.items():
        e = compute_entropy(agg, criteria=criteria_order)
        entropies.append(e)
        mean_ent = float(e["entropy"].dropna().mean()) if len(e) else None
        results.setdefault(m, {})["mean_entropy_bits"] = mean_ent
        print(f"[{m}] mean entropy = {mean_ent}")
    if entropies:
        pd.concat(entropies, ignore_index=True).to_csv(
            os.path.join(cfg.output_dir, "entropy.csv"), index=False
        )

    # --- length-vs-mass scatter across all modes ---
    combined_raw = pd.concat([df for df in head_agg_by_mode.values()],
                             ignore_index=True)
    scatter_path = os.path.join(cfg.output_dir, "length_vs_mass.png")
    save_length_vs_mass_scatter(
        combined_raw, criteria=criteria_order, modes=cfg.modes,
        path=scatter_path, dpi=cfg.figure_dpi,
    )
    # --- parallel coordinates across (length, mass, density, self-diagonal) ---
    pc_path = os.path.join(cfg.output_dir, "parallel_coordinates.png")
    save_parallel_coordinates_plot(
        combined_raw, criteria=criteria_order, modes=cfg.modes,
        path=pc_path, dpi=cfg.figure_dpi,
    )
    results["_meta"] = {"length_vs_mass_png": scatter_path,
                        "parallel_coordinates_png": pc_path,
                        "head_agg": cfg.head_agg, "modes": list(cfg.modes)}

    with open(os.path.join(cfg.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"Wrote summary -> {cfg.output_dir}/results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
