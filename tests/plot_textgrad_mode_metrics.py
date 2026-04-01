"""Plot per-task metric progression for TextGrad mode x validation_metric experiments.

Creates interactive HTML dashboards (one per dataset) with hvplot (bokeh backend):
- 4-column grid: one subplot per config (mode x val_metric)
- Each subplot shows all tasks as separate line+scatter traces
- ★ marks best optimization step per task
- Dashed horizontal line = Step 0 baseline per task
- Thick black line = Hypervolume Indicator (HV) across tasks, rescaled to plot y-axis
- Separate dashboard per metric
"""

import os
import sys
from typing import Dict, List, Optional, Set, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "expt"))

import numpy as np
import pandas as pd
import holoviews as hv
import hvplot.pandas  # noqa: F401
from pymoo.indicators.hv import HV as HVIndicator

hv.extension("bokeh")

from prompt_moo.metrics import Metric

BASE: str = os.path.join(os.path.dirname(__file__), "e2e_outputs", "unified")
OUT_DIR: str = os.path.join(BASE, "textgrad_mode_plots")
os.makedirs(OUT_DIR, exist_ok=True)

LOWER_IS_BETTER: Set[str] = {"MAE", "LCE"}

METRIC_NAMES: List[str] = [
    "Accuracy",
    "MAE",
    "SpearmanCorrelation",
    "KendallTau",
    "OffByOne",
    "OffByTwo",
    "OffByThree",
    "F1",
]

THEORETICAL_WORST: Dict[str, float] = {
    "Accuracy": 0.0,
    "F1": 0.0,
    "SpearmanCorrelation": -1.0,
    "KendallTau": -1.0,
    "OffByOne": 0.0,
    "OffByTwo": 0.0,
    "OffByThree": 0.0,
}

DATASET_MAE_WORST: Dict[str, float] = {
    "SummEval": 4.0,
    "BRIGHTER": 3.0,
}

DATASETS: List[Dict] = [
    {
        "name": "SummEval",
        "prefix": "TextGrad-SummEval-01Apr2026",
        "tasks": ["fluency", "relevance", "coherence", "consistency"],
        "task_colors": {
            "fluency": "#2196F3",
            "relevance": "#FF9800",
            "coherence": "#4CAF50",
            "consistency": "#E91E63",
        },
        "max_step": 8,
    },
    {
        "name": "BRIGHTER",
        "prefix": "TextGrad-BRIGHTER-01Apr2026",
        "tasks": ["anger", "fear", "joy", "sadness", "surprise"],
        "task_colors": {
            "anger": "#E91E63",
            "fear": "#9C27B0",
            "joy": "#FF9800",
            "sadness": "#2196F3",
            "surprise": "#4CAF50",
        },
        "max_step": 8,
    },
]

MODE_ORDER: List[str] = ["SSS", "SSC", "SCC", "CCC"]
VAL_ORDER: List[str] = ["ob1", "mae"]

CONFIGS: List[Tuple[str, str]] = []
for val in VAL_ORDER:
    for mode in MODE_ORDER:
        short_label: str = f"{mode} val={val}"
        dir_suffix: str = f"{mode}-val={val}-run_1"
        CONFIGS.append((short_label, dir_suffix))


def compute_all_per_task_metrics(
    *,
    prefix: str,
    tasks: List[str],
    max_step: int,
) -> pd.DataFrame:
    rows: List[Dict] = []
    for cfg_label, cfg_suffix in CONFIGS:
        run_dir: str = os.path.join(BASE, f"{prefix}-{cfg_suffix}", "run")
        if not os.path.isdir(run_dir):
            print(f"  SKIP {cfg_label}: {run_dir} not found")
            continue
        for step in range(0, max_step + 1):
            pq_path: str = os.path.join(run_dir, f"eval_step_{step}.parquet")
            if not os.path.exists(pq_path):
                continue
            df: pd.DataFrame = pd.read_parquet(pq_path)
            for task in tasks:
                gt_col: str = f"gt_{task}"
                pred_col: str = f"pred_{task}"
                if gt_col not in df.columns or pred_col not in df.columns:
                    continue
                gt = pd.to_numeric(df[gt_col], errors="coerce")
                pred = pd.to_numeric(df[pred_col], errors="coerce")
                valid = gt.notna() & pred.notna()
                y_true: List = gt[valid].tolist()
                y_pred: List = pred[valid].tolist()
                if len(y_true) == 0:
                    continue
                row: Dict = {"config": cfg_label, "step": step, "task": task}
                for mname in METRIC_NAMES:
                    try:
                        mcls = Metric.get_subclass(mname)
                        val = mcls.compute(y_true=y_true, y_pred=y_pred)
                        row[mname] = val
                    except Exception:
                        row[mname] = None
                rows.append(row)
    return pd.DataFrame(rows)


def compute_hypervolume_per_step(
    *,
    cfg_df: pd.DataFrame,
    metric_name: str,
    tasks: List[str],
    is_lower_better: bool,
    dataset_name: str,
) -> pd.DataFrame:
    """Compute the hypervolume indicator across tasks at each step.

    Each step produces one point in |tasks|-dimensional objective space.
    The reference point is set to the theoretical worst-case per metric:
    - Spearman/Kendall: -1 per task (worst possible correlation)
    - Accuracy/F1/OB1/OB2/OB3: 0 per task
    - MAE: max_scale_range per task (4 for SummEval 1-5 scale, 3 for BRIGHTER 0-3 scale)

    pymoo's HV assumes minimization, so for "higher is better" metrics
    we negate both the points and the reference point.

    The raw HV is then rescaled to [y_min, y_max] of the metric values
    so it can be overlaid on the same y-axis as the per-task lines.
    """
    steps_sorted: List[int] = sorted(cfg_df["step"].unique())
    if len(steps_sorted) == 0:
        return pd.DataFrame(columns=["step", "HV_raw", "HV_scaled"])

    if metric_name == "MAE":
        worst_per_task: float = DATASET_MAE_WORST[dataset_name]
    elif metric_name in THEORETICAL_WORST:
        worst_per_task = THEORETICAL_WORST[metric_name]
    else:
        worst_per_task = 0.0

    num_tasks: int = len(tasks)
    ref_point: np.ndarray = np.full(num_tasks, worst_per_task)

    step_vectors: Dict[int, np.ndarray] = {}
    for step in steps_sorted:
        step_df: pd.DataFrame = cfg_df[cfg_df["step"] == step]
        vals: List[float] = []
        for task in tasks:
            task_row: pd.DataFrame = step_df[step_df["task"] == task]
            if len(task_row) > 0 and task_row[metric_name].notna().any():
                vals.append(float(task_row[metric_name].iloc[0]))
            else:
                vals.append(np.nan)
        if not any(np.isnan(v) for v in vals):
            step_vectors[step] = np.array(vals)

    if len(step_vectors) < 2:
        return pd.DataFrame(columns=["step", "HV_raw", "HV_scaled"])

    hv_rows: List[Dict] = []
    for step in steps_sorted:
        if step not in step_vectors:
            continue
        point: np.ndarray = step_vectors[step].reshape(1, -1)
        if is_lower_better:
            hv_obj: HVIndicator = HVIndicator(ref_point=ref_point)
            hv_val: float = float(hv_obj(point))
        else:
            negated: np.ndarray = -point
            neg_ref: np.ndarray = -ref_point
            hv_obj = HVIndicator(ref_point=neg_ref)
            hv_val = float(hv_obj(negated))
        hv_rows.append({"step": step, "HV_raw": hv_val})

    hv_df: pd.DataFrame = pd.DataFrame(hv_rows)
    if len(hv_df) == 0:
        return pd.DataFrame(columns=["step", "HV_raw", "HV_scaled"])

    metric_min: float = float(cfg_df[metric_name].min())
    metric_max: float = float(cfg_df[metric_name].max())
    hv_min: float = float(hv_df["HV_raw"].min())
    hv_max: float = float(hv_df["HV_raw"].max())

    if hv_max - hv_min > 1e-12:
        hv_df["HV_scaled"] = metric_min + (hv_df["HV_raw"] - hv_min) / (hv_max - hv_min) * (metric_max - metric_min)
    else:
        hv_df["HV_scaled"] = (metric_min + metric_max) / 2.0

    return hv_df


def make_metric_dashboard(
    *,
    all_df: pd.DataFrame,
    metric_name: str,
    tasks: List[str],
    task_colors: Dict[str, str],
    dataset_name: str,
) -> Optional[hv.Layout]:
    is_lower_better: bool = metric_name in LOWER_IS_BETTER
    direction_label: str = "lower=better" if is_lower_better else "higher=better"

    plots: List = []
    for cfg_label, _ in CONFIGS:
        cfg_df: pd.DataFrame = all_df[all_df["config"] == cfg_label].copy()
        if len(cfg_df) == 0:
            continue

        baseline_vals: Dict[str, float] = {}
        for task in tasks:
            s0: pd.DataFrame = cfg_df[(cfg_df["task"] == task) & (cfg_df["step"] == 0)]
            if len(s0) > 0 and s0[metric_name].notna().any():
                baseline_vals[task] = s0[metric_name].iloc[0]

        overlay = None
        for task in tasks:
            task_df: pd.DataFrame = cfg_df[cfg_df["task"] == task].dropna(
                subset=[metric_name]
            ).copy()
            if len(task_df) == 0:
                continue
            task_df = task_df.sort_values("step")

            best_opt: pd.DataFrame = task_df[task_df["step"] > 0]
            best_step: Optional[int] = None
            best_val: Optional[float] = None
            if len(best_opt) > 0:
                if is_lower_better:
                    best_idx = best_opt[metric_name].idxmin()
                else:
                    best_idx = best_opt[metric_name].idxmax()
                best_step = best_opt.loc[best_idx, "step"]
                best_val = best_opt.loc[best_idx, metric_name]

            line = task_df.hvplot.line(
                x="step",
                y=metric_name,
                label=task,
                color=task_colors[task],
                line_width=2,
                width=380,
                height=280,
            )
            scatter = task_df.hvplot.scatter(
                x="step",
                y=metric_name,
                color=task_colors[task],
                size=50,
            )

            combined = line * scatter

            if best_step is not None:
                best_df: pd.DataFrame = pd.DataFrame(
                    [{"step": best_step, metric_name: best_val}]
                )
                star = best_df.hvplot.scatter(
                    x="step",
                    y=metric_name,
                    color=task_colors[task],
                    size=160,
                    marker="star",
                )
                combined = combined * star

            if task in baseline_vals:
                bl_val: float = baseline_vals[task]
                hline = hv.HLine(bl_val).opts(
                    color=task_colors[task],
                    line_dash="dashed",
                    line_width=1,
                    alpha=0.4,
                )
                combined = combined * hline

            overlay = combined if overlay is None else overlay * combined

        if overlay is not None:
            hv_df: pd.DataFrame = compute_hypervolume_per_step(
                cfg_df=cfg_df,
                metric_name=metric_name,
                tasks=tasks,
                is_lower_better=is_lower_better,
                dataset_name=dataset_name,
            )
            if len(hv_df) > 1:
                hv_line = hv_df.hvplot.line(
                    x="step",
                    y="HV_scaled",
                    label="HV indicator",
                    color="black",
                    line_width=3,
                    line_dash="solid",
                )
                hv_scatter = hv_df.hvplot.scatter(
                    x="step",
                    y="HV_scaled",
                    color="black",
                    size=40,
                    marker="diamond",
                )
                overlay = overlay * hv_line * hv_scatter

            overlay = overlay.opts(
                title=cfg_label,
                xlabel="Step",
                ylabel=metric_name,
                show_grid=True,
                legend_position="bottom_right" if not is_lower_better else "top_right",
                fontsize={"title": 10, "labels": 9, "ticks": 8, "legend": 7},
            )
            plots.append(overlay)

    if len(plots) == 0:
        return None

    layout: hv.Layout = hv.Layout(plots).cols(4)
    layout = layout.opts(
        hv.opts.Layout(
            title=(
                f"{dataset_name} — {metric_name} per task ({direction_label})"
                f" — ★ = best optim step, dashed = Step 0 baseline"
                f", ◆ black = Hypervolume Indicator"
            ),
        )
    )
    return layout


for ds in DATASETS:
    ds_name: str = ds["name"]
    prefix: str = ds["prefix"]
    tasks: List[str] = ds["tasks"]
    task_colors: Dict[str, str] = ds["task_colors"]
    max_step: int = ds["max_step"]

    print(f"\n{'=' * 70}")
    print(f"Dataset: {ds_name}")
    print(f"{'=' * 70}")
    print(f"Computing per-task metrics from parquet files...")

    all_df: pd.DataFrame = compute_all_per_task_metrics(
        prefix=prefix,
        tasks=tasks,
        max_step=max_step,
    )
    print(f"  Total rows: {len(all_df)}")
    print(f"  Configs found: {sorted(all_df['config'].unique())}")

    for metric_name in METRIC_NAMES:
        print(f"  Building dashboard for {metric_name}...")
        layout = make_metric_dashboard(
            all_df=all_df,
            metric_name=metric_name,
            tasks=tasks,
            task_colors=task_colors,
            dataset_name=ds_name,
        )
        if layout is None:
            print(f"    SKIP {metric_name}: no data")
            continue

        out_path: str = os.path.join(
            OUT_DIR, f"textgrad_{ds_name.lower()}_{metric_name.lower()}"
        )
        renderer = hv.renderer("bokeh")
        renderer.save(layout, out_path)
        print(f"    Saved: {out_path}.html")

    csv_path: str = os.path.join(OUT_DIR, f"textgrad_{ds_name.lower()}_all_metrics.csv")
    all_df.to_csv(csv_path, index=False)
    print(f"  Raw data CSV: {csv_path}")

print(f"\nAll plots saved to: {OUT_DIR}/")
print("Open any .html file in a browser to interact with the plots.")
