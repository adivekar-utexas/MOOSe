"""Run EmoPrompt (NSGA-II) experiments on SummEval and BRIGHTER datasets.

This script supports the SummEval multi-task evaluation dataset defined in
expt/dataset/summeval.py and the BRIGHTER emotion-intensity dataset defined in
expt/dataset/brighter.py.  It reuses the existing train/test parquet splits and
launches one EmoPrompt job per run with:

  * ``population_size = 5`` — seeded with the dataset's default prompt
    population (the dataset's hardcoded 5 seed prompts via
    ``AlgorithmBuilder.initialize_prompt_population``);
  * ``num_candidates = 3`` — 3 children generated per evolution step;
  * ``batch_size = 32`` — fixed training batch used for fitness scoring;
  * ``eval_batch_size = 160`` — the pareto-front ensemble evaluation uses
    the first 160 samples of the deterministic full-test shuffle (set to
    ``None`` to evaluate on the complete test split instead:
    480 samples for SummEval, 2767 for BRIGHTER).

Use the ``DATASET`` toggle below to select which dataset to run:
``"SummEval"``, ``"BRIGHTER"``, or ``"both"``.

EmoPrompt never returns a single final prompt: at every ``eval_every`` step the
rank-0 Pareto front is evaluated as an ensemble (``eval_step_N.parquet``, where
the ``prompt`` column reads ``pareto-front``), and each front member gets its
own per-member evidence file (``pareto_front_evals/eval_step_N_prompt_IDX.parquet``).
The Pareto-front state itself is snapshotted per step (plus the seeded baseline
as step 0) in ``pareto_fronts/pareto_front_N.parquet`` — one row per rank-0
front member with its prompt, task-wise performance, and average performance.
"""

import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from dotenv import load_dotenv


def _find_repo_root(start_path: str) -> str:
    current = os.path.abspath(start_path)
    while True:
        if os.path.exists(os.path.join(current, "pyproject.toml")) and os.path.exists(
            os.path.join(current, "expt")
        ):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    return os.path.abspath(os.path.join(start_path, ".."))


REPO_ROOT = _find_repo_root(os.path.dirname(__file__))
DATA_DIR = os.path.abspath(os.path.join(REPO_ROOT, "expt"))
load_dotenv(os.path.join(REPO_ROOT, "_env"))
load_dotenv(os.path.join(REPO_ROOT, ".env"))

assert os.getenv("AG0") not in {"", None}

sys.path.insert(0, os.path.join(REPO_ROOT, "expt"))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

METRIC_NAMES: List[str] = [
    "Accuracy",
    "MAE",
    "OffByOne",
    "OffByTwo",
    "OffByThree",
    "SpearmanCorrelation",
    "KendallTau",
]

# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------
STEPS: int = 4
BATCH_SIZE: int = 32            # training batch used for NSGA-II fitness
EVAL_BATCH_SIZE: Optional[int] = 160  # test samples per ensemble evaluation
POPULATION_SIZE: int = 5        # NSGA-II population size
NUM_CANDIDATES: int = 3         # children generated per evolution step
LLM_FAMILY: str = "DeepSeek"
DATE_PREFIX: str = "14Sep2026"
RUNS: List[int] = [1]
DATASET: str = "BRIGHTER"

# The SummEval tasks optimized in every job.
SUMMEVAL_TASK_NAMES: List[str] = [
    "fluency",
    "relevance",
    "coherence",
    "consistency",
]

# The BRIGHTER tasks optimized in every job (same configs as SummEval).
BRIGHTER_TASK_NAMES: List[str] = [
    "anger",
    "fear",
    "joy",
    "sadness",
    "surprise",
]

DATASET_CONFIGS: List[Dict[str, Any]] = [
    {
        "name": "SummEval",
        "dataset_class": "SummEval",
        "all_task_names": SUMMEVAL_TASK_NAMES,
    },
    {
        "name": "BRIGHTER",
        "dataset_class": "BRIGHTER",
        "all_task_names": BRIGHTER_TASK_NAMES,
    },
]


def run_single(
    job_name: str,
    dataset_class_name: str,
    task_names_subset: Optional[List[str]],
) -> str:
    from prompt_moo.algo_builder import AlgorithmBuilder
    from prompt_moo.algorithm import EmoPrompt
    from prompt_moo.config import temp_config

    if dataset_class_name == "SummEval":
        from dataset import SummEval as dataset_cls
    elif dataset_class_name == "BRIGHTER":
        from dataset import BRIGHTER as dataset_cls
    else:
        raise ValueError(f"Unknown dataset class: {dataset_class_name}")

    dataset = dataset_cls(data_dir=DATA_DIR)

    print(f"[{job_name}] Preparing {dataset_class_name} dataset parquet files...")
    dataset.setup(base_dir=DATA_DIR)

    if task_names_subset is not None:
        task_name_set = set(task_names_subset)
        tasks = [t for t in dataset.tasks if t.task_name in task_name_set]
        if len(tasks) != len(task_names_subset):
            found: List[str] = [t.task_name for t in tasks]
            raise ValueError(
                f"Expected tasks {task_names_subset} but found {found} "
                f"in {dataset_class_name}.tasks"
            )
    else:
        tasks = dataset.tasks

    output_dir: str = os.path.join(
        REPO_ROOT, "tests", "e2e_outputs", "unified", job_name, "run",
    )
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    with temp_config(substep_delay=1.0, verbosity=1):
        builder = AlgorithmBuilder(llm_family=LLM_FAMILY, dataset=dataset)
        initial_prompt = builder.get_initial_prompt(tasks=tasks)
        # Seed population comes from the dataset module itself
        # (SummEval: dataset/summeval.py::_SUMMEVAL_SEED_PROMPT,
        #  BRIGHTER: dataset/brighter.py::_BRIGHTER_SEED_PROMPT)
        # via AlgorithmBuilder.initialize_prompt_population.
        seed_population = builder.initialize_prompt_population(
            n=POPULATION_SIZE,
            tasks=tasks,
        )

        llm_dicts: Dict[str, Any] = builder.build_llms(task_temperature=0.0)
        task_llm = llm_dicts["task_model"]
        optimizer_llm = llm_dicts["optimizer_model"]

        try:
            algo = EmoPrompt(
                task_llm=task_llm,
                optimizer_llm=optimizer_llm,
                initial_prompts=seed_population,
                population_size=POPULATION_SIZE,
                num_candidates=NUM_CANDIDATES,
                num_steps=STEPS,
                batch_size=BATCH_SIZE,
                eval_batch_size=EVAL_BATCH_SIZE,
                eval_every=1,
                dataset_name=dataset_class_name,
                task_losses=builder.get_task_losses(tasks=tasks),
                tasks=tasks,
                name=f"emoprompt_nsga2_{job_name}",
                verbosity=1,
            )

            algo.train(
                dataset=dataset,
                initial_prompt=initial_prompt,
                output_dir=output_dir,
            )
            print(f"\n[{job_name}] COMPLETED -> {output_dir}")
        finally:
            for worker in llm_dicts.values():
                worker.stop()

    return output_dir


def extract_metrics(
    run_dir: str,
    task_names: List[str],
    max_step: int,
) -> Dict[int, Dict[str, float]]:
    from prompt_moo.metrics import Metric

    results: Dict[int, Dict[str, float]] = {}

    for step in range(0, max_step + 1):
        eval_path: str = os.path.join(run_dir, f"eval_step_{step}.parquet")
        if not os.path.exists(eval_path):
            continue

        df: pd.DataFrame = pd.read_parquet(eval_path)

        row: Dict[str, float] = {}
        for mname in METRIC_NAMES:
            task_vals: List[float] = []
            for task in task_names:
                gt_col: str = f"gt_{task}"
                pred_col: str = f"pred_{task}"
                if gt_col not in df.columns or pred_col not in df.columns:
                    continue

                gt = pd.to_numeric(df[gt_col], errors="coerce")
                pred = pd.to_numeric(df[pred_col], errors="coerce")
                valid = gt.notna() & pred.notna()

                y_true = gt[valid].tolist()
                y_pred = pred[valid].tolist()

                try:
                    mcls = Metric.get_subclass(mname)
                    val = mcls.compute(y_true=y_true, y_pred=y_pred)
                    task_vals.append(val)
                except Exception:
                    pass

            row[mname] = float(np.mean(task_vals)) if len(task_vals) > 0 else 0.0

        results[step] = row

    return results


def extract_front_sizes(run_dir: str) -> Dict[int, int]:
    """Count pareto-front members per step from the per-member eval files."""
    front_sizes: Dict[int, int] = {}
    pf_dir: str = os.path.join(run_dir, "pareto_front_evals")
    if not os.path.isdir(pf_dir):
        return front_sizes
    for fname in os.listdir(pf_dir):
        # eval_step_<step>_prompt_<idx>.parquet
        parts: List[str] = fname.split("_")
        if len(parts) >= 3 and fname.endswith(".parquet"):
            step: int = int(parts[2])
            front_sizes[step] = front_sizes.get(step, 0) + 1
    return front_sizes


def _as_plain_dict(value: Any) -> Any:
    """Normalize parquet struct/dict cells back to plain Python dicts."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            import json

            return json.loads(value)
        except Exception:
            return value
    try:
        return dict(value)
    except Exception:
        return value


def _member_task_pairs(
    train_records: Any, task: str,
) -> Tuple[List[Any], List[Any]]:
    """Extract (y_true, y_pred) pairs for one task from train_records.

    Each record holds ``ground_truths`` and ``prediction`` dicts plus the
    train-set prediction for that sample. Pairs with missing gt/pred are
    skipped; metric ``compute`` handles the rest (NaN filtering, etc.).
    """
    import math

    if train_records is None:
        return [], []
    try:
        recs = list(train_records)
    except Exception:
        return [], []
    y_true: List[Any] = []
    y_pred: List[Any] = []
    for rec in recs:
        if not isinstance(rec, dict):
            rec = _as_plain_dict(rec)
            if not isinstance(rec, dict):
                continue
        gt = _as_plain_dict(rec.get("ground_truths", None))
        pr = _as_plain_dict(rec.get("prediction", None))
        gt_val: Any = gt.get(task, None) if isinstance(gt, dict) else None
        pr_val: Any = pr.get(task, None) if isinstance(pr, dict) else None
        if gt_val is None or pr_val is None:
            continue
        try:
            if isinstance(gt_val, float) and math.isnan(gt_val):
                continue
            if isinstance(pr_val, float) and math.isnan(pr_val):
                continue
        except Exception:
            pass
        y_true.append(gt_val)
        y_pred.append(pr_val)
    return y_true, y_pred


def _metric_objective_matrix(
    df: pd.DataFrame,
    task_names: List[str],
    metric_name: str,
) -> "np.ndarray":
    """Objective matrix for one metric: rows=members, cols=tasks.

    Each cell is ``Metric.compute`` over that member's ``train_records``
    pairs for that task (post-selection population only — caller filters
    ``survived``). Non-finite values are mapped to 0.0 so HV clipping
    treats them as worst-than-reference.
    """
    from prompt_moo.metrics import Metric

    mcls = Metric.get_subclass(metric_name)
    rows: List[List[float]] = []
    for _, row in df.iterrows():
        recs: Any = row["train_records"] if "train_records" in row else []
        vals: List[float] = []
        complete: bool = True
        for task in task_names:
            yt, yp = _member_task_pairs(recs, task)
            try:
                v: float = float(mcls.compute(y_true=yt, y_pred=yp))
            except Exception:
                complete = False
                break
            if not np.isfinite(v):
                v = 0.0
            vals.append(v)
        if complete and len(vals) == len(task_names):
            rows.append(vals)
    if len(rows) == 0:
        return np.zeros((0, len(task_names)))
    return np.array(rows, dtype=float)


def extract_hvi(
    run_dir: str,
    task_names: List[str],
    max_step: int,
) -> Tuple[Dict[str, Dict[int, float]], Dict[str, List[float]]]:
    """Per-metric hypervolume indicator over snapshot steps.

    For every name in ``METRIC_NAMES`` the objective matrix is rebuilt
    from the ``pareto_fronts/pareto_front_<step>.parquet`` snapshots
    (post-selection ``survived`` rows only): each cell is that metric
    computed over the member's ``train_records`` pairs for that task.
    Objectives are columns ordered by ``task_names``, rows are members.

    Reference points (shared across steps, so start-vs-end is comparable):

    * higher=better (Accuracy, OffByOne/Two/Three, Spearman, KendallTau):
      ``ref = [0.0, 0.0, ...]`` per your spec, with the same pymoo
      max-orientation convention as ``EmoPromptState``
      (``HV(-ref).do(minimum(-X, -ref))``).
    * lower=better (MAE): ``ref = [worst, worst, ...]`` where worst is
      the observed ground-truth range (max-min across snapshots,
      fallback 4.0), minimized directly via ``HV(ref).do(minimum(X, ref))``
      so a lower MAE gives a larger HVI.

    Returns:
        (hvi_by_metric, ref_by_metric): ``hvi_by_metric[mname][step]``
        plus the shared reference vector per metric (empty dicts when no
        snapshots found).
    """
    try:
        from pymoo.indicators.hv import HV
    except Exception as e:
        print(f"  [HVI] skipped (pymoo HV unavailable: {e})")
        return {}, {}

    try:
        from prompt_moo.metrics import Metric
    except Exception as e:
        print(f"  [HVI] skipped (metrics unavailable: {e})")
        return {}, {}

    snapshots: Dict[int, pd.DataFrame] = {}
    for step in range(0, max_step + 1):
        path: str = os.path.join(
            run_dir, "pareto_fronts", f"pareto_front_{step}.parquet"
        )
        if not os.path.exists(path):
            continue
        try:
            df: pd.DataFrame = pd.read_parquet(path)
        except Exception:
            continue
        if len(df) == 0:
            continue
        if "survived" in df.columns:
            try:
                pop_df: pd.DataFrame = df[df["survived"] == True]  # noqa: E712
                if len(pop_df) > 0:
                    df = pop_df
            except Exception:
                pass
        snapshots[step] = df
    if len(snapshots) == 0:
        return {}, {}

    # Worst-case ref for minimize metrics: observed GT range across all
    # snapshots (BRIGHTER 0-3 -> 3.0, SummEval 1-5 -> 4.0).
    gt_vals: List[float] = []
    for df in snapshots.values():
        for _, row in df.iterrows():
            try:
                recs = list(row["train_records"])
            except Exception:
                continue
            for rec in recs:
                if not isinstance(rec, dict):
                    rec = _as_plain_dict(rec)
                    if not isinstance(rec, dict):
                        continue
                gt = _as_plain_dict(rec.get("ground_truths", None))
                if not isinstance(gt, dict):
                    continue
                for task in task_names:
                    v = gt.get(task, None)
                    if v is None:
                        continue
                    try:
                        fv: float = float(v)
                    except Exception:
                        continue
                    if np.isfinite(fv):
                        gt_vals.append(fv)
    if len(gt_vals) >= 2:
        gt_range: float = float(max(gt_vals) - min(gt_vals))
        if not np.isfinite(gt_range) or gt_range <= 0:
            gt_range = 4.0
    else:
        gt_range = 4.0

    hvi_by_metric: Dict[str, Dict[int, float]] = {}
    ref_by_metric: Dict[str, List[float]] = {}
    for mname in METRIC_NAMES:
        try:
            mcls = Metric.get_subclass(mname)
        except Exception:
            continue
        direction: str = getattr(mcls, "optimization_direction", "maximize")
        matrices: Dict[int, "np.ndarray"] = {
            s: _metric_objective_matrix(df, task_names, mname)
            for s, df in snapshots.items()
        }
        non_empty: Dict[int, "np.ndarray"] = {
            s: X for s, X in matrices.items() if X.shape[0] > 0
        }
        if len(non_empty) == 0:
            continue
        n_tasks: int = len(task_names)
        if direction == "minimize":
            ref: "np.ndarray" = np.full(n_tasks, gt_range, dtype=float)
            hvi: Dict[int, float] = {}
            for s, X in non_empty.items():
                clipped: "np.ndarray" = np.minimum(X, ref)
                hvi[s] = float(HV(ref_point=ref).do(clipped))
        else:
            ref = np.zeros(n_tasks, dtype=float)
            hvi = {}
            for s, X in non_empty.items():
                clipped = np.minimum(-X, -ref)
                hvi[s] = float(HV(ref_point=-ref).do(clipped))
        hvi_by_metric[mname] = hvi
        ref_by_metric[mname] = [float(v) for v in ref.tolist()]
    return hvi_by_metric, ref_by_metric


JobSpec = Tuple[str, str, Optional[List[str]], List[str]]


def build_jobs(ds_config: Dict[str, Any]) -> List[JobSpec]:
    ds_name: str = ds_config["name"]
    ds_class: str = ds_config["dataset_class"]
    all_tasks: List[str] = ds_config["all_task_names"]

    jobs: List[JobSpec] = []

    for run_n in RUNS:
        job_name: str = (
            f"EmoPrompt-{ds_name}-{DATE_PREFIX}-pop{POPULATION_SIZE}"
            f"-cand{NUM_CANDIDATES}-run_{run_n}"
        )
        jobs.append((job_name, ds_class, None, all_tasks))

    return jobs


def run_dataset(ds_config: Dict[str, Any]) -> None:
    ds_name: str = ds_config["name"]

    jobs: List[JobSpec] = build_jobs(ds_config)

    print(f"\n{'=' * 90}")
    print(
        f"Dataset: {ds_name} — Launching {len(jobs)} EmoPrompt (NSGA-II) jobs "
        f"(runs {RUNS}, pop={POPULATION_SIZE}, candidates={NUM_CANDIDATES}, "
        f"batch={BATCH_SIZE}, eval_batch={EVAL_BATCH_SIZE})"
    )
    print(f"{'=' * 90}")

    for job_name, _, subset, _ in jobs:
        task_tag: str = f"  tasks={subset}" if subset is not None else ""
        print(f"  {job_name}{task_tag}")

    print()
    start_time: float = time.time()

    output_dirs: Dict[str, Tuple[str, List[str]]] = {}
    max_workers: int = min(len(jobs), 2)

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(run_single, job_name, ds_class, subset): (job_name, eval_tasks)
            for job_name, ds_class, subset, eval_tasks in jobs
        }

        errors: Dict[str, BaseException] = {}
        for future in as_completed(futures):
            job_name, eval_tasks = futures[future]
            try:
                out_dir: str = future.result()
                output_dirs[job_name] = (out_dir, eval_tasks)
                print(f"[{job_name}] Done: {out_dir}")
            except Exception as e:
                errors[job_name] = e
                print(f"[{job_name}] FAILED: {type(e).__name__}: {e}")

    elapsed: float = time.time() - start_time
    print(f"\n{ds_name}: All jobs completed in {elapsed / 60:.1f} minutes")

    print(f"\n{'=' * 150}")
    print(f"DELTA Step 0 -> Step {STEPS}: {ds_name}")
    print(f"{'=' * 150}")

    for job_name, _, _, _ in jobs:
        if job_name in errors:
            import traceback

            print(f"\n{job_name}: FAILED (showing traceback)")
            traceback.print_exception(
                type(errors[job_name]),
                errors[job_name],
                errors[job_name].__traceback__,
            )
            continue

        out_dir, eval_tasks = output_dirs[job_name]
        metrics = extract_metrics(out_dir, eval_tasks, STEPS)
        front_sizes = extract_front_sizes(out_dir)
        hvi_by_metric, ref_by_metric = extract_hvi(out_dir, eval_tasks, STEPS)

        if 0 not in metrics:
            print(f"\n{job_name}: No Step 0 data")
            continue

        last_step: int = max(metrics.keys())
        m0 = metrics[0]
        m_last = metrics[last_step]

        print(f"\n{job_name} (Step 0 -> {last_step}):")
        for mn in METRIC_NAMES:
            v0 = m0.get(mn, 0)
            v_last = m_last.get(mn, 0)
            delta = v_last - v0
            pct = (delta / abs(v0) * 100) if v0 != 0 else 0
            direction = "lower=better" if mn == "MAE" else "higher=better"
            print(
                f"  {mn:>20}: {v0:.4f} -> {v_last:.4f}  "
                f"({delta:+.4f}, {pct:+.1f}%)  [{direction}]"
            )

        if front_sizes:
            print(
                f"  {'pareto-front size':>20}: "
                f"{front_sizes.get(0, 0)} -> {front_sizes.get(last_step, 0)} "
                f"members (per-member files in pareto_front_evals/)"
            )

        print(f"  {'HVI (train pop)':>20}: step 0 -> step {last_step} per metric")
        if not hvi_by_metric:
            print(f"  {'HVI':>20}: no pareto_front snapshots found")
        for mn in METRIC_NAMES:
            hvi_steps: Dict[int, float] = hvi_by_metric.get(mn, {})
            if not hvi_steps:
                print(f"  {'HVI-' + mn:>20}: no data")
                continue
            ref = ref_by_metric.get(mn, [])
            ref_str: str = (
                "[" + ", ".join(f"{v:.2f}" for v in ref) + "]" if ref else "n/a"
            )
            if 0 not in hvi_steps:
                trace: str = ", ".join(
                    f"{s}:{hvi_steps[s]:.4f}" for s in sorted(hvi_steps.keys())
                )
                print(f"  {'HVI-' + mn:>20}: (no step 0) {trace}  ref={ref_str}")
                continue
            last_hvi_step: int = max(hvi_steps.keys())
            h0: float = hvi_steps[0]
            h_last: float = hvi_steps[last_hvi_step]
            h_delta: float = h_last - h0
            h_pct: float = (h_delta / abs(h0) * 100) if h0 != 0 else 0.0
            print(
                f"  {'HVI-' + mn:>20}: {h0:.6f} -> {h_last:.6f}  "
                f"({h_delta:+.6f}, {h_pct:+.1f}%)  [HVI higher=better]  "
                f"ref={ref_str}"
            )


def main() -> None:
    total_start: float = time.time()

    selected = DATASET.strip().lower()
    if selected in {"both", "all"}:
        active_configs = DATASET_CONFIGS
    else:
        active_configs = [
            cfg
            for cfg in DATASET_CONFIGS
            if cfg["name"].lower() == selected
            or cfg["dataset_class"].lower() == selected
        ]
        if not active_configs:
            valid = [cfg["name"] for cfg in DATASET_CONFIGS] + ["both"]
            raise ValueError(f"Unknown DATASET={DATASET!r}. Valid options: {valid}")

    print(f"DATASET selector: {DATASET!r} -> {[c['name'] for c in active_configs]}")
    for ds_config in active_configs:
        run_dataset(ds_config)

    total_elapsed: float = time.time() - total_start
    ds_label = "+".join(c["name"] for c in active_configs)
    print(f"\n\nTotal time for {ds_label} EmoPrompt experiments: {total_elapsed / 60:.1f} minutes")


if __name__ == "__main__":
    main()
