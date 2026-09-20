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


def _normalized_objective_value(metric_name: str, value: float) -> float:
    """Map a raw metric value into maximized objective space (higher=better)."""
    try:
        from prompt_moo.metrics import Metric

        mcls = Metric.get_subclass(metric_name)
        if getattr(mcls, "optimization_direction", "maximize") == "minimize":
            return -float(value)
        return float(value)
    except Exception:
        return float(value)


def _snapshot_objective_matrix(
    run_dir: str,
    step: int,
    task_names: List[str],
) -> "np.ndarray":
    """Load the post-selection population's objective matrix for one step.

    Reads ``pareto_fronts/pareto_front_<step>.parquet`` and keeps only the
    ``survived`` rows (the post-selection population). Each member's
    ``performance`` entry (``{task: {metric, value}}``) is mapped to
    maximized objective space via :func:`_normalized_objective_value`,
    column-ordered by ``task_names``. Members missing any task are skipped
    (mirrors ``_objective_matrix`` skipping metric-less members).
    """
    import json

    path: str = os.path.join(run_dir, "pareto_fronts", f"pareto_front_{step}.parquet")
    if not os.path.exists(path):
        return np.zeros((0, len(task_names)))
    df: pd.DataFrame = pd.read_parquet(path)
    if len(df) == 0:
        return np.zeros((0, len(task_names)))
    if "survived" in df.columns:
        try:
            pop_df: pd.DataFrame = df[df["survived"] == True]  # noqa: E712
            if len(pop_df) > 0:
                df = pop_df
        except Exception:
            pass
    rows: List[List[float]] = []
    for _, row in df.iterrows():
        perf: Any = row["performance"] if "performance" in row else None
        if isinstance(perf, str):
            try:
                perf = json.loads(perf)
            except Exception:
                continue
        if not isinstance(perf, dict):
            continue
        vals: List[float] = []
        complete: bool = True
        for task in task_names:
            entry: Any = perf.get(task)
            if entry is None:
                complete = False
                break
            if isinstance(entry, dict):
                mname: str = str(entry.get("metric", "accuracy"))
                raw_val: Any = entry.get("value", None)
            else:
                mname = "accuracy"
                raw_val = entry
            if raw_val is None:
                complete = False
                break
            try:
                vals.append(_normalized_objective_value(mname, float(raw_val)))
            except Exception:
                complete = False
                break
        if complete and len(vals) == len(task_names):
            rows.append(vals)
    if len(rows) == 0:
        return np.zeros((0, len(task_names)))
    return np.array(rows, dtype=float)


def extract_hvi(
    run_dir: str,
    task_names: List[str],
    max_step: int,
) -> Tuple[Dict[int, float], List[float]]:
    """Hypervolume indicator per snapshot step over a shared reference point.

    The HVI is computed from the train-fitness objectives stored in the
    ``pareto_fronts/pareto_front_<step>.parquet`` snapshots (post-selection
    population only), using the same pymoo max-orientation convention as
    ``EmoPromptState`` (``HV(-ref).do(minimum(-X, -ref))``). The reference
    point is the pooled nadir across all available snapshot steps minus a
    small margin, shared by every step so start-vs-end values are directly
    comparable (a per-step nadir would move the reference and make the
    delta meaningless).

    Returns:
        (hvi_by_step, reference_point): HVI per step with a snapshot file
        and non-empty population, plus the shared reference vector in
        maximized objective space (empty list when no snapshots found).
    """
    try:
        from pymoo.indicators.hv import HV
    except Exception as e:
        print(f"  [HVI] skipped (pymoo HV unavailable: {e})")
        return {}, []

    matrices: Dict[int, "np.ndarray"] = {}
    for step in range(0, max_step + 1):
        path: str = os.path.join(
            run_dir, "pareto_fronts", f"pareto_front_{step}.parquet"
        )
        if not os.path.exists(path):
            continue
        matrices[step] = _snapshot_objective_matrix(run_dir, step, task_names)

    non_empty: Dict[int, "np.ndarray"] = {
        s: X for s, X in matrices.items() if X.shape[0] > 0
    }
    if len(non_empty) == 0:
        return {}, []

    pooled: "np.ndarray" = np.vstack(list(non_empty.values()))
    ref: "np.ndarray" = pooled.min(axis=0) - 1e-6

    hvi: Dict[int, float] = {}
    for step, X in non_empty.items():
        clipped: "np.ndarray" = np.minimum(-X, -ref)
        hvi[step] = float(HV(ref_point=-ref).do(clipped))
    return hvi, [float(v) for v in ref.tolist()]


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
        hvi_by_step, hvi_ref = extract_hvi(out_dir, eval_tasks, STEPS)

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

        if hvi_by_step and 0 in hvi_by_step:
            last_hvi_step: int = max(hvi_by_step.keys())
            h0: float = hvi_by_step[0]
            h_last: float = hvi_by_step[last_hvi_step]
            h_delta: float = h_last - h0
            h_pct: float = (h_delta / abs(h0) * 100) if h0 != 0 else 0.0
            print(
                f"  {'HVI':>20}: {h0:.6f} -> {h_last:.6f}  "
                f"({h_delta:+.6f}, {h_pct:+.1f}%)  [higher=better]  "
                f"(steps 0 -> {last_hvi_step}, train-fitness objectives, "
                f"shared ref)"
            )
            if len(hvi_by_step) > 2 or last_hvi_step != last_step:
                trace: str = ", ".join(
                    f"{s}:{hvi_by_step[s]:.4f}"
                    for s in sorted(hvi_by_step.keys())
                )
                print(f"  {'HVI trace':>20}: {trace}")
        elif hvi_by_step:
            trace: str = ", ".join(
                f"{s}:{hvi_by_step[s]:.4f}"
                for s in sorted(hvi_by_step.keys())
            )
            print(f"  {'HVI (no step 0)':>20}: {trace}")
        else:
            print(f"  {'HVI':>20}: no pareto_front snapshots found")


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
