"""PromptMOO demo driver — one script, four algorithms, two datasets.

Algorithm usage (constructors shown in ``run_single``; ONLY EmoPrompt is
uncommented by default — uncomment exactly one of OPRO / GPO / TextGrad to
switch):

  * ``OPRO``     (Yang et al., ICLR 2024): top-k (prompt, score) trajectory;
                 scorer + optimizer LLM only (no loss/gradient LLM).
  * ``GPO``      (Tang et al., AAAI 2025): prompt trajectory with analogical
                 momentum (relevance/importance retrieval) and a cosine-decay
                 edit-distance constraint.
  * ``TextGrad`` (Yuksekgonul et al., 2024): natural-language gradients
                 backpropagated through the computation graph; needs all four
                 LLM roles and a ``validation_metric``.
  * ``EmoPrompt`` (NSGA-II)  <-- ACTIVE: population-based evolutionary search
                 with Pareto-front selection (``population_size`` seeds,
                 ``num_candidates`` children per step).

Datasets (``DATASET`` toggle: ``"BRIGHTER"``, ``"WildGuard"``, or ``"both"``):

  * ``BRIGHTER`` — emotion-intensity dataset, 5 tasks
    (anger, fear, joy, sadness, surprise).
  * ``WildGuard`` — safety-classification dataset, 3 tasks
    (prompt_harm_label, response_harm_label, response_refusal_label).

Run-date prefix: ``22Sep2026`` (``DATE_PREFIX``).

Hypervolume Indicator (HVI) at the end of the runs
---------------------------------------------------
After every job of a dataset finishes, the per-step HVI is computed with the
same logic as ``compute_hypervolume_per_step`` in
``tests/plot_textgrad_mode_metrics.py``:

  * Input: one ``eval_step_{step}.parquet`` per step per run.
    ``_load_eval_rows`` mirrors the plot script's ``_load_parquet_rows``:
    for every run/step/task it computes ``Metric.compute(y_true, y_pred)``
    from the ``gt_{task}`` / ``pred_{task}`` columns for all
    ``METRIC_NAMES``.
  * Per-step point: for each step and task, the metric value is averaged
    over runs (``tr[metric].mean()``) to give one vector ``V_step`` in
    ``len(tasks)`` dimensions.  If any task is missing (NaN) the step is
    skipped.
  * Reference point: ``ref = [worst] * n_tasks`` where ``worst`` comes from
    ``THEORETICAL_WORST`` (0.0 for Accuracy/F1/OffBy*, -1.0 for
    Spearman/Kendall) or ``DATASET_MAE_WORST`` (4.0 SummEval, 3.0 BRIGHTER,
    1.0 WildGuard) for MAE.
  * The step vectors are accumulated into an archive, filtered to the
    non-dominated subset (``moocore.filter_dominated``), and the hypervolume
    against the reference is computed (``moocore.hypervolume`` with the
    ``maximise`` flag), so the HVI series is monotonically non-decreasing.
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
# load_dotenv(os.path.join(REPO_ROOT, "_env"))
load_dotenv(os.path.join(REPO_ROOT, ".env"))

assert os.getenv("AG0") not in {"", None}
print(os.getenv("AG0"))
# print(os.getenv("OMNIROUTE_API_BASE"))

sys.path.insert(0, os.path.join(REPO_ROOT, "expt"))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

# ---------------------------------------------------------------------------
# GPT-5.6 family config — a solitary entry kept OUTSIDE LLM_CONFIGS
# (src/prompt_moo/config.py).  LLM_CONFIGS is only a fallback registry of
# known families: this dict is passed DIRECTLY to
# AlgorithmBuilder(llm_family_config=...) in ``run_single``, so arbitrary
# families work without ever editing config.py.
# Structure mirrors the "DeepSeek" entry in config.py; only the model names
# and per-token pricing differ.  Set LLM_FAMILY = "GPT-5.6" below to use it.
# ---------------------------------------------------------------------------
gpt_family_configs = {
    "GPT-5.6": {
        "reasoning": False,
        "provider_order": {},

        # One shared API base for all GPT-5.6 OpenRouter endpoints
        "api_base": "http://localhost:20128/v1",# "https://adivekar-server.tailfcaae5.ts.net/1c32-018b-e83f/v1",
        "load_balancing": "RoundRobin",
        "endpoint_env_vars": ["AG0", "AG1", "AG2", "AG3", "AG4", "AG5"],

        # Per-role model configs (task/optimizer/loss/gradient)
        "task_model": {
            "name": "openai/gpt-5.6-luna-non-reasoning",
            "max_calls_5h": 30000,
            "max_calls_1w": 78000,
            "budget_5h_usd": 7.0,
            "max_concurrent": 10,
            "input_cost_per_token": 0.2 / 1_000_000,
            "output_cost_per_token": 1.2 / 1_000_000,
        },
        "optimizer_model": {
            "name": "openai/gpt-5.6-sol-max",
            "max_calls_5h": 3000,
            "max_calls_1w": 8000,
            "budget_5h_usd": 3.0,
            "max_concurrent": 10,
            "input_cost_per_token": 2 / 1_000_000,
            "output_cost_per_token": 10 / 1_000_000,
        },
        "loss_model": {
            "name": "openai/gpt-5.6-sol-max",
            "max_calls_5h": 3000,
            "max_calls_1w": 8000,
            "budget_5h_usd": 3.0,
            "max_concurrent": 10,
            "input_cost_per_token": 2 / 1_000_000,
            "output_cost_per_token": 10 / 1_000_000,
        },
        "gradient_model": {
            "name": "openai/gpt-5.6-sol-max",
            "max_calls_5h": 3000,
            "max_calls_1w": 8000,
            "budget_5h_usd": 3.0,
            "max_concurrent": 10,
            "input_cost_per_token": 2 / 1_000_000,
            "output_cost_per_token": 10 / 1_000_000,
        },
    },
}

print("Base: ", gpt_family_configs["GPT-5.6"]["api_base"])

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
# Hypervolume Indicator reference points (same as
# tests/plot_textgrad_mode_metrics.py).
# ---------------------------------------------------------------------------
LOWER_IS_BETTER = {"MAE", "LCE"}

# Theoretical worst value per metric (higher=better metrics).
THEORETICAL_WORST: Dict[str, float] = {
    "Accuracy": 0.0,
    "F1": 0.0,
    "SpearmanCorrelation": -1.0,
    "KendallTau": -1.0,
    "OffByOne": 0.0,
    "OffByTwo": 0.0,
    "OffByThree": 0.0,
}
# Theoretical worst MAE per dataset (lower=better metric).
DATASET_MAE_WORST: Dict[str, float] = {
    "SummEval": 4.0,
    "BRIGHTER": 3.0,
    "WildGuard": 1.0,
}

# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------
STEPS: int = 1
BATCH_SIZE: int = 32            # training batch used for fitness scoring
EVAL_BATCH_SIZE: Optional[int] = 160  # test samples per ensemble evaluation
POPULATION_SIZE: int = 5        # EmoPrompt (NSGA-II) population size
NUM_CANDIDATES: int = 3         # children generated per evolution step
LLM_FAMILY: str = "GPT-5.6"  # or "GPT-5.6" (see gpt_family_configs above)
DATE_PREFIX: str = "29Sep2026"
RUNS: List[int] = [0]
DATASET: str = "WildGuard"

# ---------------------------------------------------------------------------
# Algorithm selection — exactly ONE may be uncommented at a time.
# (The corresponding constructor blocks live in ``run_single`` below.)
# ---------------------------------------------------------------------------
# ALGORITHM = "OPRO"        # OPRO (Yang et al., ICLR 2024)
# ALGORITHM = "GPO"         # GPO (Tang et al., AAAI 2025)
ALGORITHM = "TextGrad"    # TextGrad (Yuksekgonul et al., 2024)
# ALGORITHM = "EmoPrompt"   # EmoPrompt (NSGA-II) — uncommented by default

# The BRIGHTER tasks optimized in every job.
BRIGHTER_TASK_NAMES: List[str] = [
    "anger",
    "fear",
    "joy",
    "sadness",
    "surprise",
]

# The WildGuard tasks optimized in every job.
WILDGUARD_TASK_NAMES: List[str] = [
    "prompt_harm_label",
    "response_harm_label",
    "response_refusal_label",
]

DATASET_CONFIGS: List[Dict[str, Any]] = [
    {
        "name": "BRIGHTER",
        "dataset_class": "BRIGHTER",
        "all_task_names": BRIGHTER_TASK_NAMES,
    },
    {
        "name": "WildGuard",
        "dataset_class": "WildGuard",
        "all_task_names": WILDGUARD_TASK_NAMES,
    },
    # {
    #     "name": "SummEval",
    #     "dataset_class": "SummEval",
    #     "all_task_names": ["fluency", "relevance", "coherence", "consistency"],
    # },
]


def run_single(
    job_name: str,
    dataset_class_name: str,
    task_names_subset: Optional[List[str]],
) -> str:
    from prompt_moo.algo_builder import AlgorithmBuilder
    from prompt_moo.algorithm import EmoPrompt, GPO, OPRO, TextGrad
    from prompt_moo.config import temp_config

    if dataset_class_name == "BRIGHTER":
        from dataset import BRIGHTER as dataset_cls
    elif dataset_class_name == "WildGuard":
        from dataset import WildGuard as dataset_cls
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
        REPO_ROOT, "tests", "e2e_outputs", "analysis", ALGORITHM, job_name, "run",
    )
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    with temp_config(substep_delay=1.0, verbosity=1):
        # Arbitrary family configs (like the GPT-5.6 entry in
        # gpt_family_configs above) are passed directly; LLM_CONFIGS in
        # config.py is only the fallback registry of known families.
        builder = AlgorithmBuilder(
            llm_family=LLM_FAMILY,
            llm_family_config=gpt_family_configs.get(LLM_FAMILY),
            dataset=dataset,
        )
        initial_prompt = builder.get_initial_prompt(tasks=tasks)
        # Seed population comes from prompt-side presets
        # (BRIGHTER: prompt_moo/prompt_presets.py::_BRIGHTER_SEED_PROMPT,
        #  WildGuard: prompt_moo/prompt_presets.py::_WILDGUARD_SEED_PROMPT)
        # via AlgorithmBuilder.initialize_prompt_population.
        seed_population = builder.initialize_prompt_population(
            n=POPULATION_SIZE,
            tasks=tasks,
        )

        llm_dicts: Dict[str, Any] = builder.build_llms(task_temperature=0.0)
        task_llm = llm_dicts["task_model"]
        optimizer_llm = llm_dicts["optimizer_model"]
        gradient_llm = llm_dicts["gradient_model"]
        loss_llm = llm_dicts["loss_model"]

        try:
            # ---------------------------------------------------------------
            # Algorithm usage — exactly ONE may be uncommented at a time.
            # (See the ALGORITHM toggle above; only EmoPrompt is active.)
            # ---------------------------------------------------------------

            # # OPRO (Yang et al., ICLR 2024): top-k (prompt, score)
            # # trajectory with an optimizer LLM proposing candidates.
            # # No loss/gradient LLM — scoring is programmatic.
            # algo = OPRO(
            #     task_llm=task_llm,
            #     optimizer_llm=optimizer_llm,
            #     task_losses=builder.get_task_losses(tasks=tasks),
            #     tasks=tasks,
            #     steps=STEPS,
            #     batch_size=BATCH_SIZE,
            #     eval_every=1,
            #     eval_batch_size=160,
            #     name=f"opro_{job_name}",
            #     verbosity=1,
            # )

            # # GPO (Tang et al., AAAI 2025): prompt trajectory with
            # # analogical momentum (relevance/importance retrieval) and a
            # # cosine-decay edit-distance constraint.
            # algo = GPO(
            #     task_llm=task_llm,
            #     optimizer_llm=optimizer_llm,
            #     task_losses=builder.get_task_losses(tasks=tasks),
            #     tasks=tasks,
            #     steps=STEPS,
            #     batch_size=BATCH_SIZE,
            #     eval_every=1,
            #     eval_batch_size=160,
            #     name=f"gpo_{job_name}",
            #     verbosity=1,
            # )

            # # TextGrad (Yuksekgonul et al., 2024): natural-language
            # # gradients backpropagated through the computation graph.
            # # Needs all four LLM roles plus a validation_metric.
            algo = TextGrad(
                task_llm=task_llm,
                gradient_llm=gradient_llm,
                optimizer_llm=optimizer_llm,
                loss_llm=loss_llm,
                tasks=tasks,
                steps=STEPS,
                batch_size=BATCH_SIZE,
                eval_every=1,
                eval_batch_size=160,
                validation_metric="mae",
                name=f"textgrad_{job_name}",
                verbosity=2,
            )

            # EmoPrompt (NSGA-II): population search with Pareto-front
            # selection; the rank-0 front is evaluated as an ensemble at
            # every eval_every step.
            # algo = EmoPrompt(
            #     task_llm=task_llm,
            #     optimizer_llm=optimizer_llm,
            #     initial_prompts=seed_population,
            #     population_size=POPULATION_SIZE,
            #     num_candidates=NUM_CANDIDATES,
            #     num_steps=STEPS,
            #     batch_size=BATCH_SIZE,
            #     eval_batch_size=EVAL_BATCH_SIZE,
            #     eval_every=1,
            #     dataset_name=dataset_class_name,
            #     task_losses=builder.get_task_losses(tasks=tasks),
            #     tasks=tasks,
            #     name=f"emoprompt_nsga2_{job_name}",
            #     verbosity=1,
            # )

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


# ---------------------------------------------------------------------------
# Hypervolume Indicator (HVI) — mirrors compute_hypervolume_per_step /
# _load_parquet_rows in tests/plot_textgrad_mode_metrics.py.
# ---------------------------------------------------------------------------

def _load_eval_rows(
    *,
    run_dir: str,
    run_id: int,
    tasks: List[str],
    max_step: int,
) -> List[Dict[str, Any]]:
    """One row per (step, task) of a single run.

    For every ``eval_step_{step}.parquet`` the per-task pairs are built from
    the ``gt_{task}`` / ``pred_{task}`` columns and every name in
    ``METRIC_NAMES`` is computed via ``Metric.compute`` — the same logic as
    ``_load_parquet_rows`` in ``tests/plot_textgrad_mode_metrics.py``.
    """
    from prompt_moo.metrics import Metric

    rows: List[Dict[str, Any]] = []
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
            row: Dict[str, Any] = {
                "run": run_id,
                "step": step,
                "task": task,
            }
            for mname in METRIC_NAMES:
                try:
                    mcls = Metric.get_subclass(mname)
                    val = mcls.compute(y_true=y_true, y_pred=y_pred)
                    row[mname] = val
                except Exception:
                    row[mname] = None
            rows.append(row)
    return rows


def hvi_reference_point(
    *,
    metric_name: str,
    dataset_name: str,
    n_tasks: int,
) -> np.ndarray:
    """Theoretical worst-case reference vector ``ref = [worst] * n_tasks``."""
    if metric_name == "MAE":
        worst: float = DATASET_MAE_WORST.get(dataset_name, 1.0)
    elif metric_name in THEORETICAL_WORST:
        worst = THEORETICAL_WORST[metric_name]
    else:
        worst = 0.0
    return np.full(n_tasks, worst, dtype=float)


def compute_hypervolume_per_step(
    *,
    cfg_df: pd.DataFrame,
    metric_name: str,
    tasks: List[str],
    is_lower_better: bool,
    dataset_name: str,
) -> pd.DataFrame:
    """Accumulated Pareto-set hypervolume indicator at each step.

    Same logic as ``compute_hypervolume_per_step`` in
    ``tests/plot_textgrad_mode_metrics.py``:

    * Per-step point: for each step and task, mean over runs
      (``tr[metric].mean()``) -> one vector ``V_step`` in ``len(tasks)``
      dimensions.  If any task is missing (NaN) the step is skipped.
    * Reference: ``ref = [worst] * n_tasks`` from ``THEORETICAL_WORST`` /
      ``DATASET_MAE_WORST``.
    * Step vectors are accumulated into an archive, filtered to the
      non-dominated subset and measured against the reference with
      ``moocore.filter_dominated`` + ``moocore.hypervolume`` and the
      ``maximise`` flag (no manual negation needed).  The resulting HV
      series is monotonically non-decreasing.
    """
    steps_sorted: List[int] = sorted(cfg_df["step"].unique())
    if len(steps_sorted) == 0:
        return pd.DataFrame(columns=["step", "HV"])

    try:
        import moocore
    except Exception as e:  # pragma: no cover - env-dependent
        print(f"  [HVI] skipped (moocore unavailable: {e}). "
              f"Install with: pip install moocore")
        return pd.DataFrame(columns=["step", "HV"])

    num_tasks: int = len(tasks)
    ref_point: np.ndarray = hvi_reference_point(
        metric_name=metric_name,
        dataset_name=dataset_name,
        n_tasks=num_tasks,
    )
    maximise: bool = not is_lower_better

    step_vectors: Dict[int, np.ndarray] = {}
    for step in steps_sorted:
        step_df: pd.DataFrame = cfg_df[cfg_df["step"] == step]
        vals: List[float] = []
        for task in tasks:
            tr: pd.DataFrame = step_df[step_df["task"] == task]
            if len(tr) > 0 and tr[metric_name].notna().any():
                vals.append(float(tr[metric_name].mean()))  # mean over runs
            else:
                vals.append(np.nan)
        if not any(np.isnan(v) for v in vals):
            step_vectors[step] = np.array(vals)

    if len(step_vectors) < 2:
        return pd.DataFrame(columns=["step", "HV"])

    archive: List[np.ndarray] = []
    hv_rows: List[Dict] = []
    for step in steps_sorted:
        if step not in step_vectors:
            continue
        archive.append(step_vectors[step])
        points: np.ndarray = np.array(archive)
        nd: np.ndarray = moocore.filter_dominated(points, maximise=maximise)
        hv_val: float = float(
            moocore.hypervolume(nd, ref=ref_point, maximise=maximise)
        )
        hv_rows.append({"step": step, "HV": hv_val})

    return pd.DataFrame(hv_rows)


def compute_dataset_hvi(
    *,
    run_dirs: List[str],
    dataset_name: str,
    task_names: List[str],
    max_step: int,
) -> Dict[str, pd.DataFrame]:
    """Aggregate per-step rows over runs and compute HVI per metric.

    Rows from every run are pooled; the per-step per-task mean in
    ``compute_hypervolume_per_step`` therefore averages over runs.

    Returns ``{metric_name: DataFrame(step, HV)}``.
    """
    rows: List[Dict[str, Any]] = []
    for run_id, run_dir in enumerate(sorted(run_dirs), start=1):
        rows.extend(
            _load_eval_rows(
                run_dir=run_dir,
                run_id=run_id,
                tasks=task_names,
                max_step=max_step,
            )
        )
    if len(rows) == 0:
        return {}

    cfg_df: pd.DataFrame = pd.DataFrame(rows)

    hvi_by_metric: Dict[str, pd.DataFrame] = {}
    for mname in METRIC_NAMES:
        hv_df: pd.DataFrame = compute_hypervolume_per_step(
            cfg_df=cfg_df,
            metric_name=mname,
            tasks=task_names,
            is_lower_better=mname in LOWER_IS_BETTER,
            dataset_name=dataset_name,
        )
        if len(hv_df) > 0:
            hvi_by_metric[mname] = hv_df
    return hvi_by_metric


def print_hvi_summary(
    dataset_name: str,
    task_names: List[str],
    run_dirs: List[str],
    hvi_by_metric: Dict[str, pd.DataFrame],
) -> None:
    print(f"\n{'=' * 120}")
    print(
        f"HYPERVOLUME INDICATOR (HVI): {dataset_name} — mean over "
        f"{len(run_dirs)} run(s); tasks={task_names}"
    )
    print(f"{'=' * 120}")

    n_tasks: int = len(task_names)
    ref_strs: List[str] = []
    for mname in METRIC_NAMES:
        ref = hvi_reference_point(
            metric_name=mname,
            dataset_name=dataset_name,
            n_tasks=n_tasks,
        )
        ref_strs.append(f"{mname}=[{', '.join(f'{v:.2f}' for v in ref)}]")
    print(f"  ref points ({n_tasks} tasks each): " + "; ".join(ref_strs))
    print(
        "  (HVI higher=better; archive accumulation makes it monotonically "
        "non-decreasing)"
    )
    print()

    for mname in METRIC_NAMES:
        hv_df: pd.DataFrame = hvi_by_metric.get(mname)
        if hv_df is None or len(hv_df) == 0:
            print(f"  HVI-{mname:>20}: no data (fewer than 2 valid steps)")
            continue
        series: str = ", ".join(
            f"s{int(s)}:{v:.6f}" for s, v in zip(hv_df["step"], hv_df["HV"])
        )
        h0: float = float(hv_df["HV"].iloc[0])
        h_last: float = float(hv_df["HV"].iloc[-1])
        print(
            f"  HVI-{mname:>20}: {h0:.6f} -> {h_last:.6f}  "
            f"(delta {h_last - h0:+.6f})  [{series}]"
        )


JobSpec = Tuple[str, str, Optional[List[str]], List[str]]


def build_jobs(ds_config: Dict[str, Any]) -> List[JobSpec]:
    ds_name: str = ds_config["name"]
    ds_class: str = ds_config["dataset_class"]
    all_tasks: List[str] = ds_config["all_task_names"]

    jobs: List[JobSpec] = []

    for run_n in RUNS:
        job_name: str = (
            f"{ALGORITHM}-{ds_name}-{DATE_PREFIX}-pop{POPULATION_SIZE}"
            f"-cand{NUM_CANDIDATES}-run_{run_n}-LLM-{LLM_FAMILY}"
        )
        jobs.append((job_name, ds_class, None, all_tasks))

    return jobs


def run_dataset(ds_config: Dict[str, Any]) -> None:
    ds_name: str = ds_config["name"]
    all_tasks: List[str] = ds_config["all_task_names"]

    jobs: List[JobSpec] = build_jobs(ds_config)

    print(f"\n{'=' * 90}")
    print(
        f"Dataset: {ds_name} — Launching {len(jobs)} {ALGORITHM} jobs "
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
    max_workers: int = min(len(jobs), 3)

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

    # ------------------------------------------------------------------
    # HVI at the end of the runs (mean over runs per step).
    # ------------------------------------------------------------------
    run_dirs: List[str] = [
        out_dir
        for job_name, (out_dir, _) in output_dirs.items()
        if job_name not in errors
    ]
    hvi_by_metric: Dict[str, pd.DataFrame] = compute_dataset_hvi(
        run_dirs=run_dirs,
        dataset_name=ds_name,
        task_names=all_tasks,
        max_step=STEPS,
    )
    print_hvi_summary(ds_name, all_tasks, run_dirs, hvi_by_metric)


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
    print(f"ALGORITHM: {ALGORITHM}  (OPRO / GPO / TextGrad usage is commented out)")
    for ds_config in active_configs:
        run_dataset(ds_config)

    total_elapsed: float = time.time() - total_start
    ds_label = "+".join(c["name"] for c in active_configs)
    print(f"\n\nTotal time for {ds_label} {ALGORITHM} experiments: {total_elapsed / 60:.1f} minutes")


if __name__ == "__main__":
    main()
