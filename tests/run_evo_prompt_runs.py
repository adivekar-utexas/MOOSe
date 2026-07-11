"""Run EvoPrompt experiments on a single "development" set.

EvoPrompt (Guo et al., ICLR 2024) uses a single development set for both
population fitness updates AND final evaluation.  The dev set is sampled
from the test split — there is no separate train/val split.

This script runs EvoPrompt (GA & DE) in parallel on SummEval and (optionally)
BRIGHTER, replicating the paper's dev-set protocol.
"""

import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ================================
from dotenv import load_dotenv

load_dotenv("_env")
assert os.getenv("AG0") not in {"", None}
# ================================

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "expt"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

METRIC_NAMES: List[str] = [
    "Accuracy",
    "MAE",
    "OffByOne",
    "OffByTwo",
    "OffByThree",
    "SpearmanCorrelation",
    "KendallTau",
]

STEPS: int = 8
BATCH_SIZE: int = 8
LLM_FAMILY: str = "DeepSeek"
DATE_PREFIX: str = "11July2026"

# Population size for EvoPrompt (per paper, typically 5-10).
POPULATION_SIZE: int = 5

STRATEGIES: List[str] = ["ga", "de"]

DATASET_CONFIGS: List[Dict[str, Any]] = [
    {
        "name": "SummEval",
        "dataset_class": "SummEval",
        "all_task_names": ["fluency", "relevance", "coherence", "consistency"],
    },
    # {
    #     "name": "BRIGHTER",
    #     "dataset_class": "BRIGHTER",
    #     "all_task_names": ["anger", "fear", "joy", "sadness", "surprise"],
    # },
]


def run_single(
    job_name: str,
    dataset_class_name: str,
    strategy: str,
) -> str:
    """Run a single EvoPrompt job (one strategy, one dataset, one seed)."""
    import litellm
    from runner import LLM_CONFIGS

    llm_cfg = LLM_CONFIGS[LLM_FAMILY]
    for k in ["task_model", "loss_model", "gradient_model", "optimizer_model"]:
        m = llm_cfg[k]
        litellm.register_model({
            m["name"]: {
                "input_cost_per_token": m["input_cost_per_token"],
                "output_cost_per_token": m["output_cost_per_token"],
            }
        })

    from dotenv import load_dotenv
    load_dotenv()

    from runner import (
        create_gradient_llm,
        create_loss_llm,
        create_optimizer_llm,
        create_task_llm,
        get_initial_prompt,
        get_task_losses,
        initialize_prompt_population,
    )
    from prompt_moo.algorithm import EvoPrompt
    from prompt_moo.config import temp_config

    import dataset as ds_module

    dataset_cls = getattr(ds_module, dataset_class_name)
    dataset = dataset_cls(data_dir="expt")

    tasks = dataset.tasks

    output_dir: str = f"tests/e2e_outputs/evo_prompt/{job_name}/run"
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    with temp_config(substep_delay=1.0, verbosity=1):
        initial_prompt = get_initial_prompt(dataset=dataset, tasks=tasks)
        evoprompt_initial_prompts = initialize_prompt_population(
            n=POPULATION_SIZE,
            dataset_name=dataset_class_name,
            dataset=dataset,
        )

        task_llm = create_task_llm(llm=LLM_FAMILY)
        optimizer_llm = create_optimizer_llm(llm=LLM_FAMILY)
        gradient_llm = create_gradient_llm(llm=LLM_FAMILY)
        loss_llm = create_loss_llm(llm=LLM_FAMILY)

        try:
            algo = EvoPrompt(
                task_llm=task_llm,
                optimizer_llm=optimizer_llm,
                strategy=strategy,
                initial_prompts=evoprompt_initial_prompts,
                dataset_name=dataset_class_name,
                task_losses=get_task_losses(dataset=dataset, tasks=tasks),
                tasks=tasks,
                steps=STEPS,
                batch_size=BATCH_SIZE,
                eval_every=1,
                eval_initial_prompt=True,
                eval_first_step=True,
                eval_last_step=True,
                name=job_name,
                verbosity=2,
            )

            algo.train(
                dataset=dataset,
                initial_prompt=initial_prompt,
                output_dir=output_dir,
            )
            print(f"\n[{job_name}] COMPLETED -> {output_dir}")
        finally:
            task_llm.stop()
            optimizer_llm.stop()
            gradient_llm.stop()
            loss_llm.stop()

    return output_dir


def extract_metrics(
    run_dir: str,
    task_names: List[str],
    max_step: int,
) -> Dict[int, Dict[str, float]]:
    """Extract evaluation metrics from per-step eval parquet files."""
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


def run_dataset(ds_config: Dict[str, Any]) -> None:
    ds_name: str = ds_config["name"]
    ds_class: str = ds_config["dataset_class"]

    jobs: List[Tuple[str, str]] = []
    for strategy in STRATEGIES:
        job_name: str = (
            f"EvoPrompt-{ds_name}-{DATE_PREFIX}-{strategy}"
        )
        jobs.append((job_name, strategy))

    print(f"\n{'=' * 90}")
    print(
        f"Dataset: {ds_name} — Launching {len(jobs)} EvoPrompt jobs "
        f"(strategies: {STRATEGIES})"
    )
    print(f"{'=' * 90}")

    for job_name, strategy in jobs:
        print(f"  {job_name}")

    print()
    start_time: float = time.time()

    output_dirs: Dict[str, Tuple[str, List[str]]] = {}
    max_workers: int = min(len(jobs), 1)

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                run_single, job_name, ds_class, strategy
            ): (job_name, ds_config["all_task_names"])
            for job_name, strategy in jobs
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

    # Print summary table
    print(f"\n{'=' * 150}")
    print(f"DELTA Step 0 -> Step {STEPS}: {ds_name}")
    print(f"{'=' * 150}")

    for job_name, _ in jobs:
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


def main() -> None:
    total_start: float = time.time()

    for ds_config in DATASET_CONFIGS:
        run_dataset(ds_config)

    total_elapsed: float = time.time() - total_start
    print(
        f"\n\nTotal time for all datasets: {total_elapsed / 60:.1f} minutes"
    )


if __name__ == "__main__":
    main()
