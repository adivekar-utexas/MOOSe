"""Run WildGuard EvoPrompt experiments for runs 1 and 2.

This script is tailored to the WildGuard safety-classification dataset defined in
expt/dataset.py. It prepares the dataset parquet files on demand, then launches
EvoPrompt jobs using the dataset's configured tasks.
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
EXPT_DIR = os.path.abspath(os.path.join(REPO_ROOT, "expt"))
load_dotenv(os.path.join(REPO_ROOT, "_env"))
load_dotenv(os.path.join(REPO_ROOT, ".env"))

assert os.getenv("AG0") not in {"", None}

sys.path.insert(0, EXPT_DIR)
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

STEPS: int = 1
BATCH_SIZE: int = 32
LLM_FAMILY: str = "DeepSeek"
DATE_PREFIX: str = "24Aug2026"
RUNS: List[int] = [1]
EVO_PROMPT_STRATEGY: str = "de"

CCC_CONFIG: Dict[str, str] = {
    "loss_task_strategy": "combine_all_tasks",
    "gradient_task_strategy": "combine_all_tasks",
    "optimizer_task_strategy": "combine_all_tasks",
}

MODE_CONFIGS: Dict[str, Dict[str, str]] = {
    "SSS": {
        "loss_task_strategy": "separate_tasks",
        "gradient_task_strategy": "separate_tasks",
        "optimizer_task_strategy": "separate_tasks",
    },
    "SSC": {
        "loss_task_strategy": "separate_tasks",
        "gradient_task_strategy": "separate_tasks",
        "optimizer_task_strategy": "combine_all_tasks",
    },
    "SCC": {
        "loss_task_strategy": "separate_tasks",
        "gradient_task_strategy": "combine_all_tasks",
        "optimizer_task_strategy": "combine_all_tasks",
    },
    "CCC": CCC_CONFIG,
}

COMMON_PARAMS: Dict[str, Any] = {
    "validation_gate_samples": 100,
    "gradient_llm_temperature": 0.3,
    "optimizer_llm_temperature": 0.7,
    "loss_llm_temperature": 0.3,
}

DATASET_CONFIGS: List[Dict[str, Any]] = [
    {
        "name": "WildGuard",
        "dataset_class": "WildGuard",
        "all_task_names": [
            "prompt_harm_label",
            "response_harm_label",
            "response_refusal_label",
        ],
    },
]


def run_single(
    job_name: str,
    dataset_class_name: str,
    mode_config: Dict[str, str],
    task_names_subset: Optional[List[str]],
) -> str:
    import litellm

    ## from runner import LLM_CONFIGS, create_gradient_llm, create_loss_llm, create_optimizer_llm, create_task_llm
    from prompt_moo.algorithm_runner import (
        create_task_llm,
        create_loss_llm,
        create_gradient_llm,
        create_optimizer_llm
    )
    # from prompt_moo.config import LLM_CONFIGS, promptmoo_config
    

    # llm_cfg = LLM_CONFIGS[LLM_FAMILY]
    # for k in ["task_model", "loss_model", "gradient_model", "optimizer_model"]:
    #     m = llm_cfg[k]
    #     litellm.register_model(
    #         {
    #             m["name"]: {
    #                 "input_cost_per_token": m["input_cost_per_token"],
    #                 "output_cost_per_token": m["output_cost_per_token"],
    #             }
    #         }
    #     )

    from dotenv import load_dotenv

    load_dotenv()
    api_key: str = os.environ["AG0"]

    from prompt_moo.algorithm import EvoPrompt
    from prompt_moo.config import temp_config

    import dataset as ds_module

    dataset_cls = getattr(ds_module, dataset_class_name)
    dataset = dataset_cls(data_dir=EXPT_DIR)

    train_path = dataset.train_path(EXPT_DIR)
    test_path = dataset.test_path(EXPT_DIR)
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print(f"[{job_name}] Preparing dataset parquet files for {dataset_class_name}...")
        dataset.setup(base_dir=EXPT_DIR, require_login=False)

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

    output_dir: str = os.path.join(REPO_ROOT, "tests", "e2e_outputs", "unified", job_name, "run")
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    with temp_config(substep_delay=1.0, verbosity=1):
        from runner import get_initial_prompt, get_task_losses, initialize_prompt_population

        initial_prompt = get_initial_prompt(dataset=dataset, tasks=tasks)
        evoprompt_initial_prompts = initialize_prompt_population(
            n=5,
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
                strategy=EVO_PROMPT_STRATEGY,
                initial_prompts=evoprompt_initial_prompts,
                dataset_name=dataset_class_name,
                task_losses=get_task_losses(dataset=dataset, tasks=tasks),
                tasks=tasks,
                steps=STEPS,
                batch_size=BATCH_SIZE,
                eval_every=1,
                name=f"evoprompt_e2e_{job_name}",
                verbosity=1,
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


JobSpec = Tuple[str, Dict[str, str], Optional[List[str]], List[str]]


def build_jobs(ds_config: Dict[str, Any]) -> List[JobSpec]:
    ds_name: str = ds_config["name"]
    all_tasks: List[str] = ds_config["all_task_names"]

    jobs: List[JobSpec] = []

    for run_n in RUNS:
        for mode_name in ["SSC"]:
            job_name: str = (
                f"EvoPrompt-{ds_name}-{DATE_PREFIX}-{mode_name}-val={EVO_PROMPT_STRATEGY}-run_{run_n}"
            )
            jobs.append((job_name, MODE_CONFIGS[mode_name], None, all_tasks))

    return jobs


def run_dataset(ds_config: Dict[str, Any]) -> None:
    ds_name: str = ds_config["name"]
    ds_class: str = ds_config["dataset_class"]

    jobs: List[JobSpec] = build_jobs(ds_config)

    print(f"\n{'=' * 90}")
    print(f"Dataset: {ds_name} — Launching {len(jobs)} EvoPrompt jobs (runs {RUNS})")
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
            executor.submit(run_single, job_name, ds_class, mode_cfg, subset): (
                job_name,
                eval_tasks,
            )
            for job_name, mode_cfg, subset, eval_tasks in jobs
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
            traceback.print_exception(type(errors[job_name]), errors[job_name], errors[job_name].__traceback__)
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
    print(f"\n\nTotal time for WildGuard experiments: {total_elapsed / 60:.1f} minutes")


if __name__ == "__main__":
    main()
