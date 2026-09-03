"""Run COPLE experiments for runs 1 and 2 on the SummEval dataset.

This script is tailored to the SummEval multi-task evaluation dataset defined in
src/prompt_moo/datasets/summeval.py. It reuses the existing train/test parquet
splits, then launches one COPLE job per run with the initial per-task
instruction ``Rate <task_name> from one to five.``

COPLE does not use gradient/optimizer/loss LLMs. It:
  1. ranks instruction token positions by deletion influence on a fixed proxy
     batch sampled from the training split;
  2. proposes lexical substitutions with a masked language model
     (``mlm_model_name``, default roberta-base);
  3. samples ``num_candidates`` joint combinations from the per-task candidate
     lists and evaluates them on the proxy batch;
  4. accepts the lowest-loss prompt only when it strictly beats the current one.

The normal test-set evaluation loop still runs (step 0 baseline plus one
evaluation per step), so results have the same ``eval_step_N.parquet`` shape as
the other algorithms.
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
DATA_DIR = os.path.abspath(os.path.join(REPO_ROOT, "src", "prompt_moo", "datasets"))
load_dotenv(os.path.join(REPO_ROOT, "_env"))
load_dotenv(os.path.join(REPO_ROOT, ".env"))

assert os.getenv("AG0") not in {"", None}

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
STEPS: int = 5
BATCH_SIZE: int = 32
# Fixed proxy batch used for influence ranking and candidate scoring.  Copied
# once from the train split; all COPLE evaluations reuse the same samples.
PROXY_BATCH_SIZE: int = 32
LLM_FAMILY: str = "DeepSeek"
DATE_PREFIX: str = "03Sep2026"
RUNS: List[int] = [1, 2]

# COPLE search hyperparameters.
MLM_MODEL_NAME: str = "roberta-base"
NUM_CANDIDATES: int = 5
NUM_MODEL_CANDIDATES: int = 3
MAX_ACCEPTABLE_DISTANCE: float = float("inf")
INCLUDE_ORIGINAL: bool = True
INCLUDE_DELETION: bool = False

# The SummEval tasks optimized in every job.
SUMMEVAL_TASK_NAMES: List[str] = [
    "fluency",
    "relevance",
    "coherence",
    "consistency",
]

# Initial per-task instructions. The requested setup: "Rate <task_name> from
# one to five." for every task.
INITIAL_PROMPT_SCENARIOS: Dict[str, Dict[str, str]] = {
    "rate1to5": {
        task_name: f"Score the {task_name} from one to five." for task_name in SUMMEVAL_TASK_NAMES
    },
}


def _prompt_with_instruction_overrides(
    prompt: "PromptTemplate",
    overrides: Dict[str, str],
) -> "PromptTemplate":
    """Copy ``prompt`` while replacing the given per-task instructions.

    Mirrors the prompt rebuild COPLE itself uses for candidate prompts so the
    initial prompt is structurally identical to the prompts produced during
    optimization.
    """
    from prompt_moo.data_structures import Task
    from prompt_moo.prompt_template import PromptTemplate

    instructions = dict(prompt.instruction)
    instructions.update(overrides)

    updated_tasks = [
        Task(
            task_name=task.task_name,
            task_description=task.task_description,
            task_instruction=instructions[task.task_name],
            gt_col=task.gt_col,
        )
        for task in prompt.tasks
    ]

    return PromptTemplate(
        skeleton=prompt.skeleton,
        tasks=updated_tasks,
        instruction=instructions,
        input_col_labels=prompt.input_col_labels,
        task_output_formats=prompt.task_output_formats,
        task_output_mappings=prompt.task_output_mappings,
    )


def run_single(
    job_name: str,
    task_names_subset: Optional[List[str]],
    instruction_overrides: Dict[str, str],
    random_seed: int,
) -> str:
    from prompt_moo.algo_builder import AlgorithmBuilder
    from prompt_moo.algorithm import COPLE
    from prompt_moo.config import temp_config
    from prompt_moo.datasets import SummEval

    dataset = SummEval(data_dir=DATA_DIR)

    print(f"[{job_name}] Preparing SummEval dataset parquet files...")
    dataset.setup(base_dir=DATA_DIR)

    if task_names_subset is not None:
        task_name_set = set(task_names_subset)
        tasks = [t for t in dataset.tasks if t.task_name in task_name_set]
        if len(tasks) != len(task_names_subset):
            found: List[str] = [t.task_name for t in tasks]
            raise ValueError(
                f"Expected tasks {task_names_subset} but found {found} "
                f"in SummEval.tasks"
            )
    else:
        tasks = dataset.tasks

    output_dir: str = os.path.join(REPO_ROOT, "tests", "e2e_outputs", "unified", job_name, "run")
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    with temp_config(substep_delay=1.0, verbosity=1):
        builder = AlgorithmBuilder(llm_family=LLM_FAMILY, dataset=dataset)
        initial_prompt = builder.get_initial_prompt(tasks=tasks)
        initial_prompt = _prompt_with_instruction_overrides(
            initial_prompt,
            instruction_overrides,
        )

        llm_dicts: Dict[str, Any] = builder.build_llms(task_temperature=0.0)
        task_llm = llm_dicts["task_model"]
        optimizer_llm = llm_dicts["optimizer_model"]
        gradient_llm = llm_dicts["gradient_model"]
        loss_llm = llm_dicts["loss_model"]

        try:
            algo = COPLE(
                task_llm=task_llm,
                tasks=tasks,
                num_steps=STEPS,
                batch_size=BATCH_SIZE,
                eval_every=1,
                name=f"cople_e2e_{job_name}",
                task_losses=builder.get_task_losses(tasks=tasks),
                num_candidates=NUM_CANDIDATES,
                num_model_candidates=NUM_MODEL_CANDIDATES,
                max_acceptable_distance=MAX_ACCEPTABLE_DISTANCE,
                mlm_model_name=MLM_MODEL_NAME,
                proxy_batch_size=PROXY_BATCH_SIZE,
                include_original=INCLUDE_ORIGINAL,
                include_deletion=INCLUDE_DELETION,
                random_seed=random_seed,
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


JobSpec = Tuple[str, Optional[List[str]], Dict[str, str], List[str], int]


def build_jobs() -> List[JobSpec]:
    jobs: List[JobSpec] = []

    for run_n in RUNS:
        for scenario_name, instruction_overrides in INITIAL_PROMPT_SCENARIOS.items():
            job_name: str = (
                f"COPLE-SummEval-{DATE_PREFIX}-{scenario_name}-run_{run_n}"
            )
            jobs.append(
                (
                    job_name,
                    None,
                    instruction_overrides,
                    SUMMEVAL_TASK_NAMES,
                    run_n,
                )
            )

    return jobs


def run_all() -> None:
    jobs: List[JobSpec] = build_jobs()

    print(f"\n{'=' * 90}")
    print(f"Dataset: SummEval — Launching {len(jobs)} COPLE jobs (runs {RUNS})")
    print(f"{'=' * 90}")

    for job_name, subset, overrides, _, seed in jobs:
        task_tag: str = f"  tasks={subset}" if subset is not None else ""
        instr_preview: str = " | ".join(
            f"{name}: {text}" for name, text in overrides.items()
        )
        print(f"  {job_name}{task_tag}  seed={seed}")
        print(f"      {instr_preview}")

    print()
    start_time: float = time.time()

    output_dirs: Dict[str, Tuple[str, List[str]]] = {}
    max_workers: int = min(len(jobs), 2)

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                run_single,
                job_name,
                subset,
                overrides,
                seed,
            ): (job_name, eval_tasks)
            for job_name, subset, overrides, eval_tasks, seed in jobs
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
    print(f"\nSummEval: All jobs completed in {elapsed / 60:.1f} minutes")

    print(f"\n{'=' * 150}")
    print(f"DELTA Step 0 -> Step {STEPS}: SummEval")
    print(f"{'=' * 150}")

    for job_name, _, _, _, _ in jobs:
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

    run_all()

    total_elapsed: float = time.time() - total_start
    print(f"\n\nTotal time for SummEval COPLE experiments: {total_elapsed / 60:.1f} minutes")


if __name__ == "__main__":
    main()
