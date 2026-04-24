"""Write the optimized_prompts.json data contract.

For each completed TextGrad run directory this module:
1. Picks the best step via phase1.best_step_selector.
2. Decodes the `prompt_update` column (JSON string, emitted by
   prompt_moo.prompt_algorithm.PromptAlgorithm._record_prompt_update at
   src/prompt_moo/prompt_algorithm.py:782-791) to recover the per-task
   `new_instruction` dict.
3. Rebuilds the frozen skeleton from the dataset's ClassVars via
   `expt.runner.build_prompt_skeleton` so Phase 2 can exactly reproduce the
   prompt bytes that Phase 1 sent to the task LLM.

The JSON schema is documented in the package README.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import pandas as pd

from prompt_moo.data_input import Dataset
from prompt_moo.data_structures import Task

from expt.attention_attribution.phase1.best_step_selector import (
    StepScore,
    select_best_step,
    select_last_step,
    select_step,
)


# Step-selection policy: either a string in {"best", "last"} or an integer.
StepPolicy = object  # documented below via docstring; kept loose for simplicity.


def _resolve_step(
    *, run_dir: str, task_names: List[str], policy: Any
) -> StepScore:
    """Pick the run's step via ``policy``.

    policy values:
      "best"           — highest task-averaged Spearman (default, back-compat).
      "last"           — highest-numbered eval_step_N.parquet.
      an int N         — exactly step N (must exist).
    """
    if policy == "best" or policy is None:
        return select_best_step(run_dir, task_names)
    if policy == "last":
        return select_last_step(run_dir, task_names)
    if isinstance(policy, int):
        return select_step(run_dir, task_names, step=policy)
    raise ValueError(
        f"Unknown step policy {policy!r}. Expected 'best', 'last', or an int."
    )


def _load_step_row(run_dir: str, step: int) -> Optional[pd.Series]:
    path = os.path.join(run_dir, "run_logs", f"step_{step:04d}.parquet")
    if not os.path.exists(path):
        return None
    df = pd.read_parquet(path, engine="pyarrow")
    if len(df) == 0:
        return None
    return df.iloc[0]


def _decode(value: Any) -> Any:
    """Step parquet values are JSON-stringified dicts/lists. Decode safely."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return value
    return value


def _extract_new_instruction(
    *, run_dir: str, step: int, task_names: List[str], dataset: Dataset
) -> Dict[str, str]:
    """Read the winning step's `prompt_update.new_instruction` dict.

    If step 0 (baseline) was the best, the `prompt_update` field does not
    exist yet; fall back to each task's default instruction from the Dataset.
    """
    row = _load_step_row(run_dir, step)
    if row is None or "prompt_update" not in row.index:
        return {t.task_instruction for t in dataset.tasks}  # unreachable: handled below
    decoded = _decode(row["prompt_update"])
    if not isinstance(decoded, dict):
        raise ValueError(
            f"Unexpected prompt_update payload in {run_dir!r} step {step}: "
            f"{type(decoded).__name__}"
        )
    new_instruction = decoded.get("new_instruction")
    if not isinstance(new_instruction, dict):
        raise ValueError(
            f"prompt_update.new_instruction missing or malformed in "
            f"{run_dir!r} step {step}: {new_instruction!r}"
        )
    missing = [t for t in task_names if t not in new_instruction]
    if missing:
        raise ValueError(
            f"prompt_update.new_instruction missing tasks {missing} in "
            f"{run_dir!r} step {step}. Keys present: {list(new_instruction)}"
        )
    return {t: new_instruction[t] for t in task_names}


def _default_instructions(dataset: Dataset) -> Dict[str, str]:
    """Fallback when best step is 0 (initial prompt wins)."""
    return {t.task_name: t.task_instruction for t in dataset.tasks}


def _build_skeleton(*, dataset: Dataset, tasks: List[Task]) -> str:
    """Rebuild the frozen skeleton using the exact helper the runner uses.

    Delegating to `expt.runner.build_prompt_skeleton` is important: it hides
    the `evaluation_directive` / `task_output_specs` handling and keeps this
    module in sync with whatever the runner produced at training time.
    """
    from runner import build_prompt_skeleton  # defer so this module is importable without the runner
    return build_prompt_skeleton(dataset=dataset, tasks=tasks)


def _entry_for_multitask_run(
    *, run_dir: str, dataset: Dataset, step_policy: Any = "best"
) -> Dict[str, Any]:
    task_names = [t.task_name for t in dataset.tasks]
    chosen: StepScore = _resolve_step(
        run_dir=run_dir, task_names=task_names, policy=step_policy,
    )
    if chosen.step == 0:
        instructions = _default_instructions(dataset)
    else:
        instructions = _extract_new_instruction(
            run_dir=run_dir, step=chosen.step,
            task_names=task_names, dataset=dataset,
        )
    return {
        "kind": "multi_task",
        "skeleton": _build_skeleton(dataset=dataset, tasks=list(dataset.tasks)),
        "instructions": instructions,
        "best_step": chosen.step,
        "spearman": chosen.score,
        "step_policy": str(step_policy),
        "source_run_dir": os.path.abspath(run_dir),
    }


def _entry_for_single_task_run(
    *, run_dir: str, dataset: Dataset, task: Task,
    step_policy: Any = "best",
) -> Dict[str, Any]:
    """For one single-task run (fluency alone, etc.)."""
    task_names = [task.task_name]
    chosen: StepScore = _resolve_step(
        run_dir=run_dir, task_names=task_names, policy=step_policy,
    )
    if chosen.step == 0:
        instruction = task.task_instruction
    else:
        instructions = _extract_new_instruction(
            run_dir=run_dir, step=chosen.step,
            task_names=task_names, dataset=dataset,
        )
        instruction = instructions[task.task_name]
    return {
        # Per-task skeleton at training time (single-task prompt). Phase 2 does
        # not use this field directly: it rebuilds a multi-task skeleton from
        # the full SummEval class and overlays the four single-task-optimized
        # instructions. We still record it for audit.
        "skeleton": _build_skeleton(dataset=dataset, tasks=[task]),
        "instruction": instruction,
        "best_step": chosen.step,
        "spearman": chosen.score,
        "step_policy": str(step_policy),
        "source_run_dir": os.path.abspath(run_dir),
    }


def write_optimized_prompts(
    *,
    output_path: str,
    multitask_runs: Dict[str, Dict[str, Any]],
    single_task_runs: Optional[Dict[str, Dict[str, Any]]] = None,
    dataset_for_full_prompt: Dataset,
    llm_family: str,
    local_model_id: str,
    step_policy: Any = "best",
) -> str:
    """Emit optimized_prompts.json.

    Args:
      output_path: file to write.
      multitask_runs: ``{mode_name: {"run_dir": str, "dataset": Dataset}}`` for
        the four multi-task modes (SSS/SSC/SCC/CCC). `dataset` is the Dataset
        instance used for that run — typically the full SummEval.
      single_task_runs: ``{criterion: {"run_dir": str, "dataset": Dataset,
        "task": Task}}``. When None, SINGLE_TASK is omitted from the artifact.
        `dataset` is the per-criterion dynamically-subclassed Dataset.
      dataset_for_full_prompt: Dataset with the full 4 tasks. Used to write
        `tasks_order`, `task_output_formats`, `input_col_labels`, and — at
        Phase 2 time — to rebuild the multi-task skeleton that wraps the four
        single-task-optimized instructions.
      llm_family: key into expt.runner.LLM_CONFIGS that was used at training.
      local_model_id: HuggingFace id of the matching local weights.
    """
    from runner import LLM_CONFIGS  # deferred import so tests can stub

    artifact: Dict[str, Any] = {
        "dataset": dataset_for_full_prompt.dataset_name,
        "llm_family": llm_family,
        "task_model_api_id": LLM_CONFIGS[llm_family]["task_model"],
        "local_model_id": local_model_id,
        "tasks_order": [t.task_name for t in dataset_for_full_prompt.tasks],
        "task_output_formats": dict(dataset_for_full_prompt.task_output_formats),
        "input_col_labels": dict(dataset_for_full_prompt.input_col_labels),
        "modes": {},
    }

    artifact["step_policy"] = str(step_policy)

    # multi-task modes
    for mode_name, spec in multitask_runs.items():
        entry = _entry_for_multitask_run(
            run_dir=spec["run_dir"], dataset=spec["dataset"],
            step_policy=step_policy,
        )
        artifact["modes"][mode_name] = entry

    # SINGLE_TASK: roll up the four per-task runs
    if single_task_runs:
        per_task: Dict[str, Any] = {}
        for criterion, spec in single_task_runs.items():
            per_task[criterion] = _entry_for_single_task_run(
                run_dir=spec["run_dir"], dataset=spec["dataset"],
                task=spec["task"], step_policy=step_policy,
            )
        # Also record the multi-task skeleton Phase 2 will reassemble.
        artifact["modes"]["SINGLE_TASK"] = {
            "kind": "single_task",
            "reassembly_skeleton": _build_skeleton(
                dataset=dataset_for_full_prompt,
                tasks=list(dataset_for_full_prompt.tasks),
            ),
            "per_task": per_task,
        }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(artifact, f, indent=2, default=str)
    return output_path
