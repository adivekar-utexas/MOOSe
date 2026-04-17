"""Launch one TextGrad optimization per mode, collect run directories.

Imports (no edits):
  expt.runner.AlgorithmRunner      orchestrates a single run
  expt.runner.create_shared_limits creates the shared rate-limit set
  prompt_moo.algorithm.TextGrad    the algorithm with *_task_strategy fields
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from expt.attention_attribution.config import Phase1Config
from expt.attention_attribution.modes import MODES, ModeSpec


@dataclass(frozen=True)
class RunSlot:
    """One scheduled TextGrad run."""
    mode_name: str
    sub_name: str  # "" for multi-task; criterion name for SINGLE_TASK legs
    output_dir: str
    algo_params: Dict[str, Any]
    dataset: Any  # concrete Dataset instance — keep Any to avoid circular imports


def _build_single_metric_dataset(criterion: str, full_dataset: Any) -> Any:
    """Mirror the pattern in expt/Runner-SingleMetric.ipynb cell 12.

    We also override task_output_specs and task_losses (the notebook didn't —
    but both are needed for the full TextGrad pipeline to pick the right
    metric / num_classes)."""
    from dataset import SummEval  # noqa: E501 — dynamic, present in expt/

    if not isinstance(full_dataset, SummEval):
        raise NotImplementedError(
            f"Single-task decomposition currently supports only SummEval. "
            f"Got {type(full_dataset).__name__}. Extend this function to "
            f"handle other datasets by generalizing the task/spec lookup."
        )
    task_lookup = {t.task_name: t for t in full_dataset.tasks}
    if criterion not in task_lookup:
        raise ValueError(
            f"Unknown criterion {criterion!r} for {full_dataset.dataset_name}. "
            f"Available: {list(task_lookup)}"
        )
    task = task_lookup[criterion]
    class_name = f"{full_dataset.dataset_name}_{criterion.capitalize()}"
    cls = type(
        class_name,
        (SummEval,),
        {
            "dataset_name": full_dataset.dataset_name,   # reuse existing parquet files
            "tasks": [task],
            "gt_cols": [criterion],
            "task_output_specs": {criterion: full_dataset.task_output_specs[criterion]},
            "task_output_formats": {criterion: full_dataset.task_output_formats[criterion]},
            "task_losses": {criterion: full_dataset.task_losses.get(criterion, "accuracy")},
        },
    )
    return cls(data_dir=full_dataset.data_dir)


def _algo_params_for_mode(mode: ModeSpec, cfg: Phase1Config) -> Dict[str, Any]:
    """Kwargs forwarded into TextGrad via AlgorithmRunner.run(**algo_params)."""
    return {
        "loss_task_strategy": mode.loss_task_strategy,
        "gradient_task_strategy": mode.gradient_task_strategy,
        "optimizer_task_strategy": mode.optimizer_task_strategy,
        "validation_metric": cfg.validation_metric,
        "validation_gate_samples": cfg.validation_gate_samples,
        "loss_batch_size": cfg.loss_batch_size,
        "gradient_batch_size": cfg.gradient_batch_size,
    }


def plan_runs(cfg: Phase1Config, full_dataset: Any) -> List[RunSlot]:
    """Expand a Phase1Config into the concrete list of runs to execute.

    SINGLE_TASK expands to one slot per criterion; the other four modes emit
    one slot each.
    """
    slots: List[RunSlot] = []
    for mode_name in cfg.modes:
        if mode_name not in MODES:
            raise ValueError(f"Unknown mode {mode_name!r}. Known: {sorted(MODES)}")
        mode = MODES[mode_name]

        if mode.is_single_task:
            for t in full_dataset.tasks:
                sub_dataset = _build_single_metric_dataset(t.task_name, full_dataset)
                out = os.path.join(cfg.output_dir, mode_name, t.task_name)
                slots.append(RunSlot(
                    mode_name=mode_name,
                    sub_name=t.task_name,
                    output_dir=out,
                    algo_params=_algo_params_for_mode(mode, cfg),
                    dataset=sub_dataset,
                ))
        else:
            out = os.path.join(cfg.output_dir, mode_name)
            slots.append(RunSlot(
                mode_name=mode_name,
                sub_name="",
                output_dir=out,
                algo_params=_algo_params_for_mode(mode, cfg),
                dataset=full_dataset,
            ))
    return slots


def run_sweep(
    *,
    cfg: Phase1Config,
    full_dataset: Any,
    slots: List[RunSlot],
    verbosity: int = 1,
    on_slot_done: Optional[Callable[[RunSlot, Dict[str, Any]], None]] = None,
) -> List[Dict[str, Any]]:
    """Execute all slots through an AlgorithmRunner worker pool.

    Uses `mode="thread"` — the whole sweep is I/O-bound on API calls so
    threads are enough and avoid the Ray setup overhead. One worker per slot
    is fine at this scale (~8 slots max).
    """
    from runner import AlgorithmRunner  # deferred import; present in expt/

    n_workers = max(1, len(slots))
    pool = AlgorithmRunner.options(mode="thread", max_workers=n_workers).init()

    futures = {}
    for slot in slots:
        # AlgorithmRunner.run() is the canonical per-run entry (expt/runner.py:862).
        # Env vars and API keys follow the existing notebook pattern.
        future = pool.run(
            run_name=f"{slot.mode_name}" + (f"_{slot.sub_name}" if slot.sub_name else ""),
            dataset=slot.dataset,
            output_dir=slot.output_dir,
            algo_name="textgrad",
            llm=cfg.llm_family,
            steps=cfg.n_steps,
            api_key=cfg.api_key or os.getenv(cfg.api_key_env),
            batch_size=cfg.train_batch_size,
            eval_every=cfg.eval_every,
            verbosity=verbosity,
            **slot.algo_params,
        )
        futures[id(slot)] = (slot, future)

    results: List[Dict[str, Any]] = []
    for slot_id, (slot, future) in futures.items():
        try:
            result = future.result()
        except Exception as e:  # noqa: BLE001 — surface any failure
            result = {"status": "error", "error": str(e), "output_dir": slot.output_dir}
        results.append({"slot": slot, "result": result})
        if on_slot_done is not None:
            on_slot_done(slot, result)

    pool.stop()
    return results
