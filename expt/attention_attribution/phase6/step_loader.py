"""Extract `gradient_prompt` + `gradient_text` per (task, sample) from run_logs.

The `gradients` column in `step_NNNN.parquet` is a JSON-encoded dict
`{task_name: [{gradient_prompt, gradient_text, ...}, ...]}`. We decode it,
flatten to one record per (task, sample), and return the list.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pandas as pd

from expt.attention_attribution.phase1.best_step_selector import select_best_step


@dataclass(frozen=True)
class GradientRecord:
    task: str
    sample_id: str
    gradient_prompt: str
    gradient_text: str


def _decode_gradients_column(value: Any) -> Dict[str, List[Dict[str, Any]]]:
    """The `gradients` column is JSON-stringified. Decode safely."""
    if isinstance(value, str):
        try:
            payload = json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return {}
    elif isinstance(value, dict):
        payload = value
    else:
        return {}
    # The payload is typically {"num_tasks": N, "gradients": {task: [...]}}.
    inner = payload.get("gradients", payload)
    if not isinstance(inner, dict):
        return {}
    return inner


def load_best_step_gradients(
    *, run_dir: str, tasks: List[str],
) -> List[GradientRecord]:
    """Pick the best step, return flattened gradient records."""
    best = select_best_step(run_dir, tasks)
    path = os.path.join(run_dir, "run_logs", f"step_{best.step:04d}.parquet")
    if not os.path.exists(path):
        return []
    df = pd.read_parquet(path, engine="pyarrow")
    if len(df) == 0 or "gradients" not in df.columns:
        return []
    raw = df.iloc[0]["gradients"]
    decoded = _decode_gradients_column(raw)
    out: List[GradientRecord] = []
    for task_name, grad_list in decoded.items():
        if not isinstance(grad_list, list):
            continue
        for grad in grad_list:
            if not isinstance(grad, dict):
                continue
            gp = grad.get("gradient_prompt") or ""
            gt = grad.get("gradient_text") or ""
            if not gp or not gt:
                continue
            # Each gradient is aggregated across samples; use the first
            # `based_on_feedbacks` entry as a pseudo sample_id for uniqueness.
            based_on = grad.get("based_on_feedbacks") or []
            sample_id = based_on[0] if based_on else f"{task_name}_gradient"
            out.append(GradientRecord(
                task=task_name, sample_id=str(sample_id),
                gradient_prompt=str(gp), gradient_text=str(gt),
            ))
    return out
