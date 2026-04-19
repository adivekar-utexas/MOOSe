"""Load (meta_prompt, meta_prompt_response) records from run_logs.

Reuses phase1.best_step_selector.select_best_step to pick the winning step,
then reads `run_logs/step_NNNN.parquet` and extracts the two columns.
"""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass
from typing import List, Optional

import pandas as pd

from expt.attention_attribution.phase1.best_step_selector import select_best_step


@dataclass(frozen=True)
class MetaRecord:
    step: int
    meta_prompt: str
    meta_prompt_response: str
    source_parquet: str


_STEP_RE = re.compile(r"step_(\d+)\.parquet$")


def _find_all_step_parquets(run_dir: str) -> List[str]:
    pattern = os.path.join(run_dir, "run_logs", "step_*.parquet")
    return sorted(glob.glob(pattern))


def _read_step_parquet(path: str) -> Optional[pd.Series]:
    df = pd.read_parquet(path, engine="pyarrow")
    if len(df) == 0:
        return None
    return df.iloc[0]


def load_best_step_meta(
    *, run_dir: str, tasks: List[str]
) -> Optional[MetaRecord]:
    """Pick the best step and return its MetaRecord, or None if missing data."""
    best = select_best_step(run_dir, tasks)
    path = os.path.join(run_dir, "run_logs", f"step_{best.step:04d}.parquet")
    if not os.path.exists(path):
        return None
    row = _read_step_parquet(path)
    if row is None:
        return None
    if "meta_prompt" not in row.index or "meta_prompt_response" not in row.index:
        return None
    meta_prompt = str(row["meta_prompt"]) if row["meta_prompt"] else ""
    meta_response = str(row["meta_prompt_response"]) if row["meta_prompt_response"] else ""
    if not meta_prompt or not meta_response:
        return None
    return MetaRecord(
        step=best.step, meta_prompt=meta_prompt,
        meta_prompt_response=meta_response, source_parquet=path,
    )


def load_all_steps_meta(*, run_dir: str) -> List[MetaRecord]:
    """Optionally load every step's meta record (for cross-step trajectory study)."""
    out: List[MetaRecord] = []
    for path in _find_all_step_parquets(run_dir):
        m = _STEP_RE.search(path)
        if not m:
            continue
        step = int(m.group(1))
        row = _read_step_parquet(path)
        if row is None or "meta_prompt" not in row.index:
            continue
        mp = str(row.get("meta_prompt") or "")
        mr = str(row.get("meta_prompt_response") or "")
        if not mp or not mr:
            continue
        out.append(MetaRecord(step=step, meta_prompt=mp,
                              meta_prompt_response=mr, source_parquet=path))
    return out
