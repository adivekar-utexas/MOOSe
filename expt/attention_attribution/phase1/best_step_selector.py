"""Select the best training step of a completed TextGrad run.

Reads the per-step evaluation parquets written by
`prompt_moo.prompt_algorithm.PromptAlgorithm._record_evaluation`
(see src/prompt_moo/prompt_algorithm.py:799-900) and picks the step with the
highest task-averaged Spearman rank correlation between ground-truth and
prediction columns.
"""

from __future__ import annotations

import glob
import os
import re
import warnings
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


_STEP_RE = re.compile(r"eval_step_(\d+)\.parquet$")


@dataclass(frozen=True)
class StepScore:
    step: int
    score: float  # mean Spearman across tasks; -inf if unavailable
    path: str


def _parse_step(path: str) -> Optional[int]:
    m = _STEP_RE.search(os.path.basename(path))
    return int(m.group(1)) if m else None


def _spearman_for_task(df: pd.DataFrame, task_name: str) -> float:
    gt_col = f"gt_{task_name}"
    pred_col = f"pred_{task_name}"
    if gt_col not in df.columns or pred_col not in df.columns:
        return float("nan")
    valid = df[gt_col].notna() & df[pred_col].notna()
    if valid.sum() < 2:
        return float("nan")
    y_true = pd.to_numeric(df.loc[valid, gt_col], errors="coerce")
    y_pred = pd.to_numeric(df.loc[valid, pred_col], errors="coerce")
    ok = y_true.notna() & y_pred.notna()
    if ok.sum() < 2:
        return float("nan")
    # spearmanr emits a RuntimeWarning when one array is constant; we surface
    # that as nan rather than letting it propagate.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rho, _ = spearmanr(y_true[ok], y_pred[ok])
    if rho is None or np.isnan(rho):
        return float("nan")
    return float(rho)


def score_step_file(path: str, tasks: List[str]) -> float:
    """Mean Spearman across the given tasks, nan-ignoring.

    Returns -inf if no task yields a finite score (runs where every prediction
    failed to parse).
    """
    df = pd.read_parquet(path, engine="pyarrow")
    per_task = [_spearman_for_task(df, t) for t in tasks]
    finite = [v for v in per_task if np.isfinite(v)]
    if not finite:
        return float("-inf")
    return float(np.mean(finite))


def score_all_steps(run_dir: str, tasks: List[str]) -> List[StepScore]:
    pattern = os.path.join(run_dir, "eval_step_*.parquet")
    paths = glob.glob(pattern)
    out: List[StepScore] = []
    for p in paths:
        step = _parse_step(p)
        if step is None:
            continue
        out.append(StepScore(step=step, score=score_step_file(p, tasks), path=p))
    out.sort(key=lambda s: s.step)
    return out


def select_best_step(
    run_dir: str, tasks: List[str]
) -> StepScore:
    """Return the StepScore with the maximum score. Ties broken by later step.

    Raises FileNotFoundError when no eval files exist.
    """
    scores = score_all_steps(run_dir, tasks)
    if not scores:
        raise FileNotFoundError(
            f"No eval_step_*.parquet files found under {run_dir!r}"
        )
    # np.argmax handles ties by taking the first; we want the later step on
    # ties, so scan explicitly.
    best = scores[0]
    for s in scores[1:]:
        if s.score > best.score or (s.score == best.score and s.step > best.step):
            best = s
    return best


def select_step(
    run_dir: str, tasks: List[str], step: int
) -> StepScore:
    """Return the StepScore for a specific step number.

    The returned ``score`` is the task-averaged Spearman at that step — not
    the best-step score. Useful when you want to inspect a specific step's
    prompt (e.g. the final optimization step) regardless of whether it was
    the optimization winner.

    Raises FileNotFoundError when the requested step has no eval parquet.
    """
    path = os.path.join(run_dir, f"eval_step_{step}.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No eval_step_{step}.parquet under {run_dir!r}. "
            f"Available steps: {sorted(s.step for s in score_all_steps(run_dir, tasks))}"
        )
    return StepScore(step=step, score=score_step_file(path, tasks), path=path)


def select_last_step(
    run_dir: str, tasks: List[str]
) -> StepScore:
    """Return the StepScore for the highest step number present.

    The score reflects the final step's task-averaged Spearman, regardless
    of whether that step was the optimization winner.
    """
    scores = score_all_steps(run_dir, tasks)
    if not scores:
        raise FileNotFoundError(
            f"No eval_step_*.parquet files found under {run_dir!r}"
        )
    # score_all_steps returns ascending-by-step, so the last entry is the max.
    return scores[-1]


def select_first_step(
    run_dir: str, tasks: List[str]
) -> StepScore:
    """Return the StepScore for the lowest step number present.

    Useful when the run wrote a baseline (typically eval_step_0.parquet) and
    you want to inspect it without knowing the exact filename — different
    runs may begin at different step numbers (e.g. resumed runs).
    """
    scores = score_all_steps(run_dir, tasks)
    if not scores:
        raise FileNotFoundError(
            f"No eval_step_*.parquet files found under {run_dir!r}"
        )
    # score_all_steps returns ascending-by-step.
    return scores[0]
