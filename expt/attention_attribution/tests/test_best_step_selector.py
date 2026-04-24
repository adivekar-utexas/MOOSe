"""Unit tests for phase1.best_step_selector."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from expt.attention_attribution.phase1.best_step_selector import (
    select_best_step,
    select_last_step,
    select_step,
    score_step_file,
    score_all_steps,
)


def _write_eval(dir_: str, step: int, fluency_pred: list, fluency_gt: list) -> None:
    df = pd.DataFrame({
        "sample_id": [f"s{i}" for i in range(len(fluency_gt))],
        "gt_fluency": fluency_gt,
        "pred_fluency": fluency_pred,
    })
    df.to_parquet(os.path.join(dir_, f"eval_step_{step}.parquet"))


def test_picks_step_with_max_spearman(tmp_path):
    # Step 0: anti-correlated. Step 1: perfectly correlated. Step 2: constant preds.
    _write_eval(str(tmp_path), 0, fluency_pred=[5, 4, 3, 2, 1], fluency_gt=[1, 2, 3, 4, 5])
    _write_eval(str(tmp_path), 1, fluency_pred=[1, 2, 3, 4, 5], fluency_gt=[1, 2, 3, 4, 5])
    _write_eval(str(tmp_path), 2, fluency_pred=[3, 3, 3, 3, 3], fluency_gt=[1, 2, 3, 4, 5])
    best = select_best_step(str(tmp_path), ["fluency"])
    assert best.step == 1
    assert best.score == pytest.approx(1.0, abs=1e-6)


def test_multi_task_averages(tmp_path):
    df = pd.DataFrame({
        "sample_id": ["a", "b", "c", "d"],
        "gt_fluency":    [1, 2, 3, 4],
        "pred_fluency":  [1, 2, 3, 4],    # rho = 1
        "gt_coherence":  [1, 2, 3, 4],
        "pred_coherence":[4, 3, 2, 1],    # rho = -1
    })
    df.to_parquet(os.path.join(tmp_path, "eval_step_3.parquet"))
    score = score_step_file(os.path.join(tmp_path, "eval_step_3.parquet"),
                            ["fluency", "coherence"])
    assert score == pytest.approx(0.0, abs=1e-6)


def test_tie_breaks_to_later_step(tmp_path):
    _write_eval(str(tmp_path), 1, [1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    _write_eval(str(tmp_path), 5, [1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    _write_eval(str(tmp_path), 3, [1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    best = select_best_step(str(tmp_path), ["fluency"])
    assert best.step == 5


def test_handles_unparseable_predictions(tmp_path):
    df = pd.DataFrame({
        "sample_id": ["a", "b"],
        "gt_fluency":   [1, 2],
        "pred_fluency": [None, None],
    })
    df.to_parquet(os.path.join(tmp_path, "eval_step_0.parquet"))
    score = score_step_file(os.path.join(tmp_path, "eval_step_0.parquet"), ["fluency"])
    assert score == float("-inf")


def test_missing_task_column_is_skipped(tmp_path):
    # When some eval files are for single-task runs, a task not in the parquet
    # should not break the mean.
    df = pd.DataFrame({
        "sample_id": ["a", "b", "c"],
        "gt_fluency":   [1, 2, 3],
        "pred_fluency": [1, 2, 3],
        # no coherence columns
    })
    df.to_parquet(os.path.join(tmp_path, "eval_step_4.parquet"))
    score = score_step_file(os.path.join(tmp_path, "eval_step_4.parquet"),
                            ["fluency", "coherence"])
    assert score == pytest.approx(1.0, abs=1e-6)


def test_no_eval_files_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        select_best_step(str(tmp_path), ["fluency"])


def test_score_all_steps_sorted(tmp_path):
    for step in [7, 2, 5, 0]:
        _write_eval(str(tmp_path), step, [1, 2, 3], [1, 2, 3])
    scores = score_all_steps(str(tmp_path), ["fluency"])
    assert [s.step for s in scores] == [0, 2, 5, 7]


def test_select_step_returns_requested_step(tmp_path):
    # Step 0 is anti-correlated; step 12 is perfect; we want step 12 regardless
    # of score ranking to simulate "give me the final step".
    _write_eval(str(tmp_path), 0,  [5, 4, 3, 2, 1], [1, 2, 3, 4, 5])  # rho=-1
    _write_eval(str(tmp_path), 5,  [1, 2, 3, 4, 5], [1, 2, 3, 4, 5])  # rho=+1 (best)
    _write_eval(str(tmp_path), 12, [3, 3, 3, 3, 3], [1, 2, 3, 4, 5])  # rho=nan -> -inf
    chosen = select_step(str(tmp_path), ["fluency"], step=12)
    assert chosen.step == 12
    # The chosen step's score is honestly -inf (constant prediction) — we do
    # NOT return the best score; we return the actual score for that step.
    assert chosen.score == float("-inf")


def test_select_step_raises_on_missing_step(tmp_path):
    _write_eval(str(tmp_path), 0, [1, 2, 3], [1, 2, 3])
    with pytest.raises(FileNotFoundError):
        select_step(str(tmp_path), ["fluency"], step=42)


def test_select_last_step_returns_highest_numbered(tmp_path):
    for step in [0, 3, 7, 12, 9]:
        _write_eval(str(tmp_path), step, [1, 2, 3], [1, 2, 3])
    chosen = select_last_step(str(tmp_path), ["fluency"])
    assert chosen.step == 12


def test_select_last_step_decouples_from_score(tmp_path):
    # Step 0 is a perfect fit; step 12 is worst. We still pick 12.
    _write_eval(str(tmp_path), 0,  [1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    _write_eval(str(tmp_path), 12, [5, 4, 3, 2, 1], [1, 2, 3, 4, 5])
    chosen = select_last_step(str(tmp_path), ["fluency"])
    assert chosen.step == 12
    assert chosen.score == pytest.approx(-1.0, abs=1e-6)
