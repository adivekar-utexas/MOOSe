"""Tests for the folder-scan / regex logic of phase1_from_existing_logs."""

from __future__ import annotations

import os

import pytest

from expt.attention_attribution.phase1_from_existing_logs import (
    _default_multitask_pattern,
    _default_single_task_pattern,
    _scan_logs_root,
)


def _make_tree(root, mt_modes, st_crits, run_ids, gate="none", dataset="SummEval"):
    """Build a synthetic logs-root directory matching the expected layout."""
    for mode in mt_modes:
        for run_id in run_ids:
            folder = (
                f"TextGrad-{dataset}-02Apr2026-{mode}-val={gate}-{run_id}"
            )
            inner = os.path.join(root, folder, "run")
            os.makedirs(inner)
            # marker so we can distinguish the inner dir in tests
            open(os.path.join(inner, ".marker"), "w").close()

    for crit in st_crits:
        for run_id in run_ids:
            folder = (
                f"TextGrad-{dataset}-02Apr2026-CCC-val={gate}-"
                f"task={crit}-{run_id}"
            )
            inner = os.path.join(root, folder, "run")
            os.makedirs(inner)
            open(os.path.join(inner, ".marker"), "w").close()


def test_scan_picks_exactly_the_requested_run_id(tmp_path):
    _make_tree(
        str(tmp_path),
        mt_modes=["SSS", "SSC", "SCC", "CCC"],
        st_crits=["fluency", "relevance", "coherence", "consistency"],
        run_ids=["run_1", "run_2", "run_3"],
    )
    mt, st, warnings = _scan_logs_root(
        logs_root=str(tmp_path), dataset_name="SummEval",
        run_id="run_2", gate="none",
        multitask_re=_default_multitask_pattern(),
        single_task_re=_default_single_task_pattern(),
    )
    assert set(mt.keys()) == {"SSS", "SSC", "SCC", "CCC"}
    assert set(st.keys()) == {"fluency", "relevance", "coherence", "consistency"}
    for path in mt.values():
        assert "run_2" in path
        assert path.endswith("/run")
    for path in st.values():
        assert "run_2" in path
    assert warnings == []


def test_scan_ignores_mismatched_dataset(tmp_path):
    _make_tree(str(tmp_path), mt_modes=["CCC"],
               st_crits=["fluency"], run_ids=["run_1"], dataset="BRIGHTER")
    mt, st, _ = _scan_logs_root(
        logs_root=str(tmp_path), dataset_name="SummEval",
        run_id="run_1", gate="none",
        multitask_re=_default_multitask_pattern(),
        single_task_re=_default_single_task_pattern(),
    )
    assert mt == {} and st == {}


def test_scan_ignores_mismatched_gate(tmp_path):
    _make_tree(str(tmp_path), mt_modes=["CCC"],
               st_crits=[], run_ids=["run_1"], gate="mae")
    mt, st, _ = _scan_logs_root(
        logs_root=str(tmp_path), dataset_name="SummEval",
        run_id="run_1", gate="none",
        multitask_re=_default_multitask_pattern(),
        single_task_re=_default_single_task_pattern(),
    )
    assert mt == {} and st == {}


def test_scan_tolerates_missing_inner_run_dir(tmp_path):
    # Build the outer folder but NOT the inner 'run/' subdir.
    outer = tmp_path / "TextGrad-SummEval-02Apr2026-CCC-val=none-run_1"
    outer.mkdir()
    mt, st, warnings = _scan_logs_root(
        logs_root=str(tmp_path), dataset_name="SummEval",
        run_id="run_1", gate="none",
        multitask_re=_default_multitask_pattern(),
        single_task_re=_default_single_task_pattern(),
    )
    assert "CCC" not in mt
    assert any("missing inner" in w for w in warnings)


def test_scan_skips_unknown_criterion(tmp_path):
    folder = (
        tmp_path
        / "TextGrad-SummEval-02Apr2026-CCC-val=none-task=nonexistent-run_1"
    )
    (folder / "run").mkdir(parents=True)
    mt, st, warnings = _scan_logs_root(
        logs_root=str(tmp_path), dataset_name="SummEval",
        run_id="run_1", gate="none",
        multitask_re=_default_multitask_pattern(),
        single_task_re=_default_single_task_pattern(),
    )
    assert st == {}
    assert any("unknown criterion" in w for w in warnings)


def test_multitask_regex_accepts_all_four_modes():
    rx = _default_multitask_pattern()
    for mode in ("SSS", "SSC", "SCC", "CCC"):
        name = f"TextGrad-SummEval-02Apr2026-{mode}-val=none-run_1"
        m = rx.match(name)
        assert m is not None
        assert m.group("mode") == mode


def test_single_task_regex_accepts_ccc_prefix():
    rx = _default_single_task_pattern()
    name = "TextGrad-SummEval-02Apr2026-CCC-val=none-task=coherence-run_2"
    m = rx.match(name)
    assert m is not None
    assert m.group("criterion") == "coherence"
    assert m.group("run") == "run_2"
    assert m.group("prefix") == "CCC"


def test_single_task_regex_does_not_match_multitask_folders():
    rx = _default_single_task_pattern()
    # No task= segment → should not match.
    assert rx.match("TextGrad-SummEval-02Apr2026-CCC-val=none-run_1") is None
