"""
Unit tests for ObservabilityManager step tracking.

Verifies that steps_summary.jsonl is append-only and that
finalize() merges JSONL lines into run_summary.json.
"""

import json
import os
import sys

sys.path.append(r"D:\\promptMOOC\\src\\")

import pytest

from prompt_moo.observability import ObservabilityManager


def _read_jsonl(path: str):
    """Read all JSON lines from a JSONL file."""
    entries = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


class TestRunSummaryStepTracking:
    """Verify that steps_summary.jsonl records every step and finalize merges them."""

    def test_all_steps_logged_despite_memory_pruning(self, tmp_path):
        """With max_steps_in_memory=3 and 10 steps, all 10 must appear in steps_summary.jsonl."""
        output_dir = str(tmp_path / "run_output")
        os.makedirs(output_dir, exist_ok=True)

        mgr = ObservabilityManager(output_dir=output_dir, max_steps_in_memory=3)
        mgr.log_config({"algorithm": "TEST", "steps": 10})

        num_steps = 10
        for step in range(num_steps):
            mgr.log_step_start(step)
            mgr.log_step_end(step)

        mgr.finalize()

        # Check JSONL has all 10 entries
        entries = _read_jsonl(mgr.steps_jsonl_path)
        assert len(entries) == num_steps

        # Steps must be in order 0..9
        recorded_steps = [entry["step"] for entry in entries]
        assert recorded_steps == list(range(num_steps))

        # Finalized run_summary.json should also have all steps
        with open(mgr.summary_path, "r") as f:
            summary = json.load(f)

        assert len(summary["steps_summary"]) == num_steps
        assert summary["total_steps"] == num_steps

    def test_in_memory_pruning_still_works(self, tmp_path):
        """Verify that in-memory run_data is still pruned to save RAM."""
        output_dir = str(tmp_path / "run_output")
        os.makedirs(output_dir, exist_ok=True)

        mgr = ObservabilityManager(output_dir=output_dir, max_steps_in_memory=3)
        mgr.log_config({"algorithm": "TEST", "steps": 10})

        for step in range(10):
            mgr.log_step_start(step)
            mgr.log_step_end(step)

        # In-memory data should be pruned to 3
        assert len(mgr.run_data) == 3

    def test_steps_summary_available_before_finalize(self, tmp_path):
        """Steps should appear in steps_summary.jsonl even if finalize() hasn't been called yet."""
        output_dir = str(tmp_path / "run_output")
        os.makedirs(output_dir, exist_ok=True)

        mgr = ObservabilityManager(output_dir=output_dir, max_steps_in_memory=2)
        mgr.log_config({"algorithm": "TEST", "steps": 5})

        for step in range(5):
            mgr.log_step_start(step)
            mgr.log_step_end(step)

        # JSONL should have all 5 entries before finalize
        entries = _read_jsonl(mgr.steps_jsonl_path)
        assert len(entries) == 5

        # run_summary.json should NOT have steps_summary yet (not finalized)
        with open(mgr.summary_path, "r") as f:
            summary = json.load(f)
        assert "steps_summary" not in summary
        assert "completed_at" not in summary

    def test_has_evaluation_flag(self, tmp_path):
        """Steps with evaluation data should have has_evaluation=True."""
        output_dir = str(tmp_path / "run_output")
        os.makedirs(output_dir, exist_ok=True)

        mgr = ObservabilityManager(output_dir=output_dir, max_steps_in_memory=2)
        mgr.log_config({"algorithm": "TEST", "steps": 3})

        # Step 0: no evaluation
        mgr.log_step_start(0)
        mgr.log_step_end(0)

        # Step 1: with evaluation (simulate by injecting key)
        mgr.log_step_start(1)
        mgr.current_step_data["evaluation"] = {"step": 1, "results_file": "dummy"}
        mgr.log_step_end(1)

        # Step 2: no evaluation
        mgr.log_step_start(2)
        mgr.log_step_end(2)

        mgr.finalize()

        entries = _read_jsonl(mgr.steps_jsonl_path)
        assert entries[0]["has_evaluation"] is False
        assert entries[1]["has_evaluation"] is True
        assert entries[2]["has_evaluation"] is False

    def test_resume_preserves_prior_steps(self, tmp_path):
        """When a run resumes from step 6, steps 0-5 from the prior run must be preserved."""
        output_dir = str(tmp_path / "run_output")
        os.makedirs(output_dir, exist_ok=True)

        # First run: steps 0-5, then simulate a crash (no finalize)
        mgr1 = ObservabilityManager(output_dir=output_dir, max_steps_in_memory=3)
        mgr1.log_config({"algorithm": "TEST", "steps": 21})
        for step in range(6):
            mgr1.log_step_start(step)
            mgr1.log_step_end(step)
        # Crash — no finalize()

        # Resumed run: steps 6-20
        mgr2 = ObservabilityManager(output_dir=output_dir, max_steps_in_memory=3)
        mgr2.log_config({"algorithm": "TEST", "steps": 21, "start_step": 6})
        for step in range(6, 21):
            mgr2.log_step_start(step)
            mgr2.log_step_end(step)
        mgr2.finalize()

        # JSONL should have all 21 entries (6 from run1 + 15 from run2)
        entries = _read_jsonl(mgr2.steps_jsonl_path)
        assert len(entries) == 21

        recorded_steps = [entry["step"] for entry in entries]
        assert recorded_steps == list(range(21))

        # Finalized summary should also have all 21
        with open(mgr2.summary_path, "r") as f:
            summary = json.load(f)
        assert len(summary["steps_summary"]) == 21
        assert summary["total_steps"] == 21

    def test_finalize_merges_jsonl_into_summary(self, tmp_path):
        """After finalize(), run_summary.json should contain the full steps_summary from JSONL."""
        output_dir = str(tmp_path / "run_output")
        os.makedirs(output_dir, exist_ok=True)

        mgr = ObservabilityManager(output_dir=output_dir, max_steps_in_memory=2)
        mgr.log_config({"algorithm": "TEST", "steps": 4})

        for step in range(4):
            mgr.log_step_start(step)
            if step == 2:
                mgr.current_step_data["evaluation"] = {"step": step, "results_file": "dummy"}
            mgr.log_step_end(step)

        # Before finalize: no steps_summary in JSON
        with open(mgr.summary_path, "r") as f:
            pre_summary = json.load(f)
        assert "steps_summary" not in pre_summary

        mgr.finalize()

        # After finalize: steps_summary merged from JSONL
        with open(mgr.summary_path, "r") as f:
            post_summary = json.load(f)

        assert "steps_summary" in post_summary
        assert len(post_summary["steps_summary"]) == 4
        assert post_summary["steps_summary"][2]["has_evaluation"] is True
        assert post_summary["completed_at"] is not None

    def test_error_logged_to_jsonl(self, tmp_path):
        """log_error should append an error entry to JSONL and update run_summary.json."""
        output_dir = str(tmp_path / "run_output")
        os.makedirs(output_dir, exist_ok=True)

        mgr = ObservabilityManager(output_dir=output_dir, max_steps_in_memory=2)
        mgr.log_config({"algorithm": "TEST", "steps": 5})

        for step in range(3):
            mgr.log_step_start(step)
            mgr.log_step_end(step)

        mgr.log_error(3, "TimeoutError: LLM call timed out")

        # JSONL should have 3 step entries + 1 error entry
        entries = _read_jsonl(mgr.steps_jsonl_path)
        assert len(entries) == 4
        assert entries[3]["type"] == "error"
        assert entries[3]["step"] == 3
        assert "TimeoutError" in entries[3]["error"]

        # run_summary.json should have error fields
        with open(mgr.summary_path, "r") as f:
            summary = json.load(f)
        assert summary["error_step"] == 3
        assert "TimeoutError" in summary["error"]
