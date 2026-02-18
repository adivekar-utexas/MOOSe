"""
Unit tests for ObservabilityManager step tracking.

Verifies that run_summary.json preserves ALL steps even when
in-memory data is pruned to max_steps_in_memory.
"""

import json
import os
import sys

sys.path.append(r"D:\\promptMOOC\\src\\")

import pytest

from prompt_moo.observability import ObservabilityManager


class TestRunSummaryStepTracking:
    """Verify that run_summary.json records every step, not just the last N."""

    def test_all_steps_logged_despite_memory_pruning(self, tmp_path):
        """With max_steps_in_memory=3 and 10 steps, all 10 must appear in run_summary.json."""
        output_dir = str(tmp_path / "run_output")
        os.makedirs(output_dir, exist_ok=True)

        mgr = ObservabilityManager(output_dir=output_dir, max_steps_in_memory=3)
        mgr.log_config({"algorithm": "TEST", "steps": 10})

        num_steps = 10
        for step in range(num_steps):
            mgr.log_step_start(step)
            mgr.log_step_end(step)

        mgr.finalize()

        with open(mgr.summary_path, "r") as f:
            summary = json.load(f)

        # All 10 steps must be present
        assert len(summary["steps_summary"]) == num_steps
        assert summary["total_steps"] == num_steps

        # Steps must be in order 0..9
        recorded_steps = [entry["step"] for entry in summary["steps_summary"]]
        assert recorded_steps == list(range(num_steps))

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
        """Steps should appear in run_summary.json even if finalize() hasn't been called yet."""
        output_dir = str(tmp_path / "run_output")
        os.makedirs(output_dir, exist_ok=True)

        mgr = ObservabilityManager(output_dir=output_dir, max_steps_in_memory=2)
        mgr.log_config({"algorithm": "TEST", "steps": 5})

        for step in range(5):
            mgr.log_step_start(step)
            mgr.log_step_end(step)

        # Read summary BEFORE finalize
        with open(mgr.summary_path, "r") as f:
            summary = json.load(f)

        assert len(summary["steps_summary"]) == 5
        assert "completed_at" not in summary  # finalize not called yet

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

        with open(mgr.summary_path, "r") as f:
            summary = json.load(f)

        assert summary["steps_summary"][0]["has_evaluation"] is False
        assert summary["steps_summary"][1]["has_evaluation"] is True
        assert summary["steps_summary"][2]["has_evaluation"] is False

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

        with open(mgr2.summary_path, "r") as f:
            summary = json.load(f)

        # All 21 steps must be present
        assert len(summary["steps_summary"]) == 21
        assert summary["total_steps"] == 21

        recorded_steps = [entry["step"] for entry in summary["steps_summary"]]
        assert recorded_steps == list(range(21))
