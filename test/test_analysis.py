"""
Unit tests for typed metric output classes and Calculator.
"""
import sys 
sys.path.append(r'D:\\promptMOOC\\src\\')

import os
import tempfile

import pandas as pd
import pytest

from prompt_moo.data_structures import (
    AlgoMetricSeries,
    ExptMetricReport,
    StepMetricResult,
)
from prompt_moo.context_manager import ExptRunContext, SingleRunContext
from prompt_moo.analysis import Calculator

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

DATASET_CONFIG = {
    "prompt_prefix": "Test prefix",
    "task_output_formats": {
        "fluency": "An integer between 1 to 5",
        "coherence": "An integer between 1 to 5",
    },
    "task_losses": {
        "fluency": "accuracy",
        "coherence": "accuracy",
    },
}

TASKS = ("fluency", "coherence")


def _make_eval_parquet(directory: str, step: int, accuracy: float) -> str:
    """Create a synthetic eval_step_N.parquet file with controlled accuracy."""
    n_samples = 20
    correct_count = int(n_samples * accuracy)

    gt_fluency = [1] * n_samples
    pred_fluency = [1] * correct_count + [2] * (n_samples - correct_count)

    gt_coherence = [3] * n_samples
    pred_coherence = [3] * correct_count + [4] * (n_samples - correct_count)

    df = pd.DataFrame({
        "gt_fluency": gt_fluency,
        "pred_fluency": pred_fluency,
        "gt_coherence": gt_coherence,
        "pred_coherence": pred_coherence,
    })

    path = os.path.join(directory, f"eval_step_{step}.parquet")
    df.to_parquet(path, index=False)
    return path


# ---------------------------------------------------------------------------
# StepMetricResult tests
# ---------------------------------------------------------------------------

class TestStepMetricResult:
    """Test StepMetricResult typed class."""

    def test_creation(self):
        result = StepMetricResult(
            step=5,
            split="eval",
            metric_name="accuracy",
            task_values={"fluency": 0.9, "coherence": 0.8},
        )
        assert result.step == 5
        assert result.split == "eval"
        assert result.metric_name == "accuracy"
        assert result.task_values["fluency"] == 0.9
        assert result.task_values["coherence"] == 0.8

    def test_none_task_value(self):
        result = StepMetricResult(
            step=0,
            split="eval",
            metric_name="accuracy",
            task_values={"fluency": None, "coherence": 0.7},
        )
        assert result.task_values["fluency"] is None
        assert result.task_values["coherence"] == 0.7

    def test_immutability(self):
        result = StepMetricResult(
            step=0,
            split="eval",
            metric_name="accuracy",
            task_values={"fluency": 0.5},
        )
        with pytest.raises(Exception):
            result.step = 10


# ---------------------------------------------------------------------------
# AlgoMetricSeries tests
# ---------------------------------------------------------------------------

class TestAlgoMetricSeries:
    """Test AlgoMetricSeries typed class."""

    def test_creation_with_steps(self):
        steps = [
            StepMetricResult(
                step=i * 5,
                split="eval",
                metric_name="accuracy",
                task_values={"fluency": 0.5 + i * 0.1},
            )
            for i in range(3)
        ]
        series = AlgoMetricSeries(
            algo_name="GPO",
            run_ctx=None,  # Any type allows None
            split="eval",
            metric_name="accuracy",
            steps=steps,
        )
        assert series.algo_name == "GPO"
        assert len(series.steps) == 3
        assert series.steps[0].step == 0
        assert series.steps[2].task_values["fluency"] == pytest.approx(0.7)

    def test_empty_steps(self):
        series = AlgoMetricSeries(
            algo_name="OPRO",
            run_ctx=None,
            split="eval",
            metric_name="accuracy",
            steps=[],
        )
        assert len(series.steps) == 0


# ---------------------------------------------------------------------------
# ExptMetricReport tests
# ---------------------------------------------------------------------------

class TestExptMetricReport:
    """Test ExptMetricReport typed class."""

    def test_creation(self):
        algo_series = AlgoMetricSeries(
            algo_name="GPO",
            run_ctx=None,
            split="eval",
            metric_name="accuracy",
            steps=[],
        )
        report = ExptMetricReport(
            expt_ctx=None,
            split="eval",
            metric_name="accuracy",
            algo_reports={"GPO": algo_series},
        )
        assert report.split == "eval"
        assert "GPO" in report.algo_reports
        assert report.algo_reports["GPO"].algo_name == "GPO"

    def test_multiple_algos(self):
        algos = {}
        for name in ["GPO", "OPRO", "TextGrad"]:
            algos[name] = AlgoMetricSeries(
                algo_name=name,
                run_ctx=None,
                split="eval",
                metric_name="f1",
                steps=[],
            )
        report = ExptMetricReport(
            expt_ctx=None,
            split="eval",
            metric_name="f1",
            algo_reports=algos,
        )
        assert len(report.algo_reports) == 3


# ---------------------------------------------------------------------------
# Calculator.compute_single_step_metric tests
# ---------------------------------------------------------------------------

class TestComputeSingleStepMetric:
    """Test Calculator.compute_single_step_metric with real parquet files."""

    def test_accuracy_computation(self, tmp_path):
        path = _make_eval_parquet(str(tmp_path), step=5, accuracy=0.75)

        result = Calculator.compute_single_step_metric(
            parquet_path=path,
            tasks=TASKS,
            metric="accuracy",
            step=5,
            split="eval",
        )

        assert isinstance(result, StepMetricResult)
        assert result.step == 5
        assert result.split == "eval"
        assert result.metric_name == "accuracy"
        assert result.task_values["fluency"] == pytest.approx(0.75)
        assert result.task_values["coherence"] == pytest.approx(0.75)

    def test_perfect_accuracy(self, tmp_path):
        path = _make_eval_parquet(str(tmp_path), step=0, accuracy=1.0)

        result = Calculator.compute_single_step_metric(
            parquet_path=path,
            tasks=TASKS,
            metric="accuracy",
            step=0,
        )
        assert result.task_values["fluency"] == pytest.approx(1.0)

    def test_missing_column_returns_none(self, tmp_path):
        """When a task column doesn't exist, the value should be None."""
        path = _make_eval_parquet(str(tmp_path), step=0, accuracy=1.0)

        result = Calculator.compute_single_step_metric(
            parquet_path=path,
            tasks=("fluency", "nonexistent_task"),
            metric="accuracy",
            step=0,
        )
        assert result.task_values["fluency"] == pytest.approx(1.0)
        assert result.task_values["nonexistent_task"] is None

    def test_f1_metric(self, tmp_path):
        path = _make_eval_parquet(str(tmp_path), step=10, accuracy=0.75)

        result = Calculator.compute_single_step_metric(
            parquet_path=path,
            tasks=TASKS,
            metric="f1",
            step=10,
            split="eval",
        )

        assert isinstance(result, StepMetricResult)
        assert result.metric_name == "f1"
        # F1 values should be floats (exact values depend on sklearn)
        assert isinstance(result.task_values["fluency"], float)

    def test_unknown_metric_raises(self, tmp_path):
        path = _make_eval_parquet(str(tmp_path), step=0, accuracy=1.0)

        with pytest.raises(ValueError, match="Unknown metric"):
            Calculator.compute_single_step_metric(
                parquet_path=path,
                tasks=TASKS,
                metric="rmse",
                step=0,
            )


# ---------------------------------------------------------------------------
# Calculator.compute_k_step_metric integration test
# ---------------------------------------------------------------------------

class TestComputeKStepMetric:
    """Test Calculator.compute_k_step_metric end-to-end."""

    def test_returns_list_of_reports(self, tmp_path):
        """Build a fake experiment dir with one algo and run compute_k_step_metric."""
        algo_dir = tmp_path / "GPO_SummEval_run_test"
        algo_dir.mkdir()

        # Create eval files at steps 0, 5, 10 (and step 3 which should be skipped for k=5)
        _make_eval_parquet(str(algo_dir), step=0, accuracy=0.5)
        _make_eval_parquet(str(algo_dir), step=3, accuracy=0.55)
        _make_eval_parquet(str(algo_dir), step=5, accuracy=0.7)
        _make_eval_parquet(str(algo_dir), step=10, accuracy=0.9)

        ctx = ExptRunContext.of(
            expt_dir=str(tmp_path),
            dataset_config=DATASET_CONFIG,
            runs={
                "GPO_SummEval_run_test": SingleRunContext.of(
                    algo_name="GPO_SummEval_run_test",
                    run_dir=str(algo_dir),
                    dataset_config=DATASET_CONFIG,
                    prompts_dir=str(algo_dir / "prompts"),
                    logs_path=str(algo_dir / "run_logs.parquet"),
                    summary_path=str(algo_dir / "run_summary.json"),
                ),
            },
        )

        reports = Calculator.compute_k_step_metric(
            expts=[ctx],
            k=5,
            metric="accuracy",
        )

        # Should return one report for one experiment
        assert len(reports) == 1
        report = reports[0]
        assert isinstance(report, ExptMetricReport)
        assert report.split == "eval"
        assert report.metric_name == "accuracy"

        # Should have one algo
        assert "GPO_SummEval_run_test" in report.algo_reports
        algo_series = report.algo_reports["GPO_SummEval_run_test"]

        # Step 3 should be skipped (3 % 5 != 0), so 3 steps: 0, 5, 10
        assert len(algo_series.steps) == 3
        assert [s.step for s in algo_series.steps] == [0, 5, 10]

        # Verify accuracy values
        assert algo_series.steps[0].task_values["fluency"] == pytest.approx(0.5)
        assert algo_series.steps[1].task_values["fluency"] == pytest.approx(0.7)
        assert algo_series.steps[2].task_values["fluency"] == pytest.approx(0.9)

    def test_expt_ctx_reference(self, tmp_path):
        """Verify the report holds a reference back to the ExptRunContext."""
        algo_dir = tmp_path / "OPRO_run"
        algo_dir.mkdir()
        _make_eval_parquet(str(algo_dir), step=0, accuracy=1.0)

        ctx = ExptRunContext.of(
            expt_dir=str(tmp_path),
            dataset_config=DATASET_CONFIG,
            runs={
                "OPRO_run": SingleRunContext.of(
                    algo_name="OPRO_run",
                    run_dir=str(algo_dir),
                    dataset_config=DATASET_CONFIG,
                    prompts_dir=str(algo_dir / "prompts"),
                    logs_path=str(algo_dir / "run_logs.parquet"),
                    summary_path=str(algo_dir / "run_summary.json"),
                ),
            },
        )

        reports = Calculator.compute_k_step_metric(expts=[ctx], k=1, metric="accuracy")
        report = reports[0]

        # The report should hold the original context
        assert report.expt_ctx is ctx
        assert report.algo_reports["OPRO_run"].run_ctx is ctx.runs["OPRO_run"]
