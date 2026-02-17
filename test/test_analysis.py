"""
Unit tests for typed metric output classes and Calculator.
"""

import sys
sys.path.append(r'D:\\promptMOOC\\src\\')

import os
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

    def test_creation(self):
        result = StepMetricResult(
            step=5,
            split="eval",
            metric_name="accuracy",
            task_values={"fluency": 0.9, "coherence": 0.8},
        )
        assert result.step == 5
        assert result.task_values["fluency"] == 0.9

    def test_none_task_value(self):
        result = StepMetricResult(
            step=0,
            split="eval",
            metric_name="accuracy",
            task_values={"fluency": None},
        )
        assert result.task_values["fluency"] is None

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
            run_ctx=None,
            split="eval",
            metric_name="accuracy",
            steps=steps,
        )

        assert series.algo_name == "GPO"
        assert len(series.steps) == 3
        assert series.steps[2].task_values["fluency"] == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# ExptMetricReport tests
# ---------------------------------------------------------------------------

class TestExptMetricReport:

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
            algo_reports={"GPO_unique": algo_series},
        )

        assert "GPO_unique" in report.algo_reports


# ---------------------------------------------------------------------------
# Calculator.compute_single_step_metric tests
# ---------------------------------------------------------------------------

class TestComputeSingleStepMetric:

    def test_accuracy_computation(self, tmp_path):
        path = _make_eval_parquet(str(tmp_path), step=5, accuracy=0.75)

        result = Calculator.compute_single_step_metric(
            parquet_path=path,
            tasks=TASKS,
            metric="accuracy",
            step=5,
            split="eval",
        )

        assert result.task_values["fluency"] == pytest.approx(0.75)

    def test_unknown_metric_raises(self, tmp_path):
        path = _make_eval_parquet(str(tmp_path), step=0, accuracy=1.0)

        with pytest.raises(ValueError):
            Calculator.compute_single_step_metric(
                parquet_path=path,
                tasks=TASKS,
                metric="rmse",
                step=0,
            )


# ---------------------------------------------------------------------------
# compute_k_step_metric integration tests
# ---------------------------------------------------------------------------

class TestComputeKStepMetric:

    def test_returns_list_of_reports(self, tmp_path):

        algo_dir = tmp_path / "GPO_SummEval_run_test"
        algo_dir.mkdir()

        _make_eval_parquet(str(algo_dir), step=0, accuracy=0.5)
        _make_eval_parquet(str(algo_dir), step=3, accuracy=0.55)
        _make_eval_parquet(str(algo_dir), step=5, accuracy=0.7)
        _make_eval_parquet(str(algo_dir), step=10, accuracy=0.9)

        run_ctx = SingleRunContext.of(
            algo_name="GPO",
            run_id="test123",
            unique_id="GPO_abc123",
            run_dir=str(algo_dir),
            dataset_config=DATASET_CONFIG,
            prompts_dir=str(algo_dir / "prompts"),
            logs_path=str(algo_dir / "run_logs.parquet"),
            summary_path=str(algo_dir / "run_summary.json"),
        )

        ctx = ExptRunContext.of(
            expt_dir=str(tmp_path),
            dataset_config=DATASET_CONFIG,
            runs={
                run_ctx.unique_id: run_ctx
            },
        )

        reports = Calculator.compute_k_step_metric(
            expts=[ctx],
            k=5,
            metric="accuracy",
        )

        assert len(reports) == 1
        report = reports[0]

        assert run_ctx.unique_id in report.algo_reports

        algo_series = report.algo_reports[run_ctx.unique_id]

        assert len(algo_series.steps) == 3
        assert [s.step for s in algo_series.steps] == [0, 5, 10]

        assert algo_series.steps[2].task_values["fluency"] == pytest.approx(0.9)

    def test_expt_ctx_reference(self, tmp_path):

        algo_dir = tmp_path / "OPRO_run"
        algo_dir.mkdir()

        _make_eval_parquet(str(algo_dir), step=0, accuracy=1.0)

        run_ctx = SingleRunContext.of(
            algo_name="OPRO",
            run_id="run001",
            unique_id="OPRO_xyz789",
            run_dir=str(algo_dir),
            dataset_config=DATASET_CONFIG,
            prompts_dir=str(algo_dir / "prompts"),
            logs_path=str(algo_dir / "run_logs.parquet"),
            summary_path=str(algo_dir / "run_summary.json"),
        )

        ctx = ExptRunContext.of(
            expt_dir=str(tmp_path),
            dataset_config=DATASET_CONFIG,
            runs={
                run_ctx.unique_id: run_ctx
            },
        )

        reports = Calculator.compute_k_step_metric(
            expts=[ctx],
            k=1,
            metric="accuracy",
        )

        report = reports[0]

        assert report.expt_ctx is ctx
        assert report.algo_reports[run_ctx.unique_id].run_ctx is run_ctx