"""Unit tests for EmoPrompt aggregation modes and Pareto-front snapshots.

No LLM calls: aggregation is pure, and the pareto-front snapshot writer
only needs evaluated members plus an ObservabilityManager in a tmp dir.
"""

import json
import os
from typing import Any, Dict, List

import pandas as pd
import pytest

from prompt_moo.algorithm.emoprompt import (
    EmoPrompt,
    EmoPromptPopulationMember,
)
from prompt_moo.data_structures import Task
from prompt_moo.metrics import Accuracy
from prompt_moo.observability import ObservabilityManager
from prompt_moo.prompt_template import PromptTemplate
from prompt_moo.task_output_spec import TaskOutputSpec


TASKS = [
    Task(task_name="coh", task_description="coherence",
         task_instruction="Rate coherence", gt_col="coh"),
    Task(task_name="flu", task_description="fluency",
         task_instruction="Rate fluency", gt_col="flu"),
]


def _make_algo(**overrides: Any) -> EmoPrompt:
    kwargs: Dict[str, Any] = dict(
        name="e",
        task_llm=None,
        optimizer_llm=None,
        batch_size=4,
        eval_every=1,
        tasks=TASKS,
        num_steps=3,
    )
    kwargs.update(overrides)
    algo = EmoPrompt(**kwargs)
    algo._task_output_specs = {
        "coh": TaskOutputSpec.ordinal_int(min_val=1, max_val=5),
        "flu": TaskOutputSpec.float_range(min_val=0.0, max_val=1.0),
    }
    return algo


def _as_dict(value: Any) -> Dict[str, Any]:
    """Normalize parquet dict/struct cells back to plain dicts."""
    if isinstance(value, str):
        return json.loads(value)
    if isinstance(value, dict):
        return value
    return dict(value)


class TestAggregationModes:
    def test_default_mode_is_auto(self):
        """auto (default): discrete tasks vote, continuous tasks average."""
        algo = _make_algo()
        assert algo.aggregation_mode == "auto"
        assert algo._aggregate_task_values("coh", [1, 2, 1, 3, 2, 1]) == 1
        assert abs(algo._aggregate_task_values("flu", [0.2, 0.6, 1.0]) - 0.6) < 1e-9

    def test_auto_tie_broken_deterministically(self):
        """Vote ties resolve to the first-seen value in front order."""
        algo = _make_algo()
        assert algo._aggregate_task_values("coh", [2, 1, 2, 1]) == 2

    def test_majority_vote_mode_applies_to_all_tasks(self):
        """majority_vote: modal value for continuous targets too."""
        algo = _make_algo(aggregation_mode="majority_vote")
        assert algo._aggregate_task_values("coh", [1, 2, 1]) == 1
        # All distinct -> deterministic first-seen winner.
        assert algo._aggregate_task_values("flu", [0.2, 0.6, 1.0]) == 0.2

    def test_mean_mode_applies_to_all_tasks(self):
        """mean: arithmetic mean for discrete targets too."""
        algo = _make_algo(aggregation_mode="mean")
        assert abs(
            algo._aggregate_task_values("coh", [1, 2, 1, 3, 2, 1]) - 10 / 6
        ) < 1e-9
        assert abs(algo._aggregate_task_values("flu", [0.2, 0.6, 1.0]) - 0.6) < 1e-9


class TestParetoFrontSnapshot:
    def _triangle_population(self) -> List[EmoPromptPopulationMember]:
        """Three mutually non-dominated members on the rank-0 front."""
        template = PromptTemplate(
            skeleton="SKEL",
            instruction={"coh": "i1", "flu": "i2"},
            tasks=TASKS,
        )
        objectives = [(1.0, 0.0), (0.5, 0.5), (0.0, 1.0)]
        return [
            EmoPromptPopulationMember(
                member_id=i,
                prompt_template=template,
                performance_list=[
                    Accuracy(value=obj0),
                    Accuracy(value=obj1),
                ],
                metadata={"source": "initial_prompt", "seed_index": i},
            )
            for i, (obj0, obj1) in enumerate(objectives)
        ]

    def test_snapshot_rows_and_columns(self, tmp_path):
        """One row per front member with prompt, per-task perf, avg perf."""
        algo = _make_algo()
        members = self._triangle_population()
        algo.population[:] = members

        output_dir = str(tmp_path / "run")
        os.makedirs(output_dir, exist_ok=True)
        observer = ObservabilityManager(output_dir=output_dir)

        path = algo._record_pareto_front_snapshot(observer=observer, step=0)
        assert path.endswith("pareto_fronts" + os.sep + "pareto_front_0.parquet")
        assert os.path.exists(path)

        df = pd.read_parquet(path)
        assert list(df["step"]) == [0, 0, 0]
        assert list(df["pareto_idx"]) == [0, 1, 2]
        assert list(df["member_id"]) == [0, 1, 2]
        assert list(df["rank"]) == [0, 0, 0]

        for i, row in df.iterrows():
            member = members[i]
            assert member.prompt_template.render_instructions() in row["prompt"]
            assert _as_dict(row["instructions"]) == {"coh": "i1", "flu": "i2"}
            perf = _as_dict(row["performance"])
            assert set(perf) == {"coh", "flu"}
            assert perf["coh"] == {"metric": "Accuracy", "value": 1.0 - 0.5 * i}
            assert perf["flu"] == {"metric": "Accuracy", "value": 0.5 * i}
            assert abs(row["avg_performance"] - member.fitness_score) < 1e-9
            assert _as_dict(row["metadata"])["seed_index"] == i

    def test_snapshot_uses_step_number(self, tmp_path):
        """The step argument becomes both the column and the filename."""
        algo = _make_algo()
        algo.population[:] = self._triangle_population()

        output_dir = str(tmp_path / "run")
        os.makedirs(output_dir, exist_ok=True)
        observer = ObservabilityManager(output_dir=output_dir)

        path = algo._record_pareto_front_snapshot(observer=observer, step=7)
        assert path.endswith("pareto_fronts" + os.sep + "pareto_front_7.parquet")
        df = pd.read_parquet(path)
        assert list(df["step"]) == [7, 7, 7]
