"""Unit tests for EmoPrompt aggregation modes and Pareto-front snapshots.

No LLM calls: aggregation is pure, and the pareto-front snapshot writer
only needs evaluated members plus an ObservabilityManager in a tmp dir.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, Dict, List

import pandas as pd
import pytest
import yaml

from prompt_moose.algorithm.emoprompt import (
    EmoPrompt,
    EmoPromptPopulationMember,
)
from prompt_moose.cli.eval import evaluate as evaluate_cli
from prompt_moose.data_input import Dataset
from prompt_moose.data_structures import Batch, DatasetSample, OptimizerResult, PredictionResult, Task
from prompt_moose.metrics import Accuracy
from prompt_moose.observability import ObservabilityManager
from prompt_moose.prompt_template import PromptTemplate
from prompt_moose.task_output_spec import TaskOutputSpec


TASKS = [
    Task(task_name="coh", task_description="coherence",
         task_instruction="Rate coherence", gt_col="coh"),
    Task(task_name="flu", task_description="fluency",
         task_instruction="Rate fluency", gt_col="flu"),
]


class _MockTrainDataset(Dataset):
    """Minimal Dataset so the snapshot can reconstruct train batches."""

    _allow_subclass_override = True

    dataset_name: ClassVar[str] = "MockTrain"
    train_size: ClassVar[int] = 3
    test_size: ClassVar[int] = 1
    input_cols: ClassVar[List[str]] = ["text"]
    gt_cols: ClassVar[List[str]] = ["coh", "flu"]
    input_col_labels: ClassVar[Dict[str, str]] = {"text": "Text"}
    task_output_specs: ClassVar[Dict[str, TaskOutputSpec]] = {}

    @classmethod
    def setup(cls, base_dir=None, force_download=False):
        pass


def _make_algo(**overrides: Any) -> EmoPrompt:
    kwargs: Dict[str, Any] = dict(
        name="e",
        task_llm=None,
        optimizer_llm=None,
        batch_size=4,
        tasks=TASKS,
        steps=3,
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


class TestEmptyTaskFitness:
    """A task with no usable prediction gets its fitness metric's worst value, not 0.0."""

    def _performance(self, outputs):
        from unittest.mock import Mock
        from prompt_moose.loss_computer import TaskLevelLossComputer

        algo = _make_algo(task_losses={"coh": "mae", "flu": "accuracy"})
        samples = [DatasetSample(sample_id=f"s{i}", inputs={"text": "x"}, ground_truths={"coh": 3, "flu": 1})
                   for i in range(len(outputs))]
        predictor = Mock()
        predictor.predict.return_value = [
            PredictionResult(sample_id=s.sample_id, prompt="p", task_outputs=o, raw_response="{}")
            for s, o in zip(samples, outputs)
        ]
        algo._predictor_kwargs = lambda **_: {}
        _, performance = algo._evaluate_prompt_on_batch(
            prompt=PromptTemplate(skeleton="S", instruction={"coh": "a", "flu": "b"}, tasks=TASKS),
            batch=Batch(step=1, samples=samples), predictor=predictor,
            loss_comp=TaskLevelLossComputer(), verbosity=0,
        )
        return [(m.name, m.value) for m in performance]

    def test_empty_mae_task_is_worst_not_perfect(self):
        assert self._performance([{"flu": 1}, {"flu": 1}]) == [("mae", 4.0), ("accuracy", 1.0)]

    def test_fitness_covers_every_row_when_batch_exceeds_loss_batch_size(self):
        # batch_size=4 sets loss_batch_size=4; 6 rows must still give one value over all rows.
        assert self._performance([{"coh": 3, "flu": 1}] * 5 + [{"coh": 3, "flu": 0}]) == [
            ("mae", 0.0), ("accuracy", pytest.approx(5 / 6)),
        ]

    def test_partial_rows_still_dropped(self):
        assert self._performance([{"coh": 3, "flu": 1}, {"flu": 0}]) == [("mae", 0.0), ("accuracy", 0.5)]

    def test_missing_feedback_fallback_is_worst(self):
        algo = _make_algo(task_losses={"coh": "mae", "flu": "accuracy"})
        assert algo._worst_fitness_metric("coh").value == 4.0
        assert algo._worst_fitness_metric("flu").value == 0.0


class TestFitnessOnValidationSet:
    def test_seeds_are_scored_on_the_validation_batch(self, monkeypatch):
        """Seed fitness comes from the fixed validation set, not a training batch."""
        algo = _make_algo()
        val = Batch(step=-1, samples=[DatasetSample(sample_id="val_sample0", inputs={"text": "v"},
                                                    ground_truths={"coh": 1, "flu": 0.5})])
        algo._validation_batch = val
        seen = []

        def fake_evaluate(self, *, prompt, batch, predictor, loss_comp, verbosity):
            seen.append(batch)
            return [], [Accuracy(value=1.0), Accuracy(value=1.0)]

        monkeypatch.setattr(EmoPrompt, "_evaluate_prompt_on_batch", fake_evaluate)
        monkeypatch.setattr("prompt_moose.algorithm.emoprompt.TaskPredictor.of", lambda name: None)
        monkeypatch.setattr("prompt_moose.algorithm.emoprompt.LossComputer.of", lambda name: None)
        template = PromptTemplate(skeleton="S", instruction={"coh": "a", "flu": "b"}, tasks=TASKS)
        algo._before_train(dataset=None, initial_prompt=template)
        assert seen and all(batch is val for batch in seen)


class TestMemberIds:
    def test_new_member_id_is_monotonic(self):
        """Ids come from a monotonic counter, never from positions."""
        algo = _make_algo()
        algo._next_member_id = 0
        assert [algo._new_member_id() for _ in range(4)] == [0, 1, 2, 3]
        assert algo._new_member_id() == 4
        assert algo._next_member_id == 5

    def test_children_draw_run_unique_ids(self, monkeypatch):
        """Children continue the run-wide counter instead of reusing
        len(population) + index ids."""
        from prompt_moose.data_structures import PredictionResult

        algo = _make_algo()
        template = PromptTemplate(
            skeleton="SKEL",
            instruction={"coh": "i1", "flu": "i2"},
            tasks=TASKS,
        )

        def fake_evaluate(
            self, *, prompt, batch, predictor, loss_comp, verbosity,
        ):
            return (
                [
                    PredictionResult(
                        sample_id="s0",
                        prompt="p",
                        task_outputs={"coh": 1, "flu": 0.5},
                        raw_response="{}",
                    )
                ],
                [Accuracy(value=1.0), Accuracy(value=1.0)],
            )

        monkeypatch.setattr(EmoPrompt, "_evaluate_prompt_on_batch", fake_evaluate)
        algo._next_member_id = 5  # as if five members already exist
        generated = [
            (
                {
                    "prompts": [template],
                    "decision": "mutate",
                    "parent_ids": [1],
                },
                OptimizerResult(new_prompt=template, meta_prompt="optimizer request", raw_response="optimizer response"),
            ),
            (
                {
                    "prompts": [template, template],
                    "decision": "combine",
                    "parent_ids": [2, 4],
                },
                OptimizerResult(new_prompt=template, meta_prompt="optimizer request", raw_response="optimizer response"),
            ),
        ]
        children = algo._evaluate_children(
            generated=generated,
            batch=None,
            predictor=None,
            loss_comp=None,
            step=2,
        )
        assert [c.member_id for c in children] == [5, 6]
        assert algo._next_member_id == 7
        assert children[0].metadata["parent_ids"] == [1]
        assert children[1].metadata["parent_ids"] == [2, 4]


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
        """One row per population member with prompt, per-task perf, avg perf."""
        algo = _make_algo()
        members = self._triangle_population()
        algo.population[:] = members

        output_dir = str(tmp_path / "run")
        os.makedirs(output_dir, exist_ok=True)
        observer = ObservabilityManager(output_dir=output_dir)

        path = algo._record_pareto_front_snapshot(observer=observer, step=0)
        assert os.path.normpath(path).endswith(
            os.path.join("pareto_fronts", "pareto_front_0.parquet")
        )
        assert os.path.exists(path)

        df = pd.read_parquet(path)
        assert len(df) == 3
        assert list(df["step"]) == [0, 0, 0]
        assert list(df["rank"]) == [0, 0, 0]
        assert list(df["member_id"]) == [0, 1, 2]
        assert list(df["source"]) == ["population", "population", "population"]
        assert list(df["survived"]) == [True, True, True]

        for i, row in df.iterrows():
            member = members[i]
            assert member.prompt_template.render_instructions() in row["prompt"]
            assert _as_dict(row["instructions"]) == {
                "coh": {"instructions": "i1", "criteria": {}},
                "flu": {"instructions": "i2", "criteria": {}},
            }
            system = _as_dict(row["system"])
            assert system["skeleton"] == "SKEL"
            assert system["input_col_labels"] == {}
            assert system["task_output_formats"] == {}
            assert system["task_output_mappings"] == {}
            # No batch available -> no per-sample records.
            assert list(row["train_records"]) == []
            perf = _as_dict(row["performance"])
            assert set(perf) == {"coh", "flu"}
            assert perf["coh"] == {"metric": "accuracy", "value": 1.0 - 0.5 * i}
            assert perf["flu"] == {"metric": "accuracy", "value": 0.5 * i}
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
        assert os.path.normpath(path).endswith(
            os.path.join("pareto_fronts", "pareto_front_7.parquet")
        )
        df = pd.read_parquet(path)
        assert list(df["step"]) == [7, 7, 7]

    def test_snapshot_includes_children_with_all_ranks(self, tmp_path):
        """Rows = population + children; rank covers every front (0, 1, ...)."""
        from prompt_moose.algorithm.emoprompt import EmoPromptState

        algo = _make_algo()
        population = self._triangle_population()  # (1,0), (.5,.5), (0,1)
        algo.population[:] = population
        template = population[0].prompt_template

        # Child 10 (0.9, 0.9) dominates member 1 (0.5, 0.5) and is not
        # dominated itself -> rank 0.  Child 11 (0.1, 0.1) is dominated
        # by everyone -> rank 2.  Member 1 drops to rank 1.
        children = [
            EmoPromptPopulationMember(
                member_id=10,
                prompt_template=template,
                performance_list=[
                    Accuracy(value=0.9),
                    Accuracy(value=0.9),
                ],
                metadata={"source": "child", "child_index": 1},
            ),
            EmoPromptPopulationMember(
                member_id=11,
                prompt_template=template,
                performance_list=[
                    Accuracy(value=0.1),
                    Accuracy(value=0.1),
                ],
                metadata={"source": "child", "child_index": 2},
            ),
        ]
        algo._last_children[:] = children
        algo._state = EmoPromptState(pop_size=5)

        output_dir = str(tmp_path / "run")
        os.makedirs(output_dir, exist_ok=True)
        observer = ObservabilityManager(output_dir=output_dir)

        path = algo._record_pareto_front_snapshot(observer=observer, step=1)
        df = pd.read_parquet(path)
        assert len(df) == 5  # 3 population + 2 children
        assert list(df["source"]) == [
            "population", "population", "population", "child", "child",
        ]
        assert list(df["survived"]) == [True, True, True, False, False]
        # Front 0 = (1,0), (0,1), child 10; member (0.5,0.5) is rank 1;
        # child 11 is rank 2.
        assert list(df["rank"]) == [0, 1, 0, 0, 2]
        assert list(df["member_id"]) == [0, 1, 2, 10, 11]
        # Rank-0 rows carry real crowding distances (boundaries are inf).
        assert df["crowding_distance"].notna().all()
        assert (df["crowding_distance"] > 0).all()

    def test_snapshot_deduplicates_surviving_children(self, tmp_path):
        """A child that survived truncation appears once, as a population
        row — no member id clash, and survived=True counts == population."""
        from prompt_moose.algorithm.emoprompt import EmoPromptState

        algo = _make_algo()
        population = self._triangle_population()  # (1,0), (.5,.5), (0,1)
        template = population[0].prompt_template

        # Child 10 is strong enough to survive truncation.
        child = EmoPromptPopulationMember(
            member_id=10,
            prompt_template=template,
            performance_list=[
                Accuracy(value=0.95),
                Accuracy(value=0.95),
            ],
            metadata={"source": "child", "child_index": 1},
        )
        algo._last_children[:] = [child]
        # Post-selection population: child 10 admitted, member 1 dropped.
        algo.population[:] = [population[0], population[2], child]
        algo._state = EmoPromptState(pop_size=3)

        output_dir = str(tmp_path / "run")
        os.makedirs(output_dir, exist_ok=True)
        observer = ObservabilityManager(output_dir=output_dir)

        path = algo._record_pareto_front_snapshot(observer=observer, step=1)
        df = pd.read_parquet(path)

        # One row per unique member: 3 population rows, no duplicate
        # child row for the surviving child.
        assert len(df) == 3
        assert list(df["member_id"]) == [0, 2, 10]
        assert list(df["source"]) == ["population"] * 3
        # Exactly the population rows survive — never more.
        assert list(df["survived"]) == [True, True, True]
        assert int(df["survived"].sum()) == len(algo.population)

    def test_non_dominated_fronts_eliminate_and_rerank(self):
        """Rank-0 is found by N² comparison; leftovers are re-compared
        for rank 1, and so on."""
        from prompt_moose.algorithm.emoprompt import _non_dominated_fronts

        import numpy as np

        X = np.array(
            [
                [1.0, 0.0],  # 0: rank 0
                [0.5, 0.5],  # 1: dominated by 3 -> rank 1
                [0.0, 1.0],  # 2: rank 0
                [0.9, 0.9],  # 3: rank 0
                [0.1, 0.1],  # 4: rank 2
            ]
        )
        fronts = _non_dominated_fronts(X)
        ranks = {
            row: rank for rank, front in enumerate(fronts) for row in front
        }
        assert ranks[0] == 0
        assert ranks[2] == 0
        assert ranks[3] == 0
        assert ranks[1] == 1
        assert ranks[4] == 2

    def test_snapshot_train_records_join_predictions_and_ground_truths(
        self, tmp_path,
    ):
        """Each member's validation samples (the fitness set) get inputs, the
        full rendered prompt (instruction + sample), the prediction, and the
        ground truths."""
        algo = _make_algo()
        template = PromptTemplate(
            skeleton="SKEL",
            instruction={"coh": "i1", "flu": "i2"},
            tasks=TASKS,
            input_col_labels={"text": "Text"},
        )
        train_df = pd.DataFrame(
            {
                "text": ["alpha", "beta", "gamma"],
                "coh": [1, 2, 3],
                "flu": [0.1, 0.2, 0.3],
            }
        )
        mock_dataset = _MockTrainDataset(data_dir=str(tmp_path))

        # Members are evaluated on the fixed validation set; build the
        # member's predictions in that batch order, like a real evaluation.
        batch = algo._sample_batch(data=train_df, dataset=mock_dataset, step=0)
        algo._validation_batch = batch
        text_to_values = {
            "alpha": {"coh": 1, "flu": 0.1},
            "beta": {"coh": 2, "flu": 0.2},
            "gamma": {"coh": 3, "flu": 0.3},
        }
        member = EmoPromptPopulationMember(
            member_id=0,
            prompt_template=template,
            predictions=[
                {
                    "sample_id": sample.sample_id,
                    "prompt": f"Original input including suffix: {sample.inputs['text']}",
                    "raw_response": "Original raw response",
                    "task_outputs": dict(
                        text_to_values[sample.inputs["text"]],
                    ),
                }
                for sample in batch.samples
            ],
            performance_list=[Accuracy(value=1.0), Accuracy(value=0.0)],
            metadata={"source": "initial_prompt", "seed_index": 0},
        )
        algo.population[:] = [member]

        output_dir = str(tmp_path / "run")
        os.makedirs(output_dir, exist_ok=True)
        observer = ObservabilityManager(output_dir=output_dir)

        path = algo._record_pareto_front_snapshot(
            observer=observer,
            step=0,
            train_data=train_df,
            dataset=mock_dataset,
        )
        df = pd.read_parquet(path)
        row = df.iloc[0]
        # list<struct> cells round-trip as numpy object arrays of dicts.
        records = list(row["train_records"])
        assert len(records) == len(batch.samples)
        for record, sample in zip(records, batch.samples):
            text = sample.inputs["text"]
            expected = text_to_values[text]
            assert record["sample_id"] == sample.sample_id
            assert _as_dict(record["inputs"]) == {"text": text}
            assert _as_dict(record["ground_truths"]) == expected
            assert _as_dict(record["prediction"]) == expected
            assert record["parser_error"] is None
            # The full LLM input for the sample: instruction + sample.
            assert record["prompt"] == f"Original input including suffix: {text}"
            assert record["raw_response"] == "Original raw response"
            assert text in record["prompt"]

        # Without a validation set, records degrade to predictions-only.
        algo._validation_batch = None
        path2 = algo._record_pareto_front_snapshot(observer=observer, step=0)
        df2 = pd.read_parquet(path2)
        degraded = list(df2.iloc[0]["train_records"])
        assert len(degraded) == len(batch.samples)
        for record, sample in zip(degraded, batch.samples):
            expected = text_to_values[sample.inputs["text"]]
            assert record["sample_id"] == sample.sample_id
            assert _as_dict(record["prediction"]) == expected
            assert record["inputs"] is None
            assert record["prompt"] == f"Original input including suffix: {sample.inputs['text']}"
            assert record["raw_response"] == "Original raw response"
            assert record["ground_truths"] is None

    def test_load_child_data_reads_row_from_step_parquet(self, tmp_path):
        """load_child_data(step, child_index) filters step_NNNN.parquet rows."""
        from prompt_moose.algorithm.emoprompt import EmoPromptSingleRunContext

        run_dir = tmp_path / "run"
        os.makedirs(run_dir, exist_ok=True)
        observer = ObservabilityManager(output_dir=str(run_dir))
        observer.log_step_start(1)
        observer.log_children_end(
            step=1,
            child_rows=[
                {"child_index": 1, "decision": "mutate"},
                {"child_index": 2, "decision": "combine"},
            ],
        )
        observer.log_step_end(1, write_step_parquet=False)

        ctx = EmoPromptSingleRunContext.of(
            run_dir=str(run_dir),
            dataset_config={},
        )

        df = ctx.load_child_data(step=1, child_index=2)
        assert df is not None
        assert len(df) == 1
        assert df["child_index"].iloc[0] == 2
        assert df["decision"].iloc[0] == "combine"

        # Step exists but has no such child -> empty DataFrame.
        missing = ctx.load_child_data(step=1, child_index=9)
        assert missing is not None and len(missing) == 0

        # Step file absent -> None (with a printed report).
        assert ctx.load_child_data(step=2, child_index=1) is None


class TestStructuredMetaPrompts:
    """Mutate and combine meta-prompts use the shared structured schema."""

    def _prompt(self, *, coh: str) -> PromptTemplate:
        return PromptTemplate(
            skeleton="SKEL",
            instruction={"coh": coh, "flu": "Rate fluency"},
            tasks=TASKS,
        ).with_resolved_criteria(task_output_specs={
            "coh": TaskOutputSpec.ordinal_int(min_val=1, max_val=2),
            "flu": TaskOutputSpec.float_range(min_val=0.0, max_val=1.0),
        })

    @pytest.mark.parametrize("operation, parents, index", [
        ("mutation", 1, 1), ("mutation", 1, 2), ("mutation", 1, 3), ("crossover", 2, None),
    ])
    def test_schema_lists_frozen_label_keys(self, operation: str, parents: int, index):
        from prompt_moose.algorithm.emoprompt import MUTATION_PROMPTS, EmoPromptOptimizer
        from prompt_moose.instruction_schema import FROZEN_LABELS_NOTE

        prompts: List[PromptTemplate] = [self._prompt(coh=f"Rate coherence {i}") for i in range(parents)]
        meta: str = EmoPromptOptimizer().create_meta_prompt(
            gradients={}, current_prompt=prompts[0], tasks=TASKS, operation=operation,
            mutation_prompt_index=index, child_spec={"decision": "combine", "prompts": prompts},
        )
        assert FROZEN_LABELS_NOTE in meta
        assert '"2": "one-line description of label 2"' in meta
        assert '"flu": {\n      "instructions": "improved instruction for flu",\n      "criteria": {}' in meta
        if index is not None:
            assert MUTATION_PROMPTS[index] in meta


class TestChildOperators:
    """Mutate path: 1 call with prompt #3. Combine path: crossover, then a random 1-of-3 mutation of its output."""

    class _LLM:
        def __init__(self, fail_on_call=None):
            self.prompts: List[str] = []
            self.fail_on_call = fail_on_call

        def call_llm_batch(self, *, prompts, verbosity=0, validator=None, **kwargs):
            self.prompts.extend(prompts)
            n = len(self.prompts)
            if n == self.fail_on_call:
                raise RuntimeError("optimizer failure")
            response = json.dumps({"instructions": {
                "coh": {"instructions": f"coh call {n}", "criteria": {}},
                "flu": {"instructions": f"flu call {n}", "criteria": {}},
            }})
            return SimpleNamespace(result=lambda timeout=None: [validator(response) if validator else response])

    @staticmethod
    def _parent(text: str) -> PromptTemplate:
        return PromptTemplate(skeleton="SKEL", instruction={"coh": text, "flu": "Rate fluency"}, tasks=TASKS)

    def test_mutate_path_uses_prompt_3_once(self):
        from prompt_moose.algorithm.emoprompt import MUTATION_PROMPTS, EmoPromptOptimizer

        llm = self._LLM()
        result = EmoPromptOptimizer().optimize_child(
            child_spec={"prompts": [self._parent("p")], "decision": "mutate", "parent_ids": [1]},
            llm_pool=llm, tasks=TASKS, verbosity=0,
        )
        assert len(llm.prompts) == 1 and MUTATION_PROMPTS[3] in llm.prompts[0]
        assert result.crossover is None and result.mutation_prompt_index == 3
        assert result.new_prompt.instruction["coh"].instructions == "coh call 1"

    @pytest.mark.parametrize("index", [1, 2, 3])
    def test_combine_path_mutates_crossover_output(self, monkeypatch, index):
        import prompt_moose.algorithm.emoprompt as module

        monkeypatch.setattr(module._random, "choice", lambda options: index)
        llm = self._LLM()
        result = module.EmoPromptOptimizer().optimize_child(
            child_spec={"prompts": [self._parent("a"), self._parent("b")], "decision": "combine",
                        "parent_ids": [1, 2]},
            llm_pool=llm, tasks=TASKS, verbosity=0,
        )
        assert len(llm.prompts) == 2
        assert "One prompt is:" in llm.prompts[0]
        assert module.MUTATION_PROMPTS[index] in llm.prompts[1] and "coh call 1" in llm.prompts[1]
        assert result.crossover.new_prompt.instruction["coh"].instructions == "coh call 1"
        assert result.new_prompt.instruction["coh"].instructions == "coh call 2"
        assert result.mutation_prompt_index == index

    def test_failed_mutation_after_crossover_drops_child(self):
        from prompt_moose.algorithm.emoprompt import EmoPromptOptimizer

        llm = self._LLM(fail_on_call=2)
        algo = _make_algo(optimizer_llm=llm)
        spec = {"prompts": [self._parent("a"), self._parent("b")], "decision": "combine", "parent_ids": [1, 2]}
        with pytest.warns(UserWarning, match="generation failed"):
            assert algo._generate_children(child_specs=[spec], optimizer=EmoPromptOptimizer()) == []
        assert len(llm.prompts) == 2

    def test_ledger_logs_crossover_call_and_artifact(self, tmp_path):
        from prompt_moose.algorithm.emoprompt import EmoPromptChildResult
        from prompt_moose.prompt_artifacts import list_prompt_ids

        algo = _make_algo()
        crossover = OptimizerResult(new_prompt=self._parent("crossed"), meta_prompt="cx request",
                                    raw_response="cx response")
        result = EmoPromptChildResult(new_prompt=self._parent("mutated"), meta_prompt="mut request",
                                      raw_response="mut response", crossover=crossover, mutation_prompt_index=2)
        spec = {"prompts": [self._parent("a"), self._parent("b")], "decision": "combine", "parent_ids": [1, 2]}
        observer = ObservabilityManager(output_dir=str(tmp_path), verbosity=0)
        observer.log_config({})
        observer.log_step_start(1)
        algo._last_children = []
        algo._record_child_ledgers(observer=observer, step=1, generated=[(spec, result)])
        row = pd.read_parquet(tmp_path / "run_logs" / "step_0001.parquet").iloc[0]
        assert (row["decision"], row["meta_prompt"], row["crossover_meta_prompt"]) == ("combine", "mut request", "cx request")
        assert row["crossover_raw_response"] == "cx response" and row["mutation_prompt_index"] == 2
        assert "crossed" in row["crossover_prompt"]
        ids = list_prompt_ids(tmp_path)
        assert len(ids) == 2 and Path(row["crossover_prompt_artifact"]).name.split("_id_")[1][:6] in ids

def test_optimizer_evidence_survives_failed_child_evaluation(tmp_path, monkeypatch):
    algo = _make_algo()
    template = PromptTemplate(skeleton="SKEL", instruction={"coh": "i1", "flu": "i2"}, tasks=TASKS)
    result = OptimizerResult(new_prompt=template, meta_prompt="complete optimizer request", raw_response="complete optimizer response")
    class Optimizer:
        def optimize_child(self, **kwargs):
            return result
    generated = algo._generate_children(child_specs=[{"prompts": [template], "decision": "mutate", "parent_ids": [4]}], optimizer=Optimizer())
    assert generated[0][1] == result

    def fail_evaluation(self, **kwargs):
        raise ValueError("offline evaluation failure")

    monkeypatch.setattr(EmoPrompt, "_evaluate_prompt_on_batch", fail_evaluation)
    algo._last_children = algo._evaluate_children(
        generated=generated, batch=Batch(step=1, samples=[]), predictor=None,
        loss_comp=None, step=1,
    )
    assert algo._last_children == []
    observer = ObservabilityManager(output_dir=str(tmp_path), verbosity=0)
    observer.log_config({})
    observer.log_step_start(1)
    algo._record_child_ledgers(observer=observer, step=1, generated=generated)
    row = pd.read_parquet(tmp_path / "run_logs" / "step_0001.parquet").iloc[0]
    assert row["meta_prompt"] == result.meta_prompt
    assert row["raw_response"] == result.raw_response
    assert not row["evaluated"]


def test_prediction_conversion_and_resolved_loss_context():
    prediction = PredictionResult(sample_id="s", prompt="exact suffixed input", raw_response="unparsed response", task_outputs={}, parser_error="invalid")
    entry = EmoPromptPopulationMember.predictions_from_results([prediction])[0]
    assert entry["prompt"] == prediction.prompt
    assert entry["raw_response"] == prediction.raw_response
    assert entry["parser_error"] == "invalid"
    algo = _make_algo(task_losses={"coh": "accuracy", "flu": "mae"}, fitness_metric_overrides={"coh": "f1"})
    context = algo._serialize_algorithm_context(step=2)
    assert context["loss_functions"]["coh"] == {"metric": "f1", "use_textual": False, "num_classes": 5,
                                                "score_empty_as_worst": True, "value_range": [1.0, 5.0]}
    assert context["loss_functions"]["flu"] == {"metric": "mae", "use_textual": False,
                                                "score_empty_as_worst": True, "value_range": [0.0, 1.0]}
    assert "task_demonstrations" not in context


@pytest.mark.parametrize("aggregation_mode", ["auto", "majority_vote"])
def test_final_front_manifest_reopened_evaluation(tmp_path, monkeypatch, aggregation_mode):
    from prompt_moose.algorithm.emoprompt import EmoPromptSingleRunContext
    from prompt_moose.cli._prompt_selection import resolve_prompt_ids
    from prompt_moose.runtime_config import DatasetConfig, LLMConfig
    from prompt_moose.task_predictor import TaskPredictor

    dataset_config = DatasetConfig(name="front", path={"train": str(tmp_path / "train.csv"), "test": str(tmp_path / "test.csv")},
        format="csv", val_fraction=0, tasks={
            "coh": {"task_name": "coh", "task_description": "Coherence", "gt_col": "coh", "output_spec": {"type": "ordinal_int", "min_val": 1, "max_val": 5}},
            "flu": {"task_name": "flu", "task_description": "Fluency", "gt_col": "flu", "output_spec": {"type": "float_range", "min_val": 0, "max_val": 1}}})
    for split in ("train", "test"):
        pd.DataFrame({"text": ["alpha"], "coh": [2], "flu": [0.5]}).to_csv(tmp_path / f"{split}.csv", index=False)
    algo = _make_algo(aggregation_mode=aggregation_mode)
    algo.population[:] = [EmoPromptPopulationMember(member_id=index + 10,
        prompt_template=PromptTemplate(skeleton=f"System {index}", instruction={"coh": f"coh {index}", "flu": "flu"}, tasks=TASKS, input_col_labels={"text": "Text"}),
        performance_list=[Accuracy(value=1 - index / 2), Accuracy(value=index / 2)], metadata={"source": "seed"}) for index in range(3)]
    observer = ObservabilityManager(output_dir=str(tmp_path / "run"), verbosity=0)
    observer.log_config({"algo_name": "EmoPrompt", "evaluation_settings": {"dataset": dataset_config.model_dump(mode="json"), "task_model": {"name": "offline"}, "task_predictor": {"name": "standard"}}})
    path, paths = algo._save_final_front(observer=observer, step=3)
    observer.finalize()
    manifest = yaml.safe_load(open(path, encoding="utf-8").read())
    assert Path(path).name == "pareto-front.yaml"
    assert len(paths) == len(manifest["members"]) == 3
    assert manifest["members"][0]["training_metrics"]["coh"]["direction"] == "maximize"
    assert not (tmp_path / "run" / "best_macro.yaml").exists()
    with pytest.raises(ValueError, match="use final_front"):
        resolve_prompt_ids(observer.output_dir, ["best_macro"])
    assert resolve_prompt_ids(observer.output_dir, ["final_front"]) == [entry["prompt_id"] for entry in manifest["members"]]
    calls = []
    def predict(self, batch, prompt, pool, **kwargs):
        index = int(prompt.skeleton[-1])
        calls.append(index)
        return [PredictionResult(sample_id=sample.sample_id, prompt=f"actual {index}", raw_response=f"response {index}", task_outputs={"coh": [2, 3, 2][index], "flu": [0.2, 0.5, 0.8][index]}) for sample in batch.samples]
    class Pool:
        stopped = False
        def stop(self):
            self.stopped = True
    pool = Pool()
    monkeypatch.setattr(LLMConfig, "build", lambda self: pool)
    monkeypatch.setattr(TaskPredictor.get_subclass("standard"), "predict", predict)
    reopened = EmoPromptSingleRunContext(run_dir=observer.output_dir)
    result = reopened.evaluate_final_front(["mae"], verbosity=0)
    assert calls == [0, 1, 2]
    assert pool.stopped
    assert result["predictions"]["pred_coh"].tolist() == [2]
    expected_flu = 0.5 if aggregation_mode == "auto" else 0.2
    assert result["predictions"]["pred_flu"].tolist() == [expected_flu]
    assert result["metrics"]["flu"]["mae"]["value"] == pytest.approx(abs(expected_flu - 0.5))
    assert pd.read_parquet(result["path"])["flu_mae"].tolist() == pytest.approx([abs(expected_flu - 0.5)])
    assert len(result["member_paths"]) == 3
    for index, member_path in enumerate(result["member_paths"]):
        frame = pd.read_parquet(member_path)
        assert frame["member_id"].tolist() == [index + 10]
        assert frame["raw_response"].tolist() == [f"response {index}"]
        assert frame["flu_mae"].tolist() == pytest.approx([abs([0.2, 0.5, 0.8][index] - 0.5)])
        assert result["member_metrics"][index]["flu"]["mae"]["valid_pairs"] == 1
    calls.clear()
    assert evaluate_cli(SimpleNamespace(
        run=SimpleNamespace(output_dir=observer.output_dir, verbosity=0),
        eval=SimpleNamespace(prompts=["final_front", manifest["members"][0]["prompt_id"]],
                             metrics=["mae"], size=None, seed=42),
    )) == 0
    assert calls == [0, 1, 2, 0]

    def failed_predict(self, batch, prompt, pool, **kwargs):
        return [PredictionResult(sample_id=sample.sample_id, prompt="invalid input",
                                 raw_response="invalid response", parser_error="invalid",
                                 task_outputs={"coh": 5, "flu": 1}) for sample in batch.samples]

    monkeypatch.setattr(TaskPredictor.get_subclass("standard"), "predict", failed_predict)
    caller_pool = Pool()
    failed = reopened.evaluate_final_front(["mae"], task_llm=caller_pool, verbosity=0)
    assert not caller_pool.stopped
    assert failed["metrics"]["flu"]["mae"]["value"] is None
    assert failed["metrics"]["flu"]["mae"]["valid_pairs"] == 0
    assert all(member["flu"]["mae"]["valid_pairs"] == 0 for member in failed["member_metrics"])
    assert pd.read_parquet(failed["member_paths"][0])["raw_response"].tolist() == ["invalid response"]
