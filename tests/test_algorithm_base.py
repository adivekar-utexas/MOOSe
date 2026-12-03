"""
Tests for base PromptAlgorithm functionality shared across all algorithms.

Covers:
- _candidate_ranking_score: direction-aware, multi-task averaging
- OPRO/GPO final prompt: best trajectory entry, ties to the latest
- num_candidates defaults per algorithm (OPRO, GPO, TextGrad, base)

Extracted from tests/test_opro.py where these tests were mixed in with
OPRO-specific tests despite testing base-class and cross-algorithm behavior.
"""

import pytest

import pandas as pd

from typing import Any, ClassVar, Dict, List

from prompt_moose.algorithm import GPO, OPRO, TextGrad
from prompt_moose.algorithm.gpo import GPOTrajectoryElement
from prompt_moose.algorithm.opro import OPROTrajectoryElement
from prompt_moose.prompt_algorithm import PromptAlgorithm
from prompt_moose.data_input import Dataset
from prompt_moose.data_structures import DatasetSample, NumericFeedback, PredictionResult, Task
from prompt_moose.loss_computer import TaskLevelLossComputer
from prompt_moose.metrics import Metric
from prompt_moose.prompt_template import PromptTemplate
from prompt_moose.task_output_spec import TaskOutputSpec


TASKS = [
    Task(
        task_name="fluency",
        task_description="Evaluate fluency",
        task_instruction="Rate from 1 to 5.",
        gt_col="fluency",
    ),
    Task(
        task_name="consistency",
        task_description="Evaluate consistency",
        task_instruction="Rate from 1 to 5.",
        gt_col="consistency",
    ),
]
TASK_LOSSES = {"fluency": "accuracy", "consistency": "accuracy"}


def _fb(
    *, task: str, metric: str, value: float, **metric_kwargs: Any
) -> NumericFeedback:
    metric_cls = Metric.get_subclass(metric)
    return NumericFeedback(
        task_name=task,
        metric=metric_cls(value=value, **metric_kwargs),
        aggregated_from_samples=[],
    )


class TestCandidateRankingScore:
    """Unit tests for PromptAlgorithm._candidate_ranking_score."""

    def test_empty_scores_returns_neg_inf(self):
        assert PromptAlgorithm._candidate_ranking_score({}) == float("-inf")

    def test_single_maximize_metric(self):
        scores = {
            TASKS[0]: [_fb(task="fluency", metric="accuracy", value=0.80)],
        }
        result = PromptAlgorithm._candidate_ranking_score(scores)
        assert result == pytest.approx(0.80)

    def test_single_minimize_metric_negated(self):
        scores = {
            TASKS[0]: [_fb(task="fluency", metric="lce", value=2.0, num_classes=5)],
        }
        result = PromptAlgorithm._candidate_ranking_score(scores)
        assert result == pytest.approx(-2.0)

    def test_multi_task_averages(self):
        scores = {
            TASKS[0]: [_fb(task="fluency", metric="accuracy", value=0.60)],
            TASKS[1]: [_fb(task="consistency", metric="accuracy", value=1.00)],
        }
        result = PromptAlgorithm._candidate_ranking_score(scores)
        assert result == pytest.approx(0.80)

    def test_multi_batch_per_task(self):
        scores = {
            TASKS[0]: [
                _fb(task="fluency", metric="accuracy", value=0.50),
                _fb(task="fluency", metric="accuracy", value=0.70),
            ],
        }
        result = PromptAlgorithm._candidate_ranking_score(scores)
        assert result == pytest.approx(0.60)

    def test_higher_accuracy_candidate_wins(self):
        scores_good = {
            TASKS[0]: [_fb(task="fluency", metric="accuracy", value=0.90)],
            TASKS[1]: [_fb(task="consistency", metric="accuracy", value=0.80)],
        }
        scores_bad = {
            TASKS[0]: [_fb(task="fluency", metric="accuracy", value=0.40)],
            TASKS[1]: [_fb(task="consistency", metric="accuracy", value=0.30)],
        }
        assert PromptAlgorithm._candidate_ranking_score(
            scores_good
        ) > PromptAlgorithm._candidate_ranking_score(scores_bad)

    def test_lower_loss_candidate_wins(self):
        scores_good = {
            TASKS[0]: [_fb(task="fluency", metric="lce", value=0.5, num_classes=5)],
        }
        scores_bad = {
            TASKS[0]: [_fb(task="fluency", metric="lce", value=3.0, num_classes=5)],
        }
        assert PromptAlgorithm._candidate_ranking_score(
            scores_good
        ) > PromptAlgorithm._candidate_ranking_score(scores_bad)


class TestTrajectoryFinalPrompt:
    """OPRO/GPO return the trajectory's best prompt (ties: latest), not the last accepted one."""

    @staticmethod
    def _algo(cls, num_candidates: int):
        kwargs: Dict[str, Any] = dict(task_llm=None, optimizer_llm=None, tasks=TASKS, steps=1,
                                      batch_size=2, name="t", task_losses=TASK_LOSSES,
                                      num_candidates=num_candidates)
        if cls is GPO:
            kwargs["trajectory_strategy"] = "importance"
        return cls(**kwargs)

    @staticmethod
    def _prompt(text: str) -> PromptTemplate:
        return PromptTemplate(skeleton="Rate.", tasks=TASKS, input_col_labels={"text": "Text"},
                              instruction={t.task_name: f"{text} {t.task_name}" for t in TASKS})

    def _push(self, algo, text: str, fluency: float, consistency: float) -> None:
        element_cls = GPOTrajectoryElement if isinstance(algo, GPO) else OPROTrajectoryElement
        algo.trajectory.push(element_cls(
            instructions=self._prompt(text).instruction,
            numeric_scores={
                "fluency": [_fb(task="fluency", metric="accuracy", value=fluency)],
                "consistency": [_fb(task="consistency", metric="accuracy", value=consistency)],
            },
        ))

    @pytest.mark.parametrize("cls", [OPRO, GPO])
    def test_returns_best_scored_entry_not_last_accepted(self, cls):
        algo = self._algo(cls, num_candidates=8)
        self._push(algo, "early best", 0.9, 0.9)
        self._push(algo, "last accepted", 0.5, 0.5)
        final = algo._get_final_prompt(self._prompt("last accepted"))
        assert final.instruction == self._prompt("early best").instruction
        assert final.skeleton == "Rate." and final.input_col_labels == {"text": "Text"}

    @pytest.mark.parametrize("cls", [OPRO, GPO])
    def test_tie_goes_to_latest_entry(self, cls):
        algo = self._algo(cls, num_candidates=8)
        self._push(algo, "older", 0.8, 0.6)
        self._push(algo, "newer", 0.6, 0.8)
        self._push(algo, "worse", 0.1, 0.1)
        assert algo._get_final_prompt(self._prompt("worse")).instruction == self._prompt("newer").instruction

    @pytest.mark.parametrize("cls", [OPRO, GPO])
    def test_single_candidate_also_uses_best_entry(self, cls):
        """Candidates are always scored on the validation set, so num_candidates=1 needs no exception."""
        algo = self._algo(cls, num_candidates=1)
        self._push(algo, "scored best", 0.9, 0.9)
        self._push(algo, "last", 0.4, 0.4)
        assert algo._get_final_prompt(self._prompt("last")).instruction == self._prompt("scored best").instruction

    @pytest.mark.parametrize("cls", [OPRO, GPO])
    def test_empty_trajectory_keeps_current_prompt(self, cls):
        current = self._prompt("only")
        assert self._algo(cls, num_candidates=8)._get_final_prompt(current) is current


class TestEmptyTaskScoredAsWorst:
    """A task with no usable prediction scores its worst value; partial rows are still dropped."""

    @staticmethod
    def _predictions(outputs: List[Dict[str, int]]) -> List[PredictionResult]:
        return [PredictionResult(sample_id=f"s{i}", prompt="p", task_outputs=o, raw_response="{}")
                for i, o in enumerate(outputs)]

    @staticmethod
    def _samples(n: int) -> List[DatasetSample]:
        return [DatasetSample(sample_id=f"s{i}", inputs={"text": "x"},
                              ground_truths={"fluency": 1, "consistency": 3}) for i in range(n)]

    def _scores(self, cls, outputs, losses=TASK_LOSSES, **dataset_attrs):
        algo = cls(task_llm=None, optimizer_llm=None, tasks=TASKS, steps=1, batch_size=len(outputs),
                   name="t", task_losses=losses)
        algo._task_output_specs = dataset_attrs.get("specs", {})
        algo._task_output_mappings = dataset_attrs.get("mappings", {})
        configs = {t.task_name: algo._build_loss_fn_config(task_name=t.task_name, use_textual=False)
                   for t in TASKS}
        feedbacks = TaskLevelLossComputer().compute(
            predictions=self._predictions(outputs), ground_truths=self._samples(len(outputs)), tasks=TASKS,
            prompt_template=TestTrajectoryFinalPrompt._prompt("p"), llm_pool=None,
            loss_batch_size=len(outputs), verbosity=0,
            loss_functions=configs,
        )
        return {t.task_name: [fb.value for fb in fbs] for t, fbs in feedbacks.items()}, feedbacks

    @pytest.mark.parametrize("cls", [OPRO, GPO])
    def test_empty_accuracy_task_scores_zero_and_lowers_ranking(self, cls):
        values, feedbacks = self._scores(cls, [{"fluency": 1}, {"fluency": 1}])
        assert values == {"fluency": [1.0], "consistency": [0.0]}
        assert PromptAlgorithm._candidate_ranking_score(feedbacks) == pytest.approx(0.5)

    @pytest.mark.parametrize("cls", [OPRO, GPO])
    def test_partial_parse_still_drops_missing_rows(self, cls):
        values, _ = self._scores(cls, [{"fluency": 1, "consistency": 3}, {"fluency": 2}])
        assert values == {"fluency": [0.5], "consistency": [1.0]}

    def test_empty_mae_task_uses_spec_range(self):
        values, _ = self._scores(OPRO, [{"fluency": 1}], losses={"fluency": "mae", "consistency": "mae"},
                                 specs={"consistency": TaskOutputSpec.ordinal_int(min_val=1, max_val=5)})
        assert values == {"fluency": [0.0], "consistency": [4.0]}

    def test_empty_mae_task_falls_back_to_mapping_codes(self):
        values, _ = self._scores(OPRO, [{"fluency": 1}], losses={"fluency": "mae", "consistency": "mae"},
                                 mappings={"consistency": {"low": 0, "mid": 1, "high": 3}})
        assert values["consistency"] == [3.0]

    def test_empty_mae_task_without_range_raises(self):
        with pytest.raises(ValueError, match="label range"):
            self._scores(OPRO, [{"fluency": 1}], losses={"fluency": "mae", "consistency": "mae"})


class TestMultiCandidateDefaults:
    """Verify num_candidates defaults per algorithm."""

    def test_opro_default_8(self):
        opro = OPRO(
            task_llm=None,
            optimizer_llm=None,
            tasks=TASKS,
            steps=1,
            batch_size=2,
            loss_batch_size=2,
            gradient_batch_size=2,
            name="t",
            task_losses=TASK_LOSSES,
        )
        assert opro.num_candidates == 8

    def test_gpo_default_8(self):
        gpo = GPO(
            task_llm=None,
            optimizer_llm=None,
            tasks=TASKS,
            steps=1,
            batch_size=2,
            loss_batch_size=2,
            gradient_batch_size=2,
            name="t",
            task_losses=TASK_LOSSES,
        )
        assert gpo.num_candidates == 8

    def test_textgrad_default_1(self):
        tg = TextGrad(
            task_llm=None,
            optimizer_llm=None,
            loss_llm=None,
            gradient_llm=None,
            tasks=TASKS,
            steps=1,
            batch_size=2,
            loss_batch_size=1,
            gradient_batch_size=1,
            name="t",
            validation_metric="accuracy",
        )
        assert tg.num_candidates == 1

    def test_base_default_1(self):
        assert PromptAlgorithm.model_fields["num_candidates"].default == 1


MOCK_TEST_SIZE = 60


class _MockEvalDataset(Dataset):
    """Minimal Dataset whose test() returns a synthetic frame (no parquet)."""

    _allow_subclass_override = True

    dataset_name: ClassVar[str] = "MockEval"
    train_size: ClassVar[int] = 4
    test_size: ClassVar[int] = MOCK_TEST_SIZE
    input_cols: ClassVar[List[str]] = ["text"]
    gt_cols: ClassVar[List[str]] = ["fluency", "consistency"]
    input_col_labels: ClassVar[Dict[str, str]] = {"text": "Text"}
    task_output_specs: ClassVar[Dict[str, TaskOutputSpec]] = {}

    @classmethod
    def setup(cls, base_dir=None, force_download=False):
        pass

    def test(self) -> pd.DataFrame:
        n = MOCK_TEST_SIZE
        return pd.DataFrame(
            {
                "text": [f"t{i}" for i in range(n)],
                "fluency": [1 + (i % 5) for i in range(n)],
                "consistency": [1 + (i % 5) for i in range(n)],
            }
        )


class _FakeLLMPool:
    """Duck-typed LLMPool returning one canned JSON response per prompt."""

    _prompt_suffix = ""

    def __init__(self) -> None:
        self.batch_sizes: List[int] = []

    def call_llm_batch(self, *, prompts: List[str], **kwargs: Any) -> Any:
        self.batch_sizes.append(len(prompts))

        class _Future:
            def result(self, **result_kwargs: Any) -> List[str]:
                return ['{"fluency": 4, "consistency": 3}'] * len(prompts)

        return _Future()


def _make_eval_algo(**overrides: Any) -> OPRO:
    kwargs: Dict[str, Any] = dict(
        task_llm=None,
        optimizer_llm=None,
        tasks=TASKS,
        steps=1,
        batch_size=8,
        loss_batch_size=8,
        gradient_batch_size=8,
        name="t",
        task_losses=TASK_LOSSES,
    )
    kwargs.update(overrides)
    algo = OPRO(**kwargs)
    algo._task_demonstrations = []
    return algo


def _eval_template() -> PromptTemplate:
    return PromptTemplate(
        skeleton="SKEL",
        instruction={"fluency": "i1", "consistency": "i2"},
        tasks=TASKS,
        input_col_labels={"text": "Text"},
    )


class TestExplicitEvaluation:
    def test_evaluate_full_when_unset(self):
        pool = _FakeLLMPool()
        algo = _make_eval_algo(task_llm=pool)
        dataset = _MockEvalDataset(data_dir=".")

        results = algo.evaluate(
            dataset=dataset, prompt=_eval_template(), step=1
        )

        assert pool.batch_sizes == [MOCK_TEST_SIZE]
        assert len(results["prompt_predictions"]) == MOCK_TEST_SIZE

    def test_full_eval_shuffle_is_step_independent(self):
        """full=True uses a fixed shuffle seed even when the training
        batch is re-sampled per step."""
        gpo = GPO(
            task_llm=None,
            optimizer_llm=None,
            tasks=TASKS,
            steps=1,
            batch_size=8,
            loss_batch_size=8,
            gradient_batch_size=8,
            name="t",
            task_losses=TASK_LOSSES,
        )
        dataset = _MockEvalDataset(data_dir=".")
        data = dataset.test()

        full_1 = gpo._sample_batch(data=data, dataset=dataset, step=1, full=True)
        full_3 = gpo._sample_batch(data=data, dataset=dataset, step=3, full=True)
        texts_1 = [s.inputs["text"] for s in full_1.samples]
        texts_3 = [s.inputs["text"] for s in full_3.samples]
        assert texts_1 == texts_3
        assert len(texts_1) == MOCK_TEST_SIZE

        # Training batches keep their per-step diversity.
        train_1 = gpo._sample_batch(data=data, dataset=dataset, step=1)
        train_2 = gpo._sample_batch(data=data, dataset=dataset, step=2)
        assert [s.inputs["text"] for s in train_1.samples] != [
            s.inputs["text"] for s in train_2.samples
        ]


# ---------------------------------------------------------------------------
# Task predictor auto-selection from the task model
# ---------------------------------------------------------------------------
from prompt_moose.task_predictor import DecisionTaskPredictor, StandardTaskPredictor, TaskPredictor


class _StampedPool:
    """Caller-built pool carrying the model stamp that LLMConfig.build() sets."""

    def __init__(self, *, model_name: str) -> None:
        self._moose_model_config = {"name": model_name, "api_key_name": "KEY"}


def _opro(**overrides: Any) -> OPRO:
    kwargs: Dict[str, Any] = dict(
        optimizer_llm=None, tasks=TASKS, steps=1, batch_size=2,
        loss_batch_size=2, gradient_batch_size=2, name="t", task_losses=TASK_LOSSES,
    )
    kwargs.update(overrides)
    return OPRO(**kwargs)


class TestTaskPredictorAutoSelection:
    def test_decision_model_selects_decision_predictor(self):
        algo = _opro(task_llm=_StampedPool(model_name="typesafe/jev-latest"))
        assert TaskPredictor.get_subclass(algo.task_predictor["name"]) is DecisionTaskPredictor

    def test_chat_model_selects_standard_predictor(self):
        algo = _opro(task_llm=_StampedPool(model_name="openai/deepseek-v4-pro-max"))
        assert TaskPredictor.get_subclass(algo.task_predictor["name"]) is StandardTaskPredictor

    def test_explicit_standard_with_decision_model_raises(self):
        with pytest.raises(ValueError, match="standard.*decision"):
            _opro(task_llm=_StampedPool(model_name="typesafe/jev-latest"), task_predictor={"name": "standard"})

    def test_explicit_decision_with_chat_model_raises(self):
        with pytest.raises(ValueError, match="decision.*standard"):
            _opro(task_llm=_StampedPool(model_name="gpt-4o-mini"), task_predictor={"name": "decision"})

    def test_explicit_alias_matching_model_is_accepted(self):
        algo = _opro(task_llm=_StampedPool(model_name="gpt-4o-mini"), task_predictor={"name": "default"})
        assert TaskPredictor.get_subclass(algo.task_predictor["name"]) is StandardTaskPredictor

    def test_unstamped_pool_honours_explicit_predictor(self):
        algo = _opro(task_llm=_FakeLLMPool(), task_predictor={"name": "decision"})
        assert TaskPredictor.get_subclass(algo.task_predictor["name"]) is DecisionTaskPredictor


class TestGEPAMutatorDecisionGuard:
    def _mutator(self, **overrides: Any):
        from prompt_moose.algorithm.gepa import GEPAMutator

        kwargs: Dict[str, Any] = dict(
            optimizer_llm=None, tasks=TASKS, loss_computer={"name": "unused"},
            gradient_computer={"name": "unused"}, prompt_optimizer={"name": "unused"},
        )
        kwargs.update(overrides)
        return GEPAMutator(**kwargs)

    def test_decision_task_model_without_loss_llm_raises(self):
        with pytest.raises(ValueError, match="loss_llm"):
            self._mutator(task_llm=_StampedPool(model_name="typesafe/jev-latest"))

    def test_decision_task_model_with_text_loss_llm_resolves_decision(self):
        mutator = self._mutator(task_llm=_StampedPool(model_name="typesafe/jev-latest"),
                                loss_llm=_StampedPool(model_name="gpt-4o-mini"))
        assert TaskPredictor.get_subclass(mutator.task_predictor["name"]) is DecisionTaskPredictor

    def test_chat_task_model_resolves_standard(self):
        mutator = self._mutator(task_llm=_StampedPool(model_name="gpt-4o-mini"))
        assert TaskPredictor.get_subclass(mutator.task_predictor["name"]) is StandardTaskPredictor
