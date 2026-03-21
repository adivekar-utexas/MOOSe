"""
Tests for the OPRO algorithm implementation (Yang et al., ICLR 2024) and the
refactored PromptTrajectory system.

Test groups:
1. Paper defaults (k=20, num_demos=3, 2 LLM roles)
2. Step 2 (Loss): numeric-only, no LLM calls
3. Step 3 (Gradient): deterministic score summary, no LLM calls
4. TrajectoryElement.ranking_key: direction-aware, weighted, lexicographic
5. PromptTrajectory: sort order, eviction, metric_priority validation
6. NumericFeedback.normalized_score + to_score_str
7. OPROOptimizer meta-prompt structure
8. E2E: full pipeline with mock LLM
"""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from prompt_moo.data_structures import (
    Batch,
    DatasetSample,
    NumericFeedback,
    PredictionResult,
    Task,
    TextGradient,
    TextualFeedback,
)
from prompt_moo.prompt_template_utils import PromptTemplate
from prompt_moo.prompt_trajectory import (
    GPOTrajectoryElement,
    OPROTrajectoryElement,
    PromptTrajectory,
    TrajectoryElement,
)

TASKS = [
    Task(task_name="fluency", task_description="Evaluate fluency",
         task_instruction="Rate fluency from 1 to 5.", gt_col="fluency"),
    Task(task_name="consistency", task_description="Evaluate consistency",
         task_instruction="Rate consistency from 1 to 5.", gt_col="consistency"),
]
SKELETON = "Evaluate the summary. Output JSON with the requested task scores."
TASK_LOSSES = {"fluency": "accuracy", "consistency": "accuracy"}
INPUT_COL_LABELS = {"machine_summary": "Summary", "text": "Source Text"}


def _make_prompt() -> PromptTemplate:
    return PromptTemplate.of(
        "multi", skeleton=SKELETON,
        instruction={t.task_name: t.task_instruction for t in TASKS}, tasks=TASKS,
    )


def _make_samples() -> List[DatasetSample]:
    return [
        DatasetSample(sample_id="s0",
                      inputs={"machine_summary": "The cat sat.", "text": "A story about a cat."},
                      ground_truths={"fluency": 4, "consistency": 5}),
        DatasetSample(sample_id="s1",
                      inputs={"machine_summary": "Dogs are great.", "text": "Dogs are loyal."},
                      ground_truths={"fluency": 3, "consistency": 2}),
    ]


def _make_predictions() -> List[PredictionResult]:
    return [
        PredictionResult(sample_id="s0", task_outputs={"fluency": 4, "consistency": 5},
                         raw_response='{"fluency": 4, "consistency": 5}'),
        PredictionResult(sample_id="s1", task_outputs={"fluency": 5, "consistency": 2},
                         raw_response='{"fluency": 5, "consistency": 2}'),
    ]


def _fb(*, task: str, metric: str, value: float, direction: str = "maximize") -> NumericFeedback:
    """Shorthand factory for NumericFeedback."""
    return NumericFeedback(
        task_name=task, metric_name=metric, value=value,
        optimization_direction=direction, aggregated_from_samples=[],
    )


# -----------------------------------------------------------------------
# 1. Paper defaults
# -----------------------------------------------------------------------

class TestOPROPaperDefaults:
    def test_k_equals_20(self):
        from prompt_moo.algorithm import OPRO
        opro = OPRO(task_llm=None, optimizer_llm=None, tasks=TASKS, steps=1,
                     batch_size=2, loss_batch_size=2, gradient_batch_size=2,
                     eval_every=1, name="t", task_losses=TASK_LOSSES)
        assert opro.k == 20

    def test_num_task_demonstrations_equals_3(self):
        from prompt_moo.algorithm import OPRO
        opro = OPRO(task_llm=None, optimizer_llm=None, tasks=TASKS, steps=1,
                     batch_size=2, loss_batch_size=2, gradient_batch_size=2,
                     eval_every=1, name="t", task_losses=TASK_LOSSES)
        assert opro.num_task_demonstrations == 3

    def test_no_gradient_or_loss_llm(self):
        from prompt_moo.algorithm import OPRO
        opro = OPRO(task_llm="task", optimizer_llm="opt", tasks=TASKS, steps=1,
                     batch_size=2, loss_batch_size=2, gradient_batch_size=2,
                     eval_every=1, name="t", task_losses=TASK_LOSSES)
        assert opro.gradient_llm is None
        assert opro.loss_llm is None

    def test_trajectory_order_worst_to_best(self):
        from prompt_moo.algorithm import OPRO
        opro = OPRO(task_llm=None, optimizer_llm=None, tasks=TASKS, steps=1,
                     batch_size=2, loss_batch_size=2, gradient_batch_size=2,
                     eval_every=1, name="t", task_losses=TASK_LOSSES)
        assert opro.trajectory.order == "worst_to_best"

    def test_trajectory_metric_priority_from_task_losses(self):
        from prompt_moo.algorithm import OPRO
        opro = OPRO(task_llm=None, optimizer_llm=None, tasks=TASKS, steps=1,
                     batch_size=2, loss_batch_size=2, gradient_batch_size=2,
                     eval_every=1, name="t", task_losses=TASK_LOSSES)
        assert opro.trajectory.metric_priority == ["accuracy"]


# -----------------------------------------------------------------------
# 2. Step 2: Loss (numeric only)
# -----------------------------------------------------------------------

class TestOPROLoss:
    def test_produces_only_numeric_feedback(self):
        from prompt_moo.loss_computer import OPROLossComputer
        lc = OPROLossComputer()
        feedbacks = lc.compute(
            predictions=_make_predictions(), ground_truths=_make_samples(),
            tasks=TASKS, prompt_template=_make_prompt(), llm_pool=None,
            loss_batch_size=10, verbosity=0,
            loss_functions={"fluency": {"metric": "accuracy"}, "consistency": {"metric": "accuracy"}},
        )
        for task, fb_list in feedbacks.items():
            for fb in fb_list:
                assert isinstance(fb, NumericFeedback)

    def test_accuracy_values(self):
        from prompt_moo.loss_computer import OPROLossComputer
        lc = OPROLossComputer()
        feedbacks = lc.compute(
            predictions=_make_predictions(), ground_truths=_make_samples(),
            tasks=TASKS, prompt_template=_make_prompt(), llm_pool=None,
            loss_batch_size=10, verbosity=0,
            loss_functions={"fluency": {"metric": "accuracy"}, "consistency": {"metric": "accuracy"}},
        )
        assert feedbacks[TASKS[0]][0].value == pytest.approx(0.5)
        assert feedbacks[TASKS[1]][0].value == pytest.approx(1.0)


# -----------------------------------------------------------------------
# 3. Step 3: Gradient (no LLM)
# -----------------------------------------------------------------------

class TestOPROGradient:
    def test_deterministic_no_llm(self):
        from prompt_moo.gradient_computer import OPROGradientComputer
        gc = OPROGradientComputer()
        feedbacks = {
            TASKS[0]: [_fb(task="fluency", metric="accuracy", value=0.5)],
            TASKS[1]: [_fb(task="consistency", metric="accuracy", value=1.0)],
        }
        grads = gc.compute(
            feedbacks=feedbacks, prompt_template=_make_prompt(), tasks=TASKS,
            llm_pool=None, gradient_batch_size=10, verbosity=0,
        )
        for task, gl in grads.items():
            assert len(gl) == 1
            assert gl[0].gradient_prompt is None


# -----------------------------------------------------------------------
# 4. TrajectoryElement.ranking_key
# -----------------------------------------------------------------------

class TestRankingKey:
    """ranking_key must be direction-aware, weighted, and lexicographic."""

    def test_maximize_higher_is_better(self):
        elem = OPROTrajectoryElement(
            instructions="x",
            numeric_scores={"t": [_fb(task="t", metric="accuracy", value=0.80)]},
            text_gradients=[],
        )
        key = elem.ranking_key(metric_priority=["accuracy"])
        assert key == (0.80,)

    def test_minimize_negated(self):
        elem = OPROTrajectoryElement(
            instructions="x",
            numeric_scores={"t": [_fb(task="t", metric="lce", value=2.5, direction="minimize")]},
            text_gradients=[],
        )
        key = elem.ranking_key(metric_priority=["lce"])
        assert key == (-2.5,)

    def test_equal_weights_by_default(self):
        elem = OPROTrajectoryElement(
            instructions="x",
            numeric_scores={
                "a": [_fb(task="a", metric="accuracy", value=0.80)],
                "b": [_fb(task="b", metric="accuracy", value=0.60)],
            },
            text_gradients=[],
        )
        key = elem.ranking_key(metric_priority=["accuracy"])
        assert key == pytest.approx((0.70,))

    def test_custom_task_weights(self):
        elem = OPROTrajectoryElement(
            instructions="x",
            numeric_scores={
                "a": [_fb(task="a", metric="accuracy", value=1.0)],
                "b": [_fb(task="b", metric="accuracy", value=0.0)],
            },
            text_gradients=[],
        )
        key = elem.ranking_key(
            metric_priority=["accuracy"],
            task_weights={"a": 0.75, "b": 0.25},
        )
        assert key == pytest.approx((0.75,))

    def test_lexicographic_multi_metric(self):
        elem = OPROTrajectoryElement(
            instructions="x",
            numeric_scores={"t": [
                _fb(task="t", metric="accuracy", value=0.70),
                _fb(task="t", metric="f1", value=0.40),
            ]},
            text_gradients=[],
        )
        key = elem.ranking_key(metric_priority=["accuracy", "f1"])
        assert key == pytest.approx((0.70, 0.40))

    def test_lexicographic_ordering(self):
        """Primary metric wins even when secondary is higher."""
        elem_a = OPROTrajectoryElement(
            instructions="a",
            numeric_scores={"t": [
                _fb(task="t", metric="accuracy", value=0.80),
                _fb(task="t", metric="f1", value=0.10),
            ]},
            text_gradients=[],
        )
        elem_b = OPROTrajectoryElement(
            instructions="b",
            numeric_scores={"t": [
                _fb(task="t", metric="accuracy", value=0.70),
                _fb(task="t", metric="f1", value=0.90),
            ]},
            text_gradients=[],
        )
        key_a = elem_a.ranking_key(metric_priority=["accuracy", "f1"])
        key_b = elem_b.ranking_key(metric_priority=["accuracy", "f1"])
        assert key_a > key_b

    def test_mixed_directions(self):
        elem = OPROTrajectoryElement(
            instructions="x",
            numeric_scores={"t": [
                _fb(task="t", metric="accuracy", value=0.80, direction="maximize"),
                _fb(task="t", metric="lce", value=0.50, direction="minimize"),
            ]},
            text_gradients=[],
        )
        key = elem.ranking_key(metric_priority=["accuracy", "lce"])
        assert key == pytest.approx((0.80, -0.50))


# -----------------------------------------------------------------------
# 5. PromptTrajectory: ordering, eviction, validation
# -----------------------------------------------------------------------

class TestPromptTrajectory:

    def _make_elems(self, scores: List[float]) -> List[OPROTrajectoryElement]:
        return [
            OPROTrajectoryElement(
                instructions=f"instr_{s}",
                numeric_scores={"t": [_fb(task="t", metric="accuracy", value=s)]},
                text_gradients=[],
            )
            for s in scores
        ]

    def test_worst_to_best(self):
        traj = PromptTrajectory(k=20, order="worst_to_best", metric_priority="accuracy")
        for elem in self._make_elems([0.70, 0.50, 0.90, 0.30]):
            traj.push(elem)
        topk = traj.get_topk()
        keys = [e.ranking_key(metric_priority=["accuracy"]) for e in topk]
        assert keys == sorted(keys)

    def test_best_to_worst(self):
        traj = PromptTrajectory(k=20, order="best_to_worst", metric_priority="accuracy")
        for elem in self._make_elems([0.70, 0.50, 0.90, 0.30]):
            traj.push(elem)
        topk = traj.get_topk()
        keys = [e.ranking_key(metric_priority=["accuracy"]) for e in topk]
        assert keys == sorted(keys, reverse=True)

    def test_eviction_keeps_best(self):
        traj = PromptTrajectory(k=3, order="worst_to_best", metric_priority="accuracy")
        for elem in self._make_elems([0.70, 0.50, 0.90, 0.30]):
            traj.push(elem)
        assert len(traj) == 3
        topk = traj.get_topk()
        values = [e.numeric_scores["t"][0].value for e in topk]
        assert 0.30 not in values, "lowest score should be evicted"
        assert 0.90 in values, "highest score should be retained"

    def test_metric_priority_as_string(self):
        traj = PromptTrajectory(k=5, order="worst_to_best", metric_priority="accuracy")
        assert traj.metric_priority == ["accuracy"]

    def test_metric_priority_as_list(self):
        traj = PromptTrajectory(k=5, order="worst_to_best", metric_priority=["accuracy", "f1"])
        assert traj.metric_priority == ["accuracy", "f1"]

    def test_task_weights_must_sum_to_1(self):
        with pytest.raises(ValueError, match="sum to 1.0"):
            PromptTrajectory(k=5, order="worst_to_best", metric_priority="accuracy",
                             task_weights={"a": 0.5, "b": 0.3})

    def test_task_weights_valid(self):
        traj = PromptTrajectory(
            k=5, order="worst_to_best", metric_priority="accuracy",
            task_weights={"a": 0.6, "b": 0.4},
        )
        assert traj.task_weights == {"a": 0.6, "b": 0.4}

    def test_push_validates_metric_priority(self):
        traj = PromptTrajectory(k=5, order="worst_to_best", metric_priority=["accuracy", "f1"])
        elem = OPROTrajectoryElement(
            instructions="x",
            numeric_scores={"t": [_fb(task="t", metric="accuracy", value=0.5)]},
            text_gradients=[],
        )
        with pytest.raises(ValueError, match="metric_priority references metrics"):
            traj.push(elem)

    def test_push_allows_matching_metrics(self):
        traj = PromptTrajectory(k=5, order="worst_to_best", metric_priority=["accuracy"])
        elem = OPROTrajectoryElement(
            instructions="x",
            numeric_scores={"t": [_fb(task="t", metric="accuracy", value=0.5)]},
            text_gradients=[],
        )
        traj.push(elem)
        assert len(traj) == 1

    def test_integer_score_display(self):
        traj = PromptTrajectory(k=5, order="worst_to_best", metric_priority="accuracy")
        traj.push(OPROTrajectoryElement(
            instructions="x",
            numeric_scores={"t": [_fb(task="t", metric="accuracy", value=0.7083)]},
            text_gradients=[],
        ))
        text = traj.get_top_k_str()
        assert "71" in text
        assert "0.7083" not in text

    def test_minimize_metric_ranking(self):
        """Elements with lower loss should rank higher (after negation)."""
        traj = PromptTrajectory(k=5, order="worst_to_best", metric_priority="lce")
        low_loss = OPROTrajectoryElement(
            instructions="good",
            numeric_scores={"t": [_fb(task="t", metric="lce", value=0.5, direction="minimize")]},
            text_gradients=[],
        )
        high_loss = OPROTrajectoryElement(
            instructions="bad",
            numeric_scores={"t": [_fb(task="t", metric="lce", value=2.0, direction="minimize")]},
            text_gradients=[],
        )
        traj.push(high_loss)
        traj.push(low_loss)
        topk = traj.get_topk()
        assert topk[-1].instructions == "good", "low loss should rank best (last in worst_to_best)"


# -----------------------------------------------------------------------
# 6. NumericFeedback
# -----------------------------------------------------------------------

class TestNumericFeedback:
    def test_normalized_score_maximize(self):
        fb = _fb(task="t", metric="accuracy", value=0.75, direction="maximize")
        assert fb.normalized_score == 0.75

    def test_normalized_score_minimize(self):
        fb = _fb(task="t", metric="lce", value=2.0, direction="minimize")
        assert fb.normalized_score == -2.0

    def test_to_score_str_accuracy(self):
        fb = _fb(task="t", metric="accuracy", value=0.7083)
        assert fb.to_score_str() == "71"

    def test_to_score_str_f1(self):
        fb = _fb(task="t", metric="f1", value=0.333)
        assert fb.to_score_str() == "33"

    def test_to_score_str_perfect(self):
        fb = _fb(task="t", metric="accuracy", value=1.0)
        assert fb.to_score_str() == "100"

    def test_to_score_str_zero(self):
        fb = _fb(task="t", metric="accuracy", value=0.0)
        assert fb.to_score_str() == "0"


# -----------------------------------------------------------------------
# 7. OPROOptimizer meta-prompt
# -----------------------------------------------------------------------

class TestOPROMetaPrompt:
    def _make_kwargs(self) -> Dict[str, Any]:
        traj = PromptTrajectory(k=20, order="worst_to_best", metric_priority="accuracy")
        traj.push(OPROTrajectoryElement(
            instructions={"fluency": "Rate carefully.", "consistency": "Check facts."},
            numeric_scores={
                "fluency": [_fb(task="fluency", metric="accuracy", value=0.50)],
                "consistency": [_fb(task="consistency", metric="accuracy", value=0.80)],
            },
            text_gradients=[],
        ))
        traj.push(OPROTrajectoryElement(
            instructions={"fluency": "Be precise.", "consistency": "Verify alignment."},
            numeric_scores={
                "fluency": [_fb(task="fluency", metric="accuracy", value=0.70)],
                "consistency": [_fb(task="consistency", metric="accuracy", value=0.90)],
            },
            text_gradients=[],
        ))
        demos = [DatasetSample(
            sample_id="demo0",
            inputs={"machine_summary": "Summary text.", "text": "Source text."},
            ground_truths={"fluency": 4, "consistency": 5},
        )]
        return {
            "trajectory": traj,
            "loss_functions": {"fluency": {"metric": "accuracy"}, "consistency": {"metric": "accuracy"}},
            "task_demonstrations": demos,
            "input_col_labels": INPUT_COL_LABELS,
        }

    def test_contains_trajectory(self):
        from prompt_moo.prompt_optimizer import OPROOptimizer
        meta = OPROOptimizer().create_meta_prompt(
            gradients={}, current_prompt=_make_prompt(), tasks=TASKS, **self._make_kwargs(),
        )
        assert "Rate carefully." in meta
        assert "Be precise." in meta

    def test_worst_first(self):
        from prompt_moo.prompt_optimizer import OPROOptimizer
        meta = OPROOptimizer().create_meta_prompt(
            gradients={}, current_prompt=_make_prompt(), tasks=TASKS, **self._make_kwargs(),
        )
        assert meta.find("Rate carefully.") < meta.find("Be precise.")

    def test_contains_exemplars(self):
        from prompt_moo.prompt_optimizer import OPROOptimizer
        meta = OPROOptimizer().create_meta_prompt(
            gradients={}, current_prompt=_make_prompt(), tasks=TASKS, **self._make_kwargs(),
        )
        assert "Exemplar" in meta
        assert "fluency: 4" in meta

    def test_no_float_scores(self):
        from prompt_moo.prompt_optimizer import OPROOptimizer
        meta = OPROOptimizer().create_meta_prompt(
            gradients={}, current_prompt=_make_prompt(), tasks=TASKS, **self._make_kwargs(),
        )
        assert "0.5000" not in meta
        assert "0.7000" not in meta

    def test_meta_instructions_quality(self):
        from prompt_moo.prompt_optimizer import OPROOptimizer
        meta = OPROOptimizer().create_meta_prompt(
            gradients={}, current_prompt=_make_prompt(), tasks=TASKS, **self._make_kwargs(),
        )
        assert "higher score" in meta.lower()
        assert "different" in meta.lower()


# -----------------------------------------------------------------------
# 8. E2E
# -----------------------------------------------------------------------

class _MockFuture:
    def __init__(self, value):
        self._value = value
    def result(self, timeout=None):
        return self._value


class _MockLLM:
    _prompt_suffix = ""
    def __init__(self, responses=None):
        self._responses = responses
        self._call_count = 0
    def call_llm_batch(self, *, prompts, verbosity=1, validator=None, **kw):
        self._call_count += 1
        if self._responses and self._call_count <= len(self._responses):
            results = [self._responses[self._call_count - 1]] * len(prompts)
        else:
            results = ['{"fluency": 3, "consistency": 4}'] * len(prompts)
        if validator is not None:
            results = [validator(r) for r in results]
        return _MockFuture(results)


class TestOPROE2E:
    def _make_dataset(self, tmp_dir):
        from prompt_moo.data_input import Dataset
        train = {
            "machine_summary": ["Cat sat.", "Dog ran.", "Bird flew.", "Fish swam."] * 2,
            "text": ["Cat.", "Dog.", "Bird.", "Fish."] * 2,
            "fluency": [4, 3, 5, 2, 4, 3, 5, 1],
            "consistency": [5, 2, 4, 3, 5, 4, 3, 2],
        }
        test = {"machine_summary": ["T1.", "T2."], "text": ["S1.", "S2."],
                "fluency": [4, 3], "consistency": [5, 2]}
        os.makedirs(os.path.join(tmp_dir, "DS"), exist_ok=True)
        pd.DataFrame(train).to_parquet(os.path.join(tmp_dir, "DS", "DS-train.parquet"))
        pd.DataFrame(test).to_parquet(os.path.join(tmp_dir, "DS", "DS-test.parquet"))

        class DS(Dataset):
            dataset_name = "DS"
            train_size = 8
            test_size = 2
            input_cols = ["machine_summary", "text"]
            gt_cols = ["fluency", "consistency"]
            input_col_labels = INPUT_COL_LABELS
            prompt_prefix = "Evaluate."
            task_output_formats = {"fluency": "1|2|3|4|5", "consistency": "1|2|3|4|5"}
            task_losses = TASK_LOSSES
            tasks: ClassVar[List[Task]] = TASKS
            @classmethod
            def setup(cls, base_dir): pass
        return DS(data_dir=tmp_dir)

    def test_e2e_runs(self):
        """E2E: OPRO trains for 2 steps and produces expected outputs.

        Validates:
        - Training completes and returns a final prompt
        - Run logs are written to disk
        - Trajectory contains the correct instructions: each element's
          instructions must be the prompt that was evaluated at that step
          (i.e., the prompt the task LLM actually saw), paired with the
          scores computed from that evaluation.
        """
        from prompt_moo.algorithm import OPRO
        from prompt_moo.config import temp_config

        initial_instr = {t.task_name: t.task_instruction for t in TASKS}
        step0_new = {"fluency": "new f", "consistency": "new c"}

        optimizer_resp = json.dumps({"instructions": step0_new})

        tmp = tempfile.mkdtemp()
        try:
            ds = self._make_dataset(tmp)
            initial_prompt = _make_prompt()
            with temp_config(substep_delay=0.0, batch_invocation_timeout=10.0):
                opro = OPRO(
                    task_llm=_MockLLM(), optimizer_llm=_MockLLM([optimizer_resp] * 10),
                    tasks=TASKS, steps=2, batch_size=2, loss_batch_size=2,
                    gradient_batch_size=2, eval_every=1, name="e2e",
                    task_losses=TASK_LOSSES, k=5, num_task_demonstrations=2, verbosity=0,
                )
                out = os.path.join(tmp, "out")
                results = opro.train(dataset=ds, initial_prompt=initial_prompt, output_dir=out)

            assert results["final_prompt"] is not None
            assert os.path.isdir(os.path.join(out, "run_logs"))

            topk = opro.trajectory.get_topk()
            assert len(topk) == 2
            stored_instructions = [e.instructions for e in topk]
            assert initial_instr in stored_instructions, (
                f"Trajectory should contain the initial prompt instructions "
                f"(evaluated at step 0), got: {stored_instructions}"
            )
            assert step0_new in stored_instructions, (
                f"Trajectory should contain step 0's optimizer output "
                f"(evaluated at step 1), got: {stored_instructions}"
            )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
