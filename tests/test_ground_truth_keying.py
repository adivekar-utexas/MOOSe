"""Regression tests for ground-truth keying, score display and gradient provenance."""
from types import SimpleNamespace

import pandas as pd
import pytest

from prompt_moose.data_structures import Task, TextGradient
from prompt_moose.prompt_algorithm import _task_ground_truths


def _task(name: str, column: str) -> Task:
    return Task(task_name=name, task_description=f"Rate {name}.", gt_col=column)


def _dataset(*tasks: Task) -> SimpleNamespace:
    return SimpleNamespace(gt_cols=[task.gt_col for task in tasks], tasks=list(tasks))


def test_ground_truths_are_keyed_by_task_name_when_column_differs():
    dataset = _dataset(_task("rating", "label"), _task("fluency", "fluency"))
    row = pd.Series({"label": 4, "fluency": 5})

    ground_truths = _task_ground_truths(row=row, dataset=dataset)

    # Every consumer (loss, gradient, exemplar prompts) looks up task_name.
    assert ground_truths == {"rating": 4, "fluency": 5}


def test_ground_truths_keep_columns_without_a_matching_task():
    dataset = SimpleNamespace(gt_cols=["label", "extra"], tasks=[_task("rating", "label")])
    row = pd.Series({"label": 3, "extra": "kept"})

    ground_truths = _task_ground_truths(row=row, dataset=dataset)

    # A ground-truth column with no task keeps its column name.
    assert ground_truths == {"rating": 3, "extra": "kept"}


def test_ground_truths_fall_back_to_columns_without_tasks():
    dataset = SimpleNamespace(gt_cols=["label"], tasks=[])
    row = pd.Series({"label": 2})

    assert _task_ground_truths(row=row, dataset=dataset) == {"label": 2}


def _gradient(*, text: str, prompt: str, task: str) -> TextGradient:
    return TextGradient(task_name=task, gradient_text=text, based_on_feedbacks=["s0"], gradient_prompt=prompt)


def test_identical_text_from_distinct_calls_is_not_collapsed():
    from prompt_moose.algorithm.textgrad import TextGradOptimizer

    gradients = {
        _task("fluency", "fluency"): [_gradient(text="be clearer", prompt="fluency prompt", task="fluency")],
        _task("coherence", "coherence"): [_gradient(text="be clearer", prompt="coherence prompt", task="coherence")],
    }

    text = TextGradOptimizer._format_gradients_for_meta_prompt(gradients)

    assert "Feedback for all tasks" not in text
    assert "Feedback for task 'fluency':" in text and "Feedback for task 'coherence':" in text


def test_one_combined_gradient_prints_once():
    from prompt_moose.algorithm.textgrad import TextGradOptimizer

    gradients = {
        _task("fluency", "fluency"): [_gradient(text="be clearer", prompt="combined", task="fluency")],
        _task("coherence", "coherence"): [_gradient(text="be clearer", prompt="combined", task="coherence")],
    }

    text = TextGradOptimizer._format_gradients_for_meta_prompt(gradients)

    assert text == "Feedback for all tasks:\n  - be clearer"


@pytest.mark.parametrize("value,expected", [(0.5, "0.5"), (None, "N/A")])
def test_lce_score_displays_without_num_classes(value, expected):
    from prompt_moose.cli.eval import _format_metric_value

    assert _format_metric_value(metric_name="lce", value=value) == expected


def test_task_ranges_accept_dict_keys_and_numeric_mappings():
    from prompt_moose.cli.eval import _task_value_ranges

    ranges = _task_value_ranges({"tasks": {
        "rating": {"output_spec": {"type": "ordinal_int", "min_val": 1, "max_val": 5}},
        "mapped": {"mappings": {"low": 0, "high": 2}},
    }})

    assert ranges == {"rating": (1.0, 5.0), "mapped": (0.0, 2.0)}


def test_task_ranges_reject_inverted_bounds():
    from prompt_moose.cli.eval import _task_value_ranges

    with pytest.raises(ValueError, match="invalid label range"):
        _task_value_ranges({"tasks": [{"task_name": "mae", "output_spec": {"min_val": 4, "max_val": 0}}]})
