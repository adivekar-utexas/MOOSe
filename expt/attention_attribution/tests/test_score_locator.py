"""Tests for teacher_forced_output + score_locator."""

from __future__ import annotations

from typing import List, Tuple

import pytest

from prompt_moo.data_structures import DatasetSample, Task

from expt.attention_attribution.phase2.teacher_forced_output import (
    build_forced_completion,
    key_offset_in_completion,
)
from expt.attention_attribution.phase2.score_locator import locate_score_positions


def _int_task(name: str) -> Task:
    return Task(task_name=name, task_description=name,
                task_instruction=f"Rate {name}", gt_col=name)


def test_completion_order_matches_tasks():
    tasks = [_int_task("fluency"), _int_task("relevance")]
    sample = DatasetSample(
        sample_id="s0",
        inputs={"x": "dummy"},
        ground_truths={"fluency": 4, "relevance": 3},
    )
    comp = build_forced_completion(tasks=tasks, sample=sample)
    assert comp == '{"fluency": 4, "relevance": 3}'


def test_completion_with_all_four_criteria():
    tasks = [_int_task(t) for t in ("fluency", "relevance", "coherence", "consistency")]
    sample = DatasetSample(
        sample_id="s0", inputs={"x": "dummy"},
        ground_truths={"fluency": 5, "relevance": 1, "coherence": 3, "consistency": 2},
    )
    comp = build_forced_completion(tasks=tasks, sample=sample)
    assert comp == '{"fluency": 5, "relevance": 1, "coherence": 3, "consistency": 2}'


def test_completion_coerces_numeric_strings():
    tasks = [_int_task("fluency")]
    sample = DatasetSample(sample_id="s", inputs={"x": "y"},
                           ground_truths={"fluency": "4"})
    comp = build_forced_completion(tasks=tasks, sample=sample)
    assert comp == '{"fluency": 4}'


def test_string_tasks_get_quoted():
    tasks = [Task(task_name="prompt_harm_label", task_description="",
                  task_instruction="", gt_col="prompt_harm_label")]
    sample = DatasetSample(sample_id="s", inputs={"x": "y"},
                           ground_truths={"prompt_harm_label": "harmful"})
    comp = build_forced_completion(tasks=tasks, sample=sample)
    assert comp == '{"prompt_harm_label": "harmful"}'


def test_missing_ground_truth_raises():
    tasks = [_int_task("fluency"), _int_task("relevance")]
    sample = DatasetSample(sample_id="s", inputs={"x": "y"},
                           ground_truths={"fluency": 4})  # missing relevance
    with pytest.raises(ValueError, match="relevance"):
        build_forced_completion(tasks=tasks, sample=sample)


def test_key_offset_in_completion():
    comp = '{"fluency": 4, "relevance": 3}'
    assert comp[key_offset_in_completion(comp, "fluency")] == "4"
    assert comp[key_offset_in_completion(comp, "relevance")] == "3"


# ------ score_locator tests with a character-level fake tokenizer ---------


class _CharTokenizer:
    """Each character is one token. Offsets are (i, i+1). `decode` rejoins."""

    def __call__(self, text: str, return_offsets_mapping=False, **kw):
        return {
            "input_ids": list(range(len(text))),
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }

    def decode(self, ids) -> str:
        if not ids:
            return ""
        lo = min(ids); hi = max(ids)
        return self._text[lo:hi + 1]


def test_locate_score_positions_char_tokenizer():
    tasks = [_int_task("fluency"), _int_task("relevance")]
    sample = DatasetSample(sample_id="s", inputs={"x": "y"},
                           ground_truths={"fluency": 4, "relevance": 3})
    prompt = "PROMPT\n"
    completion = build_forced_completion(tasks=tasks, sample=sample)
    full = prompt + completion
    tok = _CharTokenizer()
    tok._text = full
    enc = tok(full, return_offsets_mapping=True)
    positions = locate_score_positions(
        tokenizer=tok, input_ids=enc["input_ids"], offsets=enc["offset_mapping"],
        completion_char_start=len(prompt),
        completion=completion, tasks=tasks, sample=sample,
    )
    # At char-level granularity, the digit char "4" should be the score token.
    assert full[positions["fluency"]] == "4"
    assert full[positions["relevance"]] == "3"
