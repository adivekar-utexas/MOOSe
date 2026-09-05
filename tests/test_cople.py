"""Unit tests for COPLE whole-word ranking, candidate filtering, and sampling."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from prompt_moo.algorithm import COPLE, CopleInfluentialTokens, CopleOptimizer
from prompt_moo.data_structures import NumericFeedback, Task
from prompt_moo.metrics import MAE, Accuracy
from prompt_moo.prompt_template import PromptTemplate


@pytest.fixture
def tokenizer(tmp_path: Path) -> PreTrainedTokenizerBase:
    """Create a deterministic local tokenizer through AutoTokenizer."""

    (tmp_path / "vocab.txt").write_text(
        "\n".join(
            [
                "[PAD]",
                "[UNK]",
                "[CLS]",
                "[SEP]",
                "[MASK]",
                "alpha",
                "beta",
                "gamma",
                "one",
                "two",
                "three",
                "near",
                "boundary",
                "far",
                "better",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "config.json").write_text(
        '{"model_type":"bert"}',
        encoding="utf-8",
    )
    (tmp_path / "tokenizer_config.json").write_text(
        '{"tokenizer_class":"BertTokenizer","do_lower_case":true}',
        encoding="utf-8",
    )
    return AutoTokenizer.from_pretrained(str(tmp_path), use_fast=False)


def _numeric_feedback(task_name: str, value: float) -> NumericFeedback:
    """Represent a lower-is-better proxy value as NumericFeedback."""

    return NumericFeedback(
        task_name=task_name,
        metric=MAE(value=value),
        aggregated_from_samples=[],
    )


def _tasks() -> List[Task]:
    return [
        Task(
            task_name="task_a",
            task_description="Task A",
            task_instruction="alpha beta gamma",
            gt_col="task_a",
        ),
        Task(
            task_name="task_b",
            task_description="Task B",
            task_instruction="one two three",
            gt_col="task_b",
        ),
    ]


def _prompt() -> PromptTemplate:
    tasks = _tasks()
    return PromptTemplate(
        skeleton="Evaluate the input.",
        tasks=tasks,
        instruction={task.task_name: task.task_instruction for task in tasks},
    )


def test_influential_tokens_keep_separate_heaps_and_positions(
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    prompt = _prompt()

    def evaluate_loss(candidate: PromptTemplate) -> Dict[str, NumericFeedback]:
        # The value changes by a known amount when each whole word is deleted.
        # Word deletion preserves all whitespace, so the deleted span leaves
        # its surrounding space characters behind.
        instruction_a = candidate.instruction["task_a"]
        instruction_b = candidate.instruction["task_b"]
        return {
            "task_a": _numeric_feedback(
                "task_a",
                {
                    "alpha beta gamma": 10.0,
                    " beta gamma": 7.0,
                    "alpha  gamma": 2.0,
                    "alpha beta ": 8.0,
                }[instruction_a],
            ),
            "task_b": _numeric_feedback(
                "task_b",
                {
                    "one two three": 20.0,
                    " two three": 19.0,
                    "one  three": 15.0,
                    "one two ": 17.0,
                }[instruction_b],
            ),
        }

    analyzer = CopleInfluentialTokens()
    ranked = analyzer.find_influential_tokens(
        prompt=prompt,
        tasks=_tasks(),
        evaluate_loss=evaluate_loss,
        tokenizer=tokenizer,
    )

    assert ranked == {"task_a": [1, 0, 2], "task_b": [1, 2, 0]}
    assert analyzer.influences["task_a"] == {0: 3.0, 1: 8.0, 2: 2.0}
    assert analyzer.influences["task_b"] == {0: 1.0, 1: 5.0, 2: 3.0}
    assert set(analyzer.heaps) == {"task_a", "task_b"}
    assert all(
        isinstance(item, tuple) and len(item) == 2
        for heap in analyzer.heaps.values()
        for item in heap
    )
    assert analyzer.heaps["task_a"][0] == (-8.0, 1)
    assert not hasattr(analyzer, "rank")
    assert not hasattr(analyzer, "compute")


def test_coerce_loss_requires_numeric_feedback() -> None:
    # For a maximize-oriented metric (Accuracy), a higher score must become a
    # lower loss: 2.5 -> -2.5.
    feedback = NumericFeedback(
        task_name="task_a",
        metric=Accuracy(value=2.5),
        aggregated_from_samples=[],
    )
    assert CopleInfluentialTokens._coerce_loss(feedback, task_name="task_a") == -2.5

    with pytest.raises(TypeError, match="NumericFeedback"):
        CopleInfluentialTokens._coerce_loss(2.5, task_name="task_a")  # type: ignore[arg-type]


def test_optimizer_requires_transformers_tokenizer() -> None:
    optimizer = CopleOptimizer()
    with pytest.raises(TypeError, match="Transformers tokenizer"):
        optimizer.set_tokenizer(object())  # type: ignore[arg-type]


def test_numpy_l2_distance_is_used() -> None:
    optimizer = CopleOptimizer(max_acceptable_distance=10.0)
    assert optimizer._distance_for_candidate(
        original_word="a",
        candidate="b",
        explicit_distance=None,
        max_acceptable_distance=10.0,
        embedding_fn=lambda text: np.array([0.0, 0.0]) if text == "a" else np.array([3.0, 4.0]),
    ) == pytest.approx(5.0)


def test_candidate_filtering_uses_tokenizer_and_strict_distance_bound(
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    optimizer = CopleOptimizer(
        num_model_candidates=3,
        max_acceptable_distance=1.0,
        include_original=True,
        include_deletion=False,
        candidate_generator=lambda **_: [
            ("near", 0.25),
            ("boundary", 1.0),
            ("far", 2.0),
        ],
    )
    optimizer.set_tokenizer(tokenizer)

    candidates = optimizer.generate_candidates(
        current_prompt=_prompt(),
        tasks=_tasks(),
        token_positions={"task_a": 1, "task_b": None},
    )

    assert candidates["task_a"] == ["beta", "near"]
    assert candidates["task_b"] == ["one two three"]


def test_sample_combinations_are_bounded_and_reproducible() -> None:
    choices = {"task_a": ["a0", "a1", "a2"], "task_b": ["b0", "b1", "b2", "b3"]}
    first = CopleOptimizer.sample_combinations(choices, num_candidates=5, seed=42)
    second = CopleOptimizer.sample_combinations(choices, num_candidates=5, seed=42)

    assert first == second
    assert len(first) == 5
    assert len({tuple(item.items()) for item in first}) == 5
    assert all(set(item) == set(choices) for item in first)


def test_cople_acceptance_compares_best_candidate_to_current_score() -> None:
    tasks = _tasks()
    algo = COPLE(
        task_llm=None,
        tasks=tasks,
        num_steps=2,
        batch_size=2,
        eval_every=1,
        name="test_cople",
        task_losses={task.task_name: "accuracy" for task in tasks},
        candidate_generator=lambda **_: ["better"],
        max_acceptable_distance=float("inf"),
    )

    assert algo.steps == 2
    assert algo.num_steps == 2
    assert algo.loss_batch_size == 2
    assert algo.gradient_batch_size == 2
    assert algo.optimizer_llm is None


def test_word_spans_exclude_punctuation_and_symbols() -> None:
    from prompt_moo.algorithm.cople import _word_spans

    text = 'Please identify whether "the" two sentences have the same meaning.'
    spans = _word_spans(text)

    assert [text[start:end] for start, end in spans] == [
        "Please",
        "identify",
        "whether",
        "the",
        "two",
        "sentences",
        "have",
        "the",
        "same",
        "meaning",
    ]

    # Digits count as part of a word; punctuation and quotes never do.
    numbered_text = "Rate 1-to-5 from one to five."
    assert [
        numbered_text[start:end]
        for start, end in _word_spans(numbered_text)
    ] == ["Rate", "1", "to", "5", "from", "one", "to", "five"]
    grouped_text = "1,000 (one)"
    assert [
        grouped_text[start:end]
        for start, end in _word_spans(grouped_text)
    ] == ["1", "000", "one"]
    apostrophe_text = "don't"
    assert [
        apostrophe_text[start:end]
        for start, end in _word_spans(apostrophe_text)
    ] == ["don", "t"]


def test_replace_word_preserves_whitespace_and_punctuation() -> None:
    from prompt_moo.algorithm.cople import _replace_word, _word_spans

    text = "Please identify whether the two sentences have the same meaning."
    spans = _word_spans(text)

    # Replace the whole word "identify" with "determine".
    replaced = _replace_word(text, 1, "determine", spans)
    assert replaced == (
        "Please determine whether the two sentences have the same meaning."
    )

    # Deleting a word leaves every surrounding whitespace character in place.
    deleted = _replace_word(text, 1, "", spans)
    assert deleted == (
        "Please  whether the two sentences have the same meaning."
    )


def test_generate_candidates_masks_complete_word_span(
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    prompt = _prompt()
    punctuation_instructions = {
        "task_a": 'Please "identify" whether the two sentences match.',
        "task_b": "Rate from one to five.",
    }
    prompt = _prompt_with_instruction_overrides(prompt, punctuation_instructions)

    captured: Dict[str, str] = {}

    def provider(
        masked_instruction: str,
        position: int,
        original_word: str,
        num_candidates: int,
        task_name: str,
    ) -> List[tuple]:
        captured[task_name] = masked_instruction
        assert position == 1
        assert original_word == "identify"
        assert num_candidates == 3
        return [("determine", 0.0)]

    optimizer = CopleOptimizer(
        num_model_candidates=3,
        max_acceptable_distance=float("inf"),
        include_original=False,
        include_deletion=False,
        candidate_generator=provider,
    )
    optimizer.set_tokenizer(tokenizer)

    candidates = optimizer.generate_candidates(
        current_prompt=prompt,
        tasks=_tasks(),
        token_positions={"task_a": 1, "task_b": None},
    )

    # The mask replaced exactly the word span; quotes, punctuation, and all
    # other words are untouched.
    assert captured["task_a"] == f'Please "{tokenizer.mask_token}" whether the two sentences match.'
    assert candidates["task_a"] == ["determine"]
    assert candidates["task_b"] == ["Rate from one to five."]


def test_build_candidate_prompt_splices_word_spans(
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    prompt = _prompt()
    prompt = _prompt_with_instruction_overrides(
        prompt,
        {
            "task_a": "Please identify whether the two sentences match.",
            "task_b": "Rate from one to five.",
        },
    )

    new_prompt = CopleOptimizer.build_candidate_prompt(
        current_prompt=prompt,
        token_positions={"task_a": 1, "task_b": None},
        replacements={"task_a": "determine", "task_b": "five"},
        tokenizer=tokenizer,
    )

    assert new_prompt.instruction["task_a"] == (
        "Please determine whether the two sentences match."
    )
    assert new_prompt.instruction["task_b"] == "Rate from one to five."


def _prompt_with_instruction_overrides(
    prompt: PromptTemplate,
    overrides: Dict[str, str],
) -> PromptTemplate:
    """Copy a prompt while replacing its per-task instructions."""

    instructions = dict(prompt.instruction)
    instructions.update(overrides)
    return PromptTemplate(
        skeleton=prompt.skeleton,
        tasks=[
            Task(
                task_name=task.task_name,
                task_description=task.task_description,
                task_instruction=instructions[task.task_name],
                gt_col=task.gt_col,
            )
            for task in prompt.tasks
        ],
        instruction=instructions,
        input_col_labels=prompt.input_col_labels,
        task_output_formats=prompt.task_output_formats,
        task_output_mappings=prompt.task_output_mappings,
    )
