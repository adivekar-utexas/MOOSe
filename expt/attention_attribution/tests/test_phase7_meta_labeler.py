"""Tests for Phase 7 (optimizer LLM attention): meta-prompt + response labelers.

No GPU / no HF model needed — we only exercise the pure-Python labelers.
"""

from __future__ import annotations

import pytest

from expt.attention_attribution.phase7.meta_prompt_labeler import (
    MetaPromptStructureError,
    build_meta_prompt_spans,
    detect_structure,
)
from expt.attention_attribution.phase7.response_labeler import (
    ResponseAlignmentError,
    align_response_to_tokens,
)


TASKS = ["fluency", "relevance", "coherence", "consistency"]


# --- meta_prompt_labeler -------------------------------------------------

def _textgrad_meta_prompt():
    """Mimic the textgrad-override meta-prompt structure."""
    return (
        "You are part of an optimization system ...\n\n"
        "<ROLE>task instructions</ROLE>\n\n"
        "<VARIABLE>\n"
        '{"fluency": "rate fluency", "relevance": "rate relevance"}\n'
        "</VARIABLE>\n\n"
        "<CONTEXT>\n"
        "<FEEDBACK>\n"
        "Feedback for task 'fluency':\n"
        "  - The fluency instruction should be more specific.\n"
        "  - Add rubric examples.\n\n"
        "---\n\n"
        "Feedback for task 'relevance':\n"
        "  - Be more concrete about what relevance means.\n\n"
        "---\n\n"
        "Feedback for task 'coherence':\n"
        "  - Tighten the coherence rubric.\n\n"
        "---\n\n"
        "Feedback for task 'consistency':\n"
        "  - Consistency instruction is too generic.\n\n"
        "</FEEDBACK>\n"
        "</CONTEXT>\n\n"
        "Improve the instructions using the feedback.\n"
        "Return ONLY a JSON object.\n"
    )


def _llm_based_meta_prompt():
    """Mimic the LLMBasedOptimizer meta-prompt structure."""
    return (
        "You are a meta-optimizer that improves prompts based on feedback.\n\n"
        "Current prompt template:\n"
        "## Instructions:\n- fluency: rate fluency\n\n"
        "Improvement suggestions:\n"
        "\nFor task 'fluency':\n- Be specific.\n- Add examples.\n"
        "\nFor task 'relevance':\n- Clarify relevance meaning.\n"
        "\nFor task 'coherence':\n- Tighten the coherence rubric.\n"
        "\nFor task 'consistency':\n- Consistency is too generic.\n"
        "\nBased on these suggestions, generate improved instructions for each task.\n"
        "Return ONLY a valid JSON object.\n"
    )


def test_detect_structure_textgrad():
    assert detect_structure(_textgrad_meta_prompt()) == "textgrad"


def test_detect_structure_llm_based():
    assert detect_structure(_llm_based_meta_prompt()) == "llm_based"


def test_detect_structure_unknown_raises():
    with pytest.raises(MetaPromptStructureError):
        detect_structure("This has neither marker.")


def test_textgrad_spans_cover_all_tasks_and_tile():
    meta = _textgrad_meta_prompt()
    _, spans = build_meta_prompt_spans(meta_prompt=meta, tasks=TASKS)
    names = [sp.name for sp in spans]
    for t in TASKS:
        assert f"gradient:{t}" in names, f"Missing gradient:{t}"
    # Each gradient span should contain the task's feedback content.
    by_name = {sp.name: sp for sp in spans}
    fluency_span = by_name["gradient:fluency"]
    fluency_text = meta[fluency_span.char_start:fluency_span.char_end]
    assert "more specific" in fluency_text
    assert "rubric examples" in fluency_text


def test_llm_based_spans_cover_all_tasks_and_tile():
    meta = _llm_based_meta_prompt()
    _, spans = build_meta_prompt_spans(meta_prompt=meta, tasks=TASKS)
    names = [sp.name for sp in spans]
    for t in TASKS:
        assert f"gradient:{t}" in names, f"Missing gradient:{t}"


def test_missing_task_raises():
    meta = _textgrad_meta_prompt()
    with pytest.raises(MetaPromptStructureError, match="does not contain"):
        build_meta_prompt_spans(
            meta_prompt=meta, tasks=TASKS + ["missing_task"],
        )


def test_empty_gradient_body_raises():
    # Construct a corrupted textgrad prompt where one task's body is empty.
    broken = (
        "<VARIABLE>\n{}\n</VARIABLE>\n"
        "<FEEDBACK>\n"
        "Feedback for task 'fluency':\n"
        "Feedback for task 'relevance':\n"  # immediately follows — empty body
        "  - something\n"
        "</FEEDBACK>\n"
    )
    with pytest.raises(MetaPromptStructureError, match="Empty gradient body"):
        build_meta_prompt_spans(meta_prompt=broken, tasks=["fluency", "relevance"])


# --- response_labeler ----------------------------------------------------

class _SimpleTokenizer:
    """Word-level tokenizer with char offsets."""

    def __call__(self, text, return_offsets_mapping=True, add_special_tokens=False):
        tokens = []
        offsets = []
        i, n = 0, len(text)
        while i < n:
            if text[i].isspace():
                i += 1
                continue
            j = i
            while j < n and not text[j].isspace():
                j += 1
            tokens.append(text[i:j])
            offsets.append((i, j))
            i = j
        return {"input_ids": list(range(len(tokens))),
                "offset_mapping": offsets}


def test_align_response_to_tokens_simple_json():
    response = (
        '{"instructions": {"fluency": "rate fluency carefully", '
        '"relevance": "rate relevance carefully", '
        '"coherence": "rate coherence carefully", '
        '"consistency": "rate consistency carefully"}}'
    )
    prompt = "PROMPT_PREFIX "
    full_text = prompt + response

    tok = _SimpleTokenizer()
    groups = align_response_to_tokens(
        full_text=full_text, response_char_start=len(prompt),
        tasks=TASKS, meta_prompt_response=response, tokenizer=tok,
    )
    for t in TASKS:
        assert t in groups
        assert len(groups[t]) > 0


def test_align_response_handles_dict_literal_style():
    # Optimizer sometimes emits str(dict) with single quotes.
    response = (
        "{'instructions': {'fluency': 'rate fluency', "
        "'relevance': 'rate relevance', 'coherence': 'rate coherence', "
        "'consistency': 'rate consistency'}}"
    )
    tok = _SimpleTokenizer()
    groups = align_response_to_tokens(
        full_text="X " + response, response_char_start=2,
        tasks=TASKS, meta_prompt_response=response, tokenizer=tok,
    )
    for t in TASKS:
        assert t in groups


def test_align_response_missing_task_raises():
    response = '{"instructions": {"fluency": "a", "relevance": "b"}}'
    tok = _SimpleTokenizer()
    with pytest.raises(ResponseAlignmentError, match="missing instructions"):
        align_response_to_tokens(
            full_text=response, response_char_start=0,
            tasks=TASKS, meta_prompt_response=response, tokenizer=tok,
        )


def test_align_response_with_duplicate_instructions():
    # Two tasks share identical instruction text — positional fallback must fire.
    response = (
        '{"instructions": {"fluency": "same text", "relevance": "other", '
        '"coherence": "same text", "consistency": "different"}}'
    )
    tok = _SimpleTokenizer()
    groups = align_response_to_tokens(
        full_text=response, response_char_start=0,
        tasks=["fluency", "relevance", "coherence", "consistency"],
        meta_prompt_response=response, tokenizer=tok,
    )
    # Both "same text" duplicates must be located at DIFFERENT positions.
    fluency_positions = groups["fluency"]
    coherence_positions = groups["coherence"]
    assert fluency_positions != coherence_positions
    assert min(coherence_positions) > max(fluency_positions)
