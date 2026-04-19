"""Tests for Phase 6 (gradient LLM attention): SCC prompt labeler + classifier."""

from __future__ import annotations

import pytest

from expt.attention_attribution.phase6.output_classifier import (
    classify_sentences,
    sentence_char_ranges_to_token_positions,
    split_sentences,
)
from expt.attention_attribution.phase6.scc_prompt_labeler import (
    SCCGradientStructureError,
    build_scc_gradient_spans,
)


TASKS = ["fluency", "relevance", "coherence", "consistency"]


# --- scc_prompt_labeler --------------------------------------------------

def _make_combined_gradient_prompt(per_task_feedback: dict) -> str:
    """Mimic `_build_textgrad_combined_gradient_prompt` output."""
    feedback_parts = [
        f"Feedback for {t}:\n{fb}" for t, fb in per_task_feedback.items()
    ]
    feedback_joined = "\n\n".join(feedback_parts)
    return (
        "BACKWARD SYSTEM PROMPT\n\n"
        "You will give feedback ...\n\n"
        "<LM_SYSTEM_PROMPT>sys1</LM_SYSTEM_PROMPT>\n\n"
        "<LM_INPUT>inp1</LM_INPUT>\n\n"
        "<LM_OUTPUT>out1</LM_OUTPUT>\n\n"
        "This conversation is part of a larger system.\n\n"
        "<OBJECTIVE_FUNCTION>Your goal is to give feedback...\n\n"
        f"{feedback_joined} </OBJECTIVE_FUNCTION>\n\n"
        "We are interested ...\n\n"
        "<VARIABLE>\nfluency: X\nrelevance: Y\n</VARIABLE>\n\n"
        "Given the above history, describe how...\n"
        "Paragraph 1: ...\n"
        "Paragraph 2: ...\n"
        "Paragraph 3: ..."
    )


def test_scc_spans_tile_and_cover_all_tasks():
    feedback = {
        "fluency": "The fluency instruction needs more detail.",
        "relevance": "Relevance feedback here.",
        "coherence": "Coherence rubric should be tighter.",
        "consistency": "Consistency feedback.",
    }
    prompt = _make_combined_gradient_prompt(feedback)
    _, spans = build_scc_gradient_spans(gradient_prompt=prompt, tasks=TASKS)

    names = [sp.name for sp in spans]
    for t in TASKS:
        assert f"feedback:{t}" in names, f"Missing feedback:{t}"

    # Each feedback span should contain that task's feedback content.
    by_name = {sp.name: sp for sp in spans}
    fl = by_name["feedback:fluency"]
    fl_text = prompt[fl.char_start:fl.char_end]
    assert "more detail" in fl_text


def test_scc_missing_objective_raises():
    prompt = "BACKWARD\n\nNo objective block here."
    with pytest.raises(SCCGradientStructureError, match="<OBJECTIVE_FUNCTION>"):
        build_scc_gradient_spans(gradient_prompt=prompt, tasks=TASKS)


def test_scc_missing_task_feedback_raises():
    feedback = {"fluency": "fl", "relevance": "rel"}  # missing 2 tasks
    prompt = _make_combined_gradient_prompt(feedback)
    with pytest.raises(SCCGradientStructureError, match="missing feedback"):
        build_scc_gradient_spans(gradient_prompt=prompt, tasks=TASKS)


# --- output_classifier ---------------------------------------------------

def test_split_sentences_offsets_stable():
    text = "First sentence. Second one! Third?\nFourth line."
    sents = split_sentences(text)
    assert len(sents) == 4
    # Reconstruction preserves the original content in order.
    for s in sents:
        assert text[s.char_start:s.char_end] == s.text


def test_classify_sentences_keyword():
    text = (
        "The fluency instruction is too vague. "
        "Relevance needs more examples. "
        "This sentence mentions nothing relevant. "
        "Both fluency and coherence are unclear here."  # ambiguous
    )
    groups = classify_sentences(gradient_text=text, tasks=TASKS)
    assert len(groups["crit:fluency"]) == 1
    assert len(groups["crit:relevance"]) == 1
    assert len(groups["crit:coherence"]) == 0  # only appears in the ambiguous sentence
    assert len(groups["crit:consistency"]) == 0


def test_classify_sentences_case_insensitive():
    text = "The Fluency rubric works. FLUENCY again!"
    groups = classify_sentences(gradient_text=text, tasks=["fluency"])
    assert len(groups["crit:fluency"]) == 2


def test_sentence_char_ranges_to_token_positions():
    # Full text layout: "PROMPT " (7 chars, 1 token) + "one two three four" in response
    full_text = "PROMPT one two three four"
    response_char_start = len("PROMPT ")
    # Word-level offsets:
    offsets = []
    i, n = 0, len(full_text)
    while i < n:
        if full_text[i].isspace():
            i += 1
            continue
        j = i
        while j < n and not full_text[j].isspace():
            j += 1
        offsets.append((i, j))
        i = j
    # Target: the "two three" portion, which in RESPONSE coords is chars 4..13.
    target_ranges = [(4, 13)]  # "two three"
    positions = sentence_char_ranges_to_token_positions(
        char_ranges=target_ranges, response_char_start=response_char_start,
        offsets=offsets,
    )
    # Tokens are [PROMPT(0,6), one(7,10), two(11,14), three(15,20), four(21,25)].
    # Target range in full_text coords: 11..20 → covers two(11,14) fully and
    # three(15,20) fully. Expect tokens 2 and 3.
    assert positions == [2, 3]
