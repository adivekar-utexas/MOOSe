"""Integrity tests for phase2.span_labeler.

These tests do not require a real transformers tokenizer. A small offset-based
fake is used for token-range tests so the package's most critical invariants
can be verified without a GPU or downloaded weights. An optional real-tokenizer
round-trip test runs only when transformers is importable and the weights are
already present locally.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import pytest

from prompt_moo.data_structures import DatasetSample, Task
from prompt_moo.prompt_template import PromptTemplate

from expt.attention_attribution.phase2.span_labeler import (
    Span,
    assert_span_integrity,
    attach_token_ranges,
    build_spans,
    criterion_instruction_spans,
)


_UNSET = object()


def _make_template(
    *,
    task_names: List[str] = None,
    instructions: dict = None,
    skeleton: str = "Evaluate the summary.",
    input_col_labels: dict = None,
    task_output_formats=_UNSET,  # sentinel: `None` would be ambiguous; `{}` is meaningful
) -> PromptTemplate:
    task_names = task_names or ["fluency", "coherence"]
    instructions = instructions or {t: f"Rate {t} 1-5." for t in task_names}
    input_col_labels = input_col_labels or {"machine_summary": "Summary",
                                            "text": "Source Text"}
    if task_output_formats is _UNSET:
        task_output_formats = {t: "1|2|3|4|5" for t in task_names}
    tasks = [Task(
        task_name=t, task_description=f"Rate {t}",
        task_instruction=instructions[t], gt_col=t,
    ) for t in task_names]
    return PromptTemplate(
        skeleton=skeleton,
        tasks=tasks,
        instruction=instructions,
        input_col_labels=input_col_labels,
        task_output_formats=task_output_formats,
    )


def _make_sample() -> DatasetSample:
    return DatasetSample(
        sample_id="s0",
        inputs={"machine_summary": "A short summary.", "text": "Full source text here."},
        ground_truths={"fluency": 4, "coherence": 3},
    )


# ---- Level 1: the reconstructed prompt must match render_task_prompt byte-for-byte ----

def test_build_spans_matches_render_task_prompt():
    tmpl = _make_template()
    sample = _make_sample()
    prompt, _spans = build_spans(template=tmpl, sample=sample)
    assert prompt == tmpl.render_task_prompt(sample=sample)


def test_build_spans_matches_with_completion_appended():
    tmpl = _make_template()
    sample = _make_sample()
    completion = '{"fluency": 4, "coherence": 3}'
    prompt, spans = build_spans(template=tmpl, sample=sample, completion=completion)
    assert prompt == tmpl.render_task_prompt(sample=sample) + completion
    # The completion span is the last one and matches the completion text exactly.
    last = spans[-1]
    assert last.name == "completion"
    assert prompt[last.char_start:last.char_end] == completion


def test_build_spans_all_four_criterion_instructions_present():
    tmpl = _make_template(
        task_names=["fluency", "relevance", "coherence", "consistency"],
        instructions={
            "fluency":     "Rate fluency 1-5.",
            "relevance":   "Rate relevance 1-5.",
            "coherence":   "Rate coherence 1-5.",
            "consistency": "Rate consistency 1-5.",
        },
        task_output_formats={
            "fluency":     "1|2|3|4|5",
            "relevance":   "1|2|3|4|5",
            "coherence":   "1|2|3|4|5",
            "consistency": "1|2|3|4|5",
        },
    )
    sample = _make_sample()
    prompt, spans = build_spans(template=tmpl, sample=sample)
    instr = criterion_instruction_spans(spans, ["fluency", "relevance",
                                                "coherence", "consistency"])
    assert [s.name for s in instr] == [
        "instr:fluency", "instr:relevance", "instr:coherence", "instr:consistency",
    ]
    # Each instruction span contents include the "- <task>: <text>" prefix.
    for sp, t in zip(instr, ["fluency", "relevance", "coherence", "consistency"]):
        seg = prompt[sp.char_start:sp.char_end]
        assert seg.startswith(f"- {t}: ")


def test_build_spans_char_coverage_is_tight():
    tmpl = _make_template()
    sample = _make_sample()
    prompt, spans = build_spans(template=tmpl, sample=sample)
    # No gaps, no overlaps, sum covers every character.
    assert sum(sp.char_len for sp in spans) == len(prompt)
    prev = 0
    for sp in spans:
        assert sp.char_start == prev
        assert sp.char_end > sp.char_start
        prev = sp.char_end
    assert prev == len(prompt)


def test_adversarial_sample_containing_instructions_header_is_not_confused():
    """Our labeler must be structure-based, not regex-based."""
    tmpl = _make_template()
    sample = DatasetSample(
        sample_id="adv",
        inputs={
            "machine_summary": "## Instructions: This is a trick.",
            "text": "The source text also says ## Instructions: blah.",
        },
        ground_truths={"fluency": 3, "coherence": 3},
    )
    prompt, spans = build_spans(template=tmpl, sample=sample)
    # Exactly ONE "instructions_header" span, not one per occurrence.
    headers = [sp for sp in spans if sp.name == "instructions_header"]
    assert len(headers) == 1
    # The sample's ## Instructions is inside an input span, not labeled as one.
    assert any(sp.name == "input:machine_summary" for sp in spans)
    assert any(sp.name == "input:text" for sp in spans)


def test_skip_output_format_when_empty():
    tmpl = _make_template(task_output_formats={})
    sample = _make_sample()
    prompt, spans = build_spans(template=tmpl, sample=sample)
    assert not any(sp.name == "output_format" for sp in spans)
    # And the rendered prompt matches the template's own output.
    assert prompt == tmpl.render_task_prompt(sample=sample)


# ---- Level 2: token-range assignment via interval-overlap ----

@dataclass(frozen=True)
class _FakeTokenizer:
    """Word-level tokenizer with trivial offsets — enough to test assignment."""
    def __call__(self, text: str, return_offsets_mapping: bool = False, **kw):
        tokens = []
        offsets = []
        i = 0
        n = len(text)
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
        return {"input_ids": list(range(len(tokens))), "offset_mapping": offsets,
                "_tokens": tokens}

    def decode(self, ids) -> str:
        # Exploit the fact that _tokens was stored on the last call; simplest
        # correct thing for the round-trip assertion is to reconstitute from
        # spans at call time. We cheat: store on self.
        return self._last_decode.get(tuple(ids), " ".join(self._last_tokens[i]
                                                          for i in ids))


def _tokenize_fake(text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Produce a word-level tokenization with byte offsets."""
    tokens: List[str] = []
    offsets: List[Tuple[int, int]] = []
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
    ids = list(range(len(tokens)))
    return ids, offsets


class _InlineDecodeTokenizer:
    """Tokenizer shim whose decode() joins back from the original text."""

    def __init__(self, text: str):
        self.text = text
        self.input_ids, self.offsets = _tokenize_fake(text)

    def decode(self, ids) -> str:
        parts = []
        for i, idx in enumerate(ids):
            start, end = self.offsets[idx]
            if i > 0:
                prev_end = self.offsets[ids[i - 1]][1]
                parts.append(self.text[prev_end:start])
            parts.append(self.text[start:end])
        return "".join(parts)


def test_attach_token_ranges_tiles_all_tokens():
    tmpl = _make_template()
    sample = _make_sample()
    prompt, spans = build_spans(template=tmpl, sample=sample)
    tok = _InlineDecodeTokenizer(prompt)
    tokened = attach_token_ranges(spans=spans, offsets=tok.offsets)
    assert tokened[0].tok_start == 0
    assert tokened[-1].tok_end == len(tok.input_ids)
    # No gaps between consecutive spans.
    for a, b in zip(tokened, tokened[1:]):
        assert a.tok_end == b.tok_start


def test_assert_span_integrity_passes_on_fake_tokenizer():
    tmpl = _make_template()
    sample = _make_sample()
    prompt, spans = build_spans(template=tmpl, sample=sample)
    tok = _InlineDecodeTokenizer(prompt)
    tokened = attach_token_ranges(spans=spans, offsets=tok.offsets)
    assert_span_integrity(prompt=prompt, spans=tokened,
                          tokenizer=tok, input_ids=tok.input_ids)


def test_assert_span_integrity_catches_token_gap():
    tmpl = _make_template()
    sample = _make_sample()
    prompt, spans = build_spans(template=tmpl, sample=sample)
    tok = _InlineDecodeTokenizer(prompt)
    tokened = attach_token_ranges(spans=spans, offsets=tok.offsets)
    # Corrupt: drop a token from one span without moving subsequent tokens.
    broken = [s for s in tokened]
    broken[0] = broken[0].with_tokens(0, max(0, tokened[0].tok_end - 1))
    with pytest.raises(AssertionError):
        assert_span_integrity(prompt=prompt, spans=broken,
                              tokenizer=tok, input_ids=tok.input_ids)


# ---- Optional live tokenizer test ----

@pytest.mark.skipif(
    True,  # skip by default; enable manually by flipping to False
    reason="Requires downloaded Qwen3 tokenizer; enable locally for end-to-end check",
)
def test_with_real_qwen_tokenizer():
    try:
        from transformers import AutoTokenizer
    except ImportError:
        pytest.skip("transformers not installed")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    tmpl = _make_template(
        task_names=["fluency", "relevance", "coherence", "consistency"],
        instructions={
            "fluency":     "Rate fluency of the summary from 1 (very poor) to 5 (excellent).",
            "relevance":   "Rate relevance from 1 (irrelevant) to 5 (highly relevant).",
            "coherence":   "Rate coherence from 1 (incoherent) to 5 (fully coherent).",
            "consistency": "Rate consistency from 1 (inconsistent) to 5 (fully consistent).",
        },
        task_output_formats={
            "fluency":     "1|2|3|4|5",
            "relevance":   "1|2|3|4|5",
            "coherence":   "1|2|3|4|5",
            "consistency": "1|2|3|4|5",
        },
    )
    sample = _make_sample()
    prompt, spans = build_spans(template=tmpl, sample=sample,
                                 completion='{"fluency": 4, "relevance": 3, '
                                            '"coherence": 5, "consistency": 2}')
    enc = tok(prompt, return_offsets_mapping=True, add_special_tokens=False)
    tokened = attach_token_ranges(spans=spans, offsets=enc["offset_mapping"])
    assert_span_integrity(prompt=prompt, spans=tokened,
                          tokenizer=tok, input_ids=enc["input_ids"])
