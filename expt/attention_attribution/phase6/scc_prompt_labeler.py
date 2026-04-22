"""Span-label the SCC/CCC combined-mode gradient prompt.

The combined-mode gradient prompt is built by
`src/prompt_moo/algorithm/textgrad.py::_build_textgrad_combined_gradient_prompt`.
Structure:

  BACKWARD_SYSTEM_PROMPT
  <role description paragraph>
  <LM_SYSTEM_PROMPT>...</LM_SYSTEM_PROMPT>   -- one per seen sample
  <LM_INPUT>...</LM_INPUT>
  <LM_OUTPUT>...</LM_OUTPUT>
  ...
  <OBJECTIVE_FUNCTION>
    Your goal is to give feedback ...
    Feedback for fluency:
    <feedback_text_1>

    Feedback for relevance:
    <feedback_text_2>
    ...
  </OBJECTIVE_FUNCTION>
  <VARIABLE>...</VARIABLE>
  <trailing paragraph with paragraph-count instructions>

Key per-criterion spans we emit:
  feedback:<task_name>   — one per task inside <OBJECTIVE_FUNCTION>

Everything else is labeled but aggregated into coarse structural spans
(preamble, conversations, objective_header, variable, tail).
"""

from __future__ import annotations

import re
from typing import List, Sequence, Tuple

from expt.attention_attribution.phase2.span_labeler import Span


_OBJ_OPEN = "<OBJECTIVE_FUNCTION>"
_OBJ_CLOSE = "</OBJECTIVE_FUNCTION>"
_FEEDBACK_HEADER_RE = re.compile(r"Feedback for ([A-Za-z_][A-Za-z0-9_]*):\n")


class SCCGradientStructureError(RuntimeError):
    """Raised when the gradient prompt doesn't match the combined-mode structure."""


def _assert_char_tile(text: str, spans: List[Span]) -> None:
    covered = 0
    for sp in spans:
        if sp.char_start != covered:
            raise SCCGradientStructureError(
                f"Gap/overlap at char {covered}: next span {sp.name!r} "
                f"starts at {sp.char_start}"
            )
        if sp.char_end <= sp.char_start:
            raise SCCGradientStructureError(
                f"Non-positive span length for {sp.name!r}"
            )
        covered = sp.char_end
    if covered != len(text):
        raise SCCGradientStructureError(
            f"Spans cover {covered} chars but prompt has {len(text)}."
        )


def build_scc_gradient_spans(
    *, gradient_prompt: str, tasks: Sequence[str],
) -> Tuple[str, List[Span]]:
    """Return (gradient_prompt, labeled spans)."""
    text = gradient_prompt

    obj_open_idx = text.find(_OBJ_OPEN)
    if obj_open_idx == -1:
        raise SCCGradientStructureError(
            "Gradient prompt does not contain <OBJECTIVE_FUNCTION>. "
            "SCC labeler only supports combined-mode gradient prompts."
        )
    obj_close_idx = text.find(_OBJ_CLOSE, obj_open_idx)
    if obj_close_idx == -1:
        raise SCCGradientStructureError(
            "Gradient prompt has <OBJECTIVE_FUNCTION> but no </OBJECTIVE_FUNCTION>."
        )
    obj_body_start = obj_open_idx + len(_OBJ_OPEN)
    obj_body = text[obj_body_start:obj_close_idx]

    # Locate per-task feedback sections within the objective body.
    matches = list(_FEEDBACK_HEADER_RE.finditer(obj_body))
    if not matches:
        # Per-task gradient format: no "Feedback for X:" headers — the entire
        # objective body is a single feedback blob (from _build_textgrad_gradient_prompt).
        # Fall back: emit one coarse span covering the whole objective body.
        spans: List[Span] = []
        spans.append(Span(name="preamble", char_start=0, char_end=obj_open_idx))
        spans.append(Span(
            name="objective_open",
            char_start=obj_open_idx, char_end=obj_body_start,
        ))
        if obj_body_start < obj_close_idx:
            spans.append(Span(
                name="feedback:all_tasks",
                char_start=obj_body_start, char_end=obj_close_idx,
            ))
        tail_close = obj_close_idx + len(_OBJ_CLOSE)
        spans.append(Span(
            name="objective_close",
            char_start=obj_close_idx, char_end=tail_close,
        ))
        if tail_close < len(text):
            spans.append(Span(name="tail", char_start=tail_close, char_end=len(text)))
        _assert_char_tile(text, spans)
        return text, spans

    task_set = set(tasks)
    found_tasks = {m.group(1) for m in matches}
    missing = task_set - found_tasks
    if missing:
        raise SCCGradientStructureError(
            f"Gradient prompt missing feedback for tasks {sorted(missing)!r}. "
            f"Found: {sorted(found_tasks)!r}."
        )

    # Build spans in order (combined-gradient format with per-task headers).
    spans = []

    # 1) Preamble: everything before <OBJECTIVE_FUNCTION>.
    spans.append(Span(
        name="preamble", char_start=0, char_end=obj_open_idx,
    ))

    # 2) <OBJECTIVE_FUNCTION> opening tag.
    spans.append(Span(
        name="objective_open", char_start=obj_open_idx,
        char_end=obj_body_start,
    ))

    # 3) Before-first-feedback body (the "Your goal is to ..." preamble).
    first_match_start = obj_body_start + matches[0].start()
    if first_match_start > obj_body_start:
        spans.append(Span(
            name="objective_header",
            char_start=obj_body_start, char_end=first_match_start,
        ))

    # 4) Per-task (feedback_header:<t>, feedback:<t>) spans.
    for i, m in enumerate(matches):
        task_name = m.group(1)
        header_start_abs = obj_body_start + m.start()
        header_end_abs = obj_body_start + m.end()
        spans.append(Span(
            name=f"feedback_header:{task_name}",
            char_start=header_start_abs, char_end=header_end_abs,
        ))
        if i + 1 < len(matches):
            body_end_abs = obj_body_start + matches[i + 1].start()
        else:
            body_end_abs = obj_close_idx
        if body_end_abs <= header_end_abs:
            raise SCCGradientStructureError(
                f"Empty feedback body for task {task_name!r}."
            )
        spans.append(Span(
            name=f"feedback:{task_name}",
            char_start=header_end_abs, char_end=body_end_abs,
        ))

    # 5) </OBJECTIVE_FUNCTION> closing tag.
    spans.append(Span(
        name="objective_close",
        char_start=obj_close_idx, char_end=obj_close_idx + len(_OBJ_CLOSE),
    ))

    # 6) Tail: everything after </OBJECTIVE_FUNCTION>.
    tail_start = obj_close_idx + len(_OBJ_CLOSE)
    if tail_start < len(text):
        spans.append(Span(
            name="tail", char_start=tail_start, char_end=len(text),
        ))

    _assert_char_tile(text, spans)
    return text, spans
