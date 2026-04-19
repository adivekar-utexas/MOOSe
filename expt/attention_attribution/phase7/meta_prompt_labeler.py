"""Span-label the optimizer LLM's meta-prompt.

Two meta-prompt structures are produced by the codebase:

1. **textgrad override** (`src/prompt_moo/algorithm/textgrad.py:728`):
   Uses `<ROLE>`, `<VARIABLE>` (current instructions as JSON), and a
   `<CONTEXT>` block that wraps `<FEEDBACK>`. Inside `<FEEDBACK>`, per-task
   gradient bullets are formatted as:
   ```
   Feedback for task 'fluency':
     - <gradient_text_1>
     - <gradient_text_2>

   ---

   Feedback for task 'relevance':
     ...
   ```

2. **LLMBasedOptimizer** (`src/prompt_moo/prompt_optimizer.py:281`):
   Simpler structure. After `"Improvement suggestions:"`, per-task blocks are:
   ```
   For task 'fluency':
   - <gradient_text>
   ```

`build_meta_prompt_spans` dispatches on structural markers and emits
`gradient:<task_name>` spans over the gradient-bullet regions. Char-coverage
and token-coverage invariants mirror `phase2.span_labeler.assert_span_integrity`.
"""

from __future__ import annotations

import re
from typing import List, Sequence, Tuple

from expt.attention_attribution.phase2.span_labeler import Span


_TEXTGRAD_MARKER = "<VARIABLE>"
_LLMBASED_MARKER = "Improvement suggestions:"

# Per-task headers for each structure.
_TG_TASK_HEADER_RE = re.compile(
    r"Feedback for task '([^']+)':\n", flags=re.MULTILINE
)
_LB_TASK_HEADER_RE = re.compile(
    r"\nFor task '([^']+)':\n", flags=re.MULTILINE
)


class MetaPromptStructureError(RuntimeError):
    """Raised when the meta-prompt doesn't match any known structure."""


def detect_structure(meta_prompt: str) -> str:
    """Return 'textgrad' or 'llm_based' — fail hard on mismatch."""
    if _TEXTGRAD_MARKER in meta_prompt:
        return "textgrad"
    if _LLMBASED_MARKER in meta_prompt:
        return "llm_based"
    raise MetaPromptStructureError(
        "Meta-prompt matches neither textgrad's <VARIABLE> marker nor "
        "LLMBasedOptimizer's 'Improvement suggestions:' marker. Upstream "
        "structure may have drifted. Inspect the raw prompt and extend "
        "phase7/meta_prompt_labeler.py."
    )


def _build_textgrad_spans(meta_prompt: str, tasks: Sequence[str]) -> List[Span]:
    spans: List[Span] = []
    # Split on task headers. Each header "Feedback for task 'X':\n" starts
    # a gradient section; the section ends at the next header or at the
    # "</FEEDBACK>" / "</CONTEXT>" close.
    matches = list(_TG_TASK_HEADER_RE.finditer(meta_prompt))
    if not matches:
        raise MetaPromptStructureError(
            "textgrad meta-prompt has no 'Feedback for task' headers."
        )
    # Preamble span covers everything up to the first match.
    first = matches[0]
    if first.start() > 0:
        spans.append(Span(
            name="preamble", char_start=0, char_end=first.start(),
        ))
    # For each match, the gradient region runs from the END of the header
    # to the start of the next header (or the close of <FEEDBACK>, whichever
    # comes first). The header text itself is attributed to `gradient_header:T`.
    feedback_close = meta_prompt.find("</FEEDBACK>", first.end())
    for i, m in enumerate(matches):
        task_name = m.group(1)
        spans.append(Span(
            name=f"gradient_header:{task_name}",
            char_start=m.start(), char_end=m.end(),
        ))
        if i + 1 < len(matches):
            body_end = matches[i + 1].start()
        elif feedback_close != -1:
            body_end = feedback_close
        else:
            body_end = len(meta_prompt)
        # Require body to be non-empty — otherwise we dropped an entire task.
        if body_end <= m.end():
            raise MetaPromptStructureError(
                f"Empty gradient body for task {task_name!r}."
            )
        spans.append(Span(
            name=f"gradient:{task_name}",
            char_start=m.end(), char_end=body_end,
        ))
    # Tail span from the last body_end to end of prompt.
    last_end = spans[-1].char_end
    if last_end < len(meta_prompt):
        spans.append(Span(
            name="tail", char_start=last_end, char_end=len(meta_prompt),
        ))

    _validate_task_coverage(spans, tasks, structure_name="textgrad")
    return spans


def _build_llm_based_spans(meta_prompt: str, tasks: Sequence[str]) -> List[Span]:
    spans: List[Span] = []
    suggestions_idx = meta_prompt.index(_LLMBASED_MARKER)
    spans.append(Span(
        name="preamble", char_start=0,
        char_end=suggestions_idx,
    ))
    header_end = suggestions_idx + len(_LLMBASED_MARKER)
    spans.append(Span(
        name="suggestions_header",
        char_start=suggestions_idx, char_end=header_end,
    ))
    matches = list(_LB_TASK_HEADER_RE.finditer(meta_prompt, header_end))
    if not matches:
        raise MetaPromptStructureError(
            "LLMBased meta-prompt has no 'For task X:' headers."
        )
    # Anything between suggestions_header end and the first task header goes
    # into "between_header_and_tasks" — usually just a leading newline.
    if matches[0].start() > header_end:
        spans.append(Span(
            name="between_header_and_tasks",
            char_start=header_end, char_end=matches[0].start(),
        ))
    for i, m in enumerate(matches):
        task_name = m.group(1)
        spans.append(Span(
            name=f"gradient_header:{task_name}",
            char_start=m.start(), char_end=m.end(),
        ))
        if i + 1 < len(matches):
            body_end = matches[i + 1].start()
        else:
            # Tail: find the "Based on these suggestions" or similar marker.
            marker = meta_prompt.find("Based on these suggestions", m.end())
            body_end = marker if marker != -1 else len(meta_prompt)
        if body_end <= m.end():
            raise MetaPromptStructureError(
                f"Empty gradient body for task {task_name!r}."
            )
        spans.append(Span(
            name=f"gradient:{task_name}",
            char_start=m.end(), char_end=body_end,
        ))
    # Tail span.
    last_end = spans[-1].char_end
    if last_end < len(meta_prompt):
        spans.append(Span(
            name="tail", char_start=last_end, char_end=len(meta_prompt),
        ))

    _validate_task_coverage(spans, tasks, structure_name="llm_based")
    return spans


def _validate_task_coverage(
    spans: List[Span], tasks: Sequence[str], *, structure_name: str,
) -> None:
    task_spans_found = {
        sp.name.split(":", 1)[1]
        for sp in spans
        if sp.name.startswith("gradient:")
    }
    missing = set(tasks) - task_spans_found
    if missing:
        raise MetaPromptStructureError(
            f"[{structure_name}] meta-prompt does not contain gradient "
            f"sections for tasks {sorted(missing)!r}. Found: "
            f"{sorted(task_spans_found)!r}"
        )


def _assert_char_tile(text: str, spans: List[Span]) -> None:
    covered = 0
    for sp in spans:
        if sp.char_start != covered:
            raise MetaPromptStructureError(
                f"Gap/overlap at char {covered}: next span {sp.name!r} "
                f"starts at {sp.char_start}"
            )
        if sp.char_end <= sp.char_start:
            raise MetaPromptStructureError(
                f"Non-positive span length for {sp.name!r}"
            )
        covered = sp.char_end
    if covered != len(text):
        raise MetaPromptStructureError(
            f"Spans cover {covered} chars but meta-prompt has {len(text)}."
        )


def build_meta_prompt_spans(
    *, meta_prompt: str, tasks: Sequence[str],
) -> Tuple[str, List[Span]]:
    """Dispatch on structure and return (meta_prompt, labeled spans).

    Spans tile the meta-prompt exactly (char coverage verified).
    """
    structure = detect_structure(meta_prompt)
    if structure == "textgrad":
        spans = _build_textgrad_spans(meta_prompt, tasks)
    else:
        spans = _build_llm_based_spans(meta_prompt, tasks)
    _assert_char_tile(meta_prompt, spans)
    return meta_prompt, spans
