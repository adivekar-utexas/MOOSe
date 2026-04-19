"""Sentence-level criterion labeling for gradient output text.

Simple keyword-based classifier. Splits `gradient_text` into sentences on
`.`, `!`, `?`, and `\\n`. A sentence is labeled `crit:<task>` iff the task
name appears in it exactly once (case-insensitive, word-boundary matched).

Known limitations (documented for later upgrade to `--classifier llm`):
  - Misses paraphrases that don't use the task name.
  - Skips sentences mentioning multiple criteria (ambiguous).
  - Skips sentences that mention no criteria.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


_SENT_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class Sentence:
    text: str
    char_start: int
    char_end: int


def split_sentences(text: str) -> List[Sentence]:
    """Return (text, char_start, char_end) for each sentence. Stable offsets."""
    if not text:
        return []
    out: List[Sentence] = []
    cursor = 0
    for m in _SENT_BOUNDARY_RE.finditer(text):
        end = m.start()
        if end > cursor:
            out.append(Sentence(text=text[cursor:end], char_start=cursor, char_end=end))
        cursor = m.end()
    if cursor < len(text):
        out.append(Sentence(text=text[cursor:], char_start=cursor, char_end=len(text)))
    return out


def _task_mentioned_count(sentence: str, task: str) -> int:
    pattern = re.compile(r"\b" + re.escape(task) + r"\b", flags=re.IGNORECASE)
    return len(pattern.findall(sentence))


def classify_sentences(
    *, gradient_text: str, tasks: Sequence[str],
) -> Dict[str, List[Tuple[int, int]]]:
    """Return `{crit:<task>: [(char_start, char_end), ...]}` in gradient_text coords."""
    sentences = split_sentences(gradient_text)
    buckets: Dict[str, List[Tuple[int, int]]] = {f"crit:{t}": [] for t in tasks}
    for sent in sentences:
        matching: List[str] = []
        for t in tasks:
            cnt = _task_mentioned_count(sent.text, t)
            if cnt == 1:
                matching.append(t)
            elif cnt > 1:
                matching = ["__ambiguous__"]
                break
        if len(matching) == 1 and matching[0] != "__ambiguous__":
            buckets[f"crit:{matching[0]}"].append((sent.char_start, sent.char_end))
    return buckets


def sentence_char_ranges_to_token_positions(
    *,
    char_ranges: List[Tuple[int, int]],
    response_char_start: int,
    offsets: Sequence[Tuple[int, int]],
) -> List[int]:
    """Convert a list of (response-local) char ranges to abs token positions.

    `offsets` is the offset mapping for `full_text = prompt + response`.
    `response_char_start` is `len(prompt)` — the offset where the response
    begins in `full_text`.
    """
    positions: List[int] = []
    for c_start_local, c_end_local in char_ranges:
        abs_start = c_start_local + response_char_start
        abs_end = c_end_local + response_char_start
        for tok_idx, (a, b) in enumerate(offsets):
            if a == b:
                continue
            overlap = min(b, abs_end) - max(a, abs_start)
            token_len = b - a
            if overlap > 0 and overlap >= 0.5 * token_len:
                positions.append(tok_idx)
    return sorted(set(positions))
