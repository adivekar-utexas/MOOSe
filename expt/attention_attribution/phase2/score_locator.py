"""Locate the token positions of each criterion's score digit in the completion.

Invoked after tokenizing prompt + teacher-forced completion. For each
criterion, find the first token whose char span starts at or after the
value offset (after `"{criterion}": `). Numeric tasks: the digit token.
String tasks (e.g. WildGuard): the opening quote + first letter.

Verification: after locating a position, the decoded token(s) must match the
expected ground-truth value as a string; otherwise we fail loudly.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from prompt_moo.data_structures import DatasetSample, Task


def locate_score_positions(
    *,
    tokenizer,
    input_ids: Sequence[int],
    offsets: Sequence[Tuple[int, int]],
    completion_char_start: int,
    completion: str,
    tasks: Sequence[Task],
    sample: DatasetSample,
) -> Dict[str, int]:
    """Return `{task_name: token_index}` for the first value token per criterion.

    The returned token index points at the first content token of the value
    (e.g. the digit "4", or the opening quote of "harmful"). Attention at that
    position is what downstream extraction measures.
    """
    # Map char -> first token whose (start, end) starts AT or after that char.
    out: Dict[str, int] = {}
    for task in tasks:
        needle = f'"{task.task_name}": '
        rel = completion.find(needle)
        if rel < 0:
            raise ValueError(
                f"Task {task.task_name!r} not found in completion"
            )
        abs_value_char = completion_char_start + rel + len(needle)
        # Find the first token whose char range starts at abs_value_char.
        pos = _first_token_at(offsets, abs_value_char)
        if pos is None:
            raise ValueError(
                f"Could not locate token at char {abs_value_char} for task "
                f"{task.task_name!r}. Completion: {completion!r}"
            )
        out[task.task_name] = pos
        _verify_decodes_to(tokenizer, input_ids, pos, sample, task, completion,
                           abs_value_char=abs_value_char, offsets=offsets)
    return out


def _first_token_at(
    offsets: Sequence[Tuple[int, int]], char_pos: int
) -> int | None:
    """First token index whose char range starts at or after `char_pos` and
    overlaps it."""
    best = None
    for i, (a, b) in enumerate(offsets):
        if a <= char_pos < b:
            return i
        if a >= char_pos and best is None:
            best = i
    return best


def _verify_decodes_to(
    tokenizer, input_ids, pos, sample, task, completion, *,
    abs_value_char: int, offsets: Sequence[Tuple[int, int]]
) -> None:
    """Decode the token at `pos` (and following) to recover the value; compare
    to ground truth."""
    gt = sample.ground_truths[task.task_name]
    gt_str = str(gt).strip()
    # We don't know how many tokens the value occupies — keep going until we
    # hit a closing `,` or `}` in the completion offsets.
    end = pos
    while end < len(offsets):
        a, b = offsets[end]
        if b <= abs_value_char:
            end += 1
            continue
        if a > abs_value_char and completion[a - abs_value_char + (abs_value_char - a)]:
            pass
        end += 1
        # Stop when the char range hits punctuation that terminates the value.
        if b - abs_value_char >= 0:
            abs_slice = tokenizer.decode(list(input_ids[pos:end])) if end > pos else ""
            if any(ch in abs_slice for ch in (",", "}")):
                # Back up by one to exclude the terminator token.
                end = max(pos + 1, end - 1)
                break
    decoded = tokenizer.decode(list(input_ids[pos:end])).strip().strip(',').strip()
    # String values are quoted in JSON; unwrap a leading quote.
    decoded = decoded.lstrip('"').rstrip('"')
    if decoded != gt_str:
        # Last-chance: compare against the leading chars only (multi-token
        # integers like "42" or long strings like "harmful" may be split).
        if not decoded.startswith(gt_str) and not gt_str.startswith(decoded):
            raise AssertionError(
                f"Score token for {task.task_name!r} did not decode to "
                f"ground truth: decoded={decoded!r} gt={gt_str!r}"
            )


def score_token_indices_ordered(
    *, positions: Dict[str, int], tasks_order: Sequence[str]
) -> List[int]:
    """Return the score-token indices in the canonical task order."""
    return [positions[t] for t in tasks_order]
