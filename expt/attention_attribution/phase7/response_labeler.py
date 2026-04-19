"""Align the optimizer's JSON response to per-task output-token positions.

The optimizer emits a JSON object like:
  {"instructions": {"fluency": "...", "relevance": "...", ...}}

or, from `LLMBasedOptimizer.optimize`, sometimes `str(dict)` (non-strict
JSON using single quotes). We try strict JSON first, then `ast.literal_eval`.

For each task, we locate the verbatim new-instruction string inside the
RAW untokenized response, convert the char range to absolute token
positions (relative to the full_text = meta_prompt + response), and return
`Dict[str, List[int]]` for use as `output_token_groups` in
`phase_shared.seq2seq_extractor`.
"""

from __future__ import annotations

import ast
import json
from typing import Dict, List, Optional, Sequence, Tuple


class ResponseAlignmentError(RuntimeError):
    """Raised when the response cannot be cleanly aligned to tasks."""


def _parse_instructions(response: str) -> Dict[str, str]:
    """Return {task_name: instruction_text}. Try JSON, then literal_eval."""
    # Some optimizers wrap the JSON in markdown fences or extra text —
    # attempt to find the outermost balanced braces.
    try:
        return _extract_instructions(json.loads(response))
    except (json.JSONDecodeError, ValueError):
        pass

    # Fallback: try ast.literal_eval (handles dict-strings with single quotes).
    try:
        return _extract_instructions(ast.literal_eval(response))
    except (ValueError, SyntaxError):
        pass

    # Last resort: scan for the first balanced JSON block in the response.
    start = response.find("{")
    if start != -1:
        balanced = _find_balanced_json(response, start)
        if balanced is not None:
            try:
                return _extract_instructions(json.loads(balanced))
            except (json.JSONDecodeError, ValueError):
                pass

    raise ResponseAlignmentError(
        "Could not parse optimizer response as JSON or dict literal."
    )


def _extract_instructions(obj) -> Dict[str, str]:
    if isinstance(obj, dict):
        inner = obj.get("instructions", obj)
        if isinstance(inner, dict):
            return {str(k): str(v) for k, v in inner.items()}
    raise ValueError("Parsed JSON did not contain an instructions dict.")


def _find_balanced_json(text: str, start: int) -> Optional[str]:
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def _locate_char_range(
    haystack: str, needle: str, *, start_search_at: int = 0,
) -> Optional[Tuple[int, int]]:
    """Find needle verbatim. On miss, fall back to longest-prefix match ≥20 chars."""
    idx = haystack.find(needle, start_search_at)
    if idx != -1:
        return idx, idx + len(needle)
    # Longest-prefix fallback — trim from the right until we find a match
    # or drop below 20 chars.
    for trim in range(20, len(needle) + 1):
        candidate = needle[:-trim] if trim > 0 else needle
        if len(candidate) < 20:
            break
        idx = haystack.find(candidate, start_search_at)
        if idx != -1:
            return idx, idx + len(candidate)
    return None


def align_response_to_tokens(
    *,
    full_text: str,
    response_char_start: int,
    tasks: Sequence[str],
    meta_prompt_response: str,
    tokenizer,
) -> Dict[str, List[int]]:
    """Return `{task_name: [abs_token_positions in full_text]}`.

    `full_text` = meta_prompt + meta_prompt_response. `response_char_start`
    is `len(meta_prompt)` — the offset where the response begins in
    `full_text`. `meta_prompt_response` is the original response string;
    substring searches happen against this, then offsets are shifted by
    `response_char_start` into `full_text` coordinates.
    """
    instructions = _parse_instructions(meta_prompt_response)
    missing = [t for t in tasks if t not in instructions]
    if missing:
        raise ResponseAlignmentError(
            f"Parsed response missing instructions for {missing}. "
            f"Keys present: {sorted(instructions)}."
        )

    # Detect duplicate instructions upfront — verbatim find() would collide.
    # For duplicates we fall back to JSON-key-order positional search.
    seen: Dict[str, List[str]] = {}
    for t in tasks:
        seen.setdefault(instructions[t], []).append(t)
    has_dupes = any(len(v) > 1 for v in seen.values())

    # Tokenize full_text once with offsets; we'll pluck per-task ranges.
    enc = tokenizer(full_text, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]

    char_ranges: Dict[str, Tuple[int, int]] = {}
    cursor = 0  # in meta_prompt_response coordinates
    if has_dupes:
        # Positional: walk through `tasks` in order, searching forward.
        for t in tasks:
            rng = _locate_char_range(
                meta_prompt_response, instructions[t], start_search_at=cursor,
            )
            if rng is None:
                raise ResponseAlignmentError(
                    f"Could not locate instruction for {t!r} in response "
                    f"(duplicate handling). Instruction: {instructions[t][:100]!r}"
                )
            char_ranges[t] = rng
            cursor = rng[1]
    else:
        for t in tasks:
            rng = _locate_char_range(meta_prompt_response, instructions[t])
            if rng is None:
                raise ResponseAlignmentError(
                    f"Could not locate instruction for {t!r} verbatim in "
                    f"response. Instruction: {instructions[t][:100]!r}"
                )
            char_ranges[t] = rng

    # Convert per-task char ranges (in response coords) → abs token positions
    # in full_text coords.
    out: Dict[str, List[int]] = {}
    for t, (c_start, c_end) in char_ranges.items():
        abs_start = c_start + response_char_start
        abs_end = c_end + response_char_start
        positions: List[int] = []
        for tok_idx, (a, b) in enumerate(offsets):
            if a == b:
                continue
            # Midpoint rule — if >= 50% of the token is inside the target
            # char range, attribute it to this task.
            overlap = min(b, abs_end) - max(a, abs_start)
            token_len = b - a
            if overlap > 0 and overlap >= 0.5 * token_len:
                positions.append(tok_idx)
        if not positions:
            raise ResponseAlignmentError(
                f"No tokens overlap char range for task {t!r}."
            )
        out[t] = positions
    return out
