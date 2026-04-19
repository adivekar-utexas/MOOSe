"""Tokenize every per-criterion instruction in the artifact and report counts."""

from __future__ import annotations

import statistics
from typing import Any, Dict, List, Tuple


def iter_mode_criterion_instructions(
    artifact: Dict[str, Any],
) -> List[Tuple[str, str, str]]:
    """Yield `(mode_name, criterion, instruction_text)` for every entry.

    Handles both `kind == "multi_task"` and `kind == "single_task"` entries.
    """
    out: List[Tuple[str, str, str]] = []
    for mode_name, entry in artifact.get("modes", {}).items():
        kind = entry.get("kind")
        if kind == "single_task":
            per_task = entry.get("per_task", {})
            for criterion, sub in per_task.items():
                out.append((mode_name, criterion, sub["instruction"]))
        elif kind == "multi_task":
            for criterion, instr in entry.get("instructions", {}).items():
                out.append((mode_name, criterion, instr))
        else:
            raise ValueError(
                f"Mode {mode_name!r} has unknown kind {kind!r}; expected "
                f"'single_task' or 'multi_task'."
            )
    return out


def measure_instruction_lengths(
    artifact: Dict[str, Any], tokenizer
) -> Dict[str, Dict[str, int]]:
    """Return `{mode: {criterion: n_tokens}}` using the supplied tokenizer."""
    result: Dict[str, Dict[str, int]] = {}
    for mode, criterion, instr in iter_mode_criterion_instructions(artifact):
        ids = tokenizer(instr, add_special_tokens=False)["input_ids"]
        result.setdefault(mode, {})[criterion] = len(ids)
    return result


def pick_target(lengths: Dict[str, Dict[str, int]], target_spec: str) -> int:
    """Resolve a GLOBAL `--target` spec into a concrete token count.

    `target_spec`:
      - An integer string ("150", "1280") → that exact token count.
      - "median" → median across every (mode, criterion) length.
      - "global-max" → max across every (mode, criterion). Pad-only for all
        modes — no truncation anywhere.

    For per-mode-max targets (each mode uses its own max, no cross-mode
    coupling), use `pick_per_mode_target` instead.
    """
    if target_spec.isdigit():
        return int(target_spec)
    flat = [n for per_mode in lengths.values() for n in per_mode.values()]
    if not flat:
        raise ValueError("No instructions found; nothing to measure.")
    if target_spec == "median":
        return int(statistics.median(flat))
    if target_spec == "global-max":
        return int(max(flat))
    raise ValueError(
        f"--target must be an integer, 'median', 'global-max', or "
        f"'per-mode-max'. Got {target_spec!r}."
    )


def pick_per_mode_target(
    lengths: Dict[str, Dict[str, int]],
) -> Dict[str, int]:
    """Return `{mode: max_instruction_length_in_mode}` for pad-only mode.

    Using each mode's own max guarantees no truncation: every instruction
    either stays at its length (if it's the mode's longest) or gets padded.
    """
    return {mode: int(max(per_crit.values())) for mode, per_crit in lengths.items()
            if per_crit}
