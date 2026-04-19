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
    """Resolve the `--target` spec into a concrete token count.

    `target_spec` is either an int-as-string or the string "median".
    """
    if target_spec.isdigit():
        return int(target_spec)
    if target_spec != "median":
        raise ValueError(
            f"--target must be an integer or 'median', got {target_spec!r}."
        )
    flat = [n for per_mode in lengths.values() for n in per_mode.values()]
    if not flat:
        raise ValueError("No instructions found; nothing to measure.")
    return int(statistics.median(flat))
