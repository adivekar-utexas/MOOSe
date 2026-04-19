"""Produce `optimized_prompts_normalized.json` with rewritten instructions.

Preserves the original schema byte-for-byte except for the instruction
strings. Adds a `_normalized_meta` top-level field that records the
tokenizer model id and target length for provenance.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Tuple


def build_normalized_artifact(
    *,
    original_artifact: Dict[str, Any],
    rewrites: Dict[Tuple[str, str], str],
    tokenizer_model_id: str,
    target_tokens: int,
    tolerance: int,
) -> Dict[str, Any]:
    """Return a deep-copy of `original_artifact` with rewrites spliced in.

    Args:
      original_artifact: the parsed `optimized_prompts.json` dict.
      rewrites: mapping `(mode, criterion) -> rewritten_instruction`.
      tokenizer_model_id, target_tokens, tolerance: recorded in metadata.
    """
    new_artifact = copy.deepcopy(original_artifact)
    missing = []

    for mode_name, entry in new_artifact.get("modes", {}).items():
        kind = entry.get("kind")
        if kind == "single_task":
            per_task = entry.get("per_task", {})
            for criterion in list(per_task.keys()):
                key = (mode_name, criterion)
                if key not in rewrites:
                    missing.append(key)
                    continue
                per_task[criterion]["instruction"] = rewrites[key]
                # Also mark the original token count for audit.
                per_task[criterion].setdefault(
                    "_normalized_from_instruction_tokens",
                    per_task[criterion].get("_normalized_from_instruction_tokens"),
                )
        elif kind == "multi_task":
            instructions = entry.get("instructions", {})
            for criterion in list(instructions.keys()):
                key = (mode_name, criterion)
                if key not in rewrites:
                    missing.append(key)
                    continue
                instructions[criterion] = rewrites[key]
        else:
            raise ValueError(
                f"Mode {mode_name!r} has unknown kind {kind!r}."
            )

    if missing:
        raise ValueError(
            f"Missing rewrites for {len(missing)} instruction(s): {missing!r}"
        )

    new_artifact["_normalized_meta"] = {
        "tokenizer_model_id": tokenizer_model_id,
        "target_tokens": target_tokens,
        "tolerance": tolerance,
    }
    return new_artifact
