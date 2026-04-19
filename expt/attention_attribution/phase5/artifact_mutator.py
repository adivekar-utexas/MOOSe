"""Produce `optimized_prompts_padded.json` with neutral-filler-padded instructions.

Preserves the original schema byte-for-byte except for the instruction
strings. Adds a top-level `_normalized_meta` block recording the tokenizer,
target resolution strategy, filler text hash, and per-(mode, criterion)
token counts for audit.
"""

from __future__ import annotations

import copy
import hashlib
from typing import Any, Dict, Tuple


def _filler_hash(filler: str) -> str:
    return hashlib.sha256(filler.encode("utf-8")).hexdigest()[:12]


def build_padded_artifact(
    *,
    original_artifact: Dict[str, Any],
    padded_instructions: Dict[Tuple[str, str], str],
    per_mode_targets: Dict[str, int],
    original_lengths: Dict[str, Dict[str, int]],
    tokenizer_model_id: str,
    filler_text: str,
    target_strategy: str,
) -> Dict[str, Any]:
    """Splice padded instructions into a deep-copy of the original artifact.

    Args:
      original_artifact: the parsed `optimized_prompts.json` dict.
      padded_instructions: mapping `(mode, criterion) -> padded_text`.
      per_mode_targets: mapping `mode -> target_tokens_used` (one per mode;
        may be all-identical for global-max targets).
      original_lengths: mapping `mode -> criterion -> original_n_tokens`.
      tokenizer_model_id: HF id used to measure lengths (recorded in meta).
      filler_text: the exact filler string appended (recorded in meta).
      target_strategy: human-readable description (e.g. 'per-mode-max',
        'global-max', '150', 'median').
    """
    new_artifact = copy.deepcopy(original_artifact)
    missing = []

    for mode_name, entry in new_artifact.get("modes", {}).items():
        kind = entry.get("kind")
        if kind == "single_task":
            per_task = entry.get("per_task", {})
            for criterion in list(per_task.keys()):
                key = (mode_name, criterion)
                if key not in padded_instructions:
                    missing.append(key)
                    continue
                per_task[criterion]["instruction"] = padded_instructions[key]
        elif kind == "multi_task":
            instructions = entry.get("instructions", {})
            for criterion in list(instructions.keys()):
                key = (mode_name, criterion)
                if key not in padded_instructions:
                    missing.append(key)
                    continue
                instructions[criterion] = padded_instructions[key]
        else:
            raise ValueError(
                f"Mode {mode_name!r} has unknown kind {kind!r}."
            )

    if missing:
        raise ValueError(
            f"Missing padded instructions for {len(missing)} entry(s): {missing!r}"
        )

    new_artifact["_normalized_meta"] = {
        "method": "neutral_filler_padding",
        "tokenizer_model_id": tokenizer_model_id,
        "target_strategy": target_strategy,
        "per_mode_targets": dict(per_mode_targets),
        "original_lengths": {
            m: dict(pc) for m, pc in original_lengths.items()
        },
        "filler_sha256_12": _filler_hash(filler_text),
        "filler_preview": filler_text[:80],
    }
    return new_artifact
