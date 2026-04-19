"""Neutral-filler padding — deterministic, content-preserving length equalization.

Replaces LLM-based paraphrasing with a principled intervention: every
original instruction is kept byte-for-byte unchanged; shorter instructions
are padded with a fixed, semantically-neutral filler string until they
reach a uniform target length.

**Why this is the right instrument for the length-asymmetry causal test:**
  - Original content is preserved 100% — no paraphrase-induced meaning drift.
  - Deterministic and byte-reproducible across runs (same input → same output).
  - Isolates length as the sole manipulated variable.
  - No meaning-preservation validator needed — the original text is verbatim,
    the filler is fixed and criterion-neutral.

**Filler design:** generic scoring boilerplate that mentions no specific
criterion, rubric element, or score direction. Adds tokens without
introducing criterion-differential signal that would confound the
attention-routing measurement. The filler is appended at the end of the
original instruction; a single leading space ensures clean word-boundary
concatenation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


# Neutral scoring boilerplate. Short, generic, makes no criterion-specific
# claims. Repeated as needed to hit the target token length.
DEFAULT_FILLER = (
    " Apply the rubric consistently. Weight each relevant factor fairly. "
    "Avoid penalizing for considerations outside this criterion's scope. "
    "Treat comparable cases alike."
)


@dataclass(frozen=True)
class PadResult:
    text: str
    n_tokens: int
    n_tokens_original: int
    n_filler_tokens: int
    truncated: bool


def _count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def _decode(tokenizer, ids) -> str:
    if hasattr(tokenizer, "decode"):
        return tokenizer.decode(ids)
    # Fallback for fake tokenizers in tests: stringify ids. Not ideal but
    # only exercised in unit tests that don't need round-trip fidelity.
    return " ".join(str(i) for i in ids)


def pad_to_length(
    instruction: str,
    *,
    target_tokens: int,
    tokenizer,
    filler: str = DEFAULT_FILLER,
) -> PadResult:
    """Pad (or hard-truncate) `instruction` to exactly `target_tokens` tokens.

    Preferred path: `len(tokens(instruction)) <= target_tokens` → append filler
    until target reached (no content loss).

    Fallback path: `len(tokens(instruction)) > target_tokens` → hard-truncate
    at token boundary. This drops tail content; callers should choose a
    target >= max(instruction_lengths) to avoid truncation entirely.
    """
    if not filler:
        raise ValueError("filler must be a non-empty string.")

    orig_n = _count_tokens(tokenizer, instruction)
    if orig_n == target_tokens:
        return PadResult(
            text=instruction, n_tokens=orig_n,
            n_tokens_original=orig_n, n_filler_tokens=0, truncated=False,
        )

    if orig_n > target_tokens:
        ids = tokenizer(instruction, add_special_tokens=False)["input_ids"]
        truncated_text = _decode(tokenizer, ids[:target_tokens])
        n = _count_tokens(tokenizer, truncated_text)
        return PadResult(
            text=truncated_text, n_tokens=n,
            n_tokens_original=orig_n, n_filler_tokens=0, truncated=True,
        )

    # Pad with repeated filler until we reach (or overshoot) the target.
    padded = instruction
    while True:
        current_n = _count_tokens(tokenizer, padded)
        if current_n >= target_tokens:
            break
        padded = padded + filler

    # Trim to exact target on the token axis if we overshot.
    ids = tokenizer(padded, add_special_tokens=False)["input_ids"]
    if len(ids) != target_tokens:
        padded = _decode(tokenizer, ids[:target_tokens])

    final_n = _count_tokens(tokenizer, padded)
    return PadResult(
        text=padded, n_tokens=final_n,
        n_tokens_original=orig_n,
        n_filler_tokens=max(0, final_n - orig_n),
        truncated=False,
    )


def pad_mode_to_uniform_length(
    *,
    mode_instructions: Dict[str, str],
    tokenizer,
    target_tokens: int,
    filler: str = DEFAULT_FILLER,
) -> Dict[str, PadResult]:
    """Pad every criterion in one mode to the same target length."""
    return {
        criterion: pad_to_length(
            instr, target_tokens=target_tokens,
            tokenizer=tokenizer, filler=filler,
        )
        for criterion, instr in mode_instructions.items()
    }
