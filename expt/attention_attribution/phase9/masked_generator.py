"""Custom greedy generation loop with optional per-step instruction-span masking.

Each generation step:
  1. Build a (1, 1, T, T) attention mask: standard causal plus, if the next
     token has been flagged by the stream parser as criterion c's score,
     additive blocking at row T-1 over every OTHER criterion's instruction
     token range.
  2. Forward the full sequence (no KV-cache — see plan; simplicity > speed for
     N=100, max_new=80).
  3. argmax the last-position logits to pick the next token.
  4. If the previous step had flagged criterion c, record that this newly
     appended token sits at the score position p_c.
  5. Decode the running text and ask the detector whether the NEXT token is
     itself a score (drives the next step's mask).

Loop terminates on EOS, `}` at tail, or `max_new_tokens`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .dynamic_mask import build_causal_mask_with_blocks
from .stream_parser import StreamScoreDetector


@dataclass
class MaskedGenResult:
    """Result of a single `generate_with_dynamic_mask` call."""

    generated_tokens: List[int]
    generated_text: str
    # criterion -> absolute position of the score token in (prefix + generated)
    score_positions: Dict[str, int] = field(default_factory=dict)
    # criterion -> token id at the score position
    score_token_ids: Dict[str, int] = field(default_factory=dict)
    # criterion -> decoded score string (trimmed of surrounding quotes/whitespace)
    predicted_values: Dict[str, str] = field(default_factory=dict)
    n_steps: int = 0
    stop_reason: str = ""  # "eos" | "close_brace" | "max_tokens"


def generate_with_dynamic_mask(
    *,
    model,
    tokenizer,
    prefix_ids: List[int],
    criteria: List[str],
    instr_token_ranges: Dict[str, Tuple[int, int]],
    max_new_tokens: int,
    apply_mask: bool,
    device: str,
    dtype,
) -> MaskedGenResult:
    """Greedy generation with optional dynamic instruction-span masking.

    `apply_mask=False` produces the baseline (pure causal) generation under
    the exact same code path, so the two conditions differ only in the
    intervention. The detector is still run so we record `p_c` in both cases.

    Args:
      model, tokenizer: HF causal LM + matching tokenizer. Model must be
        loaded with `attn_implementation="eager"` so the 4D additive mask is
        honored.
      prefix_ids: token ids of the prompt prefix (ends with `## Response:\\n`).
      criteria: ordered list of criterion names (matches dataset.tasks order).
      instr_token_ranges: criterion -> (tok_start, tok_end) of its instruction
        span in the prefix. Half-open ranges.
      max_new_tokens: hard cap on generated tokens.
      apply_mask: if True, additively block other criteria's instructions at
        the predicting-query row when emitting a score.
      device, dtype: forwarded to mask construction and tensor placement.

    Returns:
      `MaskedGenResult` with predicted values and recorded score positions.
    """
    import torch

    detector = StreamScoreDetector(criteria)
    detector.reset()

    generated: List[int] = []
    score_positions: Dict[str, int] = {}
    # If non-None, the NEXT forward predicts the score for this criterion.
    pending: Optional[str] = None
    stop_reason = "max_tokens"

    eos_id = tokenizer.eos_token_id

    for _ in range(max_new_tokens):
        current_seq = prefix_ids + generated
        T = len(current_seq)
        ids_t = torch.tensor([current_seq], dtype=torch.long, device=device)

        # The predicting query is at row T-1. If pending is set, block the
        # other criteria's instruction ranges there.
        blocks: Dict[int, List[Tuple[int, int]]] = {}
        if apply_mask and pending is not None:
            blocks[T - 1] = [
                rng for c, rng in instr_token_ranges.items() if c != pending
            ]
        mask = build_causal_mask_with_blocks(
            T, blocks, dtype=dtype, device=device,
        )

        with torch.no_grad():
            out = model(
                input_ids=ids_t,
                attention_mask=mask,
                use_cache=False,
            )
        next_tok = int(out.logits[0, T - 1].argmax().item())

        # If we just predicted the value for `pending`, the new token will
        # sit at absolute position T in the sequence after the append.
        if pending is not None:
            score_positions[pending] = T
            pending = None

        generated.append(next_tok)

        # Free the per-step tensors so peak GPU usage stays at one forward.
        del ids_t, mask, out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Stop on EOS or on a closing brace at the tail of decoded text.
        if eos_id is not None and next_tok == eos_id:
            stop_reason = "eos"
            break
        decoded = tokenizer.decode(generated, skip_special_tokens=True)
        if decoded.rstrip().endswith("}"):
            stop_reason = "close_brace"
            break

        # Ask the detector whether the NEXT step will produce a score.
        pending = detector.observe(decoded)

    full_text = tokenizer.decode(generated, skip_special_tokens=True)

    score_token_ids: Dict[str, int] = {}
    predicted_values: Dict[str, str] = {}
    for c, pos in score_positions.items():
        # `pos` is absolute in (prefix + generated). Score tokens always live
        # in `generated`, so the local index is pos - len(prefix_ids).
        local = pos - len(prefix_ids)
        if 0 <= local < len(generated):
            tok_id = generated[local]
            score_token_ids[c] = tok_id
            predicted_values[c] = tokenizer.decode([tok_id]).strip().strip('"')

    return MaskedGenResult(
        generated_tokens=generated,
        generated_text=full_text,
        score_positions=score_positions,
        score_token_ids=score_token_ids,
        predicted_values=predicted_values,
        n_steps=len(generated),
        stop_reason=stop_reason,
    )
