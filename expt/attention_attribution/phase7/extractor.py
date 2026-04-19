"""Per-step optimizer-LLM attention extraction.

For each step:
  1. Concatenate meta_prompt + meta_prompt_response = full_text.
  2. Build input-side spans over meta_prompt via `meta_prompt_labeler`.
  3. Tokenize meta_prompt alone to get its token count; tokenize full_text
     to get offsets; derive each input span's token range.
  4. Align the response JSON to per-task output-token positions.
  5. Delegate to `phase_shared.seq2seq_extractor.extract_output_to_input`.
"""

from __future__ import annotations

from typing import List, Sequence

import pandas as pd

from expt.attention_attribution.phase2.span_labeler import (
    Span,
    attach_token_ranges,
)
from expt.attention_attribution.phase7.meta_prompt_labeler import (
    build_meta_prompt_spans,
)
from expt.attention_attribution.phase7.response_labeler import (
    align_response_to_tokens,
)
from expt.attention_attribution.phase_shared.seq2seq_extractor import (
    extract_output_to_input,
)


def extract_step(
    *,
    mode: str,
    step: int,
    meta_prompt: str,
    meta_prompt_response: str,
    tasks: Sequence[str],
    tokenizer,
    model,
    device: str = "cuda",
    layer_subset: List[int] | None = None,
    max_prompt_tokens: int = 8000,
) -> pd.DataFrame:
    """Run one forward pass for one step's optimizer call.

    Returns the long-format DataFrame produced by
    `phase_shared.seq2seq_extractor.extract_output_to_input` with
    additional columns `mode`, `step`.
    """
    full_text = meta_prompt + meta_prompt_response
    response_char_start = len(meta_prompt)

    # 1) Input-side span labeling (char level only).
    _, char_spans = build_meta_prompt_spans(meta_prompt=meta_prompt, tasks=tasks)

    # 2) Tokenize the full_text with offsets once; reuse for both sides.
    enc = tokenizer(full_text, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]

    # Truncate offsets to input-side only for span-range assignment. The
    # meta_prompt_labeler's spans live in [0, response_char_start); tokens
    # that fall entirely within the response must not be assigned to any
    # input span. `attach_token_ranges` expects its offsets argument to
    # correspond exactly to the tokens being covered by its spans — so we
    # slice offsets to the input-side prefix only.
    input_only_offsets = [
        (a, b) for a, b in offsets if b <= response_char_start
    ]
    input_spans: List[Span] = attach_token_ranges(
        spans=char_spans, offsets=input_only_offsets,
    )

    # 3) Align the response to per-task output-token positions.
    output_token_groups = align_response_to_tokens(
        full_text=full_text, response_char_start=response_char_start,
        tasks=tasks, meta_prompt_response=meta_prompt_response,
        tokenizer=tokenizer,
    )

    # 4) Extract.
    df = extract_output_to_input(
        full_text=full_text, input_spans=input_spans,
        output_token_groups=output_token_groups,
        tokenizer=tokenizer, model=model, device=device,
        layer_subset=layer_subset, max_prompt_tokens=max_prompt_tokens,
        extra_row_fields={"mode": mode, "step": step},
    )
    # Rename output_group → target_criterion to match downstream consumers that
    # expect phase-3-style column names.
    df = df.rename(columns={"output_group": "target_criterion"})
    return df
