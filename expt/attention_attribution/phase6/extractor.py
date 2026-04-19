"""Per-record gradient-LLM attention extraction."""

from __future__ import annotations

from typing import List, Sequence

import pandas as pd

from expt.attention_attribution.phase2.span_labeler import (
    Span,
    attach_token_ranges,
)
from expt.attention_attribution.phase6.output_classifier import (
    classify_sentences,
    sentence_char_ranges_to_token_positions,
)
from expt.attention_attribution.phase6.scc_prompt_labeler import (
    build_scc_gradient_spans,
)
from expt.attention_attribution.phase_shared.seq2seq_extractor import (
    extract_output_to_input,
)


class NoCriterionMatched(RuntimeError):
    """Raised when no output sentence maps to any criterion."""


def extract_gradient_record(
    *,
    mode: str,
    record_task: str,
    sample_id: str,
    gradient_prompt: str,
    gradient_text: str,
    tasks: Sequence[str],
    tokenizer,
    model,
    device: str = "cuda",
    layer_subset: List[int] | None = None,
    max_prompt_tokens: int = 8000,
) -> pd.DataFrame:
    """Run one forward pass for one (task, sample) gradient record."""
    full_text = gradient_prompt + gradient_text
    response_char_start = len(gradient_prompt)

    # 1) Input-side span labeling.
    _, char_spans = build_scc_gradient_spans(
        gradient_prompt=gradient_prompt, tasks=tasks,
    )

    # 2) Tokenize full_text once with offsets.
    enc = tokenizer(full_text, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]

    # Truncate to input-side only for span-range assignment (see phase7
    # extractor for rationale). Tokens past response_char_start are handled
    # separately on the output side.
    input_only_offsets = [
        (a, b) for a, b in offsets if b <= response_char_start
    ]
    input_spans: List[Span] = attach_token_ranges(
        spans=char_spans, offsets=input_only_offsets,
    )

    # 3) Output-side: classify sentences, group token positions per criterion.
    per_crit_ranges = classify_sentences(
        gradient_text=gradient_text, tasks=tasks,
    )
    output_token_groups = {}
    for label, ranges in per_crit_ranges.items():
        if not ranges:
            continue
        positions = sentence_char_ranges_to_token_positions(
            char_ranges=ranges, response_char_start=response_char_start,
            offsets=offsets,
        )
        if positions:
            output_token_groups[label] = positions
    if not output_token_groups:
        raise NoCriterionMatched(
            f"No criterion mentioned in gradient_text for record "
            f"{record_task}/{sample_id}. Keyword classifier yielded no groups."
        )

    # 4) Extract.
    df = extract_output_to_input(
        full_text=full_text, input_spans=input_spans,
        output_token_groups=output_token_groups,
        tokenizer=tokenizer, model=model, device=device,
        layer_subset=layer_subset, max_prompt_tokens=max_prompt_tokens,
        extra_row_fields={
            "mode": mode, "record_task": record_task, "sample_id": sample_id,
        },
    )
    # Rename `output_group` → `target_criterion` for downstream uniformity.
    # `output_group` values look like "crit:fluency"; strip the prefix.
    df["target_criterion"] = df["output_group"].str.replace(
        "crit:", "", regex=False,
    )
    df = df.drop(columns=["output_group"])
    return df
