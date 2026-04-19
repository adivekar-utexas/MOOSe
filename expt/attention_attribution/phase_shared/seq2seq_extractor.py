"""Generic input-span × output-group attention extractor.

Phase 2 measures attention from four fixed score-token positions to a fixed
set of prompt spans. The gradient-LLM (Phase 6) and optimizer-LLM (Phase 7)
attention studies need the same capability but with arbitrary output-token
groupings (e.g. "all tokens in the fluency sentence of the gradient output"
or "all tokens inside the fluency instruction of the optimizer response")
and arbitrary input spans.

This module installs the same per-layer `SpanReducer` hooks phase 2 uses,
but over a caller-provided output-position set. The output DataFrame is
long-format so downstream aggregation reuses the phase-3 helpers directly.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from expt.attention_attribution.phase2.attention_hooks import SpanReducer
from expt.attention_attribution.phase2.span_labeler import Span


def extract_output_to_input(
    *,
    full_text: str,
    input_spans: Sequence[Span],
    output_token_groups: Dict[str, List[int]],
    tokenizer,
    model,
    device: str = "cuda",
    layer_subset: Optional[Sequence[int]] = None,
    head_subset: Optional[Sequence[int]] = None,
    max_prompt_tokens: int = 8000,
    extra_row_fields: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Run one forward pass; return long-format attention rows.

    Args:
      full_text: input prompt concatenated with the teacher-forced output.
      input_spans: pre-built `Span` objects with `tok_start`/`tok_end` already
        filled in (caller is responsible for running their own structural
        labeler + `attach_token_ranges`).
      output_token_groups: mapping `{group_label: [abs_token_positions, ...]}`.
        Each group's positions must lie after the input region. Order matters
        only for stable column layout.
      tokenizer, model: HF objects; model must have been loaded with
        `attn_implementation="eager"` (see `phase_shared.model_loader`).
      device: the device where the model runs.
      layer_subset, head_subset: optional restrictions.
      max_prompt_tokens: guard against accidentally encoding giant strings.
      extra_row_fields: constant fields to stamp on every output row (e.g.
        `{"mode": "SCC", "sample_id": "s07"}`).

    Returns:
      DataFrame with columns: [extras...], layer, head, output_group,
      input_span_name, attn_mass, input_span_n_tokens.
    """
    import torch

    # We DO NOT re-tokenize here — the caller already tokenized so offsets and
    # input_ids match the spans. But we need input_ids on the device. Expect
    # the caller to pass `extra_row_fields={"_input_ids": [...]}` would be
    # awkward; instead, just tokenize full_text again and trust it matches
    # what the caller labeled (they must have tokenized with `add_special_tokens=False`).
    enc = tokenizer(full_text, return_offsets_mapping=False, add_special_tokens=False)
    input_ids = enc["input_ids"]
    if len(input_ids) > max_prompt_tokens:
        raise RuntimeError(
            f"full_text tokenizes to {len(input_ids)} tokens > "
            f"max_prompt_tokens ({max_prompt_tokens})."
        )

    if not output_token_groups:
        raise ValueError("output_token_groups is empty; no attention to extract.")

    # Flatten output groups into a single position list and remember slice bounds.
    group_names = list(output_token_groups.keys())
    flat_positions: List[int] = []
    slices: Dict[str, slice] = {}
    for name in group_names:
        positions = list(output_token_groups[name])
        if not positions:
            raise ValueError(f"output group {name!r} has no positions.")
        start = len(flat_positions)
        flat_positions.extend(positions)
        slices[name] = slice(start, len(flat_positions))

    if max(flat_positions) >= len(input_ids):
        raise ValueError(
            f"Output group positions reference token {max(flat_positions)} "
            f"but full_text only has {len(input_ids)} tokens."
        )

    # Build input-span-membership matrix. Rows are input spans only; we do NOT
    # include output-side spans because the caller expressed output regions
    # via `output_token_groups`, not via Span objects.
    n_tokens = len(input_ids)
    n_input_spans = len(input_spans)
    span_names = [sp.name for sp in input_spans]

    membership = torch.zeros((n_input_spans, n_tokens), dtype=torch.float32,
                              device=device)
    for s_idx, sp in enumerate(input_spans):
        if sp.tok_start is None or sp.tok_end is None:
            raise ValueError(f"Input span {sp.name!r} missing token range.")
        membership[s_idx, sp.tok_start:sp.tok_end] = 1.0

    # Determine layer / head counts.
    config = getattr(model, "config", None)
    if config is None:
        raise AttributeError("model has no `config`; cannot determine L/H.")
    n_layers = int(getattr(config, "num_hidden_layers"))
    n_heads = int(getattr(config, "num_attention_heads"))

    # Reducer output: (L, H, |flat_positions|, |input_spans|).
    out_buffer = torch.zeros(
        (n_layers, n_heads, len(flat_positions), n_input_spans),
        dtype=torch.float32, device="cpu",
    )

    reducer = SpanReducer(
        score_positions=flat_positions,
        span_membership=membership,
        output_buffer=out_buffer,
        layer_subset=layer_subset,
    )

    input_ids_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    attn_mask = torch.ones_like(input_ids_tensor)

    model.eval()
    with reducer.install(model), torch.no_grad():
        _ = model(input_ids=input_ids_tensor, attention_mask=attn_mask,
                  use_cache=False)

    # Collapse per-group attention by averaging across the tokens in the group
    # (within each (layer, head, input_span)). Averaging is the right default
    # because a longer output group would otherwise artificially dominate —
    # we want "mean attention per output token in group G to input span S".
    layers_to_report = list(range(n_layers)) if layer_subset is None else list(layer_subset)
    heads_to_report = list(range(n_heads)) if head_subset is None else list(head_subset)
    span_n_tokens = [sp.token_count for sp in input_spans]
    extras = dict(extra_row_fields or {})

    rows: List[Dict[str, Any]] = []
    for l in layers_to_report:
        for h in heads_to_report:
            for group_name in group_names:
                group_slice = slices[group_name]
                group_vals = out_buffer[l, h, group_slice]  # (|group|, n_input_spans)
                mean_vals = group_vals.mean(dim=0).tolist()
                for s_idx, span_name in enumerate(span_names):
                    row = dict(extras)
                    row.update({
                        "layer": l,
                        "head": h,
                        "output_group": group_name,
                        "input_span_name": span_name,
                        "attn_mass": float(mean_vals[s_idx]),
                        "input_span_n_tokens": int(span_n_tokens[s_idx]),
                    })
                    rows.append(row)
    return pd.DataFrame(rows)
