"""Per-sample driver: runs baseline + masked generation, plus post-hoc routing.

Output is two long-format DataFrames:

  predictions: one row per (criterion, condition) with the predicted score,
    ground truth, score-token position, and stop reason.

  routing:     one row per (criterion, condition, query_role, layer, head,
    span_name) with the SpanReducer-reduced attention mass. `query_role` is
    either `score_token` (attention read at p_c — comparable to Phase 2's
    routing matrix) or `predicting_query` (read at p_c - 1 — the row whose
    logit produced the score, and the row the mask is applied to under the
    masked condition; used as a strict sanity check).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pandas as pd

from prompt_moo.data_structures import DatasetSample
from prompt_moo.prompt_template import PromptTemplate

from expt.attention_attribution.phase2.attention_hooks import SpanReducer
from expt.attention_attribution.phase2.span_labeler import (
    Span, attach_token_ranges, build_spans,
)

from .dynamic_mask import build_causal_mask_with_blocks
from .masked_generator import generate_with_dynamic_mask, MaskedGenResult


def _prefix_spans(
    *, template: PromptTemplate, sample: DatasetSample, tokenizer,
    max_prompt_tokens: int,
) -> Tuple[str, List[int], List[Span], Dict[str, Tuple[int, int]]]:
    """Render the prefix (prompt only, no completion) and label its spans."""
    prefix_str, char_spans = build_spans(
        template=template, sample=sample, completion="",
    )
    enc = tokenizer(prefix_str, return_offsets_mapping=True,
                    add_special_tokens=False)
    prefix_ids: List[int] = enc["input_ids"]
    offsets = enc["offset_mapping"]
    if len(prefix_ids) > max_prompt_tokens:
        raise RuntimeError(
            f"Prefix has {len(prefix_ids)} tokens > max_prompt_tokens "
            f"({max_prompt_tokens})."
        )
    tokened_spans: List[Span] = attach_token_ranges(
        spans=char_spans, offsets=offsets,
    )
    instr_ranges: Dict[str, Tuple[int, int]] = {
        sp.name.removeprefix("instr:"): (sp.tok_start, sp.tok_end)
        for sp in tokened_spans
        if sp.name.startswith("instr:")
    }
    return prefix_str, prefix_ids, tokened_spans, instr_ranges


def _capture_routing(
    *,
    model,
    full_ids: List[int],
    score_positions: Dict[str, int],
    instr_ranges: Dict[str, Tuple[int, int]],
    criteria_order: List[str],
    apply_mask: bool,
    device: str,
    dtype,
    layer_subset=None,
):
    """One forward over (prefix + generated) with SpanReducer installed.

    Captures attention at two query positions per criterion:
      - `p_c`     (score token row)         -> "score_token" role
      - `p_c - 1` (predicting query row)    -> "predicting_query" role

    The latter is the row the mask is applied to during generation; under
    `apply_mask=True` its attention mass on non-target instruction spans must
    be ~0 (numerical sanity).

    Returns a list of layer-aggregated tensors and the per-layer membership
    metadata, packaged as (output_buffer, span_names, query_positions,
    query_roles, query_criteria) to be unpacked into rows by the caller.
    """
    import torch

    T = len(full_ids)
    dev = device

    # Build a partition over the FULL sequence so we have instruction-span
    # membership for the routing matrix. We don't need character-perfect
    # spans here — the post-hoc forward only cares about which tokens belong
    # to each criterion's instruction span (we already know those ranges).
    # Build a membership matrix directly from `instr_ranges`, treating the
    # rest of the sequence as a single "other" span.
    span_entries: List[Tuple[str, int, int]] = []
    cursor = 0
    # Sort instruction ranges by start position so we can interleave "other"
    # spans without overlap.
    ordered = sorted(
        instr_ranges.items(), key=lambda kv: kv[1][0],
    )
    for c, (s, e) in ordered:
        if cursor < s:
            span_entries.append(("other_pre_" + c, cursor, s))
        span_entries.append((f"instr:{c}", s, e))
        cursor = e
    if cursor < T:
        span_entries.append(("other_tail", cursor, T))

    span_names = [name for name, _, _ in span_entries]
    n_spans = len(span_entries)
    membership = torch.zeros((n_spans, T), dtype=torch.float32, device=dev)
    for idx, (_, s, e) in enumerate(span_entries):
        membership[idx, s:e] = 1.0

    # Build the two-row-per-criterion query position list.
    query_positions: List[int] = []
    query_roles: List[str] = []
    query_criteria: List[str] = []
    for c in criteria_order:
        if c not in score_positions:
            continue
        p_c = score_positions[c]
        query_positions.append(p_c)
        query_roles.append("score_token")
        query_criteria.append(c)
        query_positions.append(p_c - 1)
        query_roles.append("predicting_query")
        query_criteria.append(c)

    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    out_buffer = torch.zeros(
        (n_layers, n_heads, len(query_positions), n_spans),
        dtype=torch.float32, device="cpu",
    )

    reducer = SpanReducer(
        score_positions=query_positions,
        span_membership=membership,
        output_buffer=out_buffer,
        layer_subset=layer_subset,
    )

    # Build the post-hoc mask. If `apply_mask`, block other criteria's
    # instructions at each predicting-query row p_c - 1, matching what
    # happened during generation.
    blocks: Dict[int, List[Tuple[int, int]]] = {}
    if apply_mask:
        for c, p_c in score_positions.items():
            blocks[p_c - 1] = [
                rng for c_other, rng in instr_ranges.items() if c_other != c
            ]
    mask = build_causal_mask_with_blocks(
        T, blocks, dtype=dtype, device=dev,
    )

    ids_t = torch.tensor([full_ids], dtype=torch.long, device=dev)
    with reducer.install(model), torch.no_grad():
        _ = model(input_ids=ids_t, attention_mask=mask, use_cache=False)

    del ids_t, mask
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return out_buffer, span_names, query_positions, query_roles, query_criteria


def _routing_rows(
    *,
    mode_name: str,
    sample_id: str,
    condition: str,
    out_buffer,
    span_names: List[str],
    query_roles: List[str],
    query_criteria: List[str],
    layer_subset=None,
) -> List[Dict[str, Any]]:
    """Convert the (L, H, Q, S) buffer into long-format rows.

    Skips `other_*` spans — only criterion-instruction spans are kept, since
    those are the only columns the routing matrix is plotted over.
    """
    n_layers, n_heads, _n_q, _n_s = out_buffer.shape
    layers_to_report = (
        list(range(n_layers)) if layer_subset is None else list(layer_subset)
    )
    rows: List[Dict[str, Any]] = []
    for q_idx, (role, target_c) in enumerate(zip(query_roles, query_criteria)):
        for l in layers_to_report:
            for h in range(n_heads):
                for s_idx, span_name in enumerate(span_names):
                    if not span_name.startswith("instr:"):
                        continue
                    rows.append({
                        "mode": mode_name,
                        "sample_id": sample_id,
                        "condition": condition,
                        "query_role": role,
                        "target_criterion": target_c,
                        "layer": l,
                        "head": h,
                        "span_name": span_name,
                        "attn_mass": float(out_buffer[l, h, q_idx, s_idx]),
                    })
    return rows


def extract_sample_masked(
    *,
    mode_name: str,
    template: PromptTemplate,
    sample: DatasetSample,
    tokenizer,
    model,
    device: str,
    dtype: str,
    max_new_tokens: int = 80,
    max_prompt_tokens: int = 6000,
    layer_subset=None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run baseline + masked generation, then capture routing for both.

    Returns:
      (predictions_df, routing_df)

      `predictions_df` has one row per (criterion, condition).
      `routing_df` has rows over (layer, head, span, criterion, query_role,
      condition). Both carry the same `mode` and `sample_id`.
    """
    import torch

    tasks = list(template.tasks)
    criteria_order = [t.task_name for t in tasks]

    _, prefix_ids, _, instr_ranges = _prefix_spans(
        template=template, sample=sample, tokenizer=tokenizer,
        max_prompt_tokens=max_prompt_tokens,
    )
    missing = [c for c in criteria_order if c not in instr_ranges]
    if missing:
        raise AssertionError(
            f"Missing instruction spans for criteria {missing}; got "
            f"{list(instr_ranges)}"
        )

    torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype

    # 1) Run both conditions through the custom generation loop.
    results: Dict[str, MaskedGenResult] = {}
    for cond_name, apply_mask in (("baseline", False), ("masked", True)):
        results[cond_name] = generate_with_dynamic_mask(
            model=model, tokenizer=tokenizer,
            prefix_ids=prefix_ids,
            criteria=criteria_order,
            instr_token_ranges=instr_ranges,
            max_new_tokens=max_new_tokens,
            apply_mask=apply_mask,
            device=device, dtype=torch_dtype,
        )

    # 2) Build per-prediction rows.
    pred_rows: List[Dict[str, Any]] = []
    for c in criteria_order:
        gt = sample.ground_truths.get(c)
        for cond_name in ("baseline", "masked"):
            r = results[cond_name]
            pred_rows.append({
                "mode": mode_name,
                "sample_id": sample.sample_id,
                "criterion": c,
                "condition": cond_name,
                "predicted_value": r.predicted_values.get(c),
                "ground_truth": str(gt) if gt is not None else None,
                "score_position": r.score_positions.get(c),
                "score_token_id": r.score_token_ids.get(c),
                "n_steps": r.n_steps,
                "stop_reason": r.stop_reason,
                "detected": c in r.score_positions,
                "prefix_len": len(prefix_ids),
                "generated_text": r.generated_text,
            })
    predictions_df = pd.DataFrame(pred_rows)

    # 3) Capture post-hoc routing for each condition. We do this only if
    #    every criterion's score was detected during generation (otherwise
    #    `score_positions` is incomplete and routing is meaningless).
    routing_rows: List[Dict[str, Any]] = []
    for cond_name, apply_mask in (("baseline", False), ("masked", True)):
        r = results[cond_name]
        if len(r.score_positions) != len(criteria_order):
            # Skip routing for this condition; predictions_df records which
            # criteria failed to detect.
            continue
        full_ids = prefix_ids + r.generated_tokens
        out_buffer, span_names, _q_pos, q_roles, q_crits = _capture_routing(
            model=model, full_ids=full_ids,
            score_positions=r.score_positions,
            instr_ranges=instr_ranges,
            criteria_order=criteria_order,
            apply_mask=apply_mask,
            device=device, dtype=torch_dtype,
            layer_subset=layer_subset,
        )
        routing_rows.extend(_routing_rows(
            mode_name=mode_name, sample_id=sample.sample_id,
            condition=cond_name, out_buffer=out_buffer,
            span_names=span_names, query_roles=q_roles,
            query_criteria=q_crits, layer_subset=layer_subset,
        ))
    routing_df = pd.DataFrame(routing_rows)

    return predictions_df, routing_df
