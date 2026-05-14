"""One-sample attention extraction pipeline.

Glue that binds: prompt assembly, span labeling, teacher forcing, score
locator, and the attention-reducing hooks into a single call that yields a
long-format DataFrame suitable for appending to the per-mode parquet.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from prompt_moo.data_structures import DatasetSample, Task
from prompt_moo.prompt_template import PromptTemplate

from expt.attention_attribution.phase2.attention_hooks import SpanReducer
from expt.attention_attribution.phase2.score_locator import locate_score_positions
from expt.attention_attribution.phase2.span_labeler import (
    Span,
    assert_span_integrity,
    attach_token_ranges,
    build_spans,
)
from expt.attention_attribution.phase2.teacher_forced_output import build_forced_completion


def extract_sample(
    *,
    mode_name: str,
    template: PromptTemplate,
    sample: DatasetSample,
    tokenizer,
    model,
    device: str = "cuda",
    dtype: str = "bfloat16",
    layer_subset: Optional[List[int]] = None,
    head_subset: Optional[List[int]] = None,
    max_prompt_tokens: int = 6000,
) -> pd.DataFrame:
    """Run one forward pass over teacher-forced prompt+completion; return rows.

    Returns a DataFrame with columns:
      mode, sample_id, target_criterion, layer, head, span_name,
      attn_mass, span_n_tokens
    """
    import torch

    tasks = list(template.tasks)
    completion = build_forced_completion(tasks=tasks, sample=sample)

    prompt_str, char_spans = build_spans(template=template, sample=sample,
                                          completion=completion)

    enc = tokenizer(prompt_str, return_offsets_mapping=True, add_special_tokens=False)
    input_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    if len(input_ids) > max_prompt_tokens:
        raise RuntimeError(
            f"Prompt has {len(input_ids)} tokens > max_prompt_tokens "
            f"({max_prompt_tokens}). Skip sample or raise the cap."
        )

    tokened_spans: List[Span] = attach_token_ranges(spans=char_spans, offsets=offsets)
    assert_span_integrity(prompt=prompt_str, spans=tokened_spans,
                          tokenizer=tokenizer, input_ids=input_ids)

    # Score-token positions
    completion_char_start = char_spans[-1].char_start  # "completion" is last
    positions: Dict[str, int] = locate_score_positions(
        tokenizer=tokenizer, input_ids=input_ids, offsets=offsets,
        completion_char_start=completion_char_start,
        completion=completion, tasks=tasks, sample=sample,
    )

    criteria_order = [t.task_name for t in tasks]
    score_positions = [positions[c] for c in criteria_order]

    # Build span membership matrix on the model's device.
    #
    # Rows 0..K-1 come from the partition spans (skeleton, instr:*, input:*,
    # ...). Rows K..K+|C|-1 are *virtual* single-token "spans" pinning the
    # score-token position p_{c'} for each criterion c'. Virtual rows overlap
    # the `completion` partition row — that is intentional and harmless because
    # the SpanReducer multiplies; nothing requires `membership` to be a
    # partition. The resulting `score:<c'>` rows record A^{(l,h)}_{p_c, p_{c'}},
    # i.e. cross-score attention. By the causal mask this is zero when
    # p_{c'} > p_c, and equals self-attention when c' == c.
    dev = device
    n_tokens = len(input_ids)
    partition_names = [sp.name for sp in tokened_spans]
    score_span_names = [f"score:{c}" for c in criteria_order]
    span_names = partition_names + score_span_names
    n_spans = len(span_names)

    membership = torch.zeros((n_spans, n_tokens), dtype=torch.float32, device=dev)
    for s_idx, sp in enumerate(tokened_spans):
        membership[s_idx, sp.tok_start:sp.tok_end] = 1.0
    for c_idx, c in enumerate(criteria_order):
        membership[len(partition_names) + c_idx, positions[c]] = 1.0

    # Determine layer/head counts
    config = getattr(model, "config", None)
    if config is None:
        raise AttributeError("model has no `config`; cannot determine L/H.")
    n_layers = int(getattr(config, "num_hidden_layers"))
    n_heads = int(getattr(config, "num_attention_heads"))
    out_buffer = torch.zeros(
        (n_layers, n_heads, len(criteria_order), n_spans),
        dtype=torch.float32, device="cpu",
    )

    reducer = SpanReducer(
        score_positions=score_positions,
        span_membership=membership,
        output_buffer=out_buffer,
        layer_subset=layer_subset,
    )

    input_ids_tensor = torch.tensor([input_ids], dtype=torch.long, device=dev)
    attn_mask = torch.ones_like(input_ids_tensor)

    model.eval()
    with reducer.install(model), torch.no_grad():
        _ = model(input_ids=input_ids_tensor, attention_mask=attn_mask, use_cache=False)

    # Proactively release cached memory from this sample's forward pass —
    # prevents fragmentation-driven OOMs when prompt lengths vary widely
    # across samples (e.g. SSS with long source texts).
    del input_ids_tensor, attn_mask
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Assemble long-format rows.
    layers_to_report = list(range(n_layers)) if layer_subset is None else list(layer_subset)
    heads_to_report = list(range(n_heads)) if head_subset is None else list(head_subset)
    span_n_tokens = (
        [sp.token_count for sp in tokened_spans]
        + [1] * len(criteria_order)  # one token per virtual score:<c> span
    )

    rows: List[Dict[str, Any]] = []
    for l in layers_to_report:
        for h in heads_to_report:
            for c_idx, criterion in enumerate(criteria_order):
                values = out_buffer[l, h, c_idx].tolist()
                for s_idx, span_name in enumerate(span_names):
                    rows.append({
                        "mode": mode_name,
                        "sample_id": sample.sample_id,
                        "target_criterion": criterion,
                        "layer": l,
                        "head": h,
                        "span_name": span_name,
                        "attn_mass": float(values[s_idx]),
                        "span_n_tokens": int(span_n_tokens[s_idx]),
                    })
    return pd.DataFrame(rows)
