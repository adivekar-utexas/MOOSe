"""Orchestrator that runs head-ablation sweep over N samples and writes JSON.

Reuses:
  phase2.prompt_reassembly.rehydrate_template — reconstruct the same
    PromptTemplate Phase 2 saw.
  phase2.teacher_forced_output.build_forced_completion — same teacher-forced
    JSON completion.
  phase2.span_labeler.build_spans + attach_token_ranges — char/token spans.
  phase2.score_locator.locate_score_positions — the four score token indices.
  phase4.logit_delta.measure_sample_importance — per-sample logit deltas.

Emits `head_importance.json`:
  {
    "model_id": ..., "mode": ..., "n_samples": ...,
    "per_head": [{"layer": L, "head": H, "score": float}, ...],
    "top_k": [[L, H], ...]   # sorted descending by score, truncated
  }
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

from expt.attention_attribution.phase4.logit_delta import (
    aggregate_across_samples,
    measure_sample_importance,
)


def build_sample_inputs(*, template, sample, tokenizer, device):
    """Build the tokenized input for one sample (mirrors phase2.extractor)."""
    import torch

    from expt.attention_attribution.phase2.score_locator import (
        locate_score_positions,
    )
    from expt.attention_attribution.phase2.span_labeler import (
        assert_span_integrity,
        attach_token_ranges,
        build_spans,
    )
    from expt.attention_attribution.phase2.teacher_forced_output import (
        build_forced_completion,
    )

    tasks = list(template.tasks)
    completion = build_forced_completion(tasks=tasks, sample=sample)
    prompt_str, char_spans = build_spans(
        template=template, sample=sample, completion=completion,
    )
    enc = tokenizer(prompt_str, return_offsets_mapping=True, add_special_tokens=False)
    input_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    tokened_spans = attach_token_ranges(spans=char_spans, offsets=offsets)
    assert_span_integrity(
        prompt=prompt_str, spans=tokened_spans,
        tokenizer=tokenizer, input_ids=input_ids,
    )
    completion_char_start = char_spans[-1].char_start
    positions = locate_score_positions(
        tokenizer=tokenizer, input_ids=input_ids, offsets=offsets,
        completion_char_start=completion_char_start,
        completion=completion, tasks=tasks, sample=sample,
    )
    criteria_order = [t.task_name for t in tasks]
    score_positions = [positions[c] for c in criteria_order]

    input_ids_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    attn_mask = torch.ones_like(input_ids_tensor)
    return input_ids_tensor, attn_mask, score_positions


def run_importance_sweep(
    *,
    model, tokenizer, device: str,
    template, samples, layer_indices: List[int],
    head_indices: List[int],
    max_prompt_tokens: int = 6000,
    progress: bool = True,
) -> Dict[Tuple[int, int], float]:
    """Run the sweep and return mean importance per (layer, head)."""
    per_sample: List[Dict[Tuple[int, int], float]] = []
    n = len(samples)
    for i, sample in enumerate(samples):
        input_ids_tensor, attn_mask, score_positions = build_sample_inputs(
            template=template, sample=sample, tokenizer=tokenizer, device=device,
        )
        if input_ids_tensor.shape[1] > max_prompt_tokens:
            if progress:
                print(f"  [{i+1}/{n}] skip (prompt {input_ids_tensor.shape[1]} "
                      f"> max {max_prompt_tokens})")
            continue
        if progress:
            print(f"  [{i+1}/{n}] measuring {len(layer_indices)} × "
                  f"{len(head_indices)} = "
                  f"{len(layer_indices) * len(head_indices)} ablations...")
        per_sample.append(measure_sample_importance(
            model=model, input_ids_tensor=input_ids_tensor, attn_mask=attn_mask,
            score_positions=score_positions,
            layer_indices=layer_indices, head_indices=head_indices,
        ))
    return aggregate_across_samples(per_sample)


def write_importance_json(
    *,
    output_path: str,
    model_id: str,
    mode: str,
    n_samples_actual: int,
    importance: Dict[Tuple[int, int], float],
    top_k: int | None,
) -> str:
    per_head: List[Dict[str, Any]] = [
        {"layer": l, "head": h, "score": s} for (l, h), s in importance.items()
    ]
    per_head.sort(key=lambda r: r["score"], reverse=True)
    top = per_head if top_k is None else per_head[:top_k]
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    payload = {
        "model_id": model_id, "mode": mode, "n_samples": n_samples_actual,
        "per_head": per_head,
        "top_k": [[r["layer"], r["head"]] for r in top],
    }
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)
    return output_path
