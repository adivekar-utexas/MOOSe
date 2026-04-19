"""Per-(layer, head) logit-delta measurement for head-ablation importance.

Protocol per sample:
  1. Baseline forward pass — capture `logits[0, score_positions, :]`.
  2. For each (layer, head): install HeadAblator, forward pass, capture
     ablated logits at the same positions.
  3. Importance = mean over score positions of ||baseline - ablated||_1 /
     hidden_size. This is a scalar per (layer, head, sample).
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from expt.attention_attribution.phase4.ablation_hooks import HeadAblator


def _forward_logits(*, model, input_ids, attn_mask, score_positions):
    import torch

    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
    # out.logits: (1, T, V)
    return out.logits[0, list(score_positions), :].detach().to("cpu")


def measure_sample_importance(
    *,
    model,
    input_ids_tensor,
    attn_mask,
    score_positions: Sequence[int],
    layer_indices: Sequence[int],
    head_indices: Sequence[int],
) -> Dict[Tuple[int, int], float]:
    """Return `{(layer, head): mean_abs_logit_delta}` for one sample."""
    baseline = _forward_logits(
        model=model, input_ids=input_ids_tensor, attn_mask=attn_mask,
        score_positions=score_positions,
    )  # (|scores|, V)

    out: Dict[Tuple[int, int], float] = {}
    for l in layer_indices:
        for h in head_indices:
            with HeadAblator(layer=l, head=h).install(model):
                ablated = _forward_logits(
                    model=model, input_ids=input_ids_tensor, attn_mask=attn_mask,
                    score_positions=score_positions,
                )  # (|scores|, V)
            # Mean absolute difference across score positions × vocab.
            delta = (baseline - ablated).abs().mean().item()
            out[(l, h)] = float(delta)
    return out


def aggregate_across_samples(
    per_sample: List[Dict[Tuple[int, int], float]],
) -> Dict[Tuple[int, int], float]:
    """Mean importance per (layer, head) over samples."""
    if not per_sample:
        return {}
    keys = set(per_sample[0])
    for d in per_sample[1:]:
        if set(d) != keys:
            raise ValueError(
                "All per-sample dicts must share the same (layer, head) key set."
            )
    return {k: float(sum(d[k] for d in per_sample) / len(per_sample)) for k in keys}
