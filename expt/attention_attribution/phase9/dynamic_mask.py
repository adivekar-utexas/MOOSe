"""4D additive attention mask with per-(query, key-range) blocking.

The mask is the standard upper-triangular causal mask plus a set of additive
biases at specified (query_row, key_range) cells. Where we write the
`torch.finfo(dtype).min` sentinel, post-softmax attention is exactly zero;
elsewhere the mask is 0.0 and attention proceeds normally.

We use `finfo.min` rather than `float('-inf')` to avoid NaN propagation in
mixed-precision (bf16 / fp16) attention kernels.
"""

from __future__ import annotations

from typing import Dict, List, Tuple


def build_causal_mask_with_blocks(
    T: int,
    blocks: Dict[int, List[Tuple[int, int]]],
    *,
    dtype,
    device,
):
    """Causal mask plus additive blocking at specific (query, key-range) cells.

    Args:
      T: sequence length.
      blocks: maps `query_row` -> list of `(key_start, key_end)` half-open
        ranges to block. Empty dict produces a pure causal mask. `query_row`
        and the ranges must be valid token positions in `[0, T)`.
      dtype: torch dtype of the returned tensor (e.g. `torch.bfloat16`).
      device: torch device.

    Returns:
      A `(1, 1, T, T)` tensor compatible with HuggingFace's eager-attention
      `attention_mask` argument: `0.0` = attend freely, `finfo.min` = blocked.
    """
    import torch

    neg_inf = torch.finfo(dtype).min
    mask = torch.triu(
        torch.full((T, T), neg_inf, dtype=dtype, device=device),
        diagonal=1,
    )
    for query_row, ranges in blocks.items():
        if query_row < 0 or query_row >= T:
            raise ValueError(
                f"query_row {query_row} out of bounds for T={T}"
            )
        for start, end in ranges:
            if start < 0 or end > T or start >= end:
                raise ValueError(
                    f"Bad key range [{start}, {end}) for T={T}"
                )
            mask[query_row, start:end] = neg_inf
    return mask.unsqueeze(0).unsqueeze(0)
