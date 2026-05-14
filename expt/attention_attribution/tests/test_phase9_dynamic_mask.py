"""Unit tests for phase9.dynamic_mask."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from expt.attention_attribution.phase9.dynamic_mask import (
    build_causal_mask_with_blocks,
)


def _mask_at(mask, q, k):
    """Convenience for indexing the (1, 1, T, T) tensor."""
    return float(mask[0, 0, q, k])


def test_pure_causal_mask_no_blocks():
    T = 5
    m = build_causal_mask_with_blocks(
        T, blocks={}, dtype=torch.float32, device="cpu",
    )
    assert m.shape == (1, 1, T, T)
    neg_inf = torch.finfo(torch.float32).min
    # Upper triangle (j > i) is blocked, lower + diagonal is free.
    for i in range(T):
        for j in range(T):
            if j > i:
                assert _mask_at(m, i, j) == neg_inf, (i, j)
            else:
                assert _mask_at(m, i, j) == 0.0, (i, j)


def test_blocks_add_neg_inf_at_targeted_cells():
    T = 8
    blocks = {5: [(1, 3)], 7: [(0, 2), (4, 5)]}
    m = build_causal_mask_with_blocks(
        T, blocks, dtype=torch.float32, device="cpu",
    )
    neg_inf = torch.finfo(torch.float32).min

    # Row 5: keys 1, 2 must be neg_inf (in blocked range [1,3)). Key 0 stays
    # free (causal-attendable), key 3 stays free, etc.
    assert _mask_at(m, 5, 0) == 0.0
    assert _mask_at(m, 5, 1) == neg_inf
    assert _mask_at(m, 5, 2) == neg_inf
    assert _mask_at(m, 5, 3) == 0.0

    # Row 7: keys 0, 1 (from [0,2)) and key 4 (from [4,5)).
    assert _mask_at(m, 7, 0) == neg_inf
    assert _mask_at(m, 7, 1) == neg_inf
    assert _mask_at(m, 7, 2) == 0.0
    assert _mask_at(m, 7, 3) == 0.0
    assert _mask_at(m, 7, 4) == neg_inf
    assert _mask_at(m, 7, 5) == 0.0

    # Causal upper-triangle still holds at other rows.
    for i in range(T):
        for j in range(i + 1, T):
            assert _mask_at(m, i, j) == neg_inf, (i, j)


def test_blocks_do_not_pollute_other_rows():
    T = 6
    m = build_causal_mask_with_blocks(
        T, blocks={3: [(0, 2)]}, dtype=torch.float32, device="cpu",
    )
    # Other rows' lower-triangle remains 0.0.
    for i in (0, 1, 2, 4, 5):
        for j in range(i + 1):
            assert _mask_at(m, i, j) == 0.0, (i, j)


def test_softmax_collapses_blocked_cells_to_zero_bf16():
    """End-to-end: a row with one block has softmax mass redistributed."""
    T = 4
    m = build_causal_mask_with_blocks(
        T, blocks={3: [(1, 2)]}, dtype=torch.bfloat16, device="cpu",
    )
    # Synthetic uniform logits at row 3, then apply mask + softmax.
    logits = torch.zeros(T, dtype=torch.bfloat16)
    masked = logits + m[0, 0, 3]
    probs = torch.softmax(masked.float(), dim=-1)
    # Key 1 was blocked, keys 0, 2, 3 (causal-OK and unblocked) survive.
    assert probs[1].item() == pytest.approx(0.0, abs=1e-6)
    assert probs[0].item() > 0.3
    assert probs[2].item() > 0.3
    assert probs[3].item() > 0.3
    assert probs.sum().item() == pytest.approx(1.0, abs=1e-3)


def test_invalid_query_row_raises():
    with pytest.raises(ValueError, match="out of bounds"):
        build_causal_mask_with_blocks(
            5, blocks={10: [(0, 1)]}, dtype=torch.float32, device="cpu",
        )


def test_invalid_key_range_raises():
    with pytest.raises(ValueError, match="Bad key range"):
        build_causal_mask_with_blocks(
            5, blocks={2: [(3, 2)]}, dtype=torch.float32, device="cpu",
        )
    with pytest.raises(ValueError, match="Bad key range"):
        build_causal_mask_with_blocks(
            5, blocks={2: [(0, 10)]}, dtype=torch.float32, device="cpu",
        )
