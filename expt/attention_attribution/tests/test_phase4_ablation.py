"""Tests for Phase 4 (head ablation).

Uses a pure-torch stub model with predictable behavior — no HuggingFace
weights, no GPU required.
"""

from __future__ import annotations

import json
import os
import sys

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from expt.attention_attribution.phase3.importance_agg import (
    aggregate_heads_weighted,
)
from expt.attention_attribution.phase4.ablation_hooks import HeadAblator


# ---------- Stub model -----------------------------------------------------

class _StubConfig:
    def __init__(self, n_layers=2, n_heads=2, head_dim=4):
        self.num_hidden_layers = n_layers
        self.num_attention_heads = n_heads
        self.hidden_size = n_heads * head_dim


class _StubSelfAttn(torch.nn.Module):
    """Self-attention stub — the forward just routes an input to o_proj."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.o_proj = torch.nn.Linear(hidden, hidden, bias=False)
        # Initialize o_proj to identity for easy reasoning.
        with torch.no_grad():
            self.o_proj.weight.copy_(torch.eye(hidden))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, T, hidden). Pretend attention is identity.
        return self.o_proj(x)


class _StubLayer(torch.nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.self_attn = _StubSelfAttn(hidden)


class _StubInner(torch.nn.Module):
    def __init__(self, n_layers: int, hidden: int) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([_StubLayer(hidden) for _ in range(n_layers)])


class _StubModel(torch.nn.Module):
    def __init__(self, n_layers=2, n_heads=2, head_dim=4) -> None:
        super().__init__()
        self.config = _StubConfig(n_layers, n_heads, head_dim)
        self.model = _StubInner(n_layers, n_heads * head_dim)


# ---------- Tests ----------------------------------------------------------

def test_head_ablator_zeros_target_slice():
    model = _StubModel(n_layers=2, n_heads=2, head_dim=4)
    x = torch.arange(1.0, 9.0).reshape(1, 1, 8)  # (B=1, T=1, hidden=8)

    # Baseline: identity o_proj → output == input.
    with torch.no_grad():
        baseline = model.model.layers[0].self_attn(x)
    assert torch.allclose(baseline, x)

    # With HeadAblator(layer=0, head=0): first 4 dims zeroed.
    with HeadAblator(layer=0, head=0).install(model):
        with torch.no_grad():
            ablated_h0 = model.model.layers[0].self_attn(x)
    assert torch.allclose(ablated_h0[..., :4], torch.zeros_like(ablated_h0[..., :4]))
    assert torch.allclose(ablated_h0[..., 4:], x[..., 4:])

    # Restore check: after context exit, identity is back.
    with torch.no_grad():
        restored = model.model.layers[0].self_attn(x)
    assert torch.allclose(restored, x)


def test_head_ablator_targets_correct_head():
    model = _StubModel(n_layers=2, n_heads=2, head_dim=4)
    x = torch.arange(1.0, 9.0).reshape(1, 1, 8)

    with HeadAblator(layer=0, head=1).install(model):
        with torch.no_grad():
            out = model.model.layers[0].self_attn(x)
    # Head 1's slice (dims 4:8) should be zeroed; head 0 (0:4) preserved.
    assert torch.allclose(out[..., :4], x[..., :4])
    assert torch.allclose(out[..., 4:], torch.zeros_like(out[..., 4:]))


def test_head_ablator_other_layer_unaffected():
    model = _StubModel(n_layers=2, n_heads=2, head_dim=4)
    x = torch.arange(1.0, 9.0).reshape(1, 1, 8)

    with HeadAblator(layer=0, head=0).install(model):
        # Layer 1's forward is NOT patched — should still be identity.
        with torch.no_grad():
            out_layer1 = model.model.layers[1].self_attn(x)
    assert torch.allclose(out_layer1, x)


def test_head_ablator_rejects_invalid_indices():
    model = _StubModel(n_layers=2, n_heads=2, head_dim=4)
    with pytest.raises(IndexError):
        with HeadAblator(layer=99, head=0).install(model):
            pass
    with pytest.raises(IndexError):
        with HeadAblator(layer=0, head=99).install(model):
            pass


# ---------- aggregate_heads_weighted round-trip ---------------------------

def _write_importance_json(tmp_path, per_head):
    payload = {
        "model_id": "stub", "mode": "CCC", "n_samples": 1,
        "per_head": per_head,
        "top_k": [[r["layer"], r["head"]] for r in per_head],
    }
    path = os.path.join(tmp_path, "imp.json")
    with open(path, "w") as f:
        json.dump(payload, f)
    return path


def test_aggregate_heads_weighted_reweights_mean(tmp_path):
    # Construct a simple df: 1 mode, 1 sample, 1 criterion, 1 layer, 1 span.
    # Two heads with different attn_mass — weighted mean should match the
    # intuition.
    df = pd.DataFrame([
        {"mode": "CCC", "sample_id": "s0", "target_criterion": "fluency",
         "layer": 0, "head": 0, "span_name": "instr:fluency",
         "attn_mass": 1.0, "span_n_tokens": 10},
        {"mode": "CCC", "sample_id": "s0", "target_criterion": "fluency",
         "layer": 0, "head": 1, "span_name": "instr:fluency",
         "attn_mass": 0.0, "span_n_tokens": 10},
    ])
    # Head 0 weight 3, head 1 weight 1 → weighted mean = (3 * 1 + 1 * 0) / 4 = 0.75
    path = _write_importance_json(tmp_path, [
        {"layer": 0, "head": 0, "score": 3.0},
        {"layer": 0, "head": 1, "score": 1.0},
    ])
    out = aggregate_heads_weighted(df, path, top_k=None)
    assert len(out) == 1
    assert out["attn_mass"].iloc[0] == pytest.approx(0.75, rel=1e-6)


def test_aggregate_heads_weighted_top_k_filter(tmp_path):
    df = pd.DataFrame([
        {"mode": "CCC", "sample_id": "s0", "target_criterion": "fluency",
         "layer": 0, "head": 0, "span_name": "instr:fluency",
         "attn_mass": 1.0, "span_n_tokens": 10},
        {"mode": "CCC", "sample_id": "s0", "target_criterion": "fluency",
         "layer": 0, "head": 1, "span_name": "instr:fluency",
         "attn_mass": 0.0, "span_n_tokens": 10},
    ])
    path = _write_importance_json(tmp_path, [
        {"layer": 0, "head": 0, "score": 3.0},
        {"layer": 0, "head": 1, "score": 1.0},
    ])
    # top_k=1 picks only head 0 → weighted mean = (3*1) / 3 = 1.0
    out = aggregate_heads_weighted(df, path, top_k=1)
    assert out["attn_mass"].iloc[0] == pytest.approx(1.0, rel=1e-6)
