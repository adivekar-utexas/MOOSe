"""Per-layer attention capture and span-reduction hooks for Qwen3-8B.

The eager attention implementation in HuggingFace returns `(attn_output,
attn_weights, past_key_value)` from `forward`. We install a pre-forward patch
on each `self_attn` module that saves the attention weights tensor into a
side-channel dict after softmax. A post-layer reduction hook then consumes
that tensor, computes `attn_weights[:, :, score_positions, :] @ span_mask.T`
to get per-(head, score-token, span) mass, writes to the preallocated output
buffer, and releases the captured tensor.

Memory discipline: at most one layer's full attention tensor (~1.1 GB bf16
for T=3000) exists at any time; everything else is the tiny reduced buffer
(~144 KB).

This module imports torch / transformers lazily so the package is importable
without a GPU for Phase 1 users.
"""

from __future__ import annotations

import contextlib
from typing import Any, Dict, List, Optional, Sequence


class SpanReducer:
    """Captures attention per layer and reduces to (H, |scores|, |spans|)."""

    def __init__(
        self,
        *,
        score_positions: Sequence[int],
        span_membership,   # torch.Tensor of shape (S, T), float32, on model device
        output_buffer,     # torch.Tensor of shape (L, H, |scores|, S) on CPU
        layer_subset: Optional[Sequence[int]] = None,
    ):
        import torch  # local import so phase-1 machines don't need torch
        self._torch = torch
        self.score_positions = list(score_positions)
        self.span_membership = span_membership  # (S, T)
        self.output_buffer = output_buffer      # preallocated
        self.layer_subset = set(layer_subset) if layer_subset is not None else None
        self._score_idx_tensor = torch.tensor(self.score_positions, dtype=torch.long,
                                              device=span_membership.device)
        self._handles: List[Any] = []
        self._side_channel: Dict[int, Any] = {}  # layer_idx -> captured weights
        # Multi-GPU support: when the model is sharded via device_map="auto",
        # different layers may live on different devices. Cache the score
        # index and membership matrix per-device so the reduction matmul can
        # run on whichever GPU the attention tensor landed on.
        self._device_cache: Dict[Any, Dict[str, Any]] = {}

    # ----- Attention capture: monkey-patch decoder-layer forward -----------

    @contextlib.contextmanager
    def install(self, model):
        """Context manager that installs hooks and restores on exit."""
        try:
            self._install_capture(model)
            yield self
        finally:
            self._uninstall_capture()

    def _install_capture(self, model) -> None:
        """Monkey-patch each decoder layer's self_attn.forward.

        Qwen3's attention module (transformers.models.qwen3.modeling_qwen3.Qwen3Attention
        in transformers >=4.45) returns `(attn_output, attn_weights)` when
        called with `output_attentions=True`. We force that flag on via the
        layer's forward kwargs.
        """
        from types import MethodType

        model_layers = self._get_decoder_layers(model)
        for layer_idx, layer in enumerate(model_layers):
            if self.layer_subset is not None and layer_idx not in self.layer_subset:
                continue
            attn = layer.self_attn
            original_forward = attn.forward

            def wrapped(self_attn, *args, _layer_idx=layer_idx,
                        _original=original_forward, **kwargs):
                kwargs["output_attentions"] = True
                out = _original(*args, **kwargs)
                # Many implementations return (attn_output, attn_weights[, past])
                attn_weights = out[1] if isinstance(out, tuple) and len(out) >= 2 else None
                if attn_weights is not None:
                    self._capture_and_reduce(_layer_idx, attn_weights)
                # Drop the weights from the tuple to save downstream memory.
                if isinstance(out, tuple):
                    out = (out[0], None) + out[2:]
                return out

            attn.forward = MethodType(wrapped, attn)
            self._handles.append((attn, original_forward))

    def _uninstall_capture(self) -> None:
        for attn, original_forward in self._handles:
            attn.forward = original_forward
        self._handles.clear()

    def _get_decoder_layers(self, model):
        # Standard HF causal-LM shape: model.model.layers is a ModuleList.
        inner = getattr(model, "model", None)
        if inner is None:
            raise AttributeError(
                f"Expected model.model.layers on {type(model).__name__}."
            )
        return inner.layers

    # ----- Per-layer reduction --------------------------------------------

    def _get_cache_for(self, device):
        """Return (or lazily create) device-local copies of score_idx / membership.

        When the model is sharded across GPUs, each layer's attention tensor
        lives on that layer's device. We cache the tiny (4 longs) score index
        and the small (S, T float32) membership matrix per-device so the
        matmul stays on-device without cross-GPU copies of the big attention
        tensor.
        """
        key = str(device)
        cached = self._device_cache.get(key)
        if cached is None:
            cached = {
                "score_idx": self._score_idx_tensor.to(device, non_blocking=True),
                "membership": self.span_membership.to(device, non_blocking=True),
            }
            self._device_cache[key] = cached
        return cached

    def _capture_and_reduce(self, layer_idx: int, attn_weights) -> None:
        """Receive (1, H, T, T) weights; reduce and release."""
        torch = self._torch
        with torch.no_grad():
            # attn_weights: (batch=1, num_heads, T, T). When the model is
            # sharded, this tensor is on whichever device owns this layer.
            cache = self._get_cache_for(attn_weights.device)
            # Slice rows at score positions: (1, H, |scores|, T)
            rows = attn_weights.index_select(dim=2, index=cache["score_idx"])
            # Reduce to (1, H, |scores|, S) by matmul with span_membership^T
            # span_membership: (S, T); membership^T: (T, S)
            # rows: (1, H, |scores|, T)
            # result: (1, H, |scores|, S)
            reduced = rows.float() @ cache["membership"].float().T
            reduced_cpu = reduced[0].detach().to("cpu")
            self.output_buffer[layer_idx].copy_(reduced_cpu)
        # Release the captured tensor ASAP. Python will GC once references drop,
        # but explicitly drop any temporaries here.
        del attn_weights
