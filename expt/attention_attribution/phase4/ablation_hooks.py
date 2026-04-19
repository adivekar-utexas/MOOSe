"""Reversible monkey-patch that zeros one (layer, head)'s attention output.

Mirrors the pattern in phase2.attention_hooks.SpanReducer:
- Wrap the target layer's `self_attn.o_proj.forward`.
- Zero the target head's slice of the input tensor before `o_proj` applies
  its linear projection — this cleanly removes that one head's contribution
  to the residual stream.
- Restore the original forward on context-manager exit.

**Why `o_proj` and not `self_attn.forward`:** Qwen3's eager attention returns
a tuple where `attn_output` has already been merged and projected through
`o_proj` inside the forward. Zeroing a head-slice of the returned tensor is
too late — by then per-head signals are linearly mixed. The `o_proj.forward`
wrapper intercepts the pre-projection tensor (shape `(B, T, H_q * head_dim)`
with each head occupying a contiguous slice) and can zero exactly one head's
contribution before the mixing happens.

GQA note: Qwen3 has `num_attention_heads` (query heads) ≠
`num_key_value_heads`. Head ablation at the query-head level is unaffected
by GQA — the `o_proj` input still has query-head granularity.
"""

from __future__ import annotations

import contextlib
from typing import Any, List


class HeadAblator:
    """Zero one (layer, head)'s contribution before `o_proj`."""

    def __init__(self, layer: int, head: int) -> None:
        self.layer = int(layer)
        self.head = int(head)
        self._handles: List[Any] = []

    @contextlib.contextmanager
    def install(self, model):
        """Context manager: install the patch, restore on exit."""
        try:
            self._install(model)
            yield self
        finally:
            self._uninstall()

    # ------------------------------------------------------------------

    def _install(self, model) -> None:
        from types import MethodType

        inner = getattr(model, "model", None)
        if inner is None:
            raise AttributeError(
                f"Expected model.model.layers on {type(model).__name__}."
            )
        layers = inner.layers
        if not (0 <= self.layer < len(layers)):
            raise IndexError(
                f"Layer {self.layer} out of range [0, {len(layers)})."
            )

        config = model.config
        n_heads = int(config.num_attention_heads)
        hidden = int(config.hidden_size)
        if hidden % n_heads != 0:
            raise ValueError(
                f"hidden_size {hidden} not divisible by num_attention_heads "
                f"{n_heads}; cannot infer head_dim."
            )
        head_dim = hidden // n_heads
        if not (0 <= self.head < n_heads):
            raise IndexError(
                f"Head {self.head} out of range [0, {n_heads})."
            )

        attn = layers[self.layer].self_attn
        o_proj = attn.o_proj
        original_forward = o_proj.forward
        target_head = self.head
        expected_width = n_heads * head_dim

        def wrapped(self_proj, input_tensor, *args,
                    _original=original_forward,
                    _head=target_head, _head_dim=head_dim,
                    _expected_width=expected_width, **kwargs):
            # input_tensor shape: (B, T, n_heads * head_dim) on the forward
            # to `o_proj`. Zero exactly one head's slice. Clone first so
            # upstream activations are untouched.
            if input_tensor.shape[-1] != _expected_width:
                raise RuntimeError(
                    f"HeadAblator: unexpected o_proj input shape "
                    f"{tuple(input_tensor.shape)}; expected last dim "
                    f"{_expected_width}."
                )
            ablated = input_tensor.clone()
            ablated[..., _head * _head_dim:(_head + 1) * _head_dim] = 0.0
            return _original(ablated, *args, **kwargs)

        o_proj.forward = MethodType(wrapped, o_proj)
        self._handles.append((o_proj, original_forward))

    def _uninstall(self) -> None:
        for module, original_forward in self._handles:
            module.forward = original_forward
        self._handles.clear()
