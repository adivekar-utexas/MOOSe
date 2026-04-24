"""Eager HF causal-LM loader used by phases 2/4/6/7/8.

Factors out the model+tokenizer loading so each phase doesn't duplicate it.
Despite the legacy name ``load_qwen3_eager``, this function is fully generic —
pass any ``model_id`` accepted by ``AutoModelForCausalLM`` (Qwen3-8B,
Llama-3.1-8B-Instruct, etc.). Imports are lazy so the module is importable
on CPU-only boxes.
"""

from __future__ import annotations

from typing import Tuple


_DTYPE_ALIASES = {
    "float16": "float16",
    "bfloat16": "bfloat16",
    "float32": "float32",
}


def load_eager_causal_lm(
    model_id: str = "Qwen/Qwen3-8B",
    *,
    dtype: str = "bfloat16",
    device: str = "cuda",
    device_map=None,
    max_memory=None,
) -> Tuple:
    """Load a HF causal LM with eager attention so attention weights are exposed.

    `attn_implementation="eager"` is required because SDPA / Flash-Attention
    kernels don't return attention weights.

    Sharding across multiple GPUs:
      Pass ``device_map="auto"`` to have transformers/accelerate split the
      model across all visible GPUs. Useful when single-GPU memory is tight
      (e.g. SSS with long instructions + T>=10000). Optionally pass
      ``max_memory={0: "30GiB", 1: "30GiB", "cpu": "60GiB"}`` to cap per-GPU
      usage and leave headroom for the per-sample attention tensor.

    When ``device_map`` is None (default), the model goes entirely on
    ``device`` — the original single-GPU behavior.

    Returns:
      (model, tokenizer) — model is already ``.eval()``.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if dtype not in _DTYPE_ALIASES:
        raise ValueError(f"Unknown dtype {dtype!r}. Options: {list(_DTYPE_ALIASES)}")
    torch_dtype = getattr(torch, _DTYPE_ALIASES[dtype])

    effective_device_map = (
        device_map if device_map is not None else {"": device}
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        attn_implementation="eager",
        device_map=effective_device_map,
        max_memory=max_memory,
        low_cpu_mem_usage=True,
    )
    model.eval()
    return model, tokenizer


# Backward-compat alias. Old callers used ``load_qwen3_eager`` before this
# was generalized to arbitrary causal LMs. Keep the old name working so
# downstream phase4/6/7/8 scripts don't break.
load_qwen3_eager = load_eager_causal_lm
