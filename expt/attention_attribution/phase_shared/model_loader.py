"""Qwen3-8B (or arbitrary HF causal-LM) loader used by phases 4, 6, 7.

Factors out the model+tokenizer loading that lives inline in
`phase2_extract.py` so the new phases don't duplicate it. Intentionally thin —
delegates entirely to transformers. Imports are lazy so the module is
importable on CPU-only boxes.
"""

from __future__ import annotations

from typing import Tuple


_DTYPE_ALIASES = {
    "float16": "float16",
    "bfloat16": "bfloat16",
    "float32": "float32",
}


def load_qwen3_eager(
    model_id: str = "Qwen/Qwen3-8B",
    *,
    dtype: str = "bfloat16",
    device: str = "cuda",
) -> Tuple:
    """Load a HF causal LM with eager attention so attention weights are exposed.

    `attn_implementation="eager"` is required because SDPA / Flash-Attention
    kernels don't return attention weights. The rest matches how phase 2
    loads its model (phase2_extract.py:103-114).

    Returns:
      (model, tokenizer) — model is already `.eval()`.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if dtype not in _DTYPE_ALIASES:
        raise ValueError(f"Unknown dtype {dtype!r}. Options: {list(_DTYPE_ALIASES)}")
    torch_dtype = getattr(torch, _DTYPE_ALIASES[dtype])

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        attn_implementation="eager",
        device_map={"": device},
        low_cpu_mem_usage=True,
    )
    model.eval()
    return model, tokenizer
