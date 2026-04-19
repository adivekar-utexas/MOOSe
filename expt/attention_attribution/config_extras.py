"""Frozen config dataclasses for Phases 4-7.

Kept in a separate module (not merged into `config.py`) so existing Phase
1/2/3 code remains untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional


@dataclass(frozen=True)
class Phase4Config:
    """Head-ablation importance sweep."""
    artifact_path: str
    data_dir: str
    mode: str
    output_path: str
    model_id: str = "Qwen/Qwen3-8B"
    n_samples: int = 10
    dtype: Literal["float16", "bfloat16", "float32"] = "bfloat16"
    device: str = "cuda"
    # None = all layers; list = only measure these layer indices.
    layers: Optional[List[int]] = None
    # Top-K heads to emit in the "top_k" JSON field; None = all.
    top_k: Optional[int] = 50
    seed: int = 42
    max_prompt_tokens: int = 6000


@dataclass(frozen=True)
class Phase5Config:
    """Length-normalized Condition 3."""
    artifact_path: str
    output_path: str
    # "median" → compute across all instructions in the artifact.
    # Pass an int to force a specific target token count.
    target: str = "median"
    tolerance: int = 5
    max_retries: int = 3
    llm_family: str = "qwen3"
    api_key_env: str = "OPENROUTER_API_KEY"
    # Minimum Jaccard overlap over content words (rough meaning preservation).
    min_keyword_overlap: float = 0.8
    tokenizer_model_id: str = "Qwen/Qwen3-8B"


@dataclass(frozen=True)
class Phase6Config:
    """Gradient-LLM attention replay."""
    run_dir: str
    mode: str
    output_dir: str
    data_dir: str
    model_id: str = "Qwen/Qwen3-8B"
    n_samples: int = 50
    dtype: Literal["float16", "bfloat16", "float32"] = "bfloat16"
    device: str = "cuda"
    layers: Optional[List[int]] = None
    seed: int = 42
    classifier: Literal["keyword"] = "keyword"
    max_prompt_tokens: int = 8000


@dataclass(frozen=True)
class Phase7Config:
    """Optimizer-LLM attention replay."""
    run_dir: str
    mode: str
    output_dir: str
    model_id: str = "Qwen/Qwen3-8B"
    dtype: Literal["float16", "bfloat16", "float32"] = "bfloat16"
    device: str = "cuda"
    layers: Optional[List[int]] = None
    max_prompt_tokens: int = 8000
