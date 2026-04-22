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
    """Length-normalized Condition 3 via deterministic neutral-filler padding.

    No LLM is involved. Each criterion's optimized instruction is preserved
    byte-for-byte; shorter instructions are padded with a criterion-neutral
    filler string to reach a uniform target length.

    Target strategies:
      - "per-mode-max" (default): each mode pads to its OWN longest
        instruction. Pad-only, no truncation, cleanest causal signal.
      - "global-max": every mode pads to the global maximum across all
        instructions. Higher token budget but makes cross-mode comparisons
        use the exact same absolute length.
      - int (as string): force a specific target. If smaller than an
        instruction, that instruction is hard-truncated.
      - "median": median across every (mode, criterion) length (legacy
        strategy; requires truncation of long instructions).
    """
    artifact_path: str
    output_path: str
    target: str = "per-mode-max"
    # Custom filler string; empty/None → DEFAULT_FILLER from padder.py.
    filler: Optional[str] = None
    tokenizer_model_id: str = "Qwen/Qwen3-8B"


@dataclass(frozen=True)
class Phase8Config:
    """Criterion-order permutation re-extract.

    ``criterion_orders`` holds one or more permutations to iterate over in a
    single CLI invocation. Each order produces per-mode parquets named
    ``<mode>__<order_tag>.parquet``.
    """
    artifact_path: str
    data_dir: str
    modes: List[str]
    output_dir: str
    # One or more permutations, e.g.:
    #   [["consistency", "coherence", "relevance", "fluency"],
    #    ["relevance", "consistency", "fluency", "coherence"]]
    criterion_orders: List[List[str]]
    model_id: str = "Qwen/Qwen3-8B"
    n_samples: int = 100
    dtype: Literal["float16", "bfloat16", "float32"] = "bfloat16"
    device: str = "cuda"
    layers: Optional[List[int]] = None
    seed: int = 42
    max_prompt_tokens: int = 6000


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
