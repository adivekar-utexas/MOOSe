"""Frozen config dataclasses for the three phase CLIs.

Intentionally separate from argparse so logic can be tested and invoked
programmatically without building fake argv.
"""

from dataclasses import dataclass, field
from typing import List, Literal, Optional


@dataclass(frozen=True)
class Phase1Config:
    modes: List[str]
    dataset_name: str
    data_dir: str
    llm_family: str
    n_steps: int
    eval_every: int
    train_batch_size: int
    eval_samples: int
    output_dir: str
    api_key_env: str = "OPENROUTER_API_KEY"
    api_key: Optional[str] = None
    seed: int = 42
    # TextGrad-specific. validation_metric="none" disables the gate entirely
    # so every candidate is accepted. "accuracy" matches the paper's SUMMEVAL
    # default for the `mae` validation regime.
    validation_metric: str = "accuracy"
    validation_gate_samples: int = 50
    loss_batch_size: int = 1
    gradient_batch_size: int = 1
    max_retries: int = 2
    # Which step's prompt to save in optimized_prompts.json.
    #   "best" — highest task-averaged Spearman (original behavior)
    #   "last" — highest-numbered eval_step_N.parquet
    #   an int — exactly that step (e.g. 12 to always take the final step)
    step_policy: object = "best"


@dataclass(frozen=True)
class Phase2Config:
    artifact_path: str
    data_dir: str
    modes: List[str]
    output_dir: str
    model_id: str = "Qwen/Qwen3-8B"
    n_test_samples: int = 100
    dtype: Literal["float16", "bfloat16", "float32"] = "bfloat16"
    device: str = "cuda"
    # None means all 32 layers; a list restricts to those indices (for smoke tests).
    layers: Optional[List[int]] = None
    heads: Optional[List[int]] = None
    # Seed controls which test samples are drawn.
    seed: int = 42
    # Safety cap on prompt length in tokens; extraction aborts if exceeded.
    max_prompt_tokens: int = 6000
    # Multi-GPU sharding. "single" = everything on `device`; "auto" = let
    # transformers split across all visible GPUs (useful when single-GPU
    # memory is tight for long-prompt modes like SSS).
    device_map: Literal["single", "auto"] = "single"


@dataclass(frozen=True)
class Phase3Config:
    phase2_dir: str
    output_dir: str
    modes: List[str]
    head_agg: Literal["mean", "max"] = "max"
    figure_dpi: int = 150
