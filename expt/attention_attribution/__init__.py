"""Attention attribution experiment on PromptMOO optimized prompts.

Self-contained package. Phase 1 (API, no GPU) produces optimized prompts for
each decomposition mode; Phase 2 (local GPU) extracts attention from Qwen3-8B
on those prompts; Phase 3 (CPU) aggregates into 4x4 routing matrices and plots.

Entry points:
    python -m expt.attention_attribution.phase1_sweep
    python -m expt.attention_attribution.phase2_extract
    python -m expt.attention_attribution.phase3_analyze
"""
