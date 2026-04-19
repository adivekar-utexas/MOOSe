"""Phase 5 CLI: rewrite optimized instructions to a uniform token count.

Usage:
  python -m expt.attention_attribution.phase5_normalize \\
      --artifact <runs>/optimized_prompts.json \\
      --target median --tolerance 5 --llm-family qwen3 \\
      --output <runs>/optimized_prompts_normalized.json

Downstream (no code changes): point `phase2_extract.py --artifact` at the
output file and re-run Phase 2 / Phase 3.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

from expt.attention_attribution.config_extras import Phase5Config


def _parse_args(argv: List[str]) -> Phase5Config:
    p = argparse.ArgumentParser(description="Phase 5: length-normalize instructions.")
    p.add_argument("--artifact", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--target", default="median",
                   help="'median' (default) or an integer token count.")
    p.add_argument("--tolerance", type=int, default=5)
    p.add_argument("--max-retries", type=int, default=3)
    p.add_argument("--llm-family", default="qwen3",
                   help="Key into expt.runner.LLM_CONFIGS for the rewriter LLM.")
    p.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    p.add_argument("--min-keyword-overlap", type=float, default=0.8)
    p.add_argument("--tokenizer-model-id", default="Qwen/Qwen3-8B",
                   help="Token counts measured against this tokenizer — must "
                        "match the Phase 2 model.")
    args = p.parse_args(argv)
    return Phase5Config(
        artifact_path=args.artifact, output_path=args.output,
        target=args.target, tolerance=args.tolerance,
        max_retries=args.max_retries, llm_family=args.llm_family,
        api_key_env=args.api_key_env,
        min_keyword_overlap=args.min_keyword_overlap,
        tokenizer_model_id=args.tokenizer_model_id,
    )


def main(argv: List[str] | None = None) -> int:
    cfg = _parse_args(argv if argv is not None else sys.argv[1:])

    # dotenv for OPENROUTER_API_KEY (mirrors phase1_sweep behaviour).
    try:
        from dotenv import load_dotenv
        for candidate in ("_env", ".env"):
            if os.path.exists(candidate):
                load_dotenv(candidate)
                break
    except ImportError:
        pass

    from transformers import AutoTokenizer

    from expt.attention_attribution.phase5.length_stats import (
        iter_mode_criterion_instructions,
        measure_instruction_lengths,
        pick_target,
    )
    from expt.attention_attribution.phase5.rewriter import (
        build_litellm_client,
        rewrite_to_length,
    )
    from expt.attention_attribution.phase5.artifact_mutator import (
        build_normalized_artifact,
    )
    from runner import LLM_CONFIGS  # deferred so imports don't fail when unused

    if cfg.llm_family not in LLM_CONFIGS:
        raise ValueError(
            f"Unknown llm_family {cfg.llm_family!r}. Options: "
            f"{sorted(LLM_CONFIGS)}"
        )
    llm_cfg = LLM_CONFIGS[cfg.llm_family]
    model_id = llm_cfg["other_model"]  # use the larger model for rewrite quality
    providers = llm_cfg.get("providers", {}).get(model_id)

    # 1) Load artifact and tokenizer.
    with open(cfg.artifact_path) as f:
        artifact = json.load(f)
    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_model_id, use_fast=True)

    # 2) Measure current lengths and resolve target.
    lengths = measure_instruction_lengths(artifact, tokenizer)
    target = pick_target(lengths, cfg.target)
    print(f"Target token count: {target} (tolerance ±{cfg.tolerance})")
    for mode, per_crit in lengths.items():
        for criterion, n in per_crit.items():
            delta = n - target
            print(f"  [{mode}/{criterion}] current={n} (Δ={delta:+d})")

    # 3) Rewrite each instruction.
    api_key = os.getenv(cfg.api_key_env)
    client = build_litellm_client(
        model=model_id, providers=providers, api_key=api_key,
    )
    rewrites: Dict[Tuple[str, str], str] = {}
    failures: List[Tuple[str, str, str]] = []  # (mode, criterion, reason)
    for mode, criterion, instruction in iter_mode_criterion_instructions(artifact):
        try:
            result = rewrite_to_length(
                instruction,
                target_tokens=target,
                tokenizer=tokenizer,
                llm_client=client,
                tolerance=cfg.tolerance,
                max_retries=cfg.max_retries,
                min_keyword_overlap=cfg.min_keyword_overlap,
            )
        except Exception as e:  # noqa: BLE001 — surface per-instruction failures
            failures.append((mode, criterion, str(e)))
            print(f"[ERROR] {mode}/{criterion}: {e}", file=sys.stderr)
            continue
        rewrites[(mode, criterion)] = result.text
        print(f"  [{mode}/{criterion}] rewrote to {result.n_tokens} tokens "
              f"(overlap={result.keyword_overlap:.2f}, retries={result.retries_used})")

    if failures:
        print(f"\n{len(failures)} rewrite(s) failed; refusing to emit "
              f"a partial normalized artifact.", file=sys.stderr)
        return 2

    # 4) Splice rewrites into artifact and write.
    new_artifact = build_normalized_artifact(
        original_artifact=artifact, rewrites=rewrites,
        tokenizer_model_id=cfg.tokenizer_model_id,
        target_tokens=target, tolerance=cfg.tolerance,
    )
    os.makedirs(os.path.dirname(cfg.output_path) or ".", exist_ok=True)
    with open(cfg.output_path, "w") as f:
        json.dump(new_artifact, f, indent=2, default=str)
    print(f"Wrote normalized artifact -> {cfg.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
