"""Phase 5 CLI: neutral-filler padding for length-normalized Condition 3.

Deterministic, content-preserving replacement for LLM paraphrasing. Every
optimized instruction is kept byte-for-byte unchanged; shorter ones are
padded with a fixed criterion-neutral filler string so that all criteria
within a mode reach the same token length.

Usage (default: pad each mode to its OWN max — no truncation anywhere):
  python -m expt.attention_attribution.phase5_normalize \\
      --artifact <runs>/optimized_prompts.json \\
      --target per-mode-max \\
      --output <runs>/optimized_prompts_padded.json

Alternatives:
  --target global-max   (same absolute length across all modes)
  --target 1280         (fixed length; hard-truncates anything longer)

Downstream (no code changes): point `phase2_extract.py --artifact` at the
output file and re-run Phase 2 / Phase 3. The _normalized_meta block
records provenance (filler hash, original lengths, target strategy).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

from expt.attention_attribution.config_extras import Phase5Config


def _parse_args(argv: List[str]) -> Phase5Config:
    p = argparse.ArgumentParser(description="Phase 5: neutral-filler padding.")
    p.add_argument("--artifact", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--target", default="per-mode-max",
                   help="'per-mode-max' (default), 'global-max', 'median', "
                        "or an integer token count.")
    p.add_argument("--filler", default=None,
                   help="Custom filler string. Default: criterion-neutral "
                        "scoring boilerplate (see phase5.padder.DEFAULT_FILLER).")
    p.add_argument("--tokenizer-model-id", default="Qwen/Qwen3-8B",
                   help="Token counts measured against this tokenizer — must "
                        "match the Phase 2 model.")
    args = p.parse_args(argv)
    return Phase5Config(
        artifact_path=args.artifact, output_path=args.output,
        target=args.target, filler=args.filler,
        tokenizer_model_id=args.tokenizer_model_id,
    )


def main(argv: List[str] | None = None) -> int:
    cfg = _parse_args(argv if argv is not None else sys.argv[1:])

    from transformers import AutoTokenizer

    from expt.attention_attribution.phase5.length_stats import (
        iter_mode_criterion_instructions,
        measure_instruction_lengths,
        pick_per_mode_target,
        pick_target,
    )
    from expt.attention_attribution.phase5.padder import (
        DEFAULT_FILLER,
        pad_to_length,
    )
    from expt.attention_attribution.phase5.artifact_mutator import (
        build_padded_artifact,
    )

    filler = cfg.filler or DEFAULT_FILLER

    # 1) Load artifact and tokenizer.
    with open(cfg.artifact_path) as f:
        artifact = json.load(f)
    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_model_id, use_fast=True)

    # 2) Measure current lengths and resolve target strategy.
    lengths = measure_instruction_lengths(artifact, tokenizer)
    if cfg.target == "per-mode-max":
        per_mode_target = pick_per_mode_target(lengths)
    else:
        resolved = pick_target(lengths, cfg.target)
        per_mode_target = {mode: resolved for mode in lengths}

    print(f"Target strategy: {cfg.target}")
    for mode, target in per_mode_target.items():
        print(f"  [{mode}] target={target} tokens")
    print()
    for mode, per_crit in lengths.items():
        target = per_mode_target[mode]
        for criterion, n in per_crit.items():
            delta = target - n
            op = "pad +" if delta > 0 else ("truncate -" if delta < 0 else "noop")
            print(f"  [{mode}/{criterion}] original={n} → target={target} "
                  f"({op}{abs(delta)} tokens)")

    # 3) Pad every instruction.
    padded_texts: Dict[Tuple[str, str], str] = {}
    n_truncated = 0
    for mode, criterion, instruction in iter_mode_criterion_instructions(artifact):
        target = per_mode_target[mode]
        result = pad_to_length(
            instruction, target_tokens=target, tokenizer=tokenizer,
            filler=filler,
        )
        padded_texts[(mode, criterion)] = result.text
        if result.truncated:
            n_truncated += 1
            print(f"  [WARN] {mode}/{criterion} truncated "
                  f"({result.n_tokens_original} → {target}).", file=sys.stderr)

    if n_truncated > 0:
        print(f"\n{n_truncated} instruction(s) were hard-truncated. To avoid "
              f"any content loss use --target per-mode-max or global-max.",
              file=sys.stderr)

    # 4) Splice padded instructions into a new artifact.
    new_artifact = build_padded_artifact(
        original_artifact=artifact,
        padded_instructions=padded_texts,
        per_mode_targets=per_mode_target,
        original_lengths=lengths,
        tokenizer_model_id=cfg.tokenizer_model_id,
        filler_text=filler,
        target_strategy=cfg.target,
    )
    os.makedirs(os.path.dirname(cfg.output_path) or ".", exist_ok=True)
    with open(cfg.output_path, "w") as f:
        json.dump(new_artifact, f, indent=2, default=str)
    print(f"\nWrote padded artifact -> {cfg.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
