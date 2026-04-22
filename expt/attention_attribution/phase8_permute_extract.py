"""Phase 8 CLI: re-extract attention with permuted criterion order.

Tests whether the fluency-attractor pattern in SCC/CCC routing matrices is
positional (goes away when fluency isn't first) or content-driven (stays
put regardless of order).

Usage (single order):
  CUDA_VISIBLE_DEVICES=0 python -m expt.attention_attribution.phase8_permute_extract \\
      --artifact <runs>/optimized_prompts.json \\
      --data-dir expt --modes SCC,CCC \\
      --order consistency,coherence,relevance,fluency \\
      --n-samples 100 --layers 0,10,20,31 \\
      --output-dir <attn_permuted>

Usage (multiple orders in one run — model loads only once):
  CUDA_VISIBLE_DEVICES=0 python -m expt.attention_attribution.phase8_permute_extract \\
      --artifact <runs>/optimized_prompts.json \\
      --data-dir expt --modes SCC,CCC \\
      --order consistency,coherence,relevance,fluency \\
      --order relevance,consistency,fluency,coherence \\
      --n-samples 100 --output-dir <attn_permuted>

Output: one parquet per (mode, order) named `<mode>__<order_tag>.parquet`,
e.g. CCC__consistency_coherence_relevance_fluency.parquet and
     CCC__relevance_consistency_fluency_coherence.parquet.

Re-run Phase 3 (or phase3_analyze_v2) on this output-dir to get the
permuted routing matrices.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import List

from expt.attention_attribution.config_extras import Phase8Config


_SAFE_RE = re.compile(r"[^A-Za-z0-9_.-]")


def _safe(s: str) -> str:
    return _SAFE_RE.sub("_", s)


def _parse_args(argv: List[str]) -> Phase8Config:
    p = argparse.ArgumentParser(description="Phase 8: criterion-order permutation.")
    p.add_argument("--artifact", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--modes", required=True,
                   help="Comma-separated modes (each must appear in the artifact).")
    p.add_argument("--order", required=True, action="append",
                   help="Comma-separated criterion names in desired order. "
                        "Pass --order multiple times to run several "
                        "permutations in one invocation (the model is loaded "
                        "only once). "
                        "e.g. --order consistency,coherence,relevance,fluency "
                        "     --order relevance,consistency,fluency,coherence")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--model-id", default="Qwen/Qwen3-8B")
    p.add_argument("--n-samples", type=int, default=100)
    p.add_argument("--dtype", default="bfloat16",
                   choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--layers", default="all")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-prompt-tokens", type=int, default=6000)
    args = p.parse_args(argv)
    layers = None if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    orders = [
        [c.strip() for c in raw.split(",") if c.strip()]
        for raw in args.order
    ]
    return Phase8Config(
        artifact_path=args.artifact, data_dir=args.data_dir,
        modes=modes, output_dir=args.output_dir,
        criterion_orders=orders, model_id=args.model_id,
        n_samples=args.n_samples, dtype=args.dtype, device=args.device,
        layers=layers, seed=args.seed,
        max_prompt_tokens=args.max_prompt_tokens,
    )


def main(argv: List[str] | None = None) -> int:
    cfg = _parse_args(argv if argv is not None else sys.argv[1:])

    from prompt_moo.data_input import Dataset
    from prompt_moo.data_structures import DatasetSample
    import dataset as _dataset_module  # noqa: F401

    from expt.attention_attribution.phase2.extractor import extract_sample
    from expt.attention_attribution.phase2.prompt_reassembly import (
        rehydrate_template,
    )
    from expt.attention_attribution.phase2.writer import (
        append_sample,
        completed_sample_ids,
        finalize_mode,
    )
    from expt.attention_attribution.phase8.permute import permute_template
    from expt.attention_attribution.phase_shared.model_loader import (
        load_qwen3_eager,
    )

    # Validate every permutation against dataset up-front.
    with open(cfg.artifact_path) as f:
        artifact = json.load(f)
    full_dataset = Dataset.of(artifact["dataset"], data_dir=cfg.data_dir)
    tasks_src = list(full_dataset.tasks)
    task_names = [t.task_name for t in tasks_src]
    for order in cfg.criterion_orders:
        if sorted(order) != sorted(task_names):
            raise ValueError(
                f"--order must be a permutation of {task_names!r}; "
                f"got {order!r}"
            )
    print(f"Permuted orders to process ({len(cfg.criterion_orders)}):")
    for order in cfg.criterion_orders:
        print(f"  - {order}")

    # Load samples (same recipe as phase 2).
    test_df = full_dataset.test()
    test_df = test_df.sample(frac=1, random_state=cfg.seed).reset_index(drop=True)
    test_df = test_df.head(cfg.n_samples)

    print(f"Loading model {cfg.model_id} ...")
    model, tokenizer = load_qwen3_eager(
        cfg.model_id, dtype=cfg.dtype, device=cfg.device,
    )
    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    print(f"Model loaded. L={n_layers} H={n_heads}")

    os.makedirs(cfg.output_dir, exist_ok=True)

    for order in cfg.criterion_orders:
        order_tag = "_".join(order)
        print(f"\n### Order: {order_tag} ###")
        for mode_name in cfg.modes:
            if mode_name not in artifact.get("modes", {}):
                print(f"[skip] mode {mode_name!r} not in artifact.", file=sys.stderr)
                continue

            # Rehydrate + permute.
            try:
                base_template = rehydrate_template(
                    artifact=artifact, mode_name=mode_name, tasks_src=tasks_src,
                )
                template = permute_template(base_template, order)
            except Exception as e:
                print(f"[skip] mode {mode_name!r}: rehydrate/permute failed: {e}",
                      file=sys.stderr)
                continue

            # Name the per-mode parquet so it carries the order tag.
            mode_label = f"{mode_name}__{order_tag}"
            already_done = set(completed_sample_ids(cfg.output_dir, mode_label))
            total = len(test_df)
            print(f"\n=== Mode {mode_name} (order={order_tag}) ===")
            for i, (_, row) in enumerate(test_df.iterrows()):
                sample_id = f"test_{i:04d}"
                if sample_id in already_done:
                    continue
                inputs = {c: row[c] for c in full_dataset.input_cols if c in row.index}
                gts = {c: row[c] for c in full_dataset.gt_cols if c in row.index}
                sample = DatasetSample(sample_id=sample_id, inputs=inputs,
                                       ground_truths=gts)
                try:
                    df = extract_sample(
                        mode_name=mode_label, template=template, sample=sample,
                        tokenizer=tokenizer, model=model,
                        device=cfg.device, dtype=cfg.dtype,
                        layer_subset=cfg.layers, max_prompt_tokens=cfg.max_prompt_tokens,
                    )
                except Exception as e:  # noqa: BLE001
                    print(f"  [sample {sample_id}] error: {e}", file=sys.stderr)
                    continue
                append_sample(cfg.output_dir, mode_label, df)
                print(f"  [{i+1}/{total}] {sample_id}: {len(df)} rows")

            final_path = finalize_mode(cfg.output_dir, mode_label)
            print(f"Finalized {mode_label} -> {final_path}")

    print("\nPhase 8 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
