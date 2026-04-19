"""Phase 4 CLI: head-ablation importance sweep.

Usage:
  CUDA_VISIBLE_DEVICES=0 python -m expt.attention_attribution.phase4_head_ablation \\
      --artifact <runs>/optimized_prompts.json --mode CCC --data-dir expt \\
      --n-samples 10 --top-k 40 --output <figures>/head_importance.json

Produces a JSON summarizing per-(layer, head) score-logit impact. Phase 3
consumes this via `phase3_analyze_v2.py --head-agg importance`.

Cost: L × H × n_samples forward passes. On Qwen3-8B (32 × 32) with 10
samples at ~300ms/forward ≈ 51 minutes on an A100. Use `--layers 0,15,31`
for a smoke test.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List

from expt.attention_attribution.config_extras import Phase4Config


def _parse_args(argv: List[str]) -> Phase4Config:
    p = argparse.ArgumentParser(description="Phase 4: head-ablation importance.")
    p.add_argument("--artifact", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--mode", required=True,
                   help="Mode to replay (must appear in the artifact).")
    p.add_argument("--output", required=True)
    p.add_argument("--model-id", default="Qwen/Qwen3-8B")
    p.add_argument("--n-samples", type=int, default=10)
    p.add_argument("--dtype", default="bfloat16",
                   choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--layers", default="all",
                   help="'all' or comma-separated layer indices.")
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-prompt-tokens", type=int, default=6000)
    args = p.parse_args(argv)
    layers = None if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    return Phase4Config(
        artifact_path=args.artifact, data_dir=args.data_dir, mode=args.mode,
        output_path=args.output, model_id=args.model_id,
        n_samples=args.n_samples, dtype=args.dtype, device=args.device,
        layers=layers, top_k=args.top_k, seed=args.seed,
        max_prompt_tokens=args.max_prompt_tokens,
    )


def main(argv: List[str] | None = None) -> int:
    cfg = _parse_args(argv if argv is not None else sys.argv[1:])

    from prompt_moo.data_input import Dataset
    from prompt_moo.data_structures import DatasetSample
    import dataset as _dataset_module  # noqa: F401  — side-effect: register datasets

    from expt.attention_attribution.phase_shared.model_loader import (
        load_qwen3_eager,
    )
    from expt.attention_attribution.phase2.prompt_reassembly import (
        rehydrate_template,
    )
    from expt.attention_attribution.phase4.head_importance import (
        run_importance_sweep,
        write_importance_json,
    )

    # 1) Load artifact + dataset.
    with open(cfg.artifact_path) as f:
        artifact = json.load(f)
    if cfg.mode not in artifact.get("modes", {}):
        raise ValueError(
            f"Mode {cfg.mode!r} not in artifact. Available: "
            f"{list(artifact.get('modes', {}))}"
        )
    full_dataset = Dataset.of(artifact["dataset"], data_dir=cfg.data_dir)
    tasks_src = list(full_dataset.tasks)

    # 2) Load test samples (same recipe as phase 2).
    test_df = full_dataset.test()
    test_df = test_df.sample(frac=1, random_state=cfg.seed).reset_index(drop=True)
    test_df = test_df.head(cfg.n_samples)
    samples = []
    for i, (_, row) in enumerate(test_df.iterrows()):
        sample_id = f"test_{i:04d}"
        inputs = {c: row[c] for c in full_dataset.input_cols if c in row.index}
        gts = {c: row[c] for c in full_dataset.gt_cols if c in row.index}
        samples.append(DatasetSample(sample_id=sample_id, inputs=inputs,
                                     ground_truths=gts))

    # 3) Load model.
    print(f"Loading model {cfg.model_id} (dtype={cfg.dtype}, device={cfg.device}) ...")
    model, tokenizer = load_qwen3_eager(
        cfg.model_id, dtype=cfg.dtype, device=cfg.device,
    )
    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    layer_indices = list(range(n_layers)) if cfg.layers is None else list(cfg.layers)
    head_indices = list(range(n_heads))
    print(f"Model loaded. L={n_layers}, H={n_heads}. "
          f"Measuring {len(layer_indices)} × {n_heads} per sample.")

    # 4) Rebuild the same template phase 2 used for this mode.
    template = rehydrate_template(
        artifact=artifact, mode_name=cfg.mode, tasks_src=tasks_src,
    )

    # 5) Run the sweep.
    importance = run_importance_sweep(
        model=model, tokenizer=tokenizer, device=cfg.device,
        template=template, samples=samples,
        layer_indices=layer_indices, head_indices=head_indices,
        max_prompt_tokens=cfg.max_prompt_tokens,
    )

    # 6) Write JSON.
    out = write_importance_json(
        output_path=cfg.output_path,
        model_id=cfg.model_id, mode=cfg.mode,
        n_samples_actual=len(samples),
        importance=importance, top_k=cfg.top_k,
    )
    print(f"Wrote importance JSON -> {out}")
    print(f"Top {min(10, cfg.top_k or 10)} heads:")
    sorted_items = sorted(importance.items(), key=lambda kv: kv[1], reverse=True)
    for (l, h), s in sorted_items[:10]:
        print(f"  L{l:02d} H{h:02d}: score={s:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
