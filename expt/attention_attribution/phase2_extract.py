"""Phase 2 CLI: local attention extraction on Qwen3-8B.

Consumes `optimized_prompts.json` produced by phase1_sweep, iterates over
requested modes and test samples, runs teacher-forced forward passes with
per-layer span-reduction hooks, and writes per-sample parquet parts
(finalized into `<mode>.parquet` per mode).

Usage:
  CUDA_VISIBLE_DEVICES=0 python -m expt.attention_attribution.phase2_extract \\
      --artifact expt/attention_attribution/runs/optimized_prompts.json \\
      --data-dir expt --modes SINGLE_TASK,CCC --n-samples 100 \\
      --output-dir expt/attention_attribution/attn
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List

from expt.attention_attribution.config import Phase2Config


def _parse_args(argv: List[str]) -> Phase2Config:
    p = argparse.ArgumentParser(description="Phase 2: local attention extraction.")
    p.add_argument("--artifact", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--modes", required=True,
                   help="Comma-separated mode list; must appear in the artifact")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--model-id", default="Qwen/Qwen3-8B")
    p.add_argument("--n-samples", type=int, default=100)
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--layers", default="all",
                   help="'all' or comma-separated layer indices (e.g. '0,15,31')")
    p.add_argument("--heads", default="all",
                   help="'all' or comma-separated head indices")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-prompt-tokens", type=int, default=6000)
    p.add_argument("--device-map", default="single", choices=["single", "auto"],
                   help="'single' (default) places the whole model on --device. "
                        "'auto' shards across all visible GPUs via HuggingFace "
                        "accelerate — useful when single-GPU memory is tight, "
                        "e.g. for SSS with long instructions at T>=10000. "
                        "With 'auto', keep --device as cuda:0 (the input "
                        "embedding device).")
    args = p.parse_args(argv)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    layers = None if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    heads = None if args.heads == "all" else [int(x) for x in args.heads.split(",")]
    return Phase2Config(
        artifact_path=args.artifact,
        data_dir=args.data_dir,
        modes=modes,
        output_dir=args.output_dir,
        model_id=args.model_id,
        n_test_samples=args.n_samples,
        dtype=args.dtype,
        device=args.device,
        layers=layers,
        heads=heads,
        seed=args.seed,
        max_prompt_tokens=args.max_prompt_tokens,
        device_map=args.device_map,
    )


def main(argv: List[str] | None = None) -> int:
    cfg = _parse_args(argv if argv is not None else sys.argv[1:])

    # Load all phase1/phase2 modules that don't depend on torch first (so
    # --help and config parsing work on CPU-only boxes).
    from prompt_moo.data_input import Dataset
    import dataset as _dataset_module  # noqa: F401  — registers SummEval etc
    from expt.attention_attribution.phase2.prompt_reassembly import rehydrate_template
    from expt.attention_attribution.phase2.extractor import extract_sample
    from expt.attention_attribution.phase2.writer import (
        append_sample,
        completed_sample_ids,
        finalize_mode,
    )

    # Now the heavy imports.
    from expt.attention_attribution.phase_shared.model_loader import (
        load_qwen3_eager,
    )

    with open(cfg.artifact_path) as f:
        artifact = json.load(f)

    dataset_name = artifact["dataset"]
    full_dataset = Dataset.of(dataset_name, data_dir=cfg.data_dir)
    tasks_src = list(full_dataset.tasks)

    # Load test samples once. PromptAlgorithm uses a shuffled test set; we
    # mirror that behavior via Dataset.test() with a deterministic seed.
    test_df = full_dataset.test()
    test_df = test_df.sample(frac=1, random_state=cfg.seed).reset_index(drop=True)
    test_df = test_df.head(cfg.n_test_samples)

    effective_device_map = None if cfg.device_map == "auto" else {"": cfg.device}
    if cfg.device_map == "auto":
        print(f"Loading model {cfg.model_id} with device_map='auto' "
              f"(sharding across all visible GPUs)...")
    else:
        print(f"Loading model {cfg.model_id} "
              f"(dtype={cfg.dtype}, device={cfg.device}) ...")
    model, tokenizer = load_qwen3_eager(
        cfg.model_id, dtype=cfg.dtype, device=cfg.device,
        device_map=("auto" if cfg.device_map == "auto" else None),
    )
    print(f"Model loaded. Config: L={model.config.num_hidden_layers} "
          f"H={model.config.num_attention_heads}")
    if cfg.device_map == "auto" and hasattr(model, "hf_device_map"):
        print(f"Device map: {model.hf_device_map}")

    os.makedirs(cfg.output_dir, exist_ok=True)

    for mode_name in cfg.modes:
        if mode_name not in artifact.get("modes", {}):
            print(f"[skip] mode {mode_name!r} not in artifact", file=sys.stderr)
            continue

        print(f"\n=== Mode {mode_name} ===")
        try:
            template = rehydrate_template(
                artifact=artifact, mode_name=mode_name, tasks_src=tasks_src,
            )
        except Exception as e:
            print(f"[skip] mode {mode_name!r}: rehydrate_template failed: {e}",
                  file=sys.stderr)
            continue

        already_done = set(completed_sample_ids(cfg.output_dir, mode_name))
        total = len(test_df)
        for i, (_, row) in enumerate(test_df.iterrows()):
            sample_id = f"test_{i:04d}"
            if sample_id in already_done:
                continue

            inputs = {c: row[c] for c in full_dataset.input_cols if c in row.index}
            gts = {c: row[c] for c in full_dataset.gt_cols if c in row.index}
            from prompt_moo.data_structures import DatasetSample
            sample = DatasetSample(sample_id=sample_id, inputs=inputs, ground_truths=gts)

            try:
                df = extract_sample(
                    mode_name=mode_name,
                    template=template,
                    sample=sample,
                    tokenizer=tokenizer,
                    model=model,
                    device=cfg.device,
                    dtype=cfg.dtype,
                    layer_subset=cfg.layers,
                    head_subset=cfg.heads,
                    max_prompt_tokens=cfg.max_prompt_tokens,
                )
            except Exception as e:  # noqa: BLE001
                print(f"  [sample {sample_id}] error: {e}", file=sys.stderr)
                continue

            append_sample(cfg.output_dir, mode_name, df)
            print(f"  [{i+1}/{total}] {sample_id}: {len(df)} rows")

        final_path = finalize_mode(cfg.output_dir, mode_name)
        print(f"Finalized {mode_name} -> {final_path}")

    print("Phase 2 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
