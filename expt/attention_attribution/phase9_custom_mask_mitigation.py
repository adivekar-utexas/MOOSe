"""Phase 9 CLI: custom-mask mitigation experiment.

Mirrors `phase2_extract.py`'s argument shape and per-mode + per-sample loop,
but at each sample runs `extract_sample_masked` instead of `extract_sample`.
Outputs two parquets per mode:

  <output-dir>/<MODE>.parquet          predictions (criterion x condition)
  <output-dir>/<MODE>__routing.parquet routing matrices under both conditions

Usage:
  CUDA_VISIBLE_DEVICES=0 python -m expt.attention_attribution.phase9_custom_mask_mitigation \\
      --artifact Results/<...>/optimized_prompts.json \\
      --data-dir expt \\
      --model-id Qwen/Qwen3-8B \\
      --modes SINGLE_TASK,SSS,SSC,SCC,CCC \\
      --n-samples 100 \\
      --max-new-tokens 80 \\
      --output-dir Results/<...>/custom_mask_mitigation
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class Phase9Config:
    artifact_path: str
    data_dir: str
    modes: List[str]
    output_dir: str
    model_id: str
    n_samples: int
    dtype: str
    device: str
    seed: int
    max_new_tokens: int
    max_prompt_tokens: int
    device_map: str
    layers: Optional[List[int]]


def _parse_args(argv: List[str]) -> Phase9Config:
    p = argparse.ArgumentParser(
        description="Phase 9: custom-mask mitigation via dynamic instruction masking."
    )
    p.add_argument("--artifact", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--modes", required=True,
                   help="Comma-separated mode list; must appear in the artifact.")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--model-id", default="Qwen/Qwen3-8B")
    p.add_argument("--n-samples", type=int, default=100)
    p.add_argument("--dtype", default="bfloat16",
                   choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-new-tokens", type=int, default=80,
                   help="Hard cap on generated tokens per sample.")
    p.add_argument("--max-prompt-tokens", type=int, default=6000)
    p.add_argument("--device-map", default="single",
                   choices=["single", "auto"],
                   help="'single' (default) places the whole model on --device. "
                        "'auto' shards across all visible GPUs via accelerate.")
    p.add_argument("--layers", default="all",
                   help="'all' or comma-separated layer indices (e.g. '0,15,31')")
    args = p.parse_args(argv)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    layers = None if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    return Phase9Config(
        artifact_path=args.artifact,
        data_dir=args.data_dir,
        modes=modes,
        output_dir=args.output_dir,
        model_id=args.model_id,
        n_samples=args.n_samples,
        dtype=args.dtype,
        device=args.device,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        max_prompt_tokens=args.max_prompt_tokens,
        device_map=args.device_map,
        layers=layers,
    )


def main(argv: List[str] | None = None) -> int:
    cfg = _parse_args(argv if argv is not None else sys.argv[1:])

    # Defer heavy imports so --help works without torch.
    from prompt_moo.data_input import Dataset
    from prompt_moo.data_structures import DatasetSample
    import dataset as _dataset_module  # noqa: F401 — registers dataset classes

    from expt.attention_attribution.phase2.prompt_reassembly import (
        rehydrate_template,
    )
    from expt.attention_attribution.phase2.writer import (
        append_sample, completed_sample_ids, finalize_mode,
    )
    from expt.attention_attribution.phase_shared.model_loader import (
        load_eager_causal_lm,
    )
    from expt.attention_attribution.phase9.extractor import (
        extract_sample_masked,
    )

    with open(cfg.artifact_path) as f:
        artifact = json.load(f)

    dataset_name = artifact["dataset"]
    full_dataset = Dataset.of(dataset_name, data_dir=cfg.data_dir)
    tasks_src = list(full_dataset.tasks)

    test_df = full_dataset.test()
    test_df = test_df.sample(frac=1, random_state=cfg.seed).reset_index(drop=True)
    test_df = test_df.head(cfg.n_samples)

    if cfg.device_map == "auto":
        print(f"Loading model {cfg.model_id} with device_map='auto' "
              f"(sharding across visible GPUs)...")
    else:
        print(f"Loading model {cfg.model_id} (dtype={cfg.dtype}, "
              f"device={cfg.device}) ...")
    model, tokenizer = load_eager_causal_lm(
        cfg.model_id, dtype=cfg.dtype, device=cfg.device,
        device_map=("auto" if cfg.device_map == "auto" else None),
    )
    print(f"Model loaded. L={model.config.num_hidden_layers} "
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
            print(f"[skip] mode {mode_name!r}: rehydrate failed: {e}",
                  file=sys.stderr)
            continue

        # Resume support: skip sample_ids already on disk in the predictions
        # parts dir. The routing parts dir is named separately.
        already_done_pred = set(completed_sample_ids(cfg.output_dir, mode_name))
        routing_mode = mode_name + "__routing"
        already_done_rt = set(
            completed_sample_ids(cfg.output_dir, routing_mode)
        )

        total = len(test_df)
        for i, (_, row) in enumerate(test_df.iterrows()):
            sample_id = f"test_{i:04d}"

            inputs = {c: row[c] for c in full_dataset.input_cols
                      if c in row.index}
            gts = {c: row[c] for c in full_dataset.gt_cols
                   if c in row.index}
            sample = DatasetSample(
                sample_id=sample_id, inputs=inputs, ground_truths=gts,
            )

            try:
                pred_df, routing_df = extract_sample_masked(
                    mode_name=mode_name, template=template, sample=sample,
                    tokenizer=tokenizer, model=model,
                    device=cfg.device, dtype=cfg.dtype,
                    max_new_tokens=cfg.max_new_tokens,
                    max_prompt_tokens=cfg.max_prompt_tokens,
                    layer_subset=cfg.layers,
                )
            except Exception as e:  # noqa: BLE001
                print(f"  [{i+1}/{total}] {sample_id}: error: {e}",
                      file=sys.stderr)
                continue

            if sample_id not in already_done_pred:
                append_sample(cfg.output_dir, mode_name, pred_df)
            if sample_id not in already_done_rt and not routing_df.empty:
                append_sample(cfg.output_dir, routing_mode, routing_df)

            # Concise progress: per-condition detection counts.
            base_ok = pred_df[(pred_df.condition == "baseline")
                              & pred_df.detected].shape[0]
            mask_ok = pred_df[(pred_df.condition == "masked")
                              & pred_df.detected].shape[0]
            total_c = pred_df.criterion.nunique()
            print(f"  [{i+1}/{total}] {sample_id}: "
                  f"base={base_ok}/{total_c} masked={mask_ok}/{total_c} "
                  f"(rt_rows={len(routing_df)})")

        pred_path = finalize_mode(cfg.output_dir, mode_name)
        rt_path = finalize_mode(cfg.output_dir, routing_mode)
        print(f"Finalized {mode_name} -> {pred_path}")
        print(f"Finalized {mode_name} routing -> {rt_path}")

    print("\nPhase 9 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
