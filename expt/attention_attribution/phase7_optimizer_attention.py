"""Phase 7 CLI: optimizer-LLM attention replay.

Usage:
  CUDA_VISIBLE_DEVICES=0 python -m expt.attention_attribution.phase7_optimizer_attention \\
      --run-dir <runs>/SSC --mode SSC --dataset SummEval --data-dir expt \\
      --model-id Qwen/Qwen3-8B --output-dir <attn_optimizer>

Writes `optim_<MODE>.parquet` with long-format rows: mode, step, layer,
head, target_criterion, input_span_name, attn_mass, input_span_n_tokens.

Downstream plot (using phase3.plots.save_routing_heatmap): filter rows
where input_span_name.startswith("gradient:"), pivot to 4x4 with rows =
target_criterion, cols = input_span (stripped of "gradient:" prefix).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from typing import List

import pandas as pd

from expt.attention_attribution.config_extras import Phase7Config


_SAFE_RE = re.compile(r"[^A-Za-z0-9_.-]")


def _safe(s: str) -> str:
    return _SAFE_RE.sub("_", s)


def _parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 7: optimizer attention.")
    p.add_argument("--run-dir", required=True,
                   help="Directory of a single optimization run (has run_logs/).")
    p.add_argument("--mode", required=True,
                   help="Mode label to stamp on output rows (e.g. SSC).")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dataset", default="SummEval")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--model-id", default="Qwen/Qwen3-8B")
    p.add_argument("--dtype", default="bfloat16",
                   choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--layers", default="all")
    p.add_argument("--max-prompt-tokens", type=int, default=8000)
    p.add_argument("--all-steps", action="store_true",
                   help="Replay every step's optimizer call (default: best step).")
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])
    layers = None if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    cfg = Phase7Config(
        run_dir=args.run_dir, mode=args.mode, output_dir=args.output_dir,
        model_id=args.model_id, dtype=args.dtype, device=args.device,
        layers=layers, max_prompt_tokens=args.max_prompt_tokens,
    )
    dataset_name = args.dataset
    data_dir = args.data_dir
    all_steps = args.all_steps

    from prompt_moo.data_input import Dataset
    import dataset as _dataset_module  # noqa: F401

    from expt.attention_attribution.phase_shared.model_loader import (
        load_qwen3_eager,
    )
    from expt.attention_attribution.phase7.meta_prompt_loader import (
        load_all_steps_meta,
        load_best_step_meta,
    )
    from expt.attention_attribution.phase7.extractor import extract_step

    # Dataset gives us the task name list; order matters for response alignment.
    full_dataset = Dataset.of(dataset_name, data_dir=data_dir)
    task_names = [t.task_name for t in full_dataset.tasks]

    # Load meta records.
    if all_steps:
        records = load_all_steps_meta(run_dir=cfg.run_dir)
    else:
        rec = load_best_step_meta(run_dir=cfg.run_dir, tasks=task_names)
        records = [rec] if rec is not None else []
    if not records:
        print(f"[{cfg.mode}] no usable meta records found in {cfg.run_dir}. "
              f"Check for meta_prompt/meta_prompt_response columns.",
              file=sys.stderr)
        return 1
    print(f"[{cfg.mode}] {len(records)} meta record(s) to process.")

    print(f"Loading model {cfg.model_id} ...")
    model, tokenizer = load_qwen3_eager(
        cfg.model_id, dtype=cfg.dtype, device=cfg.device,
    )

    os.makedirs(cfg.output_dir, exist_ok=True)
    dfs: List[pd.DataFrame] = []
    for i, rec in enumerate(records):
        print(f"  [{i+1}/{len(records)}] step {rec.step}: "
              f"|meta_prompt|={len(rec.meta_prompt)} chars, "
              f"|response|={len(rec.meta_prompt_response)} chars")
        try:
            df = extract_step(
                mode=cfg.mode, step=rec.step,
                meta_prompt=rec.meta_prompt,
                meta_prompt_response=rec.meta_prompt_response,
                tasks=task_names, tokenizer=tokenizer, model=model,
                device=cfg.device, layer_subset=cfg.layers,
                max_prompt_tokens=cfg.max_prompt_tokens,
            )
        except Exception as e:  # noqa: BLE001
            print(f"    ERROR: {e}", file=sys.stderr)
            continue
        dfs.append(df)

    if not dfs:
        print(f"[{cfg.mode}] no successful extractions; nothing to write.",
              file=sys.stderr)
        return 2

    out = pd.concat(dfs, ignore_index=True)
    target = os.path.join(cfg.output_dir, f"optim_{_safe(cfg.mode)}.parquet")
    out.to_parquet(target, engine="pyarrow")
    print(f"Wrote {len(out)} rows -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
