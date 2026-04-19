"""Phase 6 CLI: gradient-LLM attention replay (SCC primary).

Usage:
  CUDA_VISIBLE_DEVICES=0 python -m expt.attention_attribution.phase6_grad_attention \\
      --run-dir <runs>/SCC --mode SCC --dataset SummEval --data-dir expt \\
      --model-id Qwen/Qwen3-8B --n-samples 50 --output-dir <attn_gradient>

Writes `grad_<MODE>.parquet` with long-format rows: mode, record_task,
sample_id, layer, head, target_criterion, input_span_name, attn_mass,
input_span_n_tokens.

Caveat: the actual gradient LLM at training was Qwen3-235B via OpenRouter.
This phase uses Qwen3-8B as a local surrogate. The output parquet records
the proxy model id in the "model_id" column.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from typing import List

import pandas as pd

from expt.attention_attribution.config_extras import Phase6Config


_SAFE_RE = re.compile(r"[^A-Za-z0-9_.-]")


def _safe(s: str) -> str:
    return _SAFE_RE.sub("_", s)


def _parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 6: gradient-LLM attention.")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--mode", required=True,
                   help="Mode label stamped on output rows (SCC recommended).")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dataset", default="SummEval")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--model-id", default="Qwen/Qwen3-8B")
    p.add_argument("--dtype", default="bfloat16",
                   choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-samples", type=int, default=50,
                   help="Upper bound on the number of gradient records to "
                        "process (the loaded records are already the "
                        "best-step aggregations).")
    p.add_argument("--layers", default="all")
    p.add_argument("--classifier", default="keyword", choices=["keyword"])
    p.add_argument("--max-prompt-tokens", type=int, default=8000)
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])
    layers = None if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    cfg = Phase6Config(
        run_dir=args.run_dir, mode=args.mode, output_dir=args.output_dir,
        data_dir=args.data_dir, model_id=args.model_id,
        n_samples=args.n_samples, dtype=args.dtype, device=args.device,
        layers=layers, classifier=args.classifier,
        max_prompt_tokens=args.max_prompt_tokens,
    )

    from prompt_moo.data_input import Dataset
    import dataset as _dataset_module  # noqa: F401

    from expt.attention_attribution.phase_shared.model_loader import (
        load_qwen3_eager,
    )
    from expt.attention_attribution.phase6.step_loader import (
        load_best_step_gradients,
    )
    from expt.attention_attribution.phase6.extractor import (
        NoCriterionMatched,
        extract_gradient_record,
    )

    full_dataset = Dataset.of(args.dataset, data_dir=args.data_dir)
    task_names = [t.task_name for t in full_dataset.tasks]

    records = load_best_step_gradients(run_dir=cfg.run_dir, tasks=task_names)
    if not records:
        print(f"[{cfg.mode}] no gradient records loaded from {cfg.run_dir}. "
              f"Check run_logs/step_*.parquet for a populated `gradients` column.",
              file=sys.stderr)
        return 1
    records = records[: cfg.n_samples]
    print(f"[{cfg.mode}] {len(records)} gradient record(s) to process.")

    print(f"Loading model {cfg.model_id} ...")
    model, tokenizer = load_qwen3_eager(
        cfg.model_id, dtype=cfg.dtype, device=cfg.device,
    )

    os.makedirs(cfg.output_dir, exist_ok=True)
    dfs: List[pd.DataFrame] = []
    for i, rec in enumerate(records):
        print(f"  [{i+1}/{len(records)}] task={rec.task} sample={rec.sample_id} "
              f"|prompt|={len(rec.gradient_prompt)} chars, "
              f"|text|={len(rec.gradient_text)} chars")
        try:
            df = extract_gradient_record(
                mode=cfg.mode, record_task=rec.task, sample_id=rec.sample_id,
                gradient_prompt=rec.gradient_prompt,
                gradient_text=rec.gradient_text,
                tasks=task_names, tokenizer=tokenizer, model=model,
                device=cfg.device, layer_subset=cfg.layers,
                max_prompt_tokens=cfg.max_prompt_tokens,
            )
        except NoCriterionMatched as e:
            print(f"    skip: {e}", file=sys.stderr)
            continue
        except Exception as e:  # noqa: BLE001
            print(f"    ERROR: {e}", file=sys.stderr)
            continue
        df["model_id"] = cfg.model_id
        dfs.append(df)

    if not dfs:
        print(f"[{cfg.mode}] no successful extractions; nothing to write.",
              file=sys.stderr)
        return 2

    out = pd.concat(dfs, ignore_index=True)
    target = os.path.join(cfg.output_dir, f"grad_{_safe(cfg.mode)}.parquet")
    out.to_parquet(target, engine="pyarrow")
    print(f"Wrote {len(out)} rows -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
