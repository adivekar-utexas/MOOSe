"""Phase 1 CLI: launch the multi-mode TextGrad sweep, emit optimized_prompts.json.

Usage:
  python -m expt.attention_attribution.phase1_sweep \\
      --modes SINGLE_TASK,SSS,SSC,SCC,CCC \\
      --dataset SummEval --data-dir expt \\
      --llm-family qwen3 --n-steps 12 --eval-every 1 \\
      --train-batch-size 16 --eval-samples 100 \\
      --output-dir expt/attention_attribution/runs \\
      --seed 42
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from typing import Any, Dict, List

from expt.attention_attribution.config import Phase1Config
from expt.attention_attribution.modes import MODES


def _parse_args(argv: List[str]) -> Phase1Config:
    p = argparse.ArgumentParser(description="Phase 1: run TextGrad across decomposition modes.")
    p.add_argument("--modes", type=str, required=True,
                   help=f"Comma-separated subset of {sorted(MODES)}")
    p.add_argument("--dataset", type=str, default="SummEval",
                   help="Dataset name registered with prompt_moo.data_input.Dataset")
    p.add_argument("--data-dir", type=str, required=True,
                   help="Directory containing <Dataset>/<Dataset>-{train,test}.parquet")
    p.add_argument("--llm-family", type=str, default="qwen3",
                   help="Key into expt.runner.LLM_CONFIGS")
    p.add_argument("--n-steps", type=int, default=12)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--train-batch-size", type=int, default=16)
    p.add_argument("--eval-samples", type=int, default=100)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--api-key-env", type=str, default="OPENROUTER_API_KEY")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--validation-metric", type=str, default="none",
                   help="TextGrad validation-gate metric. 'none' disables "
                        "the gate (default — the attention-attribution "
                        "experiment runs without validation gating so that "
                        "optimization trajectories aren't filtered).")
    p.add_argument("--validation-gate-samples", type=int, default=50)
    p.add_argument("--loss-batch-size", type=int, default=1)
    p.add_argument("--gradient-batch-size", type=int, default=1)
    p.add_argument("--verbosity", type=int, default=1)
    p.add_argument("--max-retries", type=int, default=2,
                   help="Retry failed runs this many times, halving batch size each attempt")
    p.add_argument("--step", default="best",
                   help="Which step's instruction to save in optimized_prompts.json. "
                        "Options: 'best' (default — highest task-averaged "
                        "Spearman), 'last' (highest-numbered eval step), or "
                        "an integer step number (e.g. 12).")
    args = p.parse_args(argv)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    # Parse the --step flag into a policy: "best", "last", or an int.
    if args.step in ("best", "last"):
        step_policy: object = args.step
    else:
        try:
            step_policy = int(args.step)
        except ValueError:
            raise SystemExit(
                f"--step must be 'best', 'last', or an integer; got {args.step!r}"
            )
    return Phase1Config(
        modes=modes,
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        llm_family=args.llm_family,
        n_steps=args.n_steps,
        eval_every=args.eval_every,
        train_batch_size=args.train_batch_size,
        eval_samples=args.eval_samples,
        output_dir=args.output_dir,
        api_key_env=args.api_key_env,
        seed=args.seed,
        validation_metric=args.validation_metric,
        validation_gate_samples=args.validation_gate_samples,
        loss_batch_size=args.loss_batch_size,
        gradient_batch_size=args.gradient_batch_size,
        max_retries=args.max_retries,
        step_policy=step_policy,
    )


_LOCAL_MODEL_ID_BY_FAMILY = {
    # Match the 8B task model from LLM_CONFIGS to its HuggingFace id.
    "qwen3": "Qwen/Qwen3-8B",
    "qwen3.5": "Qwen/Qwen2.5-9B-Instruct",
    "llama3.1": "meta-llama/Llama-3.1-8B-Instruct",
    "bedrock_llama3.1": "meta-llama/Llama-3.1-8B-Instruct",
}


def main(argv: List[str] | None = None) -> int:
    cfg = _parse_args(argv if argv is not None else sys.argv[1:])

    # Optional dotenv support — mirrors the notebooks.
    try:
        from dotenv import load_dotenv
        # Prefer the project's `_env` convention, fall back to .env.
        for candidate in ("_env", ".env"):
            if os.path.exists(candidate):
                load_dotenv(candidate)
                break
    except ImportError:
        pass  # dotenv is listed in requirements but be forgiving

    # Late imports so `--help` works without importing the runner stack.
    from prompt_moo.data_input import Dataset
    import dataset as _dataset_module  # noqa: F401  — side-effect: registers SummEval / WildGuard / BRIGHTER
    from expt.attention_attribution.phase1.artifact_writer import write_optimized_prompts
    from expt.attention_attribution.phase1.optimize_runner import (
        RunSlot,
        plan_runs,
        run_sweep,
    )

    full_dataset = Dataset.of(cfg.dataset_name, data_dir=cfg.data_dir)
    slots: List[RunSlot] = plan_runs(cfg, full_dataset)
    if not slots:
        print("No runs planned. Check --modes.", file=sys.stderr)
        return 1

    print(f"Launching {len(slots)} TextGrad runs:")
    for s in slots:
        print(f"  [{s.mode_name}{'/' + s.sub_name if s.sub_name else ''}] -> {s.output_dir}")

    verbosity = cfg.__dict__.get("verbosity", 1)
    results = run_sweep(cfg=cfg, full_dataset=full_dataset, slots=slots,
                        verbosity=verbosity)

    # Retry failed slots up to max_retries times, halving batch size each time.
    max_retries = getattr(cfg, "max_retries", 2)
    for attempt in range(1, max_retries + 1):
        failed_slots = [
            e["slot"] for e in results if e["result"].get("status") != "success"
        ]
        if not failed_slots:
            break
        retry_batch = max(1, cfg.train_batch_size // (2 ** attempt))
        print(f"[Retry {attempt}/{max_retries}] Re-running {len(failed_slots)} failed slot(s) "
              f"with batch_size={retry_batch}", file=sys.stderr)
        retry_cfg = dataclasses.replace(cfg, train_batch_size=retry_batch)
        retry_results = run_sweep(cfg=retry_cfg, full_dataset=full_dataset,
                                  slots=failed_slots, verbosity=verbosity)
        # Merge: replace failed entries with retry outcomes.
        retry_by_slot = {id(e["slot"]): e for e in retry_results}
        results = [
            retry_by_slot.get(id(e["slot"]), e) if e["result"].get("status") != "success"
            else e
            for e in results
        ] + [e for e in retry_results if id(e["slot"]) not in {id(r["slot"]) for r in results}]

    # Sort completed runs into the multi-task / single-task buckets the
    # artifact writer expects.
    multitask_runs: Dict[str, Dict[str, Any]] = {}
    single_task_runs: Dict[str, Dict[str, Any]] = {}
    n_errors = 0
    for entry in results:
        slot = entry["slot"]
        result = entry["result"]
        if result.get("status") != "success":
            print(f"[ERROR] {slot.mode_name}/{slot.sub_name}: "
                  f"{result.get('error', '?')}", file=sys.stderr)
            n_errors += 1
            continue
        if MODES[slot.mode_name].is_single_task:
            single_task_runs[slot.sub_name] = {
                "run_dir": slot.output_dir,
                "dataset": slot.dataset,
                "task": slot.dataset.tasks[0],
            }
        else:
            multitask_runs[slot.mode_name] = {
                "run_dir": slot.output_dir,
                "dataset": slot.dataset,
            }

    if n_errors > 0:
        print(f"{n_errors} run(s) failed. Artifact will contain only successful modes.",
              file=sys.stderr)

    artifact_path = os.path.join(cfg.output_dir, "optimized_prompts.json")
    local_model_id = _LOCAL_MODEL_ID_BY_FAMILY.get(cfg.llm_family, cfg.llm_family)
    print(f"Step-selection policy: {cfg.step_policy!r}")
    write_optimized_prompts(
        output_path=artifact_path,
        multitask_runs=multitask_runs,
        single_task_runs=single_task_runs if single_task_runs else None,
        dataset_for_full_prompt=full_dataset,
        llm_family=cfg.llm_family,
        local_model_id=local_model_id,
        step_policy=cfg.step_policy,
    )
    print(f"Wrote artifact: {artifact_path}")
    return 0 if n_errors == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
