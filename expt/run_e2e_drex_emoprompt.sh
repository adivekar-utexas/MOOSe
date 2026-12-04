#!/usr/bin/env bash
# Usage: bash expt/run_e2e_drex_emoprompt.sh
# Requires exported OPENROUTER_API_KEY (drex task model via OpenRouter) and AG0 (DeepSeek optimizer).
# LiteLLM does not list openrouter/nace-ai/drex-v2.0 as a decision model, so train and eval pass
# --force-decisions to use the decision task predictor (temporary).
# Uses .venv/bin/moose, then PATH; set MOOSE_BIN to override the executable.
#
# End-to-end EmoPrompt for the drex-deepseek family on WildGuard and BRIGHTER:
#   1. trains every dataset (6 steps, --resume) with configs/algo/emoprompt_params_drex-deepseek.yaml;
#      if any training run fails, the script stops before evaluation;
#   2. evaluates every saved prompt of each run with the drex task model on the same
#      250 test rows (seed 42, accuracy) and keeps the highest-hypervolume group of 5
#      Pareto-front prompts out of up to 25000 sampled groups.
# Per-run results: <run>/evals/pareto/pareto_sample_size_<k>_samples_25000.{parquet,json}.
# Best groups are collected in ./outputs/drex-deepseek/emoprompt_pareto_eval_summary.csv.
set -euo pipefail

family=drex-deepseek
algorithm=emoprompt
config_name=emoprompt_params_drex-deepseek.yaml
datasets=(wildguard brighter)
# Must match train.task_llm.api_key_name (drex) and optimizer_llm.api_key_name in the config.
key_envs=(OPENROUTER_API_KEY AG0)
train_steps=6
eval_task_model=openrouter/nace-ai/drex-v2.0
eval_size=250
eval_seed=42
pareto_sample_size=5
max_sampled_combinations=25000

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$root"
export PYTHONUTF8=1

moose="${MOOSE_BIN:-}"
if [[ -z "$moose" ]]; then
    if [[ -x "$root/.venv/bin/moose" ]]; then
        moose="$root/.venv/bin/moose"
    else
        moose=moose
    fi
fi
if ! command -v -- "$moose" >/dev/null 2>&1; then
    printf 'Missing executable: %s\n' "$moose" >&2
    exit 1
fi
if [[ -x "$root/.venv/bin/python" ]]; then
    python="$root/.venv/bin/python"
else
    python=python3
fi
for name in "${key_envs[@]}"; do
    if [[ -z "${!name:-}" ]]; then
        printf 'Environment variable %s is not set.\n' "$name" >&2
        exit 1
    fi
done
config="$root/configs/algo/$config_name"
if [[ ! -s "$config" ]]; then
    printf 'Missing or empty algorithm config: %s\n' "$config" >&2
    exit 1
fi

# ---- train ----
train_failures=()
for dataset in "${datasets[@]}"; do
    output_dir="./outputs/$family/$algorithm/$dataset"
    printf '=== [%s] train %s | %s | %s -> %s ===\n' \
        "$(date '+%Y-%m-%d %H:%M:%S')" "$family" "$algorithm" "$dataset" "$output_dir"
    if ! "$moose" train "$config" \
        --train.steps "$train_steps" \
        --train.val-size 32 \
        --run.output-dir "$output_dir" \
        --prompt "../prompts/${dataset}_prompts.yaml" \
        --dataset "../data/${dataset}_dataset.yaml" \
        --run.verbosity 2 \
        --force-decisions \
        --resume; then
        printf 'train %s / %s failed\n' "$algorithm" "$dataset" >&2
        train_failures+=("$dataset")
    fi
done
if (( ${#train_failures[@]} > 0 )); then
    printf 'Failed training runs: %s; skipping eval.\n' "${train_failures[*]}" >&2
    exit 1
fi

# ---- eval ----
eval_failures=()
completed=()
for dataset in "${datasets[@]}"; do
    output_dir="./outputs/$family/$algorithm/$dataset"
    if [[ ! -f "$output_dir/run_summary.json" ]] \
        || [[ -z "$(ls -A -- "$output_dir/prompts" 2>/dev/null)" ]]; then
        printf 'No run_summary.json or saved prompts in %s\n' "$output_dir" >&2
        eval_failures+=("$dataset")
        continue
    fi
    printf '=== [%s] pareto eval %s | %s | %s -> %s ===\n' \
        "$(date '+%Y-%m-%d %H:%M:%S')" "$family" "$algorithm" "$dataset" "$output_dir"
    if "$moose" eval "$config" \
        --run.output-dir "$output_dir" \
        --prompt "../prompts/${dataset}_prompts.yaml" \
        --dataset "../data/${dataset}_dataset.yaml" \
        --eval.task-llm.name "$eval_task_model" \
        --eval.task-llm.reasoning none \
        --eval.metrics '["accuracy"]' \
        --eval.size "$eval_size" \
        --eval.seed "$eval_seed" \
        --eval.pareto.pareto-sample-size "$pareto_sample_size" \
        --eval.pareto.max-sampled-combinations "$max_sampled_combinations" \
        --eval.pareto.metrics '["accuracy"]' \
        --run.verbosity 1 \
        --force-decisions; then
        completed+=("$dataset")
    else
        printf 'eval %s / %s failed\n' "$algorithm" "$dataset" >&2
        eval_failures+=("$dataset")
    fi
done

summary_csv="./outputs/$family/${algorithm}_pareto_eval_summary.csv"
if (( ${#completed[@]} > 0 )); then
    "$python" - "$summary_csv" "$family" "$algorithm" "$max_sampled_combinations" "${completed[@]}" <<'PY'
import csv
import json
import sys
from pathlib import Path

target, family, algorithm, samples = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
rows = []
for dataset in sys.argv[5:]:
    pareto_dir = Path("outputs", family, algorithm, dataset, "evals", "pareto")
    # The group size is capped at the front size, so <k> in the file name can be below 5.
    matches = sorted(pareto_dir.glob(f"pareto_sample_size_*_samples_{samples}.json"),
                     key=lambda path: path.stat().st_mtime)
    if not matches:
        print(f"No Pareto summary found for {family}/{algorithm}/{dataset}", file=sys.stderr)
        continue
    summary = json.loads(matches[-1].read_text(encoding="utf-8"))
    rows.append({
        "family": family, "algorithm": algorithm, "dataset": dataset,
        "evaluated_prompts": summary["pool_size"], "front_size": summary["front_size"],
        "group_size": summary["pareto_sample_size"], "sampled_groups": summary["num_samples"],
        "best_sample_id": summary["best_sample_id"],
        "validation_hv": summary["hv"], "test_hv": summary["test_hv"],
        "best_prompt_ids": " ".join(prompt["id"] for prompt in summary["prompts"]),
        "front_prompt_ids": " ".join(member["prompt_id"] for member in summary["pareto_front"]),
        "summary_path": matches[-1].as_posix(),
    })
if rows:
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nBest Pareto groups ({len(rows)} runs): {target.as_posix()}")
    for row in rows:
        print(f"  {row['algorithm']:<9} {row['dataset']:<10} "
              f"front {row['front_size']:>3}/{row['evaluated_prompts']:<3} hv {row['hv']:.6g}  [{row['best_prompt_ids']}]")
PY
fi

if (( ${#eval_failures[@]} > 0 )); then
    printf 'Failed evals: %s\n' "${eval_failures[*]}" >&2
    exit 1
fi
printf 'All %s %s runs trained and evaluated.\n' "$family" "$algorithm"
