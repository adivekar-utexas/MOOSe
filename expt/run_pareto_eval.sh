#!/usr/bin/env bash
# Usage: bash expt/run_pareto_eval.sh [family ...]
#   family: deepseek-decisions and/or decisions (default: both).
# Requires exported AG0 (deepseek-decisions) and OPENROUTER_API_KEY (decisions).
# Uses .venv/bin/moose, then PATH; set MOOSE_BIN to override the executable.
#
# For every (family, algorithm, dataset) run under ./outputs/<family>/<algorithm>/<dataset>:
#   1. evaluates every saved prompt on the same 250 test rows (seed 42, accuracy),
#      caching the scores in evals/prompts-eval.jsonl, so a rerun only evaluates new prompts;
#   2. keeps the exact Pareto front of those prompts;
#   3. samples up to 25000 groups of 5 front prompts and saves the group with the highest hypervolume.
# Eval settings (prompts: null, size 250, seed 42, pareto 5 x 25000, accuracy) come from
# the configs/algo YAMLs and are repeated below as flags so the run does not depend on the YAMLs.
# Per-run results: <run>/evals/pareto/pareto_sample_size_<k>_samples_25000.{parquet,json}.
# All best groups are collected in ./outputs/pareto_eval_summary.csv. Missing or failed runs
# are listed at the end.
# Runs that still hold legacy JSON prompt files are converted with
# expt/migrate_prompts_to_yaml.py and evaluated again (once).
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$root"
# AAFAQ dataset/prompt YAMLs contain Arabic labels; read configs as UTF-8.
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
    python=python
fi

families=("$@")
if (( ${#families[@]} == 0 )); then
    families=(deepseek-decisions decisions)
fi
algorithms=(opro gpo textgrad emoprompt)
datasets=(aafaq brighter help2steer wildguard)
eval_size=250
eval_seed=42
pareto_sample_size=5
max_sampled_combinations=25000

# Eval task model per family; fields not set here are taken from train.task_llm in the config.
eval_llm_args() {
    case "$1" in
        deepseek-decisions) eval_llm=(
            --eval.task-llm.name openai/deepseek-v4.1-flash-non-reasoning
            --eval.task-llm.api-key-name AG0
            --eval.task-llm.api-base http://localhost:20128/v1
            --eval.task-llm.reasoning none
        ) ; key_env=AG0 ;;
        decisions) eval_llm=(
            --eval.task-llm.name openrouter/~typesafe/jev-latest
            --eval.task-llm.api-key-name OPENROUTER_API_KEY
            --eval.task-llm.api-base https://openrouter.ai/api/v1
            --eval.task-llm.reasoning none
        ) ; key_env=OPENROUTER_API_KEY ;;
        *) printf 'Unknown family: %s (expected deepseek-decisions or decisions)\n' "$1" >&2; exit 1 ;;
    esac
}

# Same algorithm configs the training scripts used.
config_for() {
    local family="$1" algorithm="$2"
    case "$algorithm" in
        emoprompt)
            if [[ "$family" == decisions ]]; then
                printf '%s' emoprompt_params_decisions.yaml
            else
                printf '%s' emoprompt_params_deepseek.yaml
            fi ;;
        textgrad) printf '%s' tg_params_deepseek.yaml ;;
        *) printf '%s' "${algorithm}_params_deepseek.yaml" ;;
    esac
}

for family in "${families[@]}"; do
    eval_llm_args "$family"
    if [[ -z "${!key_env:-}" ]]; then
        printf 'Environment variable %s is not set (needed for %s).\n' "$key_env" "$family" >&2
        exit 1
    fi
done

err_log="$(mktemp)"
trap 'rm -f -- "$err_log"' EXIT

# Runs one Pareto eval; stderr is shown live and also kept in $err_log for error matching.
run_eval() {
    local config="$1" output_dir="$2" dataset="$3" status=0
    { "$moose" eval "$config" \
        --run.output-dir "$output_dir" \
        --prompt "../prompts/${dataset}_prompts.yaml" \
        --dataset "../data/${dataset}_dataset.yaml" \
        "${eval_llm[@]}" \
        --eval.metrics '["accuracy"]' \
        --eval.size "$eval_size" \
        --eval.seed "$eval_seed" \
        --eval.pareto.pareto-sample-size "$pareto_sample_size" \
        --eval.pareto.max-sampled-combinations "$max_sampled_combinations" \
        --eval.pareto.metrics '["accuracy"]' \
        --run.verbosity 1 \
        2>&1 1>&3 3>&- | tee -- "$err_log" >&2; } 3>&1 || status=$?
    return "$status"
}

failures=()
missing=()
completed=()

for family in "${families[@]}"; do
    eval_llm_args "$family"
    for algorithm in "${algorithms[@]}"; do
        config="$root/configs/algo/$(config_for "$family" "$algorithm")"
        if [[ ! -s "$config" ]]; then
            printf 'Missing or empty algorithm config: %s\n' "$config" >&2
            exit 1
        fi
        for dataset in "${datasets[@]}"; do
            output_dir="./outputs/$family/$algorithm/$dataset"
            label="$family/$algorithm/$dataset"
            if [[ ! -f "$output_dir/run_summary.json" ]] \
                || [[ -z "$(ls -A -- "$output_dir/prompts" 2>/dev/null)" ]]; then
                printf 'Skipping %s: no run_summary.json or saved prompts in %s\n' "$label" "$output_dir" >&2
                missing+=("$label")
                continue
            fi
            printf '=== [%s] pareto eval %s -> %s ===\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$label" "$output_dir"
            if run_eval "$config" "$output_dir" "$dataset"; then
                completed+=("$label")
            elif grep -q 'migrate_prompts_to_yaml' "$err_log"; then
                printf 'Converting JSON prompts of %s to YAML, then retrying\n' "$label" >&2
                if "$python" "$root/expt/migrate_prompts_to_yaml.py" "$output_dir" \
                    && run_eval "$config" "$output_dir" "$dataset"; then
                    completed+=("$label")
                else
                    printf '%s failed after prompt migration\n' "$label" >&2
                    failures+=("$label")
                fi
            else
                printf '%s failed\n' "$label" >&2
                failures+=("$label")
            fi
        done
    done
done

summary_csv="./outputs/pareto_eval_summary.csv"
if (( ${#completed[@]} > 0 )); then
    "$python" - "$summary_csv" "$max_sampled_combinations" "${completed[@]}" <<'PY'
import csv
import json
import sys
from pathlib import Path

target, samples, labels = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
rows = []
for label in labels:
    family, algorithm, dataset = label.split("/")
    pareto_dir = Path("outputs", family, algorithm, dataset, "evals", "pareto")
    # The group size is capped at the front size, so <k> in the file name can be below 5.
    matches = sorted(pareto_dir.glob(f"pareto_sample_size_*_samples_{samples}.json"),
                     key=lambda path: path.stat().st_mtime)
    if not matches:
        print(f"No Pareto summary found for {label}", file=sys.stderr)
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
        "summary_path": str(matches[-1]),
    })
if rows:
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nBest Pareto groups ({len(rows)} runs): {target}")
    for row in rows:
        test_hv: str = "N/A" if row["test_hv"] is None else f"{row['test_hv']:.6g}"
        print(f"  {row['family']:<19} {row['algorithm']:<9} {row['dataset']:<10} "
              f"front {row['front_size']:>3}/{row['evaluated_prompts']:<3} "
              f"validation HV {row['validation_hv']:.6g}, test HV {test_hv}  [{row['best_prompt_ids']}]")
PY
fi

if (( ${#missing[@]} > 0 )); then
    printf 'Missing runs: %s\n' "${missing[*]}" >&2
fi
if (( ${#failures[@]} > 0 )); then
    printf 'Failed evals: %s\n' "${failures[*]}" >&2
fi
if (( ${#failures[@]} > 0 || ${#missing[@]} > 0 )); then
    exit 1
fi
printf 'Pareto eval completed for: %s\n' "${families[*]}"
