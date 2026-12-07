#!/usr/bin/env bash
# Usage: bash expt/scripts/run_e2e_cfg_emoprompt.sh --<jev|drex|deepseek> --run <num_runs>
#        bash expt/scripts/run_e2e_cfg_emoprompt.sh --<jev|drex|deepseek> --id <run_id>
#   --jev       task model openrouter/~typesafe/jev-latest (OpenRouter, OPENROUTER_API_KEY)
#   --drex      task model openrouter/nace-ai/drex-v2.0 (OpenRouter, OPENROUTER_API_KEY); train and
#               eval also pass --force-decisions because LiteLLM does not list drex as a decision model
#   --deepseek  task model openai/deepseek-v4.1-flash-non-reasoning (AG0, http://localhost:20128/v1)
#   --run       number of repeated runs N (>= 1); runs 1..N execute one after another
#   --id        a single run with this id (>= 1), e.g. --id 3 runs only task-<flag>-optim-deepseek-run-3;
#               pass exactly one of --run or --id
# The optimizer is always DeepSeek (AG0), as set in expt/configs/algo/emoprompt.yaml.
# Uses .venv/bin/moose, then PATH; set MOOSE_BIN to override the executable.
#
# Run i (1..N, or the --id value) writes to ./results/task-<flag>-optim-deepseek-run-<i>/emoprompt/<dataset>.
# If ./results/task-<flag>-optim-deepseek-run-<i> already exists, that run is resumed
# (completed datasets are skipped, interrupted ones restart at their failed step);
# otherwise the directory is created and the run starts fresh. A failed run does not
# stop later runs; failed run ids are listed at the end and the script exits non-zero.
#
# Each run is an end-to-end EmoPrompt on AAFAQ, BRIGHTER, WildGuard and HelpSteer2:
#   1. trains every dataset (6 steps, --resume) with expt/configs/algo/emoprompt.yaml;
#      if any training run fails, the script stops before evaluation;
#   2. evaluates every saved prompt of each run with the selected task model on the same
#      250 test rows (seed 42, accuracy), samples up to 25000 groups of 5 Pareto-front
#      prompts and keeps the highest-hypervolume group. The validation split is not used.
# Per-run results: <run>/evals/pareto/pareto_sample_size_<k>_samples_25000.{parquet,json}.
# Best groups of run i are collected in ./results/task-<flag>-optim-deepseek-run-<i>/emoprompt_pareto_eval_summary.csv.
set -euo pipefail

algorithm=emoprompt
config_name=emoprompt.yaml
train_val_size=100
datasets=(aafaq brighter wildguard help2steer)
train_steps=6
eval_size=250
eval_seed=42
pareto_sample_size=5
max_sampled_combinations=25000

usage() {
    printf 'Usage: bash %s --<jev|drex|deepseek> (--run <num_runs> | --id <run_id>)\n' "$0" >&2
    exit 2
}

task=
num_runs=
single_id=
while (( $# > 0 )); do
    case "$1" in
        --jev|--drex|--deepseek)
            if [[ -n "$task" ]]; then
                printf 'Pass only one of --jev, --drex or --deepseek.\n' >&2
                usage
            fi
            task="${1#--}" ;;
        --run)
            (( $# >= 2 )) || usage
            num_runs="$2"
            shift ;;
        --run=*) num_runs="${1#--run=}" ;;
        --id)
            (( $# >= 2 )) || usage
            single_id="$2"
            shift ;;
        --id=*) single_id="${1#--id=}" ;;
        -h|--help) usage ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; usage ;;
    esac
    shift
done
if [[ -z "$task" ]]; then
    printf 'Missing task flag: --jev, --drex or --deepseek.\n' >&2
    usage
fi
if [[ -n "$num_runs" && -n "$single_id" ]] || [[ -z "$num_runs" && -z "$single_id" ]]; then
    printf 'Pass exactly one of --run <num_runs> or --id <run_id>.\n' >&2
    usage
fi
if [[ -n "$single_id" ]]; then
    if [[ ! "$single_id" =~ ^[0-9]+$ ]] || (( 10#$single_id < 1 )); then
        printf 'Invalid --id value (expected an integer >= 1): %s\n' "$single_id" >&2
        usage
    fi
    run_ids=("$((10#$single_id))")
else
    if [[ ! "$num_runs" =~ ^[0-9]+$ ]] || (( 10#$num_runs < 1 )); then
        printf 'Invalid --run value (expected an integer >= 1): %s\n' "$num_runs" >&2
        usage
    fi
    run_ids=($(seq 1 "$((10#$num_runs))"))
fi

# Task model per flag; the optimizer (and any other roles) keep the DeepSeek settings in the config.
decision_args=()
case "$task" in
    jev)
        task_name=openrouter/~typesafe/jev-latest
        task_key=OPENROUTER_API_KEY
        task_base=https://openrouter.ai/api/v1
        task_costs=(1.4e-07 2.8e-07) ;;
    drex)
        task_name=openrouter/nace-ai/drex-v2.0
        task_key=OPENROUTER_API_KEY
        task_base=null
        task_costs=(6.0e-08 0.0)
        decision_args=(--force-decisions) ;;
    deepseek)
        task_name=openai/deepseek-v4.1-flash-non-reasoning
        task_key=AG0
        task_base=http://localhost:20128/v1
        task_costs=(4.35e-07 8.7e-07) ;;
esac
train_task_llm=(
    --train.task-llm.name "$task_name"
    --train.task-llm.api-key-name "$task_key"
    --train.task-llm.api-base "$task_base"
    --train.task-llm.reasoning none
    --train.task-llm.input-cost-per-token "${task_costs[0]}"
    --train.task-llm.output-cost-per-token "${task_costs[1]}"
)
eval_task_llm=(
    --eval.task-llm.name "$task_name"
    --eval.task-llm.api-key-name "$task_key"
    --eval.task-llm.api-base "$task_base"
    --eval.task-llm.reasoning none
)
key_envs=("$task_key")
if [[ "$task_key" != AG0 ]]; then
    key_envs+=(AG0)
fi

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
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
    python=python3
fi
for name in "${key_envs[@]}"; do
    if [[ -z "${!name:-}" ]]; then
        printf 'Environment variable %s is not set.\n' "$name" >&2
        exit 1
    fi
done
config="$root/expt/configs/algo/$config_name"
if [[ ! -s "$config" ]]; then
    printf 'Missing or empty algorithm config: %s\n' "$config" >&2
    exit 1
fi

# Train and evaluate every dataset for one run id; returns non-zero on any failure.
# Explicit returns are used because errexit is ignored inside a function called from a condition.
run_once() {
    local run_id="$1"
    local family="task-${task}-optim-deepseek-run-${run_id}"
    local run_root="./results/$family"

    if [[ -d "$run_root" ]]; then
        printf 'Resuming existing run %s\n' "$run_root"
    else
        mkdir -p -- "$run_root" || return 1
        printf 'Created new run %s\n' "$run_root"
    fi

    # ---- train ----
    local -a train_failures=()
    local dataset output_dir
    for dataset in "${datasets[@]}"; do
        output_dir="$run_root/$algorithm/$dataset"
        printf '=== [%s] train %s | %s | %s -> %s ===\n' \
            "$(date '+%Y-%m-%d %H:%M:%S')" "$family" "$algorithm" "$dataset" "$output_dir"
        if ! "$moose" train "$config" \
            "${train_task_llm[@]}" \
            --train.steps "$train_steps" \
            --train.val-size "$train_val_size" \
            --run.name "${family}-${algorithm}-${dataset}" \
            --run.output-dir "$output_dir" \
            --prompt "../rubric/${dataset}_prompts.yaml" \
            --dataset "../data/${dataset}_dataset.yaml" \
            --run.verbosity 2 \
            "${decision_args[@]}" \
            --resume; then
            printf 'train %s / %s failed\n' "$algorithm" "$dataset" >&2
            train_failures+=("$dataset")
        fi
    done
    if (( ${#train_failures[@]} > 0 )); then
        printf 'Failed training runs: %s; skipping eval.\n' "${train_failures[*]}" >&2
        return 1
    fi

    # ---- eval ----
    local -a eval_failures=()
    local -a completed=()
    for dataset in "${datasets[@]}"; do
        output_dir="$run_root/$algorithm/$dataset"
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
            --prompt "../rubric/${dataset}_prompts.yaml" \
            --dataset "../data/${dataset}_dataset.yaml" \
            "${eval_task_llm[@]}" \
            --eval.metrics '["accuracy"]' \
            --eval.size "$eval_size" \
            --eval.seed "$eval_seed" \
            --eval.pareto.pareto-sample-size "$pareto_sample_size" \
            --eval.pareto.max-sampled-combinations "$max_sampled_combinations" \
            --eval.pareto.metrics '["accuracy"]' \
            --run.verbosity 1 \
            "${decision_args[@]}"; then
            completed+=("$dataset")
        else
            printf 'eval %s / %s failed\n' "$algorithm" "$dataset" >&2
            eval_failures+=("$dataset")
        fi
    done

    local summary_csv="$run_root/${algorithm}_pareto_eval_summary.csv"
    if (( ${#completed[@]} > 0 )); then
        "$python" - "$summary_csv" "$run_root" "$family" "$algorithm" "$max_sampled_combinations" "${completed[@]}" <<'PY' \
        || printf 'Failed to write %s\n' "$summary_csv" >&2
import csv
import json
import sys
from pathlib import Path

target, run_root, family, algorithm, samples = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
rows = []
for dataset in sys.argv[6:]:
    pareto_dir = run_root / algorithm / dataset / "evals" / "pareto"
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
        "best_sample_id": summary["best_sample_id"], "test_hv": summary["hv"],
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
              f"front {row['front_size']:>3}/{row['evaluated_prompts']:<3} "
              f"test hv {row['test_hv']:.6g}  [{row['best_prompt_ids']}]")
PY
    fi

    if (( ${#eval_failures[@]} > 0 )); then
        printf 'Failed evals: %s\n' "${eval_failures[*]}" >&2
        return 1
    fi
    printf 'All %s %s runs trained and evaluated.\n' "$family" "$algorithm"
}

failed_runs=()
for run_id in "${run_ids[@]}"; do
    printf '\n##### [%s] run id %d (%s) #####\n' \
        "$(date '+%Y-%m-%d %H:%M:%S')" "$run_id" "task-${task}-optim-deepseek-run-${run_id}"
    if ! run_once "$run_id"; then
        printf 'Run %d failed.\n' "$run_id" >&2
        failed_runs+=("$run_id")
    fi
done
if (( ${#failed_runs[@]} > 0 )); then
    printf 'Failed runs (task-%s-optim-deepseek-run-<id>): %s\n' "$task" "${failed_runs[*]}" >&2
    exit 1
fi
printf 'All %s runs of task-%s-optim-deepseek completed (run ids: %s).\n' "$algorithm" "$task" "${run_ids[*]}"
