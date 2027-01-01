#!/usr/bin/env bash
# Run one algorithm x dataset matrix for one task/optimizer LLM pair.
#
# Usage:
#   expt/scripts/run_family.sh --task-llm drex
#   expt/scripts/run_family.sh --task-llm jev --algorithms opro,tg
#   expt/scripts/run_family.sh --task-llm drex --datasets aafaq,wildguard --dry-run
#   expt/scripts/run_family.sh --task-llm deepseek-v4.1-flash-none --optimizer-llm deepseek-v4.1-flash-max
#   expt/scripts/run_family.sh --task-llm drex --algorithms opro --datasets aafaq --batch-size 4 --val-size 8 --eval-size 16 --dry-run
#
# LLMs are YAML files in expt/configs/llm/<name>.yaml. --task-llm replaces
# train.task_llm; --optimizer-llm (default deepseek-v4.1-flash-max) replaces
# train.optimizer_llm. Other roles keep the files referenced by the algorithm
# config. The API-key environment variables named by both files must be set.
# The small experiment defaults to batch size 4, validation size 8, and eval size
# 16. Output goes to results/<task-llm>-<optimizer-llm>/<algorithm>/<dataset>.
#
# --dry-run prints every command and exits without calling moose or checking
# credentials, so it is safe to run anywhere.
set -euo pipefail

usage() {
    sed -n '2,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

task_llm=""
optimizer_llm="deepseek-v4.1-flash-max"
algorithms="opro,gpo,tg,emoprompt"
datasets="aafaq,wildguard,brighter"
steps="3"
batch_size=4
val_size=8
eval_size=16
dry_run=0
extra_flags=()

while (( $# > 0 )); do
    case "$1" in
        --task-llm)      task_llm="${2:?--task-llm needs a value}"; shift 2 ;;
        --optimizer-llm) optimizer_llm="${2:?--optimizer-llm needs a value}"; shift 2 ;;
        --algorithms) algorithms="${2:?--algorithms needs a value}"; shift 2 ;;
        --datasets)   datasets="${2:?--datasets needs a value}"; shift 2 ;;
        --steps)      steps="${2:?--steps needs a value}"; shift 2 ;;
        --batch-size) batch_size="${2:?--batch-size needs a value}"; shift 2 ;;
        --val-size)   val_size="${2:?--val-size needs a value}"; shift 2 ;;
        --eval-size)  eval_size="${2:?--eval-size needs a value}"; shift 2 ;;
        --dry-run)    dry_run=1; shift ;;
        -h|--help)    usage; exit 0 ;;
        *)            extra_flags+=("$1"); shift ;;
    esac
done

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

llm_dir="$script_dir/../configs/llm"
if [[ -z "$task_llm" ]]; then
    printf 'Missing --task-llm. Available LLMs:\n' >&2
    for f in "$llm_dir/"*.yaml; do
        printf '  %s\n' "$(basename -- "$f" .yaml)" >&2
    done
    exit 2
fi
required_envs=()
for llm in "$task_llm" "$optimizer_llm"; do
    if [[ ! -f "$llm_dir/$llm.yaml" ]]; then
        printf 'Unknown LLM %s; no such file: %s\n' "$llm" "$llm_dir/$llm.yaml" >&2
        exit 2
    fi
    required_envs+=("$(sed -n 's/^  api_key_name: *\([A-Za-z0-9_]*\).*/\1/p' "$llm_dir/$llm.yaml")")
done
pair="$task_llm-$optimizer_llm"

root="$(cd -- "$script_dir/../.." && pwd)"

moose="${MOOSE_BIN:-}"
if [[ -z "$moose" ]]; then
    if [[ -x "$root/.venv/bin/moose" ]]; then moose="$root/.venv/bin/moose"; else moose=moose; fi
fi

# The algorithm YAML lives in expt/configs/algo, so dataset, rubric and LLM
# references are relative to that directory.
model_flags=(
    --train.task-llm "../llm/$task_llm.yaml"
    --train.optimizer-llm "../llm/$optimizer_llm.yaml"
)
eval_model_flags=(--eval.task-llm "../llm/$task_llm.yaml")

if (( dry_run == 0 )); then
    for name in "${required_envs[@]}"; do
        if [[ -z "${!name:-}" ]]; then
            printf 'Environment variable %s is not set (required by pair %s).\n' "$name" "$pair" >&2
            exit 1
        fi
    done
    if ! command -v -- "$moose" >/dev/null 2>&1; then
        printf 'Missing executable: %s (set MOOSE_BIN to override).\n' "$moose" >&2
        exit 1
    fi
fi

IFS=',' read -r -a algo_list <<< "$algorithms"
IFS=',' read -r -a dataset_list <<< "$datasets"
failures=()

for algorithm in "${algo_list[@]}"; do
    config="expt/configs/algo/$algorithm.yaml"
    if [[ ! -s "$root/$config" ]]; then
        printf 'Missing algorithm config: %s\n' "$config" >&2
        exit 2
    fi
    for dataset in "${dataset_list[@]}"; do
        output_dir="./results/$pair/$algorithm/$dataset"
        train_command=(
            "$moose" train "$config"
            --dataset "../data/${dataset}_dataset.yaml"
            --prompt "../rubric/${dataset}_prompts.yaml"
            --run.output-dir "$output_dir"
            "${model_flags[@]}"
            --train.batch-size "$batch_size"
            --train.val-size "$val_size"
        )
        [[ -n "$steps" ]] && train_command+=(--train.steps "$steps")
        (( ${#extra_flags[@]} > 0 )) && train_command+=("${extra_flags[@]}")

        eval_command=(
            "$moose" eval "$config"
            --dataset "../data/${dataset}_dataset.yaml"
            --prompt "../rubric/${dataset}_prompts.yaml"
            --run.output-dir "$output_dir"
            "${eval_model_flags[@]}"
            --eval.metrics '["accuracy"]'
            --eval.size "$eval_size"
        )

        if (( dry_run == 1 )); then
            printf 'cd %q && %s\n' "$root" "${train_command[*]}"
            printf 'cd %q && %s\n' "$root" "${eval_command[*]}"
            continue
        fi
        printf '=== [%s] %s | %s | %s -> %s ===\n' \
            "$(date '+%Y-%m-%d %H:%M:%S')" "$pair" "$algorithm" "$dataset" "$output_dir"
        if ! ( cd "$root" && "${train_command[@]}" --resume ); then
            printf 'train %s / %s failed\n' "$algorithm" "$dataset" >&2
            failures+=("$algorithm/$dataset")
            continue
        fi
        if ! ( cd "$root" && "${eval_command[@]}" ); then
            printf 'eval %s / %s failed\n' "$algorithm" "$dataset" >&2
            failures+=("$algorithm/$dataset")
        fi
    done
done

if (( dry_run == 1 )); then
    printf '\nDry run: %d command(s) for pair %s. Nothing was executed.\n' \
        "$(( ${#algo_list[@]} * ${#dataset_list[@]} * 2 ))" "$pair"
    exit 0
fi
if (( ${#failures[@]} > 0 )); then
    printf 'Failed runs: %s\n' "${failures[*]}" >&2
    exit 1
fi
printf 'All %s runs completed for pair %s.\n' "$(( ${#algo_list[@]} * ${#dataset_list[@]} ))" "$pair"
