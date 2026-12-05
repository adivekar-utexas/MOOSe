#!/usr/bin/env bash
# Run one algorithm x dataset matrix for one model pair.
#
# Usage:
#   expt/scripts/run_family.sh --pair deepseek-drex
#   expt/scripts/run_family.sh --pair deepseek-jev --algorithms opro,tg
#   expt/scripts/run_family.sh --pair deepseek-drex --datasets aafaq,wildguard --dry-run
#
# Model pairs live in expt/configs/llm/<pair>.env. Each file names the task and
# optimizer models, their api_base and key environment variable, plus the
# environment variables that must be exported before a real run.
#
# --dry-run prints every command and exits without calling moose or checking
# credentials, so it is safe to run anywhere.
set -euo pipefail

usage() {
    sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

pair=""
algorithms="opro,gpo,tg,emoprompt"
datasets="aafaq,wildguard,brighter"
steps=""
dry_run=0
extra_flags=()

while (( $# > 0 )); do
    case "$1" in
        --pair)       pair="${2:?--pair needs a value}"; shift 2 ;;
        --algorithms) algorithms="${2:?--algorithms needs a value}"; shift 2 ;;
        --datasets)   datasets="${2:?--datasets needs a value}"; shift 2 ;;
        --steps)      steps="${2:?--steps needs a value}"; shift 2 ;;
        --dry-run)    dry_run=1; shift ;;
        -h|--help)    usage; exit 0 ;;
        *)            extra_flags+=("$1"); shift ;;
    esac
done

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [[ -z "$pair" ]]; then
    printf 'Missing --pair. Available pairs:\n' >&2
    for f in "$script_dir/../configs/llm/"*.env; do
        printf '  %s\n' "$(basename -- "$f" .env)" >&2
    done
    exit 2
fi

root="$(cd -- "$script_dir/../.." && pwd)"
pair_file="$script_dir/../configs/llm/$pair.env"
if [[ ! -f "$pair_file" ]]; then
    printf 'Unknown pair %s; no such file: %s\n' "$pair" "$pair_file" >&2
    exit 2
fi
# shellcheck source=/dev/null
source "$pair_file"

moose="${MOOSE_BIN:-}"
if [[ -z "$moose" ]]; then
    if [[ -x "$root/.venv/bin/moose" ]]; then moose="$root/.venv/bin/moose"; else moose=moose; fi
fi

# The algorithm YAML lives in expt/configs/algo, so dataset and rubric
# references are relative to that directory.
model_flags=(
    --train.task-llm.name "$TASK_MODEL"
    --train.task-llm.api-base "$TASK_API_BASE"
    --train.task-llm.api-key-name "$TASK_KEY_ENV"
    --train.optimizer-llm.name "$OPT_MODEL"
    --train.optimizer-llm.api-base "$OPT_API_BASE"
    --train.optimizer-llm.api-key-name "$OPT_KEY_ENV"
)
[[ -n "${TASK_TEMPERATURE:-}" ]] && model_flags+=(--train.task-llm.temperature "$TASK_TEMPERATURE")
[[ -n "${OPT_TEMPERATURE:-}"  ]] && model_flags+=(--train.optimizer-llm.temperature "$OPT_TEMPERATURE")

if (( dry_run == 0 )); then
    for name in "${REQUIRED_ENVS[@]}"; do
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
        output_dir="outputs/$pair/$algorithm/$dataset"
        command=(
            "$moose" train "$config"
            --dataset "../data/${dataset}_dataset.yaml"
            --prompt "../rubric/${dataset}_prompts.yaml"
            --run.output-dir "$output_dir"
            "${model_flags[@]}"
        )
        [[ -n "$steps" ]] && command+=(--train.steps "$steps")
        (( ${#extra_flags[@]} > 0 )) && command+=("${extra_flags[@]}")

        if (( dry_run == 1 )); then
            printf 'cd %q && %s\n' "$root" "${command[*]}"
            continue
        fi
        printf '=== [%s] %s | %s | %s -> %s ===\n' \
            "$(date '+%Y-%m-%d %H:%M:%S')" "$pair" "$algorithm" "$dataset" "$output_dir"
        if ! ( cd "$root" && "${command[@]}" --resume ); then
            printf '%s / %s failed\n' "$algorithm" "$dataset" >&2
            failures+=("$algorithm/$dataset")
        fi
    done
done

if (( dry_run == 1 )); then
    printf '\nDry run: %d command(s) for pair %s. Nothing was executed.\n' \
        "$(( ${#algo_list[@]} * ${#dataset_list[@]} ))" "$pair"
    exit 0
fi
if (( ${#failures[@]} > 0 )); then
    printf 'Failed runs: %s\n' "${failures[*]}" >&2
    exit 1
fi
printf 'All %s runs completed for pair %s.\n' "$(( ${#algo_list[@]} * ${#dataset_list[@]} ))" "$pair"
