#!/usr/bin/env bash
# Usage: bash expt/run_deepseek_family.sh
# Requires exported AG0. Uses .venv/bin/promptmoo, then PATH;
# set PROMPTMOO_BIN to override the executable.
# Runs OPRO, GPO, TextGrad and EmoPrompt on AAFAQ with the DeepSeek task model.
# Every algorithm uses its configs/algo/*_params_deepseek.yaml (tg_* for TextGrad).
# Completed runs are skipped and unfinished runs resumed; failures are collected at the end.
set -euo pipefail

family=deepseek-decisions
key_envs=(AG0)
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$root"
# AAFAQ dataset/prompt YAMLs contain Arabic labels; read configs as UTF-8.
export PYTHONUTF8=1

promptmoo="${PROMPTMOO_BIN:-}"
if [[ -z "$promptmoo" ]]; then
    if [[ -x "$root/.venv/bin/promptmoo" ]]; then
        promptmoo="$root/.venv/bin/promptmoo"
    else
        promptmoo=promptmoo
    fi
fi
if ! command -v -- "$promptmoo" >/dev/null 2>&1; then
    printf 'Missing executable: %s\n' "$promptmoo" >&2
    exit 1
fi
for name in "${key_envs[@]}"; do
    if [[ -z "${!name:-}" ]]; then
        printf 'Environment variable %s is not set.\n' "$name" >&2
        exit 1
    fi
done

datasets=(aafaq)
algorithms=(opro gpo textgrad emoprompt)
failures=()

for algorithm in "${algorithms[@]}"; do
    case "$algorithm" in
        textgrad) config_name=tg_params_deepseek.yaml ;;
        *) config_name="${algorithm}_params_deepseek.yaml" ;;
    esac
    config="$root/configs/algo/$config_name"
    if [[ ! -s "$config" ]]; then
        printf 'Missing or empty algorithm config: %s\n' "$config" >&2
        exit 1
    fi
    for dataset in "${datasets[@]}"; do
        output_dir="./outputs/$family/$algorithm/$dataset"
        printf '=== [%s] %s | %s | %s -> %s ===\n' \
            "$(date '+%Y-%m-%d %H:%M:%S')" "$family" "$algorithm" "$dataset" "$output_dir"
        if ! "$promptmoo" train "$config" \
            --train.steps 6 \
            --run.output-dir "$output_dir" \
            --prompt "../prompts/${dataset}_prompts.yaml" \
            --dataset "../data/${dataset}_dataset.yaml" \
            --run.verbosity 2 \
            --resume; then
            printf '%s / %s failed\n' "$algorithm" "$dataset" >&2
            failures+=("$algorithm/$dataset")
        fi
    done
done

if (( ${#failures[@]} > 0 )); then
    printf 'Failed runs: %s\n' "${failures[*]}" >&2
    exit 1
fi
printf 'All %s runs completed.\n' "$family"
