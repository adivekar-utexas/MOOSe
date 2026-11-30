#!/usr/bin/env bash
# Usage: bash expt/run_decisions_family.sh
# Requires exported AG0 and OPENROUTER_API_KEY. Uses .venv/bin/promptmoo, then PATH;
# set PROMPTMOO_BIN to override the executable.
# Runs only EmoPrompt on BRIGHTER and HelpSteer2, resuming unfinished runs.
# Completed runs are skipped; failures are collected at the end.
set -euo pipefail

family=decisions
# Output labels are independent of the existing algorithm config suffix.
config_family=decisions
key_envs=(AG0 OPENROUTER_API_KEY)
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$root"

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

datasets=(brighter help2steer)
algorithms=(emoprompt)
failures=()

for algorithm in "${algorithms[@]}"; do
    config="$root/configs/algo/${algorithm}_params_${config_family}.yaml"
    if [[ ! -s "$config" ]]; then
        printf 'Missing or empty algorithm config: %s\n' "$config" >&2
        exit 1
    fi
    for dataset in "${datasets[@]}"; do
        output_dir="./outputs/$family/$algorithm/$dataset"
        printf '=== [%s] %s | %s | %s -> %s ===\n' \
            "$(date '+%Y-%m-%d %H:%M:%S')" "$family" "$algorithm" "$dataset" "$output_dir"
        if "$promptmoo" train "$config" \
            --train.steps 6 \
            --run.output-dir "$output_dir" \
            --prompt "../prompts/${dataset}_prompts.yaml" \
            --dataset "../data/${dataset}_dataset.yaml" \
            --run.verbosity 2 \
            --resume; then
            :
        else
            status=$?
            printf '%s / %s failed (exit %s)\n' "$algorithm" "$dataset" "$status" >&2
            failures+=("$algorithm/$dataset")
        fi
    done
done

if (( ${#failures[@]} > 0 )); then
    printf 'Failed runs: %s\n' "${failures[*]}" >&2
    exit 1
fi
printf 'All %s runs completed.\n' "$family"
