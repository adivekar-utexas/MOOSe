#!/usr/bin/env bash
# Usage: bash expt/run_openai_family.sh
# Requires exported OPENROUTER_API_KEY and AG0. Uses .venv/bin/promptmoo, then PATH;
# set PROMPTMOO_BIN to override the executable.
# Finds every run of this family that has not completed and resumes it with
# `promptmoo train --resume`: interrupted runs restart at their failed step,
# runs without a run_summary.json start fresh, and completed runs are skipped.
# A pause of textgrad_sleep_seconds separates consecutive TextGrad runs that
# actually execute. Explicit provider refusals retry with up to three seed
# increments in outputs/<family>/<algorithm>/<dataset>/resume_dataset.yaml;
# shared dataset configs are never edited. The retry config persists for resume.
# Set PROMPTMOO_PYTHON to the environment's Python if python3 is not appropriate.
# Failures are collected at the end.
set -euo pipefail

family=gpt-decision-deepseek-optim
# Output labels are independent of the existing algorithm config suffix.
config_family=openai
key_envs=(OPENROUTER_API_KEY AG0)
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

datasets=(brighter help2steer wildguard)
algorithms=(opro gpo textgrad)
textgrad_sleep_seconds=$((3600 * 0))
max_seed_changes=3
python_bin="${PROMPTMOO_PYTHON:-}"
if [[ -z "$python_bin" ]]; then
    if [[ -x "$root/.venv/bin/python" ]]; then
        python_bin="$root/.venv/bin/python"
    else
        python_bin=python3
    fi
fi
attempt_log="$(mktemp)"
trap 'rm -f -- "$attempt_log"' EXIT

# Keep retries local to this run; absolute source paths preserve YAML-relative inputs.
advance_dataset_seed() {
    "$python_bin" - "$1" "$2" <<'PY'
import sys
from pathlib import Path

import yaml

source, destination = map(Path, sys.argv[1:])
settings = yaml.safe_load(source.read_text(encoding="utf-8"))
setup = settings["dataset"]["setup"]
setup["seed"] = int(setup.get("seed", 42)) + 1
for split, value in setup.get("path", {}).items():
    if value is not None:
        setup["path"][split] = str((source.parent / Path(value.replace("\\", "/"))).resolve())
if setup.get("data_dir") is not None:
    setup["data_dir"] = str((source.parent / Path(setup["data_dir"].replace("\\", "/"))).resolve())
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
print(f"Retry dataset seed: {setup['seed']} ({destination})")
PY
}

# A run is complete once its run_summary.json records "completed_at".
run_completed() {
    local summary="$1/run_summary.json"
    [[ -s "$summary" ]] && grep -q '"completed_at"' -- "$summary"
}

pending=()
for algorithm in "${algorithms[@]}"; do
    for dataset in "${datasets[@]}"; do
        output_dir="./outputs/$family/$algorithm/$dataset"
        if run_completed "$output_dir"; then
            printf 'Completed: %s/%s\n' "$algorithm" "$dataset"
        elif [[ -e "$output_dir/run_summary.json" ]]; then
            printf 'Interrupted (will resume): %s/%s\n' "$algorithm" "$dataset"
            pending+=("$algorithm/$dataset")
        else
            printf 'Not started: %s/%s\n' "$algorithm" "$dataset"
            pending+=("$algorithm/$dataset")
        fi
    done
done

if (( ${#pending[@]} == 0 )); then
    printf 'All %s runs completed.\n' "$family"
    exit 0
fi

failures=()
previous_textgrad_ran=false
for entry in "${pending[@]}"; do
    algorithm="${entry%%/*}"
    dataset="${entry#*/}"
    config_stem="$algorithm"
    if [[ "$algorithm" == textgrad ]]; then
        config_stem=tg
    fi
    config="$root/configs/algo/${config_stem}_params_${config_family}.yaml"
    if [[ ! -s "$config" ]]; then
        printf 'Missing or empty algorithm config: %s\n' "$config" >&2
        exit 1
    fi
    if [[ "$algorithm" == textgrad && "$previous_textgrad_ran" == true ]]; then
        printf 'Sleeping %s s before next TextGrad run.\n' "$textgrad_sleep_seconds"
        sleep "$textgrad_sleep_seconds"
    fi
    output_dir="./outputs/$family/$algorithm/$dataset"
    printf '=== [%s] %s | %s | %s -> %s ===\n' \
        "$(date '+%Y-%m-%d %H:%M:%S')" "$family" "$algorithm" "$dataset" "$output_dir"
    dataset_config="$root/configs/data/${dataset}_dataset.yaml"
    retry_config="$root/$output_dir/resume_dataset.yaml"
    if [[ -s "$retry_config" ]]; then
        dataset_config="$retry_config"
    fi
    seed_changes=0
    while true; do
        if "$promptmoo" train "$config" \
            --train.steps 6 \
            --run.output-dir "$output_dir" \
            --prompt "../prompts/${dataset}_prompts.yaml" \
            --dataset "$dataset_config" \
            --run.verbosity 2 \
            --resume 2>&1 | tee "$attempt_log"; then
            break
        else
            statuses=("${PIPESTATUS[@]}")
            status="${statuses[0]}"
        fi
        if (( status == 130 || status == 143 )); then
            exit "$status"
        fi
        if (( status != 0 && seed_changes < max_seed_changes )) &&
            grep -qi 'OpenAI refused to answer question' "$attempt_log"; then
            if ! advance_dataset_seed "$dataset_config" "$retry_config"; then
                printf 'Failed to prepare retry dataset for %s/%s\n' "$algorithm" "$dataset" >&2
                failures+=("$algorithm/$dataset")
                break
            fi
            dataset_config="$retry_config"
            seed_changes=$((seed_changes + 1))
            printf 'Retrying %s/%s after provider refusal (seed change %s/%s).\n' \
                "$algorithm" "$dataset" "$seed_changes" "$max_seed_changes"
        else
            printf '%s / %s failed (exit %s)\n' "$algorithm" "$dataset" "$status" >&2
            failures+=("$algorithm/$dataset")
            break
        fi
    done
    if [[ "$algorithm" == textgrad ]]; then
        previous_textgrad_ran=true
    fi
done

if (( ${#failures[@]} > 0 )); then
    printf 'Failed runs: %s\n' "${failures[*]}" >&2
    exit 1
fi
printf 'All %s runs completed.\n' "$family"
