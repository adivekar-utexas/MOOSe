#!/usr/bin/env bash
# Pareto-evaluate every saved prompt of one model pair's runs.
#
# Usage:
#   expt/scripts/pareto_eval.sh --pair deepseek-drex
#   expt/scripts/pareto_eval.sh --pair deepseek-jev --algorithms opro,tg --dry-run
#
# For every (pair, algorithm, dataset) run under ./outputs/<pair>/<algorithm>/<dataset>:
#   1. evaluates every saved prompt on the same validation sample (seed 42), caching
#      scores in evals/prompts-eval.jsonl so a rerun only evaluates new prompts;
#   2. keeps the exact validation Pareto front of those prompts;
#   3. samples up to 25000 groups of 5 front prompts, picks the best-validation group,
#      and evaluates only that group once on the test split.
#
# The eval task model comes from the pair file in expt/configs/llm/. Results land in
# <run>/evals/pareto/, and every selected group is collected in
# ./outputs/pareto_eval_summary.csv with separate validation and test hypervolume.
# --dry-run prints the commands without executing them.
set -euo pipefail

usage() {
    sed -n '2,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

pair=""
algorithms="opro,gpo,tg,emoprompt"
datasets="aafaq,brighter,help2steer,wildguard"
dry_run=0

while (( $# > 0 )); do
    case "$1" in
        --pair)       pair="${2:?--pair needs a value}"; shift 2 ;;
        --algorithms) algorithms="${2:?--algorithms needs a value}"; shift 2 ;;
        --datasets)   datasets="${2:?--datasets needs a value}"; shift 2 ;;
        --dry-run)    dry_run=1; shift ;;
        -h|--help)    usage; exit 0 ;;
        *)            printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
    esac
done

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$script_dir/../.." && pwd)"
if [[ -z "$pair" ]]; then
    printf 'Missing --pair. Available pairs:\n' >&2
    for f in "$script_dir/../configs/llm/"*.env; do printf '  %s\n' "$(basename -- "$f" .env)" >&2; done
    exit 2
fi
pair_file="$script_dir/../configs/llm/$pair.env"
if [[ ! -f "$pair_file" ]]; then
    printf 'Unknown pair %s; no such file: %s\n' "$pair" "$pair_file" >&2
    exit 2
fi
# shellcheck source=/dev/null
source "$pair_file"

cd -- "$root"
export PYTHONUTF8=1

moose="${MOOSE_BIN:-}"
if [[ -z "$moose" ]]; then
    if [[ -x "$root/.venv/bin/moose" ]]; then moose="$root/.venv/bin/moose"; else moose=moose; fi
fi
if [[ -x "$root/.venv/bin/python" ]]; then python="$root/.venv/bin/python"; else python=python; fi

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

eval_flags=(
    --eval.task-llm.name "$TASK_MODEL"
    --eval.task-llm.api-base "$TASK_API_BASE"
    --eval.task-llm.api-key-name "$TASK_KEY_ENV"
)
[[ -n "${TASK_TEMPERATURE:-}" ]] && eval_flags+=(--eval.task-llm.temperature "$TASK_TEMPERATURE")
[[ -n "${TASK_REASONING:-}"   ]] && eval_flags+=(--eval.task-llm.reasoning "$TASK_REASONING")

IFS=',' read -r -a algo_list <<< "$algorithms"
IFS=',' read -r -a dataset_list <<< "$datasets"
failures=(); missing=(); completed=()

for algorithm in "${algo_list[@]}"; do
    config="expt/configs/algo/$algorithm.yaml"
    if [[ ! -s "$root/$config" ]]; then
        printf 'Missing algorithm config: %s\n' "$config" >&2
        exit 2
    fi
    for dataset in "${dataset_list[@]}"; do
        output_dir="outputs/$pair/$algorithm/$dataset"
        label="$pair/$algorithm/$dataset"
        if [[ ! -f "$output_dir/run_summary.json" ]] \
            || [[ -z "$(ls -A -- "$output_dir/prompts" 2>/dev/null)" ]]; then
            printf 'Skipping %s: no run_summary.json or saved prompts in %s\n' "$label" "$output_dir" >&2
            missing+=("$label"); continue
        fi
        command=(
            "$moose" eval "$config" --run.output-dir "$output_dir"
            --eval.pareto.pareto-sample-size 5
            --eval.pareto.max-sampled-combinations 25000
            --eval.pareto.metrics '["accuracy"]'
            --eval.size 250 --eval.seed 42
            "${eval_flags[@]}"
        )
        if (( dry_run == 1 )); then
            printf 'cd %q && %s\n' "$root" "${command[*]}"
            continue
        fi
        printf '=== [%s] pareto eval %s -> %s ===\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$label" "$output_dir"
        if "${command[@]}"; then
            completed+=("$label")
        else
            printf '%s failed\n' "$label" >&2
            failures+=("$label")
        fi
    done
done

if (( dry_run == 1 )); then
    printf '\nDry run: nothing was evaluated.\n'
    exit 0
fi

summary_csv="./outputs/pareto_eval_summary.csv"
if (( ${#completed[@]} > 0 )); then
    "$python" - "$summary_csv" "${completed[@]}" <<'PY'
import csv
import json
import sys
from pathlib import Path

target, labels = Path(sys.argv[1]), sys.argv[2:]
rows = []
for label in labels:
    pair, algorithm, dataset = label.split("/")
    pareto_dir = Path("outputs", pair, algorithm, dataset, "evals", "pareto")
    # The group size is capped at the front size, so <k> in the file name can be below 5.
    matches = sorted(pareto_dir.glob("pareto_sample_size_*_samples_25000.json"),
                     key=lambda path: path.stat().st_mtime)
    if not matches:
        print(f"No Pareto summary found for {label}", file=sys.stderr)
        continue
    summary = json.loads(matches[-1].read_text(encoding="utf-8"))
    rows.append({
        "pair": pair, "algorithm": algorithm, "dataset": dataset,
        "evaluated_prompts": summary["pool_size"], "front_size": summary["front_size"],
        "group_size": summary["pareto_sample_size"], "sampled_groups": summary["num_samples"],
        "best_sample_id": summary["best_sample_id"],
        "validation_hv": summary["hv"], "test_hv": summary["test_hv"],
        "best_prompt_ids": " ".join(prompt["id"] for prompt in summary["prompts"]),
        "front_prompt_ids": " ".join(member["prompt_id"] for member in summary["pareto_front"]),
        "summary_path": str(matches[-1]),
    })
if rows:
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nBest Pareto groups ({len(rows)} runs): {target}")
    for row in rows:
        test_hv = "N/A" if row["test_hv"] is None else f"{row['test_hv']:.6g}"
        print(f"  {row['pair']:<18} {row['algorithm']:<9} {row['dataset']:<11} "
              f"front {row['front_size']:>3}/{row['evaluated_prompts']:<3} "
              f"validation HV {row['validation_hv']:.6g}, test HV {test_hv}  [{row['best_prompt_ids']}]")
PY
fi

(( ${#missing[@]}  > 0 )) && printf 'Missing runs: %s\n'  "${missing[*]}"  >&2
(( ${#failures[@]} > 0 )) && printf 'Failed evals: %s\n'  "${failures[*]}" >&2
if (( ${#failures[@]} > 0 || ${#missing[@]} > 0 )); then exit 1; fi
printf 'Pareto eval completed for pair %s.\n' "$pair"
