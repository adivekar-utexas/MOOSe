#!/usr/bin/env bash
# Usage: bash expt/scripts/run_e2e_algo_id.sh --algo <opro|emoprompt|gpo|tg> --llms [jev, drex] --id <run_id>
#   --algo  algorithm; tg runs run_e2e_cfg_textgrad.sh
#   --llms  task-model flags (jev, drex, deepseek), as "[jev, drex]", "jev,drex" or "jev drex"
#   --id    run id passed to each script (>= 1)
# Runs `bash expt/scripts/run_e2e_cfg_<algo>.sh --<llm> --id <id>` for each LLM in order.
# A failed LLM does not stop the remaining ones; the exit status is 1 if any failed.

set -uo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    printf 'Usage: bash %s --algo <opro|emoprompt|gpo|tg> --llms [jev, drex] --id <run_id>\n' "$0" >&2
    exit 2
}

algo=
run_id=
llm_tokens=()
while (( $# > 0 )); do
    case "$1" in
        --algo) (( $# >= 2 )) || usage; algo="$2"; shift 2 ;;
        --algo=*) algo="${1#--algo=}"; shift ;;
        --id) (( $# >= 2 )) || usage; run_id="$2"; shift 2 ;;
        --id=*) run_id="${1#--id=}"; shift ;;
        --llms=*) llm_tokens+=("${1#--llms=}"); shift ;;
        --llms)
            shift
            while (( $# > 0 )) && [[ "$1" != --* ]]; do
                llm_tokens+=("$1")
                shift
            done ;;
        -h|--help) usage ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; usage ;;
    esac
done

case "$algo" in
    opro|emoprompt|gpo) target="$script_dir/run_e2e_cfg_${algo}.sh" ;;
    tg|textgrad) target="$script_dir/run_e2e_cfg_textgrad.sh" ;;
    *) printf 'Missing or invalid --algo: %s\n' "${algo:-<none>}" >&2; usage ;;
esac
if [[ ! "$run_id" =~ ^[0-9]+$ ]] || (( 10#$run_id < 1 )); then
    printf 'Missing or invalid --id (expected an integer >= 1): %s\n' "${run_id:-<none>}" >&2
    usage
fi

llms=()
for token in "${llm_tokens[@]}"; do
    for llm in ${token//[\[\],]/ }; do
        case "$llm" in
            jev|drex|deepseek) llms+=("$llm") ;;
            *) printf 'Unknown LLM %s (expected jev, drex or deepseek).\n' "$llm" >&2; usage ;;
        esac
    done
done
(( ${#llms[@]} > 0 )) || { printf 'Missing --llms.\n' >&2; usage; }

failed=()
for llm in "${llms[@]}"; do
    printf '\n===== [%s] bash %s --%s --id %d =====\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$target" "$llm" "$((10#$run_id))"
    if ! bash "$target" "--$llm" --id "$((10#$run_id))"; then
        printf '%s --%s --id %d failed.\n' "$(basename "$target")" "$llm" "$((10#$run_id))" >&2
        failed+=("$llm")
    fi
done

if (( ${#failed[@]} > 0 )); then
    printf 'Failed LLMs: %s\n' "${failed[*]}" >&2
    exit 1
fi
printf 'All %s runs completed for id %d: %s\n' "$algo" "$((10#$run_id))" "${llms[*]}"
