#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 --subtask {FD-30s,FD-1m,FD-5m,FD-10m} [--data-root DIR] [--offline] [--dry-run]"
    echo "Runs all configs/fd/ recipes from the repository root."
    echo "Seeds: 13, 75, 142, 271, 404. PYTHON selects the interpreter."
}
if [[ ${1:-} == --help && $# == 1 ]]; then usage; exit 0; fi

dry_run=false
extra=()
axis=
while (( $# )); do
    case "$1" in
        --subtask)
            if (( $# < 2 )) || [[ -n $axis ]]; then
                echo "Specify exactly one --subtask {FD-30s,FD-1m,FD-5m,FD-10m}" >&2; exit 2
            fi
            case "$2" in
                FD-30s|FD-1m|FD-5m|FD-10m) axis=$2 ;;
                *) echo "Invalid --subtask: $2" >&2; exit 2 ;;
            esac
            shift 2 ;;
        --dry-run) dry_run=true; shift ;;
        --offline) extra+=(--offline); shift ;;
        --data-root)
            if (( $# < 2 )) || [[ -z $2 || $2 == --* ]]; then echo "--data-root requires DIR" >&2; exit 2; fi
            extra+=(--data-root "$2"); shift 2 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done
if [[ -z $axis ]]; then echo "--subtask is required" >&2; usage >&2; exit 2; fi

if [[ ! -d configs/fd ]]; then echo "Missing configs/fd/ recipe tree" >&2; exit 2; fi
recipes=$(find configs/fd -type f -name '*.yaml' | LC_ALL=C sort)
if [[ -z $recipes ]]; then echo "No recipes under configs/fd/" >&2; exit 2; fi

while IFS= read -r config; do
    recipe=${config#configs/fd/}
    recipe=${recipe%.yaml}
    # Include directories to separate same-stem recipes in different groups.
    recipe=${recipe//\//__}
    for seed in 13 75 142 271 404; do
        command=("${PYTHON:-python}" -m baselines train --config "$config" --subtask "$axis"
            --seed "$seed" --run-name-suffix "${recipe}_seed$seed")
        if (( ${#extra[@]} )); then command+=("${extra[@]}"); fi
        printf '%q ' "${command[@]}"
        printf '\n'
        if [[ $dry_run == false ]]; then "${command[@]}"; fi
    done
done <<< "$recipes"
