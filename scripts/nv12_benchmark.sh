#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Complete Host pipeline, including enabled original RGB return. SDK auto trace disabled privately.
defaults=()
has_loops=false
has_warmup=false
for arg in "$@"; do
    case "$arg" in
        --loops|--loops=*) has_loops=true ;;
        --warmup|--warmup=*) has_warmup=true ;;
    esac
done
$has_loops || defaults+=(--loops 100)
$has_warmup || defaults+=(--warmup 1)
exec "$root/scripts/nv12_run.sh" "${defaults[@]}" "$@"
