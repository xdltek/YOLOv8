#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build_dir="$root/build-nv12"
forward=()
while (( $# )); do
    case "$1" in
        -b|--build-dir)
            (( $# >= 2 )) || { echo "--build-dir requires a directory" >&2; exit 2; }
            build_dir="$2"; shift 2 ;;
        *) forward+=("$1"); shift ;;
    esac
done
[[ "$build_dir" == /* ]] || build_dir="$root/$build_dir"
binary="$build_dir/bin/yolov8_nv12_demo"
[[ -x "$binary" ]] || { echo "Build first: scripts/build.sh --nv12 (missing $binary)" >&2; exit 1; }
if (( ${#forward[@]} == 0 )); then forward=(--help); fi
cd "$root"
exec "$binary" "${forward[@]}"
