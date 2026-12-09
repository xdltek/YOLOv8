#!/usr/bin/env bash
set -euo pipefail
if (( $# < 1 )); then
    echo "Usage: $0 build/bin/yolov8_*_demo <args including --execution-mode fused-network --export-ir-dir DIR>" >&2
    exit 2
fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
binary=$(realpath -- "$1")
shift
library=${YOLO_MODULE_INTERCEPT_LIBRARY:-$(dirname -- "$binary")/../lib/libyolo_module_intercept.so}
[[ -r "$library" ]] || { echo "Module export compatibility library missing: $library" >&2; exit 2; }
library=$(realpath -- "$library")
[[ "$library" != *[[:space:]:]* ]] || { echo "LD_PRELOAD path must not contain whitespace or colons" >&2; exit 2; }
found=0
for arg in "$@"; do if [[ "$arg" == --export-ir-dir || "$arg" == --export-ir-dir=* ]]; then found=1; fi; done
(( found )) || { echo "--export-ir-dir is required" >&2; exit 2; }
export AEOS_MODULE_INTERCEPT=1 AEOS_FUSED_EXPORT_IR=1
export AEOS_MODULE_CACHE_DIR
AEOS_MODULE_CACHE_DIR=$(mktemp -d -t yolov8-graph-modules.XXXXXXXX)
export LD_PRELOAD="$library${LD_PRELOAD:+:$LD_PRELOAD}"
echo "[GRAPH IR] Module cache: $AEOS_MODULE_CACHE_DIR" >&2
exec "$binary" "$@"
