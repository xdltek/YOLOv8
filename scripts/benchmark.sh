#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if (( $# == 0 )) || [[ "$1" == "--help" || "$1" == "-h" ]]; then
    cat <<'EOF'
Usage: scripts/benchmark.sh -m MODEL -i INPUT [yolov8_demo options]

Runs the unified full-pipeline benchmark with trace disabled by default.
All arguments are forwarded to scripts/run.sh; use --build-dir for another build.
Example:
  scripts/benchmark.sh -m yolov8s.onnx -i assets/test.jpg --channels 4 \
    --warmup 20 --loops 100 --csv results/yolo-timing.csv
For all Demo options: scripts/run.sh --help
EOF
    exit 0
fi
# argparse rejects duplicate options; only inject the default when absent.
for arg in "$@"; do
    case "$arg" in
        --trace|--trace=*) exec "${SCRIPT_DIR}/run.sh" "$@" ;;
    esac
done
exec "${SCRIPT_DIR}/run.sh" --trace off "$@"
