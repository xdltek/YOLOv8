#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Compatibility entry point; all configuration/build logic lives in build.sh.
exec "$root/scripts/build.sh" --build-dir build-nv12 --nv12 "$@"
