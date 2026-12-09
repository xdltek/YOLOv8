#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

CMAKE_GENERATOR_NAME="Unix Makefiles"

# Print the supported build options and their defaults.
show_help() {
    cat <<'EOF'
Usage: scripts/build.sh [options]

Options:
  -b, --build-dir DIR   Build directory. Default: build
      --perf            Enable YOLO_ENABLE_RPP_PERF.
      --nv12            Include the NV12 demo and its verification targets.
      --tests           Include all regression targets (also enables NV12).
  -h, --help            Show this help message.
EOF
}

# Resolve relative user paths against the repository directory.
resolve_repo_path() {
    local path="$1"
    if [[ "${path}" == /* ]]; then
        readlink -m "${path}"
    else
        readlink -m "${ROOT_DIR}/${path}"
    fi
}

build_dir="build"
enable_perf="OFF"
enable_nv12="OFF"
enable_tests="OFF"

while [[ $# -gt 0 ]]; do
    case "$1" in
        -b|--build-dir)
            if [[ $# -lt 2 || -z "$2" || "$2" == -* ]]; then
                echo "Missing directory after $1" >&2
                exit 1
            fi
            build_dir="$2"
            shift 2
            ;;
        --perf)
            enable_perf="ON"
            shift
            ;;
        --nv12)
            enable_nv12="ON"
            shift
            ;;
        --tests)
            enable_tests="ON"
            enable_nv12="ON"
            shift
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            show_help >&2
            exit 1
            ;;
    esac
done

build_dir="$(resolve_repo_path "${build_dir}")"
# Incremental builds preserve outputs; CMake reports incompatible caches.
if [[ "${build_dir}" == "/" || "${build_dir}" == "${ROOT_DIR}" ]]; then
    echo "Refusing unsafe build directory: ${build_dir}" >&2
    exit 1
fi
cmake -S "${ROOT_DIR}" -B "${build_dir}" -G "${CMAKE_GENERATOR_NAME}" -DCMAKE_BUILD_TYPE=Release \
    -DYOLO_ENABLE_RPP_PERF="${enable_perf}" \
    -DYOLO_BUILD_NV12="${enable_nv12}" \
    -DYOLO_BUILD_PREPROCESS_TESTS="${enable_tests}" \
    -DYOLO_BUILD_POSTPROCESS_TESTS="${enable_tests}" \
    -DYOLO_BUILD_FUSION_TESTS="${enable_tests}"
cmake --build "${build_dir}" -j"$(nproc)"
