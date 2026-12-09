#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
build_dir="${ROOT_DIR}/build"
demo="infer"
has_input=false
has_width=false
has_height=false
forward=()
while (( $# )); do
    case "$1" in
        -b|--build-dir)
            (( $# >= 2 )) || { echo "--build-dir requires a directory" >&2; exit 2; }
            build_dir="$2"; shift 2 ;;
        -d|--demo)
            (( $# >= 2 )) || { echo "--demo requires infer, rgb, yuv or all" >&2; exit 2; }
            demo="$2"; shift 2 ;;
        -i|--input|--input=*) has_input=true; forward+=("$1"); shift ;;
        --yuv-width|--yuv-width=*) has_width=true; forward+=("$1"); shift ;;
        --yuv-height|--yuv-height=*) has_height=true; forward+=("$1"); shift ;;
        *) forward+=("$1"); shift ;;
    esac
done
[[ "${build_dir}" == /* ]] || build_dir="${ROOT_DIR}/${build_dir}"
case "$demo" in
    infer) application=yolov8_demo ;;
    rgb) application=yolov8_rgb_image_demo ;;
    yuv) application=yolov8_yuv_frame_demo ;;
    all)
        if $has_input; then echo "Select --demo rgb or yuv for a custom input" >&2; exit 2; fi
        for workload in rgb yuv; do
            "${SCRIPT_DIR}/run.sh" --build-dir "$build_dir" --demo "$workload" "${forward[@]}"
        done
        exit 0 ;;
    *) echo "Unknown demo: $demo (infer, rgb, yuv or all)" >&2; exit 2 ;;
esac
binary="${build_dir}/bin/${application}"
[[ -x "${binary}" ]] || { echo "Build first: scripts/build.sh (missing ${binary})" >&2; exit 1; }
if (( ${#forward[@]} == 0 )); then forward=(--help); fi
if [[ "$demo" == "rgb" ]] && ! $has_input; then forward+=(-i "${build_dir}/assets/test.jpg"); fi
if [[ "$demo" == "yuv" ]]; then
    if ! $has_input; then forward+=(-i "${build_dir}/assets/test_0.yuv"); fi
    if ! $has_width; then forward+=(--yuv-width 1280); fi
    if ! $has_height; then forward+=(--yuv-height 720); fi
fi
cd "${ROOT_DIR}"
exec "${binary}" "${forward[@]}"
