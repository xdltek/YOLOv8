#!/usr/bin/env python3
"""Verify the shared YOLOv8 detect tensor contract for every supplied model."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx


EXPECTED_ROWS = {
    "640x640": (8400, 6400),
    "1280x1024": (26880, 20480),
    "1920x1088": (42840, 32640),
    "2560x1440": (75600, 57600),
}


def tensor_shape(value_info: onnx.ValueInfoProto) -> list[int]:
    return [dimension.dim_value
            for dimension in value_info.type.tensor_type.shape.dim]


def verify_model(path: Path, models_root: Path) -> tuple[bool, str]:
    resolution = path.relative_to(models_root).parts[0]
    if resolution not in EXPECTED_ROWS:
        return False, f"unsupported resolution directory: {resolution}"

    total_rows, stride8_rows = EXPECTED_ROWS[resolution]
    model = onnx.shape_inference.infer_shapes(
        onnx.load(str(path), load_external_data=False))
    if len(model.graph.output) != 1:
        return False, f"expected one output, found {len(model.graph.output)}"

    output_shape = tensor_shape(model.graph.output[0])
    if output_shape[-2:] != [84, total_rows]:
        return False, f"unexpected output shape {output_shape}"

    regression_tensors: list[tuple[str, list[int]]] = []
    for value_info in [*model.graph.value_info, *model.graph.output]:
        shape = tensor_shape(value_info)
        if (value_info.name.endswith("/Reshape_output_0") and
                len(shape) == 3 and shape[-2] == 64):
            regression_tensors.append((value_info.name, shape))

    expected_regression = [1, 64, stride8_rows]
    if regression_tensors != [("/model.22/Reshape_output_0",
                               expected_regression)]:
        return False, f"unexpected stride-8 regression tensor {regression_tensors}"
    return True, f"output={output_shape}, stride8_reg={expected_regression}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-root", type=Path, required=True)
    args = parser.parse_args()

    models_root = args.models_root.resolve()
    models = sorted(models_root.glob("*/yolov8/detect/yolov8[nsmlx]_*_sim.onnx"))
    failures = 0
    for path in models:
        passed, detail = verify_model(path, models_root)
        print(f"{'PASS' if passed else 'FAIL'} {path.name}: {detail}")
        failures += int(not passed)

    print(f"checked={len(models)} failed={failures}")
    return 0 if len(models) == 20 and failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
