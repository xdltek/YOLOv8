#!/usr/bin/env python3
"""Compare YOLOv8 application detections with an FP32 ONNX Runtime reference."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def round_positive(value: float) -> int:
    return int(math.floor(value + 0.5))


def letterbox(source_width: int, source_height: int, model_width: int, model_height: int):
    scale = min(model_width / source_width, model_height / source_height)
    resized_width = max(1, round_positive(source_width * scale))
    resized_height = max(1, round_positive(source_height * scale))
    pad_x = round_positive((model_width - resized_width) * 0.5 - 0.1)
    pad_y = round_positive((model_height - resized_height) * 0.5 - 0.1)
    return scale, resized_width, resized_height, pad_x, pad_y


def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"unable to read image: {path}")
    return bgr[:, :, ::-1]


def read_i420(path: Path, width: int, height: int) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint8)
    expected = width * height * 3 // 2
    if raw.size < expected:
        raise RuntimeError(f"I420 input has {raw.size} bytes; expected {expected}")
    y_size = width * height
    uv_size = y_size // 4
    y = raw[:y_size].reshape(height, width).astype(np.int32)
    u = raw[y_size:y_size + uv_size].reshape(height // 2, width // 2).astype(np.int32)
    v = raw[y_size + uv_size:y_size + 2 * uv_size].reshape(height // 2, width // 2).astype(np.int32)
    u = np.repeat(np.repeat(u, 2, axis=0), 2, axis=1)
    v = np.repeat(np.repeat(v, 2, axis=0), 2, axis=1)
    c = y - 16
    d = u - 128
    e = v - 128
    c298 = 298 * c
    r = (c298 + 409 * e + 128) >> 8
    g = (c298 - 100 * d - 208 * e + 128) >> 8
    b = (c298 + 516 * d + 128) >> 8
    return np.stack((np.clip(r, 0, 255), np.clip(g, 0, 255),
                     np.clip(b, 0, 255)), axis=2).astype(np.uint8)


def preprocess(rgb: np.ndarray, model_width: int, model_height: int):
    source_height, source_width = rgb.shape[:2]
    scale, resized_width, resized_height, pad_x, pad_y = letterbox(
        source_width, source_height, model_width, model_height)
    xs = ((np.arange(resized_width, dtype=np.float32) + 0.5) *
          (source_width / resized_width)).astype(np.int32)
    ys = ((np.arange(resized_height, dtype=np.float32) + 0.5) *
          (source_height / resized_height)).astype(np.int32)
    xs = np.clip(xs, 0, source_width - 1)
    ys = np.clip(ys, 0, source_height - 1)
    resized = rgb[ys[:, None], xs[None, :], :]
    tensor = np.zeros((1, 3, model_height, model_width), dtype=np.float32)
    tensor[0, :, pad_y:pad_y + resized_height, pad_x:pad_x + resized_width] = (
        resized.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0))
    metadata = {
        "source_width": source_width,
        "source_height": source_height,
        "scale": scale,
        "pad_x": pad_x,
        "pad_y": pad_y,
    }
    return tensor, metadata


def center_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    left = np.maximum(box[0] - box[2] * 0.5, boxes[:, 0] - boxes[:, 2] * 0.5)
    top = np.maximum(box[1] - box[3] * 0.5, boxes[:, 1] - boxes[:, 3] * 0.5)
    right = np.minimum(box[0] + box[2] * 0.5, boxes[:, 0] + boxes[:, 2] * 0.5)
    bottom = np.minimum(box[1] + box[3] * 0.5, boxes[:, 1] + boxes[:, 3] * 0.5)
    intersection = np.maximum(right - left, 0.0) * np.maximum(bottom - top, 0.0)
    area_a = max(float(box[2] * box[3]), 0.0)
    area_b = np.maximum(boxes[:, 2] * boxes[:, 3], 0.0)
    return intersection / np.maximum(area_a + area_b - intersection, 1.0e-12)


def restore_box(box: np.ndarray, metadata: dict) -> list[int]:
    scale = metadata["scale"]
    left = (float(box[0] - box[2] * 0.5) - metadata["pad_x"]) / scale
    top = (float(box[1] - box[3] * 0.5) - metadata["pad_y"]) / scale
    right = (float(box[0] + box[2] * 0.5) - metadata["pad_x"]) / scale
    bottom = (float(box[1] + box[3] * 0.5) - metadata["pad_y"]) / scale
    left = min(max(left, 0.0), metadata["source_width"] - 1.0)
    top = min(max(top, 0.0), metadata["source_height"] - 1.0)
    right = min(max(right, 0.0), metadata["source_width"] - 1.0)
    bottom = min(max(bottom, 0.0), metadata["source_height"] - 1.0)
    x0, y0, x1, y1 = int(left), int(top), int(right), int(bottom)
    return [x0, y0, max(x1 - x0, 0), max(y1 - y0, 0)]


def reference_detections(output: np.ndarray, metadata: dict,
                         score_threshold: float, iou_threshold: float,
                         max_output: int) -> list[dict]:
    rows = output[0].T if output.shape[1] < output.shape[2] else output[0]
    boxes = rows[:, :4]
    class_scores = rows[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(class_scores.shape[0]), class_ids]
    candidates = np.flatnonzero(scores >= score_threshold)
    order = candidates[np.argsort(-scores[candidates], kind="stable")]
    selected: list[int] = []
    while order.size and len(selected) < max_output:
        current = int(order[0])
        selected.append(current)
        if order.size == 1:
            break
        remaining = order[1:]
        order = remaining[center_iou(boxes[current], boxes[remaining]) <= iou_threshold]
    result = []
    for index in selected:
        restored = restore_box(boxes[index], metadata)
        if restored[2] > 0 and restored[3] > 0:
            result.append({
                "class_id": int(class_ids[index]),
                "confidence": float(scores[index]),
                "box": restored,
            })
    return result


def xywh_iou(left: list[int], right: list[int]) -> float:
    lx1, ly1, lw, lh = left
    rx1, ry1, rw, rh = right
    lx2, ly2 = lx1 + lw, ly1 + lh
    rx2, ry2 = rx1 + rw, ry1 + rh
    intersection = max(min(lx2, rx2) - max(lx1, rx1), 0) * max(
        min(ly2, ry2) - max(ly1, ry1), 0)
    union = lw * lh + rw * rh - intersection
    return intersection / union if union > 0 else 0.0


def compare(reference: list[dict], application: list[dict], iou_gate: float,
            score_gate: float) -> dict:
    unmatched = set(range(len(reference)))
    matches = []
    for actual_index, actual in enumerate(application):
        candidates = [index for index in unmatched
                      if reference[index]["class_id"] == actual["class_id"]]
        if not candidates:
            matches.append({"application_index": actual_index, "reference_index": None,
                            "iou": 0.0, "score_abs": None})
            continue
        reference_index = max(candidates, key=lambda index: xywh_iou(
            actual["box"], reference[index]["box"]))
        unmatched.remove(reference_index)
        matches.append({
            "application_index": actual_index,
            "reference_index": reference_index,
            "iou": xywh_iou(actual["box"], reference[reference_index]["box"]),
            "score_abs": abs(actual["confidence"] -
                             reference[reference_index]["confidence"]),
        })
    matched = [item for item in matches if item["reference_index"] is not None]
    minimum_iou = min((item["iou"] for item in matched), default=0.0)
    maximum_score_abs = max((item["score_abs"] for item in matched), default=0.0)
    passed = (len(reference) == len(application) == len(matched) and not unmatched and
              minimum_iou >= iou_gate and maximum_score_abs <= score_gate)
    return {
        "status": "PASS" if passed else "FAIL",
        "reference_count": len(reference),
        "application_count": len(application),
        "matched_count": len(matched),
        "unmatched_reference": sorted(unmatched),
        "minimum_iou": minimum_iou,
        "mean_iou": (sum(item["iou"] for item in matched) / len(matched)
                     if matched else 0.0),
        "maximum_score_abs": maximum_score_abs,
        "iou_gate": iou_gate,
        "score_abs_gate": score_gate,
        "matches": matches,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--format", choices=("rgb", "i420"), required=True)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--application-json", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--score-threshold", type=float, default=0.25)
    parser.add_argument("--iou-threshold", type=float, default=0.45)
    parser.add_argument("--match-iou", type=float, default=0.99)
    parser.add_argument("--score-abs", type=float, default=0.03)
    args = parser.parse_args()

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    shape = session.get_inputs()[0].shape
    model_height, model_width = int(shape[-2]), int(shape[-1])
    rgb = (read_rgb(args.input) if args.format == "rgb" else
           read_i420(args.input, args.width, args.height))
    tensor, metadata = preprocess(rgb, model_width, model_height)
    output = session.run(None, {session.get_inputs()[0].name: tensor})[0]
    reference = reference_detections(
        output, metadata, args.score_threshold, args.iou_threshold, 200)
    # Apply the requested comparison threshold to both sides. The application
    # JSON may have been produced with a lower runtime threshold, which is
    # useful when qualifying BF16 behaviour around the decision boundary.
    application = [
        detection
        for detection in json.loads(
            args.application_json.read_text())["detections"]
        if float(detection["confidence"]) >= args.score_threshold
    ]
    result = compare(reference, application, args.match_iou, args.score_abs)
    report = {
        "model": str(args.model.resolve()),
        "input": str(args.input.resolve()),
        "format": args.format,
        "model_shape": [model_height, model_width],
        "reference": "ONNX Runtime FP32",
        "comparison": result,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "matches"},
                     indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
