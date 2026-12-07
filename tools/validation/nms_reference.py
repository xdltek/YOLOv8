#!/usr/bin/env python3
"""Offline YOLOv8 NMS references and root-cause diagnostics.

This module is deliberately independent of the product runtime.  It provides
four diagnostic references over the same integrated YOLOv8 detect head:

* FP32 greedy NMS
* BF16 greedy NMS
* FP32 all-higher (Fast-NMS-style) suppression
* BF16 all-higher (Fast-NMS-style) suppression

The output is validation evidence, not a dataset accuracy or mAP result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


REFERENCE_SPECS = (
    ("fp32_greedy", "fp32", "greedy"),
    ("bf16_greedy", "bf16", "greedy"),
    ("fp32_all_higher", "fp32", "all_higher"),
    ("bf16_all_higher", "bf16", "all_higher"),
)


@dataclass(frozen=True)
class Letterbox:
    source_width: int
    source_height: int
    model_width: int
    model_height: int
    scale: float
    pad_x: int
    pad_y: int


@dataclass(frozen=True)
class NmsConfig:
    class_count: int = 80
    score_threshold: float = 0.25
    iou_threshold: float = 0.45
    max_output: int = 200
    class_agnostic: bool = True
    candidate_capacity: int = 2816


def round_positive(value: float) -> int:
    return int(math.floor(value + 0.5))


def make_letterbox(source_width: int, source_height: int,
                   model_width: int, model_height: int) -> Letterbox:
    if min(source_width, source_height, model_width, model_height) <= 0:
        raise ValueError("letterbox dimensions must be positive")
    scale = min(model_width / source_width, model_height / source_height)
    resized_width = max(1, round_positive(source_width * scale))
    resized_height = max(1, round_positive(source_height * scale))
    pad_x = round_positive((model_width - resized_width) * 0.5 - 0.1)
    pad_y = round_positive((model_height - resized_height) * 0.5 - 0.1)
    return Letterbox(source_width, source_height, model_width, model_height,
                     scale, pad_x, pad_y)


def fp32_to_bf16_fp32(values: np.ndarray) -> np.ndarray:
    """Round FP32 to BF16 with round-to-nearest-even and return FP32 values."""
    fp32 = np.ascontiguousarray(values, dtype=np.float32)
    bits = fp32.view(np.uint32).copy()
    rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))
    rounded &= np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def bf16_bits_to_fp32(values: np.ndarray) -> np.ndarray:
    bits = np.ascontiguousarray(values, dtype=np.uint16).astype(np.uint32)
    return (bits << np.uint32(16)).view(np.float32)


def normalize_integrated_head(head: np.ndarray, class_count: int,
                              layout: str = "auto") -> np.ndarray:
    """Return a contiguous [N, 4 + classes] FP32 integrated detect head."""
    array = np.asarray(head)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2:
        raise ValueError(f"expected [C,N], [N,C], [1,C,N], or [1,N,C], got {array.shape}")
    dimensions = class_count + 4
    if layout == "auto":
        if array.shape[0] == dimensions and array.shape[1] != dimensions:
            layout = "cn"
        elif array.shape[1] == dimensions and array.shape[0] != dimensions:
            layout = "nc"
        else:
            raise ValueError(
                f"cannot infer layout for shape {array.shape} and {class_count} classes")
    if layout == "cn":
        if array.shape[0] != dimensions:
            raise ValueError(f"C,N head must have C={dimensions}, got {array.shape}")
        array = array.T
    elif layout == "nc":
        if array.shape[1] != dimensions:
            raise ValueError(f"N,C head must have C={dimensions}, got {array.shape}")
    else:
        raise ValueError(f"unsupported layout: {layout}")
    return np.ascontiguousarray(array, dtype=np.float32)


def center_to_corners(boxes: np.ndarray) -> np.ndarray:
    corners = np.empty_like(boxes, dtype=np.float32)
    corners[:, 0] = boxes[:, 0] - boxes[:, 2] * 0.5
    corners[:, 1] = boxes[:, 1] - boxes[:, 3] * 0.5
    corners[:, 2] = boxes[:, 0] + boxes[:, 2] * 0.5
    corners[:, 3] = boxes[:, 1] + boxes[:, 3] * 0.5
    return corners


def corner_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    left = np.maximum(box[0], boxes[:, 0])
    top = np.maximum(box[1], boxes[:, 1])
    right = np.minimum(box[2], boxes[:, 2])
    bottom = np.minimum(box[3], boxes[:, 3])
    intersection = np.maximum(right - left, 0.0) * np.maximum(bottom - top, 0.0)
    area_a = max(float((box[2] - box[0]) * (box[3] - box[1])), 0.0)
    area_b = np.maximum(boxes[:, 2] - boxes[:, 0], 0.0) * np.maximum(
        boxes[:, 3] - boxes[:, 1], 0.0)
    return intersection / np.maximum(area_a + area_b - intersection, 1.0e-12)


def restore_box(box: np.ndarray, letterbox: Letterbox | None) -> list[float] | list[int]:
    left = float(box[0] - box[2] * 0.5)
    top = float(box[1] - box[3] * 0.5)
    right = float(box[0] + box[2] * 0.5)
    bottom = float(box[1] + box[3] * 0.5)
    if letterbox is None:
        return [left, top, max(right - left, 0.0), max(bottom - top, 0.0)]
    left = (left - letterbox.pad_x) / letterbox.scale
    top = (top - letterbox.pad_y) / letterbox.scale
    right = (right - letterbox.pad_x) / letterbox.scale
    bottom = (bottom - letterbox.pad_y) / letterbox.scale
    left = min(max(left, 0.0), letterbox.source_width - 1.0)
    top = min(max(top, 0.0), letterbox.source_height - 1.0)
    right = min(max(right, 0.0), letterbox.source_width - 1.0)
    bottom = min(max(bottom, 0.0), letterbox.source_height - 1.0)
    x0, y0, x1, y1 = int(left + 1.0e-4), int(top + 1.0e-4), \
        int(right + 1.0e-4), int(bottom + 1.0e-4)
    return [x0, y0, max(x1 - x0, 0), max(y1 - y0, 0)]


def run_reference(rows: np.ndarray, config: NmsConfig, precision: str,
                  suppression: str,
                  letterbox: Letterbox | None = None) -> dict[str, Any]:
    """Run one deterministic NMS reference and retain source-row identities."""
    if rows.ndim != 2 or rows.shape[1] != config.class_count + 4:
        raise ValueError("rows do not match the configured integrated head contract")
    if precision == "fp32":
        working = np.ascontiguousarray(rows, dtype=np.float32)
    elif precision == "bf16":
        working = fp32_to_bf16_fp32(rows)
    else:
        raise ValueError(f"unsupported precision: {precision}")
    if suppression not in ("greedy", "all_higher"):
        raise ValueError(f"unsupported suppression policy: {suppression}")

    class_scores = working[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(rows.shape[0]), class_ids]
    candidates = np.flatnonzero(np.isfinite(scores) &
                                (scores >= config.score_threshold))
    order = candidates[np.argsort(-scores[candidates], kind="stable")]
    corners = center_to_corners(working[:, :4])
    selected: list[int] = []
    higher: list[int] = []
    for candidate in order.tolist():
        comparison = higher if suppression == "all_higher" else selected
        suppress = False
        if comparison:
            comparison_array = np.asarray(comparison, dtype=np.int64)
            if config.class_agnostic:
                eligible = comparison_array
            else:
                eligible = comparison_array[
                    class_ids[comparison_array] == class_ids[candidate]]
            if eligible.size:
                suppress = bool(np.any(
                    corner_iou(corners[candidate], corners[eligible]) >
                    config.iou_threshold))
        if not suppress:
            selected.append(candidate)
            if len(selected) >= config.max_output:
                break
        higher.append(candidate)

    detections = []
    for index in selected:
        box = restore_box(working[index, :4], letterbox)
        if box[2] <= 0 or box[3] <= 0:
            continue
        detections.append({
            "source_index": int(index),
            "class_id": int(class_ids[index]),
            "confidence": float(scores[index]),
            "box": box,
        })
    return {
        "precision": precision,
        "suppression": suppression,
        "candidate_count": int(candidates.size),
        "selected_count": len(detections),
        "selected_source_indices": [item["source_index"] for item in detections],
        "detections": detections,
    }


def xywh_iou(left: list[float], right: list[float]) -> float:
    lx1, ly1, lw, lh = left
    rx1, ry1, rw, rh = right
    lx2, ly2 = lx1 + lw, ly1 + lh
    rx2, ry2 = rx1 + rw, ry1 + rh
    intersection = max(min(lx2, rx2) - max(lx1, rx1), 0.0) * max(
        min(ly2, ry2) - max(ly1, ry1), 0.0)
    union = lw * lh + rw * rh - intersection
    return intersection / union if union > 0 else 0.0


def compare_detections(reference: list[dict], application: list[dict],
                       iou_gate: float, score_gate: float) -> dict[str, Any]:
    unmatched = set(range(len(reference)))
    matches = []
    for actual_index, actual in enumerate(application):
        compatible = [index for index in unmatched
                      if reference[index]["class_id"] == actual["class_id"]]
        if not compatible:
            matches.append({"application_index": actual_index,
                            "reference_index": None, "iou": 0.0,
                            "score_abs": None})
            continue
        reference_index = max(
            compatible,
            key=lambda index: xywh_iou(actual["box"], reference[index]["box"]))
        unmatched.remove(reference_index)
        score_abs = abs(float(actual["confidence"]) -
                        float(reference[reference_index]["confidence"]))
        matches.append({
            "application_index": actual_index,
            "reference_index": reference_index,
            "iou": xywh_iou(actual["box"], reference[reference_index]["box"]),
            "score_abs": score_abs,
        })
    matched = [item for item in matches if item["reference_index"] is not None]
    minimum_iou = min((item["iou"] for item in matched), default=0.0)
    maximum_score_abs = max((item["score_abs"] for item in matched), default=0.0)
    passed = (len(reference) == len(application) == len(matched) and
              not unmatched and minimum_iou >= iou_gate and
              maximum_score_abs <= score_gate)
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


def compare_tensors(reference: np.ndarray, candidate: np.ndarray,
                    atol: float = 0.001, rtol: float = 0.01) -> dict[str, Any]:
    reference = np.asarray(reference, dtype=np.float32)
    candidate = np.asarray(candidate, dtype=np.float32)
    if reference.shape != candidate.shape:
        return {
            "status": "FAIL",
            "reference_shape": list(reference.shape),
            "candidate_shape": list(candidate.shape),
            "reason": "shape_mismatch",
        }
    finite = np.isfinite(reference) & np.isfinite(candidate)
    difference = np.abs(reference - candidate)
    finite_difference = difference[finite]
    squared = np.square(finite_difference, dtype=np.float64)
    denominator = np.maximum(np.abs(reference[finite]), 1.0e-12)
    relative = finite_difference / denominator
    close = np.isclose(reference, candidate, atol=atol, rtol=rtol,
                       equal_nan=False)
    reference_flat = reference[finite].astype(np.float64, copy=False)
    candidate_flat = candidate[finite].astype(np.float64, copy=False)
    norm_product = float(np.linalg.norm(reference_flat) *
                         np.linalg.norm(candidate_flat))
    cosine = (float(np.dot(reference_flat, candidate_flat)) / norm_product
              if norm_product > 0.0 else 1.0)
    return {
        "status": "PASS" if bool(np.all(close)) else "FAIL",
        "shape": list(reference.shape),
        "elements": int(reference.size),
        "reference_nonfinite": int((~np.isfinite(reference)).sum()),
        "candidate_nonfinite": int((~np.isfinite(candidate)).sum()),
        "mismatched_elements": int((~close).sum()),
        "mismatch_fraction": float((~close).sum() / max(reference.size, 1)),
        "mean_absolute_error": (float(finite_difference.mean())
                                if finite_difference.size else 0.0),
        "rmse": (float(np.sqrt(squared.mean())) if squared.size else 0.0),
        "maximum_absolute_error": (float(finite_difference.max())
                                   if finite_difference.size else 0.0),
        "maximum_relative_error": (float(relative.max())
                                   if relative.size else 0.0),
        "cosine_similarity": cosine,
        "atol": atol,
        "rtol": rtol,
    }


def diagnose_matches(comparisons: dict[str, dict[str, Any]],
                     candidate_overflow: bool) -> dict[str, Any]:
    passing = sorted(name for name, result in comparisons.items()
                     if result["status"] == "PASS")
    if candidate_overflow:
        category = "candidate_capacity_overflow"
    elif not comparisons:
        category = "no_application_result"
    elif not passing:
        category = "upstream_inference_or_contract_difference"
    elif len(passing) == len(REFERENCE_SPECS):
        category = "no_observable_nms_difference"
    elif ("bf16_all_higher" in passing and
          "fp32_all_higher" not in passing and
          not any(name.endswith("greedy") for name in passing)):
        category = "bf16_and_all_higher_difference"
    elif any(name.endswith("all_higher") for name in passing) and not any(
            name.endswith("greedy") for name in passing):
        category = "all_higher_suppression_semantics"
    elif "bf16_greedy" in passing and "fp32_greedy" not in passing:
        category = "bf16_boundary_difference"
    else:
        category = "ambiguous_multiple_reference_match"
    return {
        "category": category,
        "matching_references": passing,
        "interpretation": (
            "Diagnostic classification only; confirm with retained raw engine "
            "outputs and dataset-level detection metrics before release."),
    }


def analyze_head(rows: np.ndarray, config: NmsConfig,
                 letterbox: Letterbox | None = None,
                 application: list[dict] | None = None,
                 match_iou: float = 0.90,
                 score_abs: float = 0.04) -> dict[str, Any]:
    references = {
        name: run_reference(rows, config, precision, suppression, letterbox)
        for name, precision, suppression in REFERENCE_SPECS
    }
    comparisons: dict[str, dict[str, Any]] = {}
    if application is not None:
        comparisons = {
            name: compare_detections(result["detections"], application,
                                     match_iou, score_abs)
            for name, result in references.items()
        }
    fp32_candidate_count = references["fp32_greedy"]["candidate_count"]
    bf16_candidate_count = references["bf16_greedy"]["candidate_count"]
    overflow_references = []
    if fp32_candidate_count > config.candidate_capacity:
        overflow_references.append("fp32")
    if bf16_candidate_count > config.candidate_capacity:
        overflow_references.append("bf16")
    overflow = bool(overflow_references)
    diagnostic_passed = not overflow and (
        application is None or any(result["status"] == "PASS"
                                   for result in comparisons.values()))
    return {
        "diagnostic_status": "PASS" if diagnostic_passed else "FAIL",
        "contract": {
            "rows": int(rows.shape[0]),
            "dimensions": int(rows.shape[1]),
            "class_count": config.class_count,
            "score_threshold": config.score_threshold,
            "iou_threshold": config.iou_threshold,
            "max_output": config.max_output,
            "class_agnostic": config.class_agnostic,
            "candidate_capacity": config.candidate_capacity,
        },
        "capacity": {
            "candidate_count_fp32": fp32_candidate_count,
            "candidate_count_bf16": bf16_candidate_count,
            "overflow": overflow,
            "overflow_references": overflow_references,
            "status": "FAIL" if overflow else "PASS",
        },
        "references": references,
        "application_comparisons": comparisons,
        "diagnosis": diagnose_matches(comparisons, overflow),
        "validation_scope": (
            "single-head implementation consistency; not dataset mAP or an "
            "accuracy-unchanged release claim"),
    }


def load_head(path: Path, layout: str, head_dtype: str,
              rows: int | None, dimensions: int | None,
              class_count: int) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        array = np.load(path, allow_pickle=False)
    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if len(archive.files) != 1:
                raise ValueError("NPZ head must contain exactly one array")
            array = archive[archive.files[0]]
    else:
        if rows is None or dimensions is None:
            raise ValueError("raw BIN input requires --rows and --dimensions")
        dtype = np.float32 if head_dtype == "fp32" else np.uint16
        flat = np.fromfile(path, dtype=dtype)
        expected = rows * dimensions
        if flat.size != expected:
            raise ValueError(f"raw head has {flat.size} elements; expected {expected}")
        array = flat.reshape((dimensions, rows) if layout == "cn" else
                             (rows, dimensions))
    if head_dtype == "bf16":
        if array.dtype != np.uint16:
            raise ValueError("BF16 head files must store raw uint16 BF16 bits")
        array = bf16_bits_to_fp32(array)
    return normalize_integrated_head(array, class_count, layout)


def load_split_dfl_manifest(manifest_path: Path, model_width: int,
                            model_height: int, class_count: int) -> np.ndarray:
    """Reconstruct a packed BF16 YOLOv8 head from six split DFL bindings."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bindings = {item["name"]: item for item in manifest.get("bindings", [])}
    scales = []
    for stride in (8, 16, 32):
        anchors = (model_width // stride) * (model_height // stride)
        expected = (
            (f"yolov8_dfl_reg_stride_{stride}_bf16", 64),
            (f"yolov8_dfl_cls_stride_{stride}_bf16", class_count),
        )
        arrays = []
        for name, channels in expected:
            if name not in bindings:
                raise ValueError(f"split DFL manifest is missing binding {name}")
            binding = bindings[name]
            if binding.get("dtype") != "kBF":
                raise ValueError(f"binding {name} is not BF16")
            if binding.get("shape") != [channels, anchors]:
                raise ValueError(
                    f"binding {name} has shape {binding.get('shape')}; "
                    f"expected {[channels, anchors]}")
            path = manifest_path.parent / binding["file"]
            bits = np.fromfile(path, dtype=np.uint16)
            if bits.size != channels * anchors:
                raise ValueError(
                    f"binding {name} has {bits.size} elements; "
                    f"expected {channels * anchors}")
            arrays.append(bf16_bits_to_fp32(bits).reshape(channels, anchors))

        regression, classes = arrays
        logits = regression.reshape(4, 16, anchors)
        shifted = np.maximum(
            logits - np.max(logits, axis=1, keepdims=True), -80.0)
        probabilities = np.exp(shifted, dtype=np.float32)
        bins = np.arange(16, dtype=np.float32).reshape(1, 16, 1)
        distances = np.sum(probabilities * bins, axis=1) / np.sum(
            probabilities, axis=1)
        columns = model_width // stride
        grid_y, grid_x = np.divmod(np.arange(anchors), columns)
        left, top, right, bottom = distances
        boxes = np.empty((anchors, 4), dtype=np.float32)
        boxes[:, 0] = (grid_x + 0.5 + (right - left) * 0.5) * stride
        boxes[:, 1] = (grid_y + 0.5 + (bottom - top) * 0.5) * stride
        boxes[:, 2] = (left + right) * stride
        boxes[:, 3] = (top + bottom) * stride
        class_probabilities = 1.0 / (1.0 + np.exp(-classes, dtype=np.float32))
        scale_rows = np.concatenate((boxes, class_probabilities.T), axis=1)
        # The device pack kernel stores both decoded boxes and probabilities as
        # BF16 before candidate compaction and opt_nms.
        scales.append(fp32_to_bf16_fp32(scale_rows))
    return np.ascontiguousarray(np.concatenate(scales, axis=0), dtype=np.float32)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_fixture(rows: int, class_count: int,
                 boxes: list[tuple[float, float, float, float]],
                 scores: list[dict[int, float]]) -> np.ndarray:
    head = np.zeros((class_count + 4, rows), dtype=np.float32)
    for index, (box, probabilities) in enumerate(zip(boxes, scores)):
        head[:4, index] = box
        for class_id, score in probabilities.items():
            head[4 + class_id, index] = score
    return head


def generate_fixtures(output_dir: Path, class_count: int) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    definitions = [
        ("iou_vs_distance_iou", 8400,
         [(200, 200, 100, 100), (236, 200, 100, 100)],
         [{0: 0.9}, {0: 0.8}],
         "Confirms that suppression uses IoU rather than a distance-IoU metric."),
        ("suppression_chain", 8400,
         [(200, 200, 100, 100), (230, 200, 100, 100), (260, 200, 100, 100)],
         [{0: 0.9}, {0: 0.8}, {0: 0.7}],
         "Greedy keeps the first and third boxes; all-higher suppression keeps one."),
        ("threshold", 8400,
         [(100, 100, 20, 20), (140, 100, 20, 20), (180, 100, 20, 20)],
         [{0: 0.2499}, {0: 0.25}, {0: 0.2501}],
         "Exercises FP32/BF16 threshold crossings and the inclusive >= policy."),
        ("class_tie", 8400, [(200, 200, 60, 60)],
         [{0: 0.7001, 1: 0.7002}], "Exercises best-class selection after BF16 rounding."),
        ("class_policy", 8400,
         [(200, 200, 80, 80), (200, 200, 80, 80)],
         [{0: 0.9}, {1: 0.8}], "Separates agnostic and class-aware suppression."),
        ("over_output_capacity", 8400,
         [(20 + 10 * index, 20, 4, 4) for index in range(205)],
         [{0: 0.99 - index * 0.001} for index in range(205)],
         "Confirms that output is deterministically limited to max_output=200."),
        ("border", 8400,
         [(-5, 100, 30, 30), (630, 630, 40, 40)],
         [{0: 0.9}, {0: 0.8}], "Exercises clipping and invalid restored boxes at image borders."),
        ("letterbox", 8400,
         [(100, 190, 100, 50)], [{0: 0.9}],
         "For model 640x640 and source 1280x720, restores to [100,50,200,100]."),
        ("empty", 8400, [], [], "Exercises the zero-candidate and zero-output contract."),
    ]
    for anchors in (26880, 33600, 42840):
        definitions.append((
            f"large_{anchors}", anchors,
            [(40 + 80 * index, 80, 24, 24) for index in range(8)],
            [{index % min(class_count, 4): 0.95 - index * 0.02}
             for index in range(8)],
            f"Sparse large-anchor contract fixture for N={anchors}."))

    manifest = {"format": "compressed NPZ containing one FP32 [C,N] array",
                "class_count": class_count, "cases": []}
    config = NmsConfig(class_count=class_count)
    for name, anchors, boxes, scores, description in definitions:
        head = make_fixture(anchors, class_count, boxes, scores)
        path = output_dir / f"{name}.npz"
        np.savez_compressed(path, head=head)
        normalized = normalize_integrated_head(head, class_count, "cn")
        counts = {
            reference_name: run_reference(normalized, config, precision,
                                          suppression)["selected_count"]
            for reference_name, precision, suppression in REFERENCE_SPECS
        }
        manifest["cases"].append({
            "name": name,
            "path": path.name,
            "anchors": anchors,
            "description": description,
            "sha256": sha256(path),
            "reference_counts": counts,
        })
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def command_generate_fixtures(args: argparse.Namespace) -> int:
    manifest = generate_fixtures(args.output_dir, args.classes)
    print(json.dumps(manifest, indent=2))
    return 0


def command_analyze(args: argparse.Namespace) -> int:
    rows = load_head(args.head, args.layout, args.head_dtype,
                     args.rows, args.dimensions, args.classes)
    config = NmsConfig(
        class_count=args.classes,
        score_threshold=args.score_threshold,
        iou_threshold=args.iou_threshold,
        max_output=args.max_output,
        class_agnostic=not args.class_aware,
        candidate_capacity=args.candidate_capacity,
    )
    letterbox = None
    geometry_values = (args.source_width, args.source_height,
                       args.model_width, args.model_height)
    if any(value is not None for value in geometry_values):
        if not all(value is not None for value in geometry_values):
            raise ValueError("source/model width and height must be provided together")
        letterbox = make_letterbox(*geometry_values)
    application = None
    if args.application_json:
        application = json.loads(args.application_json.read_text(
            encoding="utf-8"))["detections"]
    report = analyze_head(rows, config, letterbox, application,
                          args.match_iou, args.score_abs)
    report["inputs"] = {
        "head": str(args.head.resolve()),
        "head_sha256": sha256(args.head),
        "head_dtype": args.head_dtype,
        "layout": args.layout,
        "application_json": (str(args.application_json.resolve())
                             if args.application_json else None),
    }
    write_json(args.report, report)
    print(json.dumps({
        "diagnostic_status": report["diagnostic_status"],
        "capacity": report["capacity"],
        "reference_counts": {
            name: value["selected_count"]
            for name, value in report["references"].items()
        },
        "diagnosis": report["diagnosis"],
        "report": str(args.report.resolve()),
    }, indent=2))
    return 0 if report["diagnostic_status"] == "PASS" else 1


def command_analyze_onnx(args: argparse.Namespace) -> int:
    try:
        import onnxruntime as ort
        from compare_onnx_detections import preprocess, read_i420, read_rgb
    except ImportError as error:
        raise ValueError(f"ONNX analysis dependency is unavailable: {error}") from error

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.ort_threads
    session = ort.InferenceSession(
        str(args.model), options, providers=["CPUExecutionProvider"])
    model_input = session.get_inputs()[0]
    model_height, model_width = int(model_input.shape[-2]), int(model_input.shape[-1])
    rgb = (read_rgb(args.input) if args.format == "rgb" else
           read_i420(args.input, args.input_width, args.input_height))
    tensor, _ = preprocess(rgb, model_width, model_height)
    outputs = session.run(None, {model_input.name: tensor})
    if len(outputs) != 1:
        raise ValueError(f"expected one integrated detect output, found {len(outputs)}")
    rows = normalize_integrated_head(outputs[0], args.classes, "auto")
    config = NmsConfig(
        class_count=args.classes,
        score_threshold=args.score_threshold,
        iou_threshold=args.iou_threshold,
        max_output=args.max_output,
        class_agnostic=not args.class_aware,
        candidate_capacity=args.candidate_capacity,
    )
    application = None
    if args.application_json:
        application = json.loads(args.application_json.read_text(
            encoding="utf-8"))["detections"]
    letterbox = make_letterbox(
        int(rgb.shape[1]), int(rgb.shape[0]), model_width, model_height)
    report = analyze_head(rows, config, letterbox, application,
                          args.match_iou, args.score_abs)
    if args.engine_input:
        engine_input = np.fromfile(args.engine_input, dtype=np.float32)
        if engine_input.size != tensor.size:
            raise ValueError(
                f"engine input has {engine_input.size} elements; expected {tensor.size}")
        report["engine_input_comparison"] = compare_tensors(
            tensor, engine_input.reshape(tensor.shape), args.tensor_atol,
            args.tensor_rtol)
    if args.engine_head and args.engine_split_manifest:
        raise ValueError("provide either --engine-head or --engine-split-manifest")
    if args.engine_head:
        engine_rows = load_head(
            args.engine_head, args.engine_head_layout, args.engine_head_dtype,
            int(rows.shape[0]), int(rows.shape[1]), args.classes)
        report["engine_head_comparison"] = compare_tensors(
            rows, engine_rows, args.tensor_atol, args.tensor_rtol)
        report["engine_head_analysis"] = analyze_head(
            engine_rows, config, letterbox, application,
            args.match_iou, args.score_abs)
    elif args.engine_split_manifest:
        engine_rows = load_split_dfl_manifest(
            args.engine_split_manifest, model_width, model_height, args.classes)
        if engine_rows.shape != rows.shape:
            raise ValueError(
                f"reconstructed split head has shape {engine_rows.shape}; "
                f"expected {rows.shape}")
        report["engine_head_comparison"] = compare_tensors(
            rows, engine_rows, args.tensor_atol, args.tensor_rtol)
        report["engine_head_analysis"] = analyze_head(
            engine_rows, config, letterbox, application,
            args.match_iou, args.score_abs)
    report["inputs"] = {
        "model": str(args.model.resolve()),
        "model_sha256": sha256(args.model),
        "input": str(args.input.resolve()),
        "input_sha256": sha256(args.input),
        "format": args.format,
        "source_shape": [int(rgb.shape[0]), int(rgb.shape[1])],
        "model_shape": [model_height, model_width],
        "onnx_output_shape": [int(value) for value in outputs[0].shape],
        "application_json": (str(args.application_json.resolve())
                             if args.application_json else None),
        "engine_input": (str(args.engine_input.resolve())
                         if args.engine_input else None),
        "engine_head": (str(args.engine_head.resolve())
                        if args.engine_head else None),
        "engine_split_manifest": (str(args.engine_split_manifest.resolve())
                                  if args.engine_split_manifest else None),
        "reference_runtime": "ONNX Runtime CPU FP32",
    }
    write_json(args.report, report)
    print(json.dumps({
        "diagnostic_status": report["diagnostic_status"],
        "capacity": report["capacity"],
        "reference_counts": {
            name: value["selected_count"]
            for name, value in report["references"].items()
        },
        "diagnosis": report["diagnosis"],
        "engine_head_diagnosis": (
            report["engine_head_analysis"]["diagnosis"]
            if "engine_head_analysis" in report else None),
        "report": str(args.report.resolve()),
    }, indent=2))
    return 0 if report["diagnostic_status"] == "PASS" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    analyze = commands.add_parser("analyze-head", help="analyze one integrated detect head")
    analyze.add_argument("--head", type=Path, required=True)
    analyze.add_argument("--head-dtype", choices=("fp32", "bf16"), default="fp32")
    analyze.add_argument("--layout", choices=("auto", "cn", "nc"), default="auto")
    analyze.add_argument("--rows", type=int)
    analyze.add_argument("--dimensions", type=int)
    analyze.add_argument("--classes", type=int, default=80)
    analyze.add_argument("--score-threshold", type=float, default=0.25)
    analyze.add_argument("--iou-threshold", type=float, default=0.45)
    analyze.add_argument("--max-output", type=int, default=200)
    analyze.add_argument("--candidate-capacity", type=int, default=2816)
    analyze.add_argument("--class-aware", action="store_true")
    analyze.add_argument("--source-width", type=int)
    analyze.add_argument("--source-height", type=int)
    analyze.add_argument("--model-width", type=int)
    analyze.add_argument("--model-height", type=int)
    analyze.add_argument("--application-json", type=Path)
    analyze.add_argument("--match-iou", type=float, default=0.90)
    analyze.add_argument("--score-abs", type=float, default=0.04)
    analyze.add_argument("--report", type=Path, required=True)
    analyze.set_defaults(function=command_analyze)

    analyze_onnx = commands.add_parser(
        "analyze-onnx", help="run an FP32 ONNX reference and analyze application JSON")
    analyze_onnx.add_argument("--model", type=Path, required=True)
    analyze_onnx.add_argument("--input", type=Path, required=True)
    analyze_onnx.add_argument("--format", choices=("rgb", "i420"), required=True)
    analyze_onnx.add_argument("--input-width", type=int, default=1280)
    analyze_onnx.add_argument("--input-height", type=int, default=720)
    analyze_onnx.add_argument("--application-json", type=Path)
    analyze_onnx.add_argument("--engine-input", type=Path)
    analyze_onnx.add_argument("--engine-head", type=Path)
    analyze_onnx.add_argument("--engine-split-manifest", type=Path)
    analyze_onnx.add_argument("--engine-head-layout", choices=("auto", "cn", "nc"),
                              default="nc")
    analyze_onnx.add_argument("--engine-head-dtype", choices=("fp32", "bf16"),
                              default="fp32")
    analyze_onnx.add_argument("--classes", type=int, default=80)
    analyze_onnx.add_argument("--score-threshold", type=float, default=0.25)
    analyze_onnx.add_argument("--iou-threshold", type=float, default=0.45)
    analyze_onnx.add_argument("--max-output", type=int, default=200)
    analyze_onnx.add_argument("--candidate-capacity", type=int, default=2816)
    analyze_onnx.add_argument("--class-aware", action="store_true")
    analyze_onnx.add_argument("--match-iou", type=float, default=0.90)
    analyze_onnx.add_argument("--score-abs", type=float, default=0.04)
    analyze_onnx.add_argument("--tensor-atol", type=float, default=0.001)
    analyze_onnx.add_argument("--tensor-rtol", type=float, default=0.01)
    analyze_onnx.add_argument("--ort-threads", type=int, default=2)
    analyze_onnx.add_argument("--report", type=Path, required=True)
    analyze_onnx.set_defaults(function=command_analyze_onnx)

    fixtures = commands.add_parser("generate-fixtures",
                                   help="write deterministic synthetic NMS fixtures")
    fixtures.add_argument("--output-dir", type=Path, required=True)
    fixtures.add_argument("--classes", type=int, default=80)
    fixtures.set_defaults(function=command_generate_fixtures)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return int(args.function(args))
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
