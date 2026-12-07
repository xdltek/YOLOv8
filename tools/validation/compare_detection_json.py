#!/usr/bin/env python3
"""Compare two machine-readable YOLO detection result files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from compare_onnx_detections import compare


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-json", type=Path, required=True)
    parser.add_argument("--candidate-json", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--match-iou", type=float, default=0.99)
    parser.add_argument("--score-abs", type=float, default=0.0)
    args = parser.parse_args()
    reference = json.loads(args.reference_json.read_text())["detections"]
    candidate = json.loads(args.candidate_json.read_text())["detections"]
    result = compare(reference, candidate, args.match_iou, args.score_abs)
    report = {
        "reference_json": str(args.reference_json.resolve()),
        "candidate_json": str(args.candidate_json.resolve()),
        "comparison": result,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "matches"},
                     indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
