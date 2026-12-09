#!/usr/bin/env python3
"""Reject incomplete/permuted/nonfinite frame evidence before reporting performance."""
import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("benchmark", Path(__file__).resolve().parents[3] / "scripts/nv12_benchmark_models.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class FrameEvidenceTest(unittest.TestCase):
    def test_stage_partition_and_hidden_time(self):
        """Verify stage partition and hidden time with controlled fixtures."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "frames.csv"
            def write(**changes):
                """Write a temporary CSV fixture used by the report parser tests."""
                with path.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=["frame", "full_pipeline_ms"] + benchmark.STAGE_COLUMNS)
                    writer.writeheader()
                    for i in range(100):
                        row = dict(frame=i, full_pipeline_ms=12, h2d_ms=1, fused_engine_ms=7,
                                   nms_ms=1, d2h_ms=1, device_span_ms=10, host_runtime_ms=2,
                                   boundary_hidden_ms=0)
                        row.update(changes)
                        writer.writerow(row)
            write()
            self.assertEqual(benchmark.read_stages(path)["fused_engine_ms"], [7] * 100)
            for changes in [dict(device_span_ms=11), dict(host_runtime_ms=3),
                            dict(boundary_hidden_ms=1), dict(d2h_ms="nan"), dict(h2d_ms=-1)]:
                write(**changes)
                with self.assertRaises(ValueError):
                    benchmark.read_stages(path)

    def test_complete_and_invalid_frames(self):
        """Verify complete and invalid frames with controlled fixtures."""
        valid = [[i, 10 + i / 10] for i in range(100)]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "frames.csv"
            for rows, accepted in [(valid, True), (valid[:-1], False), (list(reversed(valid)), False),
                                   (valid[:-1] + [[99, "nan"]], False), (valid[:-1] + [[99, 0]], False)]:
                with path.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["frame", "full_pipeline_ms"])
                    writer.writerows(rows)
                if accepted:
                    self.assertEqual(len(benchmark.read_frames(path)), 100)
                else:
                    with self.assertRaises(ValueError):
                        benchmark.read_frames(path)

    def test_report_does_not_show_failed_run_as_performance(self):
        """Verify report does not show failed run as performance with controlled fixtures."""
        case = {"model": "yolov8s_1920x1088.onnx", "width": 1920, "height": 1080,
                "model_width": 1920, "model_height": 1088, "sha256": "test"}
        run = {"case": case, "name": "model", "model_sha256": "test", "command": ["demo"],
               "status": "FAIL", "error": "incomplete CSV", "frames": [1]}
        metadata = {"date": "2026-12-08", "rgb_output": "on", "platform": "test", "binary": "demo",
                    "binary_sha256": "test", "commit": "test"}
        with tempfile.TemporaryDirectory() as temp:
            benchmark.write_report(Path(temp), [run], metadata)
            report = (Path(temp) / "report.md").read_text()
            self.assertIn("INCOMPLETE / FAIL", report)
            self.assertIn("1920×1080 → 1920×1088", report)
            self.assertIn("未确认 | — | — | — | — | FAIL", report)


if __name__ == "__main__":
    unittest.main()
