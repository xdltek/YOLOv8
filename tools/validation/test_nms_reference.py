#!/usr/bin/env python3
"""Unit checks for the offline YOLOv8 NMS diagnostic references."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nms_reference import (  # noqa: E402
    NmsConfig,
    analyze_head,
    compare_tensors,
    fp32_to_bf16_fp32,
    load_split_dfl_manifest,
    make_fixture,
    make_letterbox,
    normalize_integrated_head,
    run_reference,
)


class NmsReferenceTest(unittest.TestCase):
    def rows(self, anchors, boxes, scores, classes=80):
        head = make_fixture(anchors, classes, boxes, scores)
        return normalize_integrated_head(head, classes, "cn")

    def test_suppression_chain_separates_greedy_and_all_higher(self):
        rows = self.rows(
            32,
            [(200, 200, 100, 100), (230, 200, 100, 100),
             (260, 200, 100, 100)],
            [{0: 0.9}, {0: 0.8}, {0: 0.7}],
        )
        config = NmsConfig()
        greedy = run_reference(rows, config, "fp32", "greedy")
        all_higher = run_reference(rows, config, "fp32", "all_higher")
        self.assertEqual(greedy["selected_source_indices"], [0, 2])
        self.assertEqual(all_higher["selected_source_indices"], [0])

    def test_threshold_is_inclusive_and_exposes_bf16_crossing(self):
        rows = self.rows(
            16,
            [(100, 100, 10, 10), (120, 100, 10, 10),
             (140, 100, 10, 10)],
            [{0: 0.2499}, {0: 0.25}, {0: 0.2501}],
        )
        config = NmsConfig()
        fp32 = run_reference(rows, config, "fp32", "greedy")
        bf16 = run_reference(rows, config, "bf16", "greedy")
        self.assertEqual(fp32["candidate_count"], 2)
        self.assertEqual(bf16["candidate_count"], 3)

    def test_class_policy(self):
        rows = self.rows(
            16,
            [(200, 200, 80, 80), (200, 200, 80, 80)],
            [{0: 0.9}, {1: 0.8}],
        )
        agnostic = run_reference(rows, NmsConfig(class_agnostic=True),
                                 "fp32", "greedy")
        aware = run_reference(rows, NmsConfig(class_agnostic=False),
                              "fp32", "greedy")
        self.assertEqual(agnostic["selected_count"], 1)
        self.assertEqual(aware["selected_count"], 2)

    def test_bf16_class_tie_is_visible(self):
        rows = self.rows(16, [(200, 200, 60, 60)],
                         [{0: 0.7001, 1: 0.7002}])
        fp32 = run_reference(rows, NmsConfig(), "fp32", "greedy")
        bf16 = run_reference(rows, NmsConfig(), "bf16", "greedy")
        self.assertEqual(fp32["detections"][0]["class_id"], 1)
        self.assertEqual(bf16["detections"][0]["class_id"], 0)

    def test_output_capacity_is_deterministic(self):
        rows = self.rows(
            512,
            [(20 + index * 10, 20, 4, 4) for index in range(205)],
            [{0: 0.99 - index * 0.001} for index in range(205)],
        )
        result = run_reference(rows, NmsConfig(max_output=200),
                               "fp32", "greedy")
        self.assertEqual(result["candidate_count"], 205)
        self.assertEqual(result["selected_count"], 200)
        self.assertEqual(result["selected_source_indices"], list(range(200)))

    def test_letterbox_restore_matches_demo_geometry(self):
        rows = self.rows(16, [(100, 190, 100, 50)], [{0: 0.9}])
        letterbox = make_letterbox(1280, 720, 640, 640)
        result = run_reference(rows, NmsConfig(), "fp32", "greedy", letterbox)
        self.assertEqual(result["detections"][0]["box"], [100, 50, 200, 100])

    def test_layouts_are_equivalent(self):
        head = make_fixture(64, 80, [(100, 100, 20, 20)], [{3: 0.8}])
        cn = normalize_integrated_head(head, 80, "cn")
        nc = normalize_integrated_head(head.T, 80, "nc")
        np.testing.assert_array_equal(cn, nc)

    def test_large_anchor_contracts(self):
        config = NmsConfig()
        for anchors in (26880, 33600, 42840):
            with self.subTest(anchors=anchors):
                rows = self.rows(
                    anchors,
                    [(40, 80, 20, 20), (100, 80, 20, 20),
                     (160, 80, 20, 20)],
                    [{0: 0.9}, {1: 0.8}, {2: 0.7}],
                )
                result = run_reference(rows, config, "bf16", "greedy")
                self.assertEqual(result["candidate_count"], 3)
                self.assertEqual(result["selected_count"], 3)

    def test_capacity_overflow_is_a_hard_failure_category(self):
        rows = self.rows(
            16,
            [(20 + index * 20, 20, 5, 5) for index in range(5)],
            [{0: 0.9 - index * 0.01} for index in range(5)],
        )
        report = analyze_head(rows, NmsConfig(candidate_capacity=4))
        self.assertTrue(report["capacity"]["overflow"])
        self.assertEqual(report["diagnosis"]["category"],
                         "candidate_capacity_overflow")

    def test_bf16_only_threshold_overflow_is_detected(self):
        rows = self.rows(
            16,
            [(100, 100, 10, 10), (120, 100, 10, 10),
             (140, 100, 10, 10)],
            [{0: 0.2499}, {0: 0.25}, {0: 0.2501}],
        )
        report = analyze_head(rows, NmsConfig(candidate_capacity=2))
        self.assertTrue(report["capacity"]["overflow"])
        self.assertEqual(report["capacity"]["overflow_references"], ["bf16"])
        self.assertEqual(report["diagnostic_status"], "FAIL")

    def test_diagnosis_identifies_all_higher_semantics(self):
        rows = self.rows(
            32,
            [(200, 200, 100, 100), (230, 200, 100, 100),
             (260, 200, 100, 100)],
            [{0: 0.9}, {0: 0.8}, {0: 0.7}],
        )
        config = NmsConfig()
        application = run_reference(
            rows, config, "bf16", "all_higher")["detections"]
        report = analyze_head(rows, config, application=application,
                              match_iou=0.99, score_abs=0.01)
        self.assertEqual(report["diagnosis"]["category"],
                         "all_higher_suppression_semantics")

    def test_diagnosis_identifies_combined_bf16_and_all_higher_difference(self):
        rows = self.rows(
            32,
            [(200, 200, 100, 100), (230, 200, 100, 100),
             (260, 200, 100, 100), (400, 400, 20, 20)],
            [{0: 0.9}, {0: 0.8}, {0: 0.7}, {0: 0.2499}],
        )
        config = NmsConfig()
        application = run_reference(
            rows, config, "bf16", "all_higher")["detections"]
        report = analyze_head(rows, config, application=application,
                              match_iou=0.99, score_abs=0.0)
        self.assertEqual(report["diagnosis"]["category"],
                         "bf16_and_all_higher_difference")

    def test_bf16_rounding_preserves_fp32_shape(self):
        values = np.asarray([0.2499, 0.25, 0.2501], dtype=np.float32)
        rounded = fp32_to_bf16_fp32(values)
        self.assertEqual(rounded.dtype, np.float32)
        self.assertEqual(rounded.shape, values.shape)

    def test_tensor_comparison_reports_numerical_error(self):
        reference = np.asarray([0.0, 1.0, 2.0], dtype=np.float32)
        candidate = np.asarray([0.0, 1.0, 2.1], dtype=np.float32)
        result = compare_tensors(reference, candidate, atol=0.001, rtol=0.01)
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["mismatched_elements"], 1)
        self.assertAlmostEqual(result["maximum_absolute_error"], 0.1, places=5)

    def test_split_dfl_manifest_reconstructs_expected_box(self):
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bindings = []
            for stride in (8, 16, 32):
                anchors = (32 // stride) * (32 // stride)
                regression = np.full((64, anchors), -8.0, dtype=np.float32)
                for direction in range(4):
                    regression[direction * 16 + 1, :] = 8.0
                classes = np.full((80, anchors), -8.0, dtype=np.float32)
                classes[3, 0] = 8.0
                for kind, array in (("reg", regression), ("cls", classes)):
                    name = f"yolov8_dfl_{kind}_stride_{stride}_bf16"
                    file_name = f"{name}.bf16.bin"
                    bits = fp32_to_bf16_fp32(array).view(np.uint32)
                    (bits >> 16).astype(np.uint16).tofile(root / file_name)
                    bindings.append({
                        "name": name,
                        "dtype": "kBF",
                        "shape": list(array.shape),
                        "file": file_name,
                    })
            manifest = root / "dump.manifest.json"
            manifest.write_text(json.dumps({"bindings": bindings}),
                                encoding="utf-8")
            rows = load_split_dfl_manifest(manifest, 32, 32, 80)
            self.assertEqual(rows.shape, (21, 84))
            np.testing.assert_allclose(rows[0, :4], [4, 4, 16, 16], atol=0.1)
            self.assertGreater(rows[0, 4 + 3], 0.99)


if __name__ == "__main__":
    unittest.main()
