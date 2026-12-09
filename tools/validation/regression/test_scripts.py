"""Exercise script arguments without requiring the SDK or a device."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]


class ScriptArguments(unittest.TestCase):
    def setUp(self):
        """Create isolated command stubs and temporary paths for script contract tests."""
        self.temp = tempfile.TemporaryDirectory(prefix="yolo-scripts-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        shutil.copytree(ROOT / "scripts", self.root / "scripts")
        self.capture = self.root / "calls.jsonl"
        stub = '#!/usr/bin/env python3\nimport json,os,sys\nwith open(os.environ["SCRIPT_CAPTURE"],"a") as f: f.write(json.dumps(sys.argv[1:])+"\\n")\n'
        for name in ("cmake", "custom build/bin/yolov8_demo", "custom build/bin/yolov8_nv12_demo",
                     "custom build/bin/yolov8_rgb_image_demo", "custom build/bin/yolov8_yuv_frame_demo"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(stub)
            path.chmod(0o755)
        self.env = dict(os.environ, SCRIPT_CAPTURE=str(self.capture),
                        PATH=str(self.root) + os.pathsep + os.environ["PATH"])

    def run_script(self, script, *args, expected=0):
        """Execute a script with controlled dependencies and check its exit status."""
        result = subprocess.run(["bash", str(self.root / "scripts" / script), *args],
                                env=self.env, cwd=self.root.parent, capture_output=True, text=True)
        self.assertEqual(result.returncode, expected, result.stderr)
        return [json.loads(line) for line in self.capture.read_text().splitlines()] if self.capture.exists() else []

    def test_benchmark_trace_default_and_overrides(self):
        """Verify benchmark trace default and overrides with controlled fixtures."""
        for flags, expected in (([], ["--trace", "off"]), (["--trace", "on"], ["--trace", "on"]),
                                (["--trace", "off"], ["--trace", "off"]), (["--trace=on"], ["--trace=on"])):
            with self.subTest(flags=flags):
                args = self.run_script("benchmark.sh", "--build-dir", "custom build", "-m", "model with spaces.onnx", *flags)[-1]
                self.assertEqual(args, [*expected, "-m", "model with spaces.onnx"] if not flags else ["-m", "model with spaces.onnx", *expected])

    def test_build_config_and_incremental_output(self):
        """Verify build config and incremental output with controlled fixtures."""
        sentinel = self.root / "custom build/bin/keep.txt"
        sentinel.write_text("preserve")
        calls = self.run_script("build.sh", "--build-dir", "custom build", "--tests", "--perf")
        for option in ("YOLO_BUILD_NV12", "YOLO_BUILD_PREPROCESS_TESTS", "YOLO_BUILD_POSTPROCESS_TESTS", "YOLO_BUILD_FUSION_TESTS", "YOLO_ENABLE_RPP_PERF"):
            self.assertIn("-D" + option + "=ON", calls[0])
        self.assertIn("-DCMAKE_BUILD_TYPE=Release", calls[0])
        self.assertEqual(sentinel.read_text(), "preserve")
        self.assertEqual(calls[1][:2], ["--build", str(self.root / "custom build")])

    def test_nv12_delegates_build_and_run(self):
        """Verify nv12 delegates build and run with controlled fixtures."""
        calls = self.run_script("nv12_build.sh", "--build-dir", "custom build")
        self.assertIn("-DYOLO_BUILD_NV12=ON", calls[0])
        self.assertEqual(calls[0][calls[0].index("-B") + 1], str(self.root / "custom build"))
        calls = self.run_script("nv12_benchmark.sh", "--build-dir", "custom build", "-m", "model.onnx")
        self.assertEqual(calls[-1], ["--loops", "100", "--warmup", "1", "-m", "model.onnx"])

    def test_nv12_benchmark_overrides(self):
        """Accept explicit frame counts without injecting duplicate default options."""
        for flags in (("--loops", "3", "--warmup", "0"), ("--loops=3", "--warmup=0")):
            calls = self.run_script("nv12_benchmark.sh", "--build-dir", "custom build", *flags)
            self.assertEqual(calls[-1], list(flags))

    def test_benchmark_from_source_archive(self):
        """Generate a four-model report outside the project without Git metadata."""
        import hashlib
        import onnx
        from onnx import TensorProto, helper

        data = self.root / "assets/nv12"
        data.mkdir(parents=True)
        weights = self.root / "weights"
        weights.mkdir()
        cases = []
        for i in range(4):
            frame = data / f"frame_{i}.nv12"
            frame.write_bytes(bytes(32 * 32 * 3 // 2))
            name = f"model_{i}.onnx"
            tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 32, 32])
            output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 32, 32])
            graph = helper.make_graph([helper.make_node("Identity", ["input"], ["output"])],
                                      "fixture", [tensor], [output])
            onnx.save(helper.make_model(graph), str(weights / name))
            cases.append(dict(model=name, input=frame.name, width=32, height=32,
                              model_width=32, model_height=32, bytes=frame.stat().st_size,
                              sha256=hashlib.sha256(frame.read_bytes()).hexdigest()))
        (data / "manifest.json").write_text(json.dumps(dict(cases=cases)))
        binary = self.root / "custom build/bin/yolov8_nv12_demo"
        binary.write_text('''#!/usr/bin/env python3
import csv,pathlib,sys
path = pathlib.Path(sys.argv[sys.argv.index("--csv")+1])
with path.open("w",newline="") as stream:
    writer=csv.writer(stream)
    writer.writerow(["frame","full_pipeline_ms","h2d_ms","fused_engine_ms","nms_ms","d2h_ms","device_span_ms","host_runtime_ms","boundary_hidden_ms"])
    writer.writerows([i,12,1,7,1,1,10,2,0] for i in range(100))
print("[RESULT] warmup_frames=1 measured_frames=100 setup_frames=0")
''')
        git = self.root / "git"
        git.write_text("#!/usr/bin/env bash\nexit 1\n")
        git.chmod(0o755)
        result = subprocess.run([sys.executable, str(self.root / "scripts/nv12_benchmark_models.py"),
                                 "--build", "custom build", "--weights", "weights", "--output", "report"],
                                cwd=self.root.parent, env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = (self.root / "report/report.md").read_text()
        self.assertIn("unavailable", report)
        self.assertEqual(report.count("| 1/100 |"), 4)

    def test_run_uses_project_working_directory(self):
        """Resolve forwarded model/input/output paths in the relocated project."""
        for script, binary in (("run.sh", "yolov8_demo"), ("nv12_run.sh", "yolov8_nv12_demo")):
            path = self.root / "custom build/bin" / binary
            path.write_text('#!/usr/bin/env python3\nimport os,pathlib\npathlib.Path(os.environ["SCRIPT_CAPTURE"]).write_text(os.getcwd())\n')
            result = subprocess.run(["bash", str(self.root / "scripts" / script),
                                     "--build-dir", "custom build", "--help"],
                                    cwd=self.root.parent, env=self.env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(self.capture.read_text(), str(self.root))

    def test_rgb_yuv_workload_selection(self):
        """Verify rgb yuv workload selection with controlled fixtures."""
        calls = self.run_script("run.sh", "--build-dir", "custom build", "--demo", "rgb", "-m", "model.onnx")
        self.assertEqual(calls[-1], ["-m", "model.onnx", "-i", str(self.root / "custom build/assets/test.jpg")])
        calls = self.run_script("run.sh", "--build-dir", "custom build", "--demo", "yuv", "-m", "model.onnx", "--yuv-width", "640", "--yuv-height", "480")
        self.assertEqual(calls[-1], ["-m", "model.onnx", "--yuv-width", "640", "--yuv-height", "480", "-i", str(self.root / "custom build/assets/test_0.yuv")])
        calls = self.run_script("run.sh", "--build-dir", "custom build", "--demo", "all", "-m", "model.onnx")
        self.assertEqual(calls[-2][-1], str(self.root / "custom build/assets/test.jpg"))
        self.assertEqual(calls[-1][-4:], ["--yuv-width", "1280", "--yuv-height", "720"])

    def test_build_invalid_paths_and_arguments(self):
        """Verify build invalid paths and arguments with controlled fixtures."""
        for args in (("--build-dir",), ("--build-dir", "/"), ("--build-dir", str(self.root)), ("--bad",)):
            with self.subTest(args=args):
                self.assertEqual(self.run_script("build.sh", *args, expected=1), [])

    def test_regression_keeps_failure_and_continues(self):
        """Verify regression keeps failure and continues with controlled fixtures."""
        binary = self.root / "custom build/bin"
        for name in ("yolov8_model_repeat_verify", "yolov8_fusion_verify", "yolov8_early_rgb_verify"):
            path = binary / name
            path.write_text('#!/usr/bin/env python3\nimport sys\nsys.exit(int(sys.argv[0].endswith("model_repeat_verify") and sys.argv[-1] == "on"))\n')
            path.chmod(0o755)
        model = self.root / "model.onnx"
        model.touch()
        output = self.root / "regression"
        result = subprocess.run([sys.executable, str(ROOT / "tools/validation/regression/verify.py"),
                                 "--module", "inference", "--build", str(binary.parent),
                                 "--model", str(model), "--output", str(output)],
                                env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        checks = json.loads((output / "checks.json").read_text())
        self.assertEqual(len(checks), 9)
        self.assertEqual([c["name"] for c in checks if c["status"] == "FAIL"], ["raw-on"])
        self.assertEqual(checks[-1]["name"], "early-rgb")
        self.assertIn("结论：FAIL", (output / "report.md").read_text())

    def test_regression_stops_after_device_connection_failure(self):
        """Verify regression stops after device connection failure with controlled fixtures."""
        binary = self.root / "custom build/bin"
        path = binary / "yolov8_model_repeat_verify"
        path.write_text('#!/usr/bin/env python3\nprint("Connection refused")\nraise SystemExit(1)\n')
        path.chmod(0o755)
        model = self.root / "model.onnx"
        model.touch()
        output = self.root / "stopped"
        result = subprocess.run([sys.executable, str(ROOT / "tools/validation/regression/verify.py"),
                                 "--module", "inference", "--build", str(binary.parent),
                                 "--model", str(model), "--output", str(output)],
                                env=self.env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(len(json.loads((output / "checks.json").read_text())), 1)
        self.assertTrue((output / "STOP.txt").is_file())
        self.assertIn("FAIL / 未完成", (output / "report.md").read_text())


if __name__ == "__main__":
    unittest.main()
