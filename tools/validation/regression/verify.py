#!/usr/bin/env python3
"""Serial module regression. Numerical failures remain failures; no service reset."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import subprocess
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
MODULES = ("host", "preprocess", "postprocess", "inference", "nv12", "graph", "scripts", "integration", "performance")


def main():
    """Parse command-line options and execute this tool workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    parser.add_argument("--model", type=Path, help="static 640x640 YOLOv8 detection ONNX for inference/Graph IR")
    parser.add_argument("--models", type=Path, default=ROOT / "weights", help="NV12 four-model directory")
    parser.add_argument("--module", choices=("all", *MODULES), default="all")
    parser.add_argument("--output", type=Path, required=True, help="new result directory")
    args = parser.parse_args()
    modules = MODULES if args.module == "all" else (args.module,)
    args.build = (ROOT / args.build).resolve()
    args.models = (ROOT / args.models).resolve()
    if args.model is not None:
        args.model = (ROOT / args.model).resolve()
    if any(m in modules for m in ("inference", "graph", "scripts", "integration")):
        if args.model is None or not args.model.is_file():
            parser.error("this module requires --model MODEL.onnx")
    out = (ROOT / args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    checks = []

    def save():
        """Persist the current verification summary, including failures already observed."""
        (out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
        lines = ["# 模块回归结果", "", "生成时间：" + datetime.now(timezone(timedelta(hours=8))).isoformat(), "",
                 "结论：" + ("FAIL / 未完成" if (out / "STOP.txt").exists() else ("FAIL" if any(c["status"] != "PASS" for c in checks) else "PASS（仅限已执行项）")), "",
                 "严格重复性/路径比较未使用容差。执行成功不代表mAP验收；详细命令见 checks.json。", "",
                 "| 用例 | 状态 | 退出码 / 预期 | 日志 |", "|---|---|---|---|"]
        lines += [f'| {c["name"]} | {c["status"]} | {c["returncode"]} / {c["expected"]} | [log]({c["name"]}.log) |' for c in checks]
        (out / "report.md").write_text("\n".join(lines) + "\n")

    def run(name, command, expected=0, timeout=180):
        """Execute one verification case and record its command, status and captured output."""
        command = list(map(str, command))
        start = time.monotonic()
        with (out / (name + ".log")).open("w") as log:
            try:
                code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                code = 124
            except OSError as error:
                log.write(str(error) + "\n")
                code = 127
        checks.append(dict(name=name, command=command, returncode=code, expected=expected,
                           status="PASS" if code == expected else "FAIL", seconds=time.monotonic() - start))
        save()
        print(name, checks[-1]["status"], flush=True)
        text = (out / (name + ".log")).read_text(errors="replace")
        if code in (124, -6, -11) or re.search(r"Connection refused|queue.*(?:fault|exception)|illegal memory access", text, re.I):
            raise RuntimeError("stop after timeout/device fault; inspect " + name + ".log")
        return code == expected

    binary = args.build / "bin"
    image = ROOT / "assets/test.jpg"
    demo = [binary / "yolov8_demo", "-m", args.model, "-i", image, "--trace", "off"]
    collector = None
    owned_sockets = {}
    try:
        # Only trace/integration needs a collector. Reuse existing sockets; never
        # start/restart rpp_server, or stop a collector owned by another process.
        if any(m in modules for m in ("scripts", "integration")) and not Path("/tmp/perfetto-consumer").exists():
            sockets = [Path("/tmp/perfetto-consumer"), Path("/tmp/perfetto-producer")]
            existing_sockets = {p for p in sockets if p.exists()}
            collector_log = (out / "collector.log").open("w")
            service = shutil.which("rpp_perf_service")
            if service is None:
                cache = (args.build / "CMakeCache.txt").read_text()
                sdk = next(line.split("=", 1)[1] for line in cache.splitlines()
                           if line.startswith("RppRT_DIR:PATH="))
                service = str(Path(sdk) / "bin/rpp_perf_service")
            collector = subprocess.Popen([service, "traced"],
                                         stdout=collector_log, stderr=subprocess.STDOUT)
            collector_log.close()
            for _ in range(50):
                if Path("/tmp/perfetto-consumer").exists():
                    owned_sockets = {p: p.stat().st_ino for p in sockets if p not in existing_sockets and p.is_socket()}
                    break
                if collector.poll() is not None:
                    raise RuntimeError("trace collector exited; inspect collector.log")
                time.sleep(0.1)
            else:
                raise RuntimeError("trace collector socket missing")
        for module in modules:
            if module == "host":
                run("nv12-host", [sys.executable, ROOT / "tools/validation/nv12/verify.py", "--build", args.build, "--models", args.models])
                run("topology-host", [binary / "yolov8_master_compat_host_verify"])
                run("report-unit", [sys.executable, ROOT / "tools/validation/nv12/benchmark_report_test.py"])
                run("scripts-unit", [sys.executable, ROOT / "tools/validation/regression/test_scripts.py"])
                for name in ("yolov8_demo", "yolov8_rgb_image_demo", "yolov8_yuv_frame_demo", "yolov8_nv12_demo", "yolov8_graph_ir_demo"):
                    run(name + "-help", [binary / name, "--help"])
            elif module == "preprocess":
                for name, flags in (("pixels", []), ("resize-ab", ["--resize-ab"]), ("4k", ["--4k"])):
                    run("preprocess-" + name, [binary / "yolov8_preprocess_verify", *flags])
                for flag in ("--legacy-copy-only", "--model-graph-only", "--sdk-scale-only"):
                    run("normalize-" + flag[2:], [binary / "yolov8_normalize_verify", flag])
            elif module == "postprocess":
                run("collector", [binary / "yolov8_collect_verify"])
                run("lifecycle", [binary / "yolov8_postprocess_lifecycle_verify"])
                for path in ("host-collect", "graph-collect"):
                    for mode in ("agnostic", "class-aware"):
                        run(path + "-" + mode, [binary / "yolov8_large_anchors_verify", "--anchors", 26880, "--suite", "all", "--loops", 2, "--path", path, "--mode", mode])
            elif module == "inference":
                for opt in ("off", "on"):
                    run("raw-" + opt, [binary / "yolov8_model_repeat_verify", args.model, opt])
                    for mode in ("fused-network", "separate"):
                        run(mode + "-" + opt, [*demo, "--execution-mode", mode, "--onnx-opt", opt, "--warmup", 1, "--loops", 30, "--verify-results"])
                run("fusion-rgb", [binary / "yolov8_fusion_verify", args.model, image, 1023, 687, "rgb", "nearest", 0, 0, 1])
                run("fusion-i420", [binary / "yolov8_fusion_verify", args.model, image, 1280, 720, "yuv", "linear", 1, 1, 0])
                run("early-rgb", [binary / "yolov8_early_rgb_verify", args.model, ROOT / "assets/test_0.yuv", 1280, 720, 1280, 720, 0])
            elif module == "nv12":
                run("nv12-device", [sys.executable, ROOT / "tools/validation/nv12/verify.py", "--build", args.build, "--models", args.models, "--device"], timeout=600)
            elif module == "graph":
                for mode, flags in (("plain", ["-i", image]), ("early", ["-i", ROOT / "assets/test_0.yuv", "--yuv-width", 1280, "--yuv-height", 720, "--rgb-d2h", "early"])):
                    target = out / (mode + "-ir")
                    if run("export-" + mode, ["bash", ROOT / "scripts/export_fused_ir.sh", binary / "yolov8_demo", "-m", args.model, *flags, "--trace", "off", "--warmup", 1, "--loops", 2, "--export-ir-dir", target]):
                        graph = next(target.glob("run_*/generation_*"))
                        run("inspect-" + mode, [binary / "yolov8_graph_ir_demo", "--ir-dir", graph, "--inspect"])
                        run("replay-" + mode, [binary / "yolov8_graph_ir_demo", "--ir-dir", graph, "--warmup", 1, "--loops", 3, "--verify", "--output", out / (mode + "-replay")])
            elif module == "scripts":
                for mode in ("default", "on", "off", "equals"):
                    flags = [] if mode == "default" else (["--trace=on"] if mode == "equals" else ["--trace", mode])
                    run("benchmark-trace-" + mode, ["bash", ROOT / "scripts/benchmark.sh", "--build-dir", args.build, "-m", args.model, "-i", image, "--loops", 2, "--warmup", 1, "--trace-dir", out / ("trace-" + mode), *flags])
                run("nv12-run-help", ["bash", ROOT / "scripts/nv12_run.sh", "--build-dir", args.build, "--help"])
                for workload in ("rgb", "yuv", "all"):
                    run("workload-" + workload, ["bash", ROOT / "scripts/run.sh", "--build-dir", args.build, "--demo", workload, "-m", args.model, "--trace", "off", "--warmup", 1, "--loops", 3, "--verify-results"])
            elif module == "integration":
                run("integration", [sys.executable, ROOT / "tools/validation/demo_integration/verify.py", "--build", args.build, "--model", args.model, "--output", out / "integration"], timeout=600)
            elif module == "performance":
                run("four-model-performance", [sys.executable, ROOT / "scripts/nv12_benchmark_models.py", "--build", args.build, "--weights", args.models, "--output", out / "four-model-performance", "--rgb-output", "on"], timeout=600)
    except Exception as error:
        (out / "STOP.txt").write_text(str(error) + "\n")
        print(error, file=sys.stderr)
        return 1
    finally:
        if collector is not None:
            collector.terminate()
            collector.wait(timeout=10)
            for path, inode in owned_sockets.items():
                if path.is_socket() and path.stat().st_ino == inode:
                    path.unlink()
        save()
    return int(any(c["status"] != "PASS" for c in checks))


if __name__ == "__main__":
    sys.exit(main())
