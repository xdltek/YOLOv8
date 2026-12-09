#!/usr/bin/env python3
"""Serial four-model benchmark: one warmup, 100 measured frames, CSV and Markdown."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import shlex
import statistics
import subprocess

import onnx

ROOT = Path(__file__).resolve().parents[1]
WARMUP, LOOPS = 1, 100
STAGE_COLUMNS = ["h2d_ms", "fused_engine_ms", "nms_ms", "d2h_ms", "device_span_ms",
                 "host_runtime_ms", "boundary_hidden_ms"]


def sha256(path):
    """Hash a file for reproducible model and input identification."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values, quantile):
    """Interpolate the requested percentile from sorted timing samples."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def read_frames(path):
    """Read and validate completed per-frame timing samples from a CSV file."""
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames not in (["frame", "full_pipeline_ms"], ["frame", "full_pipeline_ms"] + STAGE_COLUMNS):
            raise ValueError("unexpected frame CSV header")
        rows = list(reader)
    if len(rows) != LOOPS or [int(row["frame"]) for row in rows] != list(range(LOOPS)):
        raise ValueError("CSV must contain exactly 100 ordered measured frames (0..99)")
    values = [float(row["full_pipeline_ms"]) for row in rows]
    if not all(math.isfinite(value) and value > 0 for value in values):
        raise ValueError("invalid frame latency")
    return values


def read_stages(path):
    """Validate stage timings and summarize each measured stage."""
    read_frames(path)
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["frame", "full_pipeline_ms"] + STAGE_COLUMNS:
            raise ValueError("stage timing CSV required; rebuild Demo first")
        rows = list(reader)
    result = {key: [float(row[key]) for row in rows] for key in STAGE_COLUMNS}
    for key, values in result.items():
        if not all(math.isfinite(v) and (key == "host_runtime_ms" or v >= 0) for v in values):
            raise ValueError("invalid stage latency: " + key)
    for i in range(LOOPS):
        parts = sum(result[key][i] for key in STAGE_COLUMNS[:4])
        if abs(parts - result["device_span_ms"][i]) > .05:
            raise ValueError("device intervals do not partition the frame")
        full = float(rows[i]["full_pipeline_ms"])
        if abs(full - result["device_span_ms"][i] - result["host_runtime_ms"][i]) > .05:
            raise ValueError("Host/device timing residual mismatch")
        if result["boundary_hidden_ms"][i] != 0:
            raise ValueError("serial synchronous pipeline must not claim boundary overlap")
    return result


def write_report(output, runs, metadata):
    """Write the Markdown benchmark report from validated runs and metadata."""
    lines = ["# YOLOv8 NV12 四模型性能报告", "", f"生成时间：{metadata['date']}（Asia/Shanghai）", "",
             f"结果：{'PASS' if all(run['status'] == 'PASS' for run in runs) else 'INCOMPLETE / FAIL'}", "",
             "每模型预热1次（首次构建/捕获执行计入），随后正式推理100次。各模型独立进程串行执行；输入为重复使用的同一张NV12测试帧，不是100张不同图像。", "",
             f"原尺寸RGB回传：**{metadata['rgb_output']}**。计时包含有效行暂存、H2D、前处理/letterbox、模型、布局转换、NMS、启用的RGB及检测D2H、同步和Host解析。", "",
             "模型构建、预热、文件读取、画框及文件输出不计入。FPS = 正式帧数 × 1000 / 正式帧耗时之和；P50/P95采用线性插值。表中未执行/失败项不作为有效性能结果。", "",
             "## 汇总", "",
             "| 模型 | 有效输入 → 模型输入 | 实际预热/正式帧 | 平均 ms | P50 ms | P95 ms | FPS | 状态 |",
             "|---|---|---:|---:|---:|---:|---:|---|"]
    for run in runs:
        case = run["case"]
        shape = f"{case['width']}×{case['height']} → {case['model_width']}×{case['model_height']}"
        if run["status"] == "PASS":
            values = run["frames"]
            stats = [statistics.mean(values), percentile(values, .5), percentile(values, .95), 1000 * len(values) / sum(values)]
            metrics = " | ".join(f"{value:.3f}" for value in stats)
            counts = f"{run['warmup']}/{len(values)}"
        else:
            metrics, counts = "— | — | — | —", "未确认"
        lines.append(f"| {case['model']} | {shape} | {counts} | {metrics} | {run['status']} |")
    lines += ["", "## 搬运与推理时间（正式帧平均，ms）", "",
              "纯推理按融合engine口径：包含NV12前处理、letterbox、YOLO和输出布局转换，排除Host↔设备搬运及NMS。设备event标记区间，包含区间内调度间隙及engine内部DMA，不等于kernel活跃时间。新增event会引入测量开销，历史无event报告不能直接作为优化收益基线。", "",
              "| 模型 | 端到端 | H2D | 纯推理（融合engine） | NMS | D2H |",
              "|---|---:|---:|---:|---:|---:|"]
    for run in runs:
        if run["status"] == "PASS" and run.get("stages"):
            values = [statistics.mean(run["frames"])] + [statistics.mean(run["stages"][key]) for key in STAGE_COLUMNS[:4]]
            metrics = " | ".join(f"{v:.3f}" for v in values)
        else:
            metrics = " | ".join(["—"] * 5)
        lines.append(f"| {run['case']['model']} | {metrics} |")
    lines += ["", "D2H包含开启的RGB及NMS结果缓冲区下载。", ""]
    lines += ["", "## 各模型工件与命令", ""]
    for run in runs:
        case, name = run["case"], run["name"]
        lines += [f"### {case['model']}", "",
                  f"- 日志：[{name}/run.log]({name}/run.log)",
                  f"- 逐帧CSV：[{name}/frames.csv]({name}/frames.csv)（CSV编号0..99，对应下表第1..100次正式推理）",
                  f"- 最后一帧结果目录：`{name}/outputs/`（RGB、标注图片及检测CSV）",
                  f"- 模型SHA256：`{run['model_sha256']}`",
                  f"- 输入SHA256：`{case['sha256']}`", "", "```bash", shlex.join(run["command"]), "```", ""]
        if run.get("error"):
            lines += [f"错误：{run['error']}", ""]
    lines += ["## 正式帧逐帧耗时（ms）", "",
              "| 正式帧序号 | " + " | ".join(run["case"]["model"] for run in runs) + " |",
              "|---:|" + "---:|" * len(runs)]
    for index in range(LOOPS):
        cells = [f"{run['frames'][index]:.6f}" if run["status"] == "PASS" else "—" for run in runs]
        lines.append(f"| {index+1} | " + " | ".join(cells) + " |")
    lines += ["", "## 环境与解释", "", f"- 平台：`{metadata['platform']}`",
              f"- Demo：`{metadata['binary']}`", f"- Demo SHA256：`{metadata['binary_sha256']}`",
              f"- Git提交：`{metadata['commit']}`（工作区版本；以Demo哈希为实际运行工件标识）",
              "- score=0.25、IoU=0.45、max-detections=300、class-aware、balanced NMS、BT.601 limited；SDK自动trace通过进程私有配置关闭。",
              "- 1080P有效输入1920×1080，模型1920×1088；上下各补4行114。其他三档同尺寸旁路。测试图片已等比缩放/补边。",
              "- 本报告记录一次串行单路性能测试，不代表真实相机、多路吞吐或带标注mAP验收；SDK提示保留在各模型日志。", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    """Parse command-line options and execute this tool workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--build", type=Path, default=ROOT / "build-nv12")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rgb-output", choices=["on", "off"], default="on")
    parser.add_argument("--timeout", type=int, default=600, help="per-model timeout in seconds")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    weights, binary = (ROOT / args.weights).resolve(), (ROOT / args.build).resolve() / "bin/yolov8_nv12_demo"
    if not binary.is_file():
        parser.error("Demo missing; run bash scripts/nv12_build.sh first")
    data = ROOT / "assets/nv12"
    manifest = json.loads((data / "manifest.json").read_text())
    if len(manifest["cases"]) != 4:
        parser.error("expected four source/model mappings in assets/nv12/manifest.json")
    now = datetime.now(timezone(timedelta(hours=8)))
    output = (ROOT / args.output).resolve() if args.output else ROOT / "results" / f"nv12-benchmark-{now:%Y%m%d-%H%M%S-%f}"
    runs = []
    # Preflight every model and data mapping before submitting any device work.
    for case in manifest["cases"]:
        model, image = weights / case["model"], data / case["input"]
        if not model.is_file() or not image.is_file():
            parser.error(f"missing model or input: {model}, {image}")
        m = onnx.load(str(model), load_external_data=False)
        shape = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
        if shape != [1, 3, case["model_height"], case["model_width"]]:
            parser.error(f"unexpected model input: {model.name}: {shape}")
        if image.stat().st_size != case["bytes"] or sha256(image) != case["sha256"]:
            parser.error(f"test frame hash/size mismatch: {image}")
        name = model.stem
        command = [str(binary), "-m", str(model), "-i", str(image), "--width", str(case["width"]),
                   "--height", str(case["height"]), "--warmup", str(WARMUP), "--loops", str(LOOPS),
                   "--score", "0.25", "--iou", "0.45", "--max-detections", "300",
                   "--class-agnostic", "off", "--nms-policy", "balanced", "--yuv-range", "limited",
                   "--rgb-output", args.rgb_output, "--csv", str(output / name / "frames.csv"),
                   "--output-dir", str(output / name / "outputs")]
        runs.append({"case": case, "name": name, "command": command, "model_sha256": sha256(model),
                     "status": "NOT RUN", "frames": []})
    if output.exists():
        parser.error(f"output directory already exists: {output}")
    output.mkdir(parents=True)
    # Source archives remain usable without Git metadata or the Git executable.
    try:
        revision = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                  capture_output=True, text=True, check=False)
        commit = revision.stdout.strip() if revision.returncode == 0 else "unavailable"
    except OSError:
        commit = "unavailable"
    metadata = {"date": now.isoformat(timespec="seconds"), "platform": platform.platform(),
                "binary": str(binary), "binary_sha256": sha256(binary), "rgb_output": args.rgb_output,
                "commit": commit}
    write_report(output, runs, metadata)
    for run in runs:
        case_dir = output / run["name"]
        case_dir.mkdir()
        print(f"RUN {run['case']['model']}: warmup={WARMUP}, measured={LOOPS}", flush=True)
        try:
            with (case_dir / "run.log").open("w") as log:
                completed = subprocess.run(run["command"], stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
            if completed.returncode:
                raise RuntimeError(f"Demo exited with code {completed.returncode}; see run.log")
            run["frames"] = read_frames(case_dir / "frames.csv")
            run["stages"] = read_stages(case_dir / "frames.csv")
            text = (case_dir / "run.log").read_text(errors="replace")
            result = next((line for line in reversed(text.splitlines()) if line.startswith("[RESULT]")), "")
            fields = dict(re.findall(r"(\w+)=([\w.]+)", result))
            if (fields.get("warmup_frames"), fields.get("measured_frames"), fields.get("setup_frames")) != ("1", "100", "0"):
                raise RuntimeError("Demo does not confirm exactly one warmup and 100 measured frames; rebuild first")
            run["warmup"], run["status"] = int(fields["warmup_frames"]), "PASS"
            print(f"PASS {run['name']}: {len(run['frames'])} frames, end-to-end={statistics.mean(run['frames']):.3f} ms", flush=True)
            print("  " + ", ".join(f"{key}={statistics.mean(run['stages'][key]):.3f}" for key in STAGE_COLUMNS[:4]), flush=True)
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
            run["status"], run["error"] = "FAIL", str(error)
            write_report(output, runs, metadata)
            print(f"Stopped: {error}\nReport: {output / 'report.md'}", flush=True)
            return 1
        write_report(output, runs, metadata)
    print(f"Report: {output / 'report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
