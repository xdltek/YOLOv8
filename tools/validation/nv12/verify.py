#!/usr/bin/env python3
"""Host contract checks; --device additionally runs serial hardware acceptance."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_nv12_data import rgb_reference, letterbox_image


def main():
    """Parse command-line options and execute this tool workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build-nv12")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--device", action="store_true")
    args = parser.parse_args()
    build = (ROOT / args.build).resolve()
    if args.models is not None:
        args.models = (ROOT / args.models).resolve()
    # Vendored updates must preserve the project's ABI and kernel-module boundary.
    backend = ROOT / "rpp/postprocess/yolov8_rpp_nms"
    provenance = json.loads((backend / "UPSTREAM.json").read_text())
    for item in provenance["files"]:
        content = (backend / item["local"]).read_bytes()
        assert hashlib.sha256(content).hexdigest() == item["local_sha256"]
        if item["local"].endswith(".s"):
            # Ignore translated comments while retaining the original instruction identity.
            instructions = re.sub(rb"/\*.*?\*/|//[^\n]*", b"", content, flags=re.S)
            digest = hashlib.sha256(b" ".join(instructions.split())).hexdigest()
            assert digest == item["upstream_instruction_sha256"]
    symbols = subprocess.check_output(["nm", "-D", "--defined-only", "-C",
                                      str(build / "lib/libyolov8_rpp_nms.so")], text=True)
    assert "yolov8_rpp_nms::compileNmsPlan" in symbols
    assert "rpp_nms_opt::" not in symbols and "YOLOV8_RPP_NMS_1.0" in symbols
    linkage = subprocess.check_output(["readelf", "-d", str(build / "lib/libyolov8_nv12_pipeline.so")], text=True)
    assert "libyolov8_rpp_nms.so" in linkage and "librpp_nms_opt.so" not in linkage
    sections = subprocess.check_output(["readelf", "-W", "-S",
                                       str(build / "lib/yolov8_rpp_nms_kernel.o")], text=True)
    kernel_cfg = json.loads((backend / "kernel/kernel_cfg.json").read_text())
    for name in kernel_cfg["kernel_name"]:
        assert name.startswith("yolov8_rpp_")
        assert f".text.{name} " in sections and f".rpp.info.{name} " in sections
    print("PASS project-local source hashes, unchanged ASM instructions, ABI and 26 isolated kernel entries", flush=True)
    data = ROOT / "assets/nv12"
    manifest = json.loads((data / "manifest.json").read_text())
    source = cv2.imread(str(data / manifest["source"]))
    assert source is not None
    subprocess.run([str(build / "bin/nv12_host_verify")], check=True)
    subprocess.run([str(build / "bin/nv12_nms_plan_verify")], check=True)
    for case in manifest["cases"]:
        w, h = case["width"], case["height"]
        raw = (data / case["input"]).read_bytes()
        assert len(raw) == w * h * 3 // 2
        assert hashlib.sha256(raw).hexdigest() == case["sha256"]
        image = cv2.imread(str(data / case["image"]))
        assert image.shape == (h, w, 3)
        reference_image, preparation = letterbox_image(source, w, h)
        assert np.array_equal(image, reference_image)
        assert case["image_preparation"] == preparation
        assert abs(preparation["resized_width"] / source.shape[1] - preparation["gain"]) <= 0.5 / source.shape[1]
        assert abs(preparation["resized_height"] / source.shape[0] - preparation["gain"]) <= 0.5 / source.shape[0]
        rgb = rgb_reference(np.frombuffer(raw, np.uint8), w, h)
        # Check a separately implemented OpenCV decoder, allowing integer rounding variation.
        cv_rgb = cv2.cvtColor(np.frombuffer(raw, np.uint8).reshape(h * 3 // 2, w), cv2.COLOR_YUV2RGB_NV12)
        assert np.max(np.abs(rgb.transpose(1, 2, 0).astype(int) - cv_rgb.astype(int))) <= 2
        if args.models:
            import onnx
            m = onnx.load(str(args.models / case["model"]), load_external_data=False)
            onnx.checker.check_model(m)
            assert [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim] == [1, 3, case["model_height"], case["model_width"]]
        print(f"PASS fixture/model {w}x{h}", flush=True)
    if not args.device:
        print("PASS HOST ONLY; device execution and model accuracy NOT TESTED")
        return
    if not args.models:
        parser.error("--device requires --models")
    subprocess.run([str(build / "bin/nv12_device_verify")], check=True, timeout=60)
    with tempfile.TemporaryDirectory(prefix="nv12-acceptance-") as temp:
        for case in manifest["cases"]:
            w, h = case["width"], case["height"]
            results = []
            # Tight and padded layouts must produce identical RGB and detections.
            src = np.fromfile(data / case["input"], np.uint8)
            ys, us, sh = w + 64, w + 128, h + 32
            uv_offset = ys * sh + 64
            padded = np.full(uv_offset + us * sh // 2, 0xa5, np.uint8)
            for r in range(h):
                padded[r * ys:r * ys + w] = src[r * w:(r + 1) * w]
            for r in range(h // 2):
                padded[uv_offset + r * us:uv_offset + r * us + w] = src[w * h + r * w:w * h + (r + 1) * w]
            padded_file = Path(temp) / f"padded_{w}.nv12"
            padded.tofile(padded_file)
            for layout in ("tight", "padded"):
                out = Path(temp) / f"{w}_{layout}"
                cmd = [str(build / "bin/yolov8_nv12_demo"), "-m", str(args.models / case["model"]),
                       "-i", str(data / case["input"] if layout == "tight" else padded_file),
                       "--width", str(w), "--height", str(h), "--loops", "3", "--warmup", "1", "--output-dir", str(out)]
                if layout == "padded":
                    cmd += ["--y-stride", str(ys), "--uv-stride", str(us), "--storage-height", str(sh), "--uv-offset", str(uv_offset)]
                subprocess.run(cmd, check=True, timeout=600)
                rgb = (out / "rgb.chw").read_bytes()
                assert rgb == rgb_reference(src, w, h).tobytes()
                assert (out / "rgb.png").is_file() and (out / "detections.jpg").is_file()
                results.append((out / "detections.csv").read_bytes())
            assert results[0] == results[1], f"layout changed detections at {w}x{h}"
    print("PASS DEVICE RGB + four models + tight/padded layout equality; mAP NOT TESTED")


if __name__ == "__main__":
    main()
