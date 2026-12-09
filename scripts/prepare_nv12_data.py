#!/usr/bin/env python3
"""Reproducible BT.601 limited NV12 fixtures from an official Ultralytics image."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Actual camera dimensions and the corresponding stride-32 exported model dimensions.
SIZES = [((1024, 768), (1024, 768)), ((1280, 1024), (1280, 1024)),
         ((1920, 1080), (1920, 1088)), ((2560, 1440), (2560, 1440))]
SOURCE_URL = "https://raw.githubusercontent.com/ultralytics/ultralytics/v8.3.0/ultralytics/assets/bus.jpg"


def letterbox_image(image, width, height):
    """Resize with preserved aspect ratio and center the image on a padded canvas."""
    ih, iw = image.shape[:2]
    gain = min(width / iw, height / ih)
    rw, rh = round(iw * gain), round(ih * gain)
    left, top = (width - rw) // 2, (height - rh) // 2
    resized = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_LINEAR)
    result = cv2.copyMakeBorder(resized, top, height - rh - top,
                               left, width - rw - left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return result, {"gain": gain, "resized_width": rw, "resized_height": rh,
                    "left": left, "top": top, "padding_value": 114}


def rgb_reference(nv12, width, height, full=False):
    """Compute the independent NV12-to-RGB reference for the selected range."""
    y = nv12[:width * height].reshape(height, width).astype(np.int32)
    uv = nv12[width * height:].reshape(height // 2, width // 2, 2).astype(np.int32)
    uv = uv.repeat(2, 0).repeat(2, 1) - 128
    u, v = uv[..., 0], uv[..., 1]
    if full:
        r = y + ((359 * v + 128) >> 8)
        g = y - ((88 * u + 183 * v + 128) >> 8)
        b = y + ((454 * u + 128) >> 8)
    else:
        c = 298 * (y - 16)
        r, g, b = ((c + 409 * v + 128) >> 8,
                   (c - 100 * u - 208 * v + 128) >> 8,
                   (c + 516 * u + 128) >> 8)
    return np.clip(np.stack([r, g, b]), 0, 255).astype(np.uint8)


def main():
    """Parse command-line options and execute this tool workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "assets/nv12/bus.jpg")
    parser.add_argument("--output", type=Path, default=ROOT / "assets/nv12")
    args = parser.parse_args()
    args.source = (ROOT / args.source).resolve()
    args.output = (ROOT / args.output).resolve()
    image = cv2.imread(str(args.source))
    if image is None:
        raise SystemExit(f"Download {SOURCE_URL} to {args.source} first")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"source_url": SOURCE_URL, "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
                "source": args.source.name, "opencv": cv2.__version__, "format": "NV12", "matrix": "BT.601",
                "range": "limited", "scope": "Resized official sample; functional fixtures, not labelled mAP dataset", "cases": []}
    for (w, h), (mw, mh) in SIZES:
        stem = f"bus_{w}x{h}"
        bgr, preparation = letterbox_image(image, w, h)
        if not cv2.imwrite(str(args.output / f"{stem}.png"), bgr):
            raise RuntimeError("write image failed")
        planar = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420).reshape(-1)
        plane = w * h
        uv = np.stack([planar[plane:plane * 5 // 4], planar[plane * 5 // 4:]], axis=1).reshape(-1)
        nv12 = np.concatenate([planar[:plane], uv])
        nv12.tofile(args.output / f"{stem}.nv12")
        rgb_reference(nv12, w, h).tofile(args.output / f"{stem}.rgb.chw")
        manifest["cases"].append({"width": w, "height": h, "y_stride": w, "uv_stride": w,
            "storage_height": h, "input": f"{stem}.nv12", "image": f"{stem}.png", "rgb_reference": f"{stem}.rgb.chw",
            "model": f"yolov8s_{mw}x{mh}.onnx", "model_width": mw, "model_height": mh,
            "image_preparation": preparation, "bytes": len(nv12), "sha256": hashlib.sha256(nv12).hexdigest()})
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
