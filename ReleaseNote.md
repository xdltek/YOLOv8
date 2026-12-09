<a id="english"></a>

# Release Notes

**English | [中文](#chinese)**

## YOLOv8 Application 1.6.12

| Item | Value |
| --- | --- |
| Validation date | 2026-12-09 |
| SDK | RPP SDK 1.6.12.1 |
| Models | Static COCO80 YOLOv8n/s/m/l/x Detect |
| Resolutions | 640×640, 1280×1024, 1920×1088, 2560×1440 |
| Workloads | RGB images and packed I420 frames |

- BF16 is the default input binding. Use `--fp32-input` to select the ONNX FP32 input binding.
- The combined runner constructs one in-memory OpenRT plan per process and reuses it for both workloads. Startup reports construction and warmup separately.
- The inference planner selects one, two, or three engines according to tensor size and keeps intermediate tensors on the device.
- Preprocessing applies letterbox and normalization on RPP. Postprocessing filters candidates before split-head DFL and uses the bundled `opt_nms`.
- Exact 2× enlargement in the tiled I420 path uses bilinear interpolation. This restores three detections for YOLOv8m 2560×1440 on the supplied I420 sample.
- The release includes the demo sources, workload guides, build scripts, and sample inputs.

All 40 model and input combinations passed the performance and numerical regression checks on the supplied samples. Each performance run measured 20 frames per workload after one warmup. Dataset-level mAP was outside this validation scope.

See the [model matrix and default BF16 performance](README.md#validated-models).

## Earlier Release

The V2.0 demo established the reusable C++ pipeline, RGB and I420 workloads, and OpenRT inference from customer-supplied ONNX models.

---

<a id="chinese"></a>

# 发布说明

**[English](#english) | 中文**

## YOLOv8 应用 1.6.12

| 项目 | 内容 |
| --- | --- |
| 验证日期 | 2026-12-09 |
| SDK | RPP SDK 1.6.12.1 |
| 模型 | 静态 COCO80 YOLOv8n/s/m/l/x Detect |
| 分辨率 | 640×640、1280×1024、1920×1088、2560×1440 |
| 输入 | RGB 图片和紧凑 I420 帧 |

- 默认使用 BF16 输入绑定。可用 `--fp32-input` 选择 ONNX 的 FP32 输入绑定。
- 联合运行器在单进程内构建一次 OpenRT 执行计划，并供两种输入复用。启动日志分别报告构建和预热。
- 推理规划根据张量大小自动选择一段、两段或三段引擎，中间张量保留在设备上。
- 前处理在 RPP 上完成 letterbox 和归一化。拆分检测头先筛选候选再执行 DFL，随后使用随附的 `opt_nms`。
- I420 分块路径在恰好放大 2 倍时使用双线性插值。YOLOv8m 2560×1440 在随附 I420 样帧上恢复了 3 个检测。
- 发布内容包括 Demo 源码、输入指南、构建脚本和样例输入。

全部 40 组模型与输入组合通过随附样例的性能和数值回归检查。每种输入预热 1 帧后测量 20 帧。本轮验证范围为随附样例。

详见[模型矩阵和默认 BF16 性能](README.md#已验证模型)。

## 历史版本

V2.0 建立了可复用 C++ 流水线，支持 RGB 和 I420 两种输入，并通过 OpenRT 加载外部 ONNX 模型。
