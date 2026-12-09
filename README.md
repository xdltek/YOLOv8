<a id="english"></a>

# RPP-Accelerated YOLOv8 Application

**English | [中文](#chinese)**

![XDL Logo](docs/logo/logo_color_horizontal.png)

Run static COCO80 YOLOv8 object detection on RPP with OpenRT. The demo supports RGB images and I420 frames. The [validated matrix](#validated-models) covers YOLOv8n/s/m/l/x from 640×640 through 2560×1440 on SDK 1.6.12.1.

## Quick Start

Build on Linux with RPP SDK 1.6.12.1 installed under `/usr/local/rpp`, CMake 3.16.3 or newer, a C++17 compiler, and the OpenCV development libraries `core`, `imgproc`, and `imgcodecs`.

```bash
bash scripts/build.sh
bash scripts/run.sh --model /path/to/yolov8s.onnx
bash scripts/benchmark.sh --model /path/to/yolov8s.onnx --loop 20
```

The build needs no model. Supply an external ONNX at runtime. If you omit `--model`, the scripts look for a model you have placed at `weights/yolov8s.onnx`. The repository distributes no model files.

By default, the runner builds one in-memory execution plan and uses it for the RGB and I420 samples in sequence. Each workload warms up once and prints its own timing report. Annotated images go to `build/output/output_rgb.jpg` and `build/output/output_yuv.jpg`. Benchmark logs go to `build/logs`.

## Run Options

| Option | Behavior |
| --- | --- |
| `-m, --model PATH` | Path to the ONNX file |
| `-d, --demo all\|rgb\|yuv` | Select both workloads or one workload. Default `all` |
| `-i, --input PATH` | RGB image or packed I420 file for a single workload |
| `-o, --output PATH` | Annotated image path for a single workload |
| `--yuv-width N --yuv-height N` | Source I420 dimensions. Default 1280×720 |
| `-l, --loop N` | Measured frames per workload. Default 1 for run and 20 for benchmark |
| `-b, --build-dir DIR` | Build and output directory. Default `build` |
| `--fp32-input` | Keep the original FP32 ONNX input binding |
| `--bf16-input` | Use the default BF16 input policy |

```bash
bash scripts/run.sh -m /path/to/model.onnx -d rgb -i /path/to/image.jpg -o /path/to/result.jpg
bash scripts/run.sh -m /path/to/model.onnx -d yuv -i /path/to/frame.yuv \
  --yuv-width 1280 --yuv-height 720 -o /path/to/result.jpg
```

The scripts resolve relative paths from the repository root and start the installed RPP server when needed. If startup fails, check `build/logs/rpp_server.log`. Run the scripts with `-h` for all options, or see the [RGB guide](demos/rgb_image/README.md) and [I420 guide](demos/yuv_frame/README.md) for direct executable commands.

## Processing Workflow

```text
Host RGB decode / I420 read
         │ one H2D transfer
         ▼
RPP preprocess  ── resize, letterbox, color conversion, normalized NCHW
         │ model input binding in device DDR
         ▼
OpenRT BF16    ── one, two, or three in-memory engines
         │ detection output bindings in device DDR
         ▼
RPP postprocess ── confidence filter, selected-row DFL where needed, opt_nms
         │ one compact D2H transfer
         ▼
Host result parsing and rendering
```

Static three-channel NCHW exports use a linear BF16 input binding by default. The original ONNX retains its FP32 input contract on disk. The tiled I420 path uses bilinear interpolation for exact 2× enlargement. The SRAM planner selects stages from tensor shapes and keeps intermediate bindings in device DDR. The 640×640 models use the integrated model output. Larger models expose three scales of regression and class logits so RPP can decode only score-qualified candidates. See the [RPP module guides](rpp/README.md).

For continuous input, initialize [`YoloV8Pipeline`](src/yolov8/README.md) once per model and reuse it for RGB or I420 frames. The engines live in that instance for its lifetime. Each new process constructs its own plan in memory.

## Repository Layout

```text
YOLOv8/
├── CMakeLists.txt           Build targets
├── scripts/                 Build, run, and benchmark
├── demos/                   Shared runner and RGB/I420 entry points
├── src/                     Reusable pipeline, labels, rendering, and tracing
├── rpp/                     Preprocess, OpenRT inference, and postprocess
├── third_party/             Argument parser and optimized NMS source
├── assets/                  RGB and I420 sample frames
├── docs/                    Customer guides and API index
├── weights/                 Optional local model directory
└── ReleaseNote.md           Release history
```

Build outputs include `build/bin/yolov8_demo`, `build/bin/yolov8_rgb_image_demo`, and `build/bin/yolov8_yuv_frame_demo`. See the [documentation index](docs/README.md) for integration and [Perfetto capture](src/perf/README.md).

## Validated Models

| Models | Resolution (W×H) | ONNX input | ONNX output |
| --- | --- | --- | --- |
| YOLOv8n/s/m/l/x | 640×640 | `[1,3,640,640]` | `[1,84,8400]` |
| YOLOv8n/s/m/l/x | 1280×1024 | `[1,3,1024,1280]` | `[1,84,26880]` |
| YOLOv8n/s/m/l/x | 1920×1088 | `[1,3,1088,1920]` | `[1,84,42840]` |
| YOLOv8n/s/m/l/x | 2560×1440 | `[1,3,1440,2560]` | `[1,84,75600]` |

All 20 models produced detections on both supplied samples. Bilinear enlargement of the 1280×720 I420 frame to 2560×1440 restored three detections for YOLOv8m, with the same classes and corresponding boxes as the CPU ONNX reference. All RGB result images and the I420 result images through 1920×1088 matched the previous BF16 build byte for byte.

Measurements use the default BF16 input binding, RPP at 920 MHz, and SDK 1.6.12.1 with tracing disabled. Each row averages 20 frames after one warmup. The sample RGB image is 1023×687 and the I420 frame is 1280×720. End-to-end is host wall time through completed transfers and result parsing. OpenRT inference is the elapsed interval between device events on the pipeline stream, including cross-stage copies and gaps between submitted work. FPS is 1,000 divided by the corresponding mean latency in milliseconds. Accelerator-stage FPS uses the sum of preprocess, inference, and postprocess spans. Frame timings exclude file loading, engine construction, and rendering.

### RGB

| Model | Resolution | Pre (ms) | Inference (ms) | Post (ms) | End-to-end (ms) | End-to-end FPS | Model FPS | Accelerator-stage FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | 640×640 | 0.315 | 3.304 | 2.539 | 8.744 | 114.370 | 302.686 | 162.417 |
| YOLOv8s | 640×640 | 0.317 | 5.148 | 2.459 | 10.501 | 95.226 | 194.233 | 126.199 |
| YOLOv8m | 640×640 | 0.316 | 13.729 | 2.653 | 19.144 | 52.235 | 72.840 | 59.887 |
| YOLOv8l | 640×640 | 0.311 | 23.596 | 2.680 | 29.273 | 34.161 | 42.381 | 37.611 |
| YOLOv8x | 640×640 | 0.312 | 39.343 | 2.940 | 45.406 | 22.024 | 25.417 | 23.476 |
| YOLOv8n | 1280×1024 | 0.622 | 9.443 | 4.134 | 16.765 | 59.649 | 105.901 | 70.432 |
| YOLOv8s | 1280×1024 | 0.623 | 19.121 | 4.290 | 26.620 | 37.566 | 52.298 | 41.608 |
| YOLOv8m | 1280×1024 | 0.615 | 48.446 | 4.310 | 56.105 | 17.824 | 20.642 | 18.737 |
| YOLOv8l | 1280×1024 | 0.623 | 80.051 | 4.351 | 87.758 | 11.395 | 12.492 | 11.761 |
| YOLOv8x | 1280×1024 | 0.624 | 132.569 | 4.497 | 140.435 | 7.121 | 7.543 | 7.263 |
| YOLOv8n | 1920×1088 | 1.865 | 16.271 | 4.962 | 25.833 | 38.711 | 61.461 | 43.296 |
| YOLOv8s | 1920×1088 | 1.862 | 30.647 | 5.120 | 40.407 | 24.748 | 32.629 | 26.575 |
| YOLOv8m | 1920×1088 | 1.861 | 79.473 | 5.128 | 89.278 | 11.201 | 12.583 | 11.566 |
| YOLOv8l | 1920×1088 | 1.864 | 136.157 | 5.288 | 146.130 | 6.843 | 7.344 | 6.978 |
| YOLOv8x | 1920×1088 | 1.862 | 224.291 | 5.107 | 234.073 | 4.272 | 4.458 | 4.324 |
| YOLOv8n | 2560×1440 | 3.268 | 33.195 | 6.518 | 45.772 | 21.847 | 30.125 | 23.266 |
| YOLOv8s | 2560×1440 | 3.266 | 61.359 | 6.590 | 74.089 | 13.497 | 16.297 | 14.042 |
| YOLOv8m | 2560×1440 | 3.265 | 153.714 | 6.536 | 166.345 | 6.012 | 6.506 | 6.116 |
| YOLOv8l | 2560×1440 | 3.259 | 253.319 | 9.433 | 269.575 | 3.710 | 3.948 | 3.759 |
| YOLOv8x | 2560×1440 | 3.288 | 411.092 | 9.597 | 427.622 | 2.339 | 2.433 | 2.359 |

### I420

| Model | Resolution | Pre (ms) | Inference (ms) | Post (ms) | End-to-end (ms) | End-to-end FPS | Model FPS | Accelerator-stage FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | 640×640 | 0.570 | 3.265 | 2.473 | 8.352 | 119.736 | 306.283 | 158.529 |
| YOLOv8s | 640×640 | 0.568 | 5.150 | 2.465 | 10.258 | 97.489 | 194.163 | 122.205 |
| YOLOv8m | 640×640 | 0.569 | 13.648 | 2.559 | 18.747 | 53.343 | 73.271 | 59.609 |
| YOLOv8l | 640×640 | 0.570 | 23.807 | 2.727 | 29.362 | 34.057 | 42.004 | 36.894 |
| YOLOv8x | 640×640 | 0.565 | 39.145 | 2.591 | 44.499 | 22.472 | 25.546 | 23.641 |
| YOLOv8n | 1280×1024 | 0.823 | 9.437 | 4.176 | 16.559 | 60.389 | 105.960 | 69.266 |
| YOLOv8s | 1280×1024 | 0.826 | 18.998 | 4.349 | 26.353 | 37.946 | 52.637 | 41.368 |
| YOLOv8m | 1280×1024 | 0.823 | 48.299 | 4.349 | 55.760 | 17.934 | 20.704 | 18.702 |
| YOLOv8l | 1280×1024 | 0.826 | 79.741 | 4.373 | 87.174 | 11.471 | 12.541 | 11.773 |
| YOLOv8x | 1280×1024 | 0.830 | 132.211 | 4.486 | 139.826 | 7.152 | 7.564 | 7.271 |
| YOLOv8n | 1920×1088 | 2.161 | 16.233 | 4.999 | 25.531 | 39.168 | 61.604 | 42.748 |
| YOLOv8s | 1920×1088 | 2.162 | 30.579 | 5.373 | 40.317 | 24.803 | 32.702 | 26.237 |
| YOLOv8m | 1920×1088 | 2.165 | 79.551 | 5.014 | 88.947 | 11.243 | 12.571 | 11.530 |
| YOLOv8l | 1920×1088 | 2.162 | 135.756 | 5.326 | 145.509 | 6.872 | 7.366 | 6.981 |
| YOLOv8x | 1920×1088 | 2.170 | 223.876 | 5.118 | 233.423 | 4.284 | 4.467 | 4.326 |
| YOLOv8n | 2560×1440 | 8.140 | 33.108 | 6.578 | 50.085 | 19.966 | 30.204 | 20.909 |
| YOLOv8s | 2560×1440 | 8.142 | 61.266 | 6.570 | 78.238 | 12.781 | 16.322 | 13.162 |
| YOLOv8m | 2560×1440 | 8.146 | 153.623 | 6.569 | 170.697 | 5.858 | 6.509 | 5.940 |
| YOLOv8l | 2560×1440 | 8.165 | 253.028 | 8.626 | 273.026 | 3.663 | 3.952 | 3.706 |
| YOLOv8x | 2560×1440 | 8.149 | 410.832 | 9.351 | 431.384 | 2.318 | 2.434 | 2.335 |

Qualification covers static batch-1 COCO80 detection. Dynamic shapes, other class contracts, and other model tasks require separate validation. A result can contain zero detections for a given image. Model accuracy across a dataset requires an mAP evaluation.

## Appendix: Export ONNX From a PT Model

Install Ultralytics and export YOLOv8 detection weights in the same Python environment.

```bash
python3 -m pip install ultralytics==8.4.30 onnx onnxruntime onnxslim
python3 -c 'from ultralytics.cfg import entrypoint; entrypoint()' export \
  model=yolov8s.pt format=onnx imgsz=640 batch=1 opset=18 \
  dynamic=False simplify=True nms=False
```

For a rectangular export, pass height then width, for example `imgsz=1024,1280` for 1280×1024. The qualified exports use a static FP32 NCHW input and a channel-major detection output. Keep batch size at one and leave embedded NMS disabled so the RPP postprocessor handles detection filtering. [Ultralytics export options](https://docs.ultralytics.com/modes/export/)

---

<a id="chinese"></a>

# RPP 加速 YOLOv8 应用

**[English](#english) | 中文**

本应用通过 OpenRT 在 RPP 加速器上运行静态 COCO80 YOLOv8 目标检测，支持 RGB 图片和 I420 帧。SDK 1.6.12.1 的[验证矩阵](#已验证模型)覆盖 YOLOv8n/s/m/l/x，分辨率从 640×640 到 2560×1440。

## 快速开始

在 Linux 上构建。需要安装到 `/usr/local/rpp` 的 RPP SDK 1.6.12.1、CMake 3.16.3 或更新版本、C++17 编译器，以及 OpenCV 的 `core`、`imgproc`、`imgcodecs` 开发库。

```bash
bash scripts/build.sh
bash scripts/run.sh --model /path/to/yolov8s.onnx
bash scripts/benchmark.sh --model /path/to/yolov8s.onnx --loop 20
```

构建无需模型。运行时请传入外部 ONNX。省略 `--model` 时，脚本查找用户自行放置的 `weights/yolov8s.onnx`。仓库不分发模型文件。

默认构建一次内存执行计划，依次处理 RGB 和 I420 样例。每种输入各预热一次并输出独立报告。检测可视化写入 `build/output/output_rgb.jpg` 和 `build/output/output_yuv.jpg`，性能日志写入 `build/logs`。

## 运行参数

| 参数 | 说明 |
| --- | --- |
| `-m, --model PATH` | ONNX 文件路径 |
| `-d, --demo all\|rgb\|yuv` | 运行全部或单一输入类型，默认 `all` |
| `-i, --input PATH` | 单一 workload 的 RGB 图片或紧凑 I420 文件 |
| `-o, --output PATH` | 单一 workload 的检测结果图路径 |
| `--yuv-width N --yuv-height N` | I420 源帧尺寸，默认 1280×720 |
| `-l, --loop N` | 每种输入的测量帧数，run 默认 1，benchmark 默认 20 |
| `-b, --build-dir DIR` | 构建和输出目录，默认 `build` |
| `--fp32-input` | 保留 ONNX 原有的 FP32 输入绑定 |
| `--bf16-input` | 使用默认 BF16 输入策略 |

```bash
bash scripts/run.sh -m /path/to/model.onnx -d rgb -i /path/to/image.jpg -o /path/to/result.jpg
bash scripts/run.sh -m /path/to/model.onnx -d yuv -i /path/to/frame.yuv \
  --yuv-width 1280 --yuv-height 720 -o /path/to/result.jpg
```

脚本从仓库根目录解析相对路径，并在需要时启动已安装的 RPP 服务。启动失败时可查看 `build/logs/rpp_server.log`。完整参数可用 `-h` 查看，直接执行二进制的示例见 [RGB 指南](demos/rgb_image/README.md)和 [I420 指南](demos/yuv_frame/README.md)。

## 处理流程

```text
Host 解码 RGB / 读取 I420
         │ 一次 H2D
         ▼
RPP 前处理    ── 缩放、letterbox、颜色转换、归一化 NCHW
         │ device DDR 中的模型输入绑定
         ▼
OpenRT BF16  ── 一段、两段或三段内存引擎
         │ device DDR 中的检测输出绑定
         ▼
RPP 后处理    ── 置信度筛选、按需 DFL 解码、opt_nms
         │ 一次紧凑结果 D2H
         ▼
Host 解析和绘图
```

静态三通道 NCHW 模型默认使用线性 BF16 输入绑定，磁盘上的原始 ONNX 保持 FP32 输入契约。I420 分块路径在恰好放大 2 倍时使用双线性插值。SRAM 规划根据张量尺寸选择引擎段数，中间绑定留在设备 DDR。640×640 模型使用集成检测输出。更大尺寸暴露三个尺度的回归和分类 logits，RPP 只对达到阈值的候选执行 DFL。详见 [RPP 模块指南](rpp/README.md)。

连续处理时，每个模型初始化一次 [`YoloV8Pipeline`](src/yolov8/README.md)，再向同一实例提交 RGB 或 I420 帧。引擎在实例生命周期内常驻内存，每个新进程构建自己的执行计划。

## 仓库结构

```text
YOLOv8/
├── CMakeLists.txt           构建目标
├── scripts/                 构建、运行和性能测试
├── demos/                   公共运行器与 RGB/I420 入口
├── src/                     可复用 pipeline、标签、绘图和追踪
├── rpp/                     前处理、OpenRT 推理、后处理
├── third_party/             参数解析与优化 NMS 源码
├── assets/                  RGB 和 I420 示例帧
├── docs/                    使用指南和 API 索引
├── weights/                 可选的本地模型目录
└── ReleaseNote.md           发布记录
```

构建产物包括 `build/bin/yolov8_demo`、`build/bin/yolov8_rgb_image_demo` 和 `build/bin/yolov8_yuv_frame_demo`。[文档索引](docs/README.md)包含集成说明和 [Perfetto 采集指南](src/perf/README.md)。

## 已验证模型

| 模型 | 分辨率（宽×高） | ONNX 输入 | ONNX 输出 |
| --- | --- | --- | --- |
| YOLOv8n/s/m/l/x | 640×640 | `[1,3,640,640]` | `[1,84,8400]` |
| YOLOv8n/s/m/l/x | 1280×1024 | `[1,3,1024,1280]` | `[1,84,26880]` |
| YOLOv8n/s/m/l/x | 1920×1088 | `[1,3,1088,1920]` | `[1,84,42840]` |
| YOLOv8n/s/m/l/x | 2560×1440 | `[1,3,1440,2560]` | `[1,84,75600]` |

全部 20 个模型均在两种随附样例上检出目标。将 1280×720 I420 样帧以双线性方式放大到 2560×1440 后，YOLOv8m 恢复了 3 个检测，均能按类别和位置与 CPU ONNX 参考匹配。全部 RGB 结果图及 1920×1088 及以下尺寸的 I420 结果图与上一版 BF16 构建逐字节一致。

测试使用 SDK 1.6.12.1、RPP 920 MHz 和默认 BF16 输入绑定，关闭追踪。每项为预热 1 帧后测量 20 帧的平均值。RGB 样例为 1023×687，I420 样例为 1280×720。端到端使用 Host 墙钟计时，直到传输和结果解析完成。OpenRT 推理使用同一条 stream 上首尾设备事件的时间差，包括跨段拷贝及已提交工作之间的间隙。FPS 为 1,000 除以对应的平均毫秒数。加速阶段 FPS 使用前处理、推理和后处理时间窗之和。单帧计时不包含文件读取、引擎构建和绘图。

### RGB

| 模型 | 分辨率 | 前处理 (ms) | 推理 (ms) | 后处理 (ms) | 端到端 (ms) | 端到端 FPS | 模型 FPS | 加速阶段 FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | 640×640 | 0.315 | 3.304 | 2.539 | 8.744 | 114.370 | 302.686 | 162.417 |
| YOLOv8s | 640×640 | 0.317 | 5.148 | 2.459 | 10.501 | 95.226 | 194.233 | 126.199 |
| YOLOv8m | 640×640 | 0.316 | 13.729 | 2.653 | 19.144 | 52.235 | 72.840 | 59.887 |
| YOLOv8l | 640×640 | 0.311 | 23.596 | 2.680 | 29.273 | 34.161 | 42.381 | 37.611 |
| YOLOv8x | 640×640 | 0.312 | 39.343 | 2.940 | 45.406 | 22.024 | 25.417 | 23.476 |
| YOLOv8n | 1280×1024 | 0.622 | 9.443 | 4.134 | 16.765 | 59.649 | 105.901 | 70.432 |
| YOLOv8s | 1280×1024 | 0.623 | 19.121 | 4.290 | 26.620 | 37.566 | 52.298 | 41.608 |
| YOLOv8m | 1280×1024 | 0.615 | 48.446 | 4.310 | 56.105 | 17.824 | 20.642 | 18.737 |
| YOLOv8l | 1280×1024 | 0.623 | 80.051 | 4.351 | 87.758 | 11.395 | 12.492 | 11.761 |
| YOLOv8x | 1280×1024 | 0.624 | 132.569 | 4.497 | 140.435 | 7.121 | 7.543 | 7.263 |
| YOLOv8n | 1920×1088 | 1.865 | 16.271 | 4.962 | 25.833 | 38.711 | 61.461 | 43.296 |
| YOLOv8s | 1920×1088 | 1.862 | 30.647 | 5.120 | 40.407 | 24.748 | 32.629 | 26.575 |
| YOLOv8m | 1920×1088 | 1.861 | 79.473 | 5.128 | 89.278 | 11.201 | 12.583 | 11.566 |
| YOLOv8l | 1920×1088 | 1.864 | 136.157 | 5.288 | 146.130 | 6.843 | 7.344 | 6.978 |
| YOLOv8x | 1920×1088 | 1.862 | 224.291 | 5.107 | 234.073 | 4.272 | 4.458 | 4.324 |
| YOLOv8n | 2560×1440 | 3.268 | 33.195 | 6.518 | 45.772 | 21.847 | 30.125 | 23.266 |
| YOLOv8s | 2560×1440 | 3.266 | 61.359 | 6.590 | 74.089 | 13.497 | 16.297 | 14.042 |
| YOLOv8m | 2560×1440 | 3.265 | 153.714 | 6.536 | 166.345 | 6.012 | 6.506 | 6.116 |
| YOLOv8l | 2560×1440 | 3.259 | 253.319 | 9.433 | 269.575 | 3.710 | 3.948 | 3.759 |
| YOLOv8x | 2560×1440 | 3.288 | 411.092 | 9.597 | 427.622 | 2.339 | 2.433 | 2.359 |

### I420

| 模型 | 分辨率 | 前处理 (ms) | 推理 (ms) | 后处理 (ms) | 端到端 (ms) | 端到端 FPS | 模型 FPS | 加速阶段 FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n | 640×640 | 0.570 | 3.265 | 2.473 | 8.352 | 119.736 | 306.283 | 158.529 |
| YOLOv8s | 640×640 | 0.568 | 5.150 | 2.465 | 10.258 | 97.489 | 194.163 | 122.205 |
| YOLOv8m | 640×640 | 0.569 | 13.648 | 2.559 | 18.747 | 53.343 | 73.271 | 59.609 |
| YOLOv8l | 640×640 | 0.570 | 23.807 | 2.727 | 29.362 | 34.057 | 42.004 | 36.894 |
| YOLOv8x | 640×640 | 0.565 | 39.145 | 2.591 | 44.499 | 22.472 | 25.546 | 23.641 |
| YOLOv8n | 1280×1024 | 0.823 | 9.437 | 4.176 | 16.559 | 60.389 | 105.960 | 69.266 |
| YOLOv8s | 1280×1024 | 0.826 | 18.998 | 4.349 | 26.353 | 37.946 | 52.637 | 41.368 |
| YOLOv8m | 1280×1024 | 0.823 | 48.299 | 4.349 | 55.760 | 17.934 | 20.704 | 18.702 |
| YOLOv8l | 1280×1024 | 0.826 | 79.741 | 4.373 | 87.174 | 11.471 | 12.541 | 11.773 |
| YOLOv8x | 1280×1024 | 0.830 | 132.211 | 4.486 | 139.826 | 7.152 | 7.564 | 7.271 |
| YOLOv8n | 1920×1088 | 2.161 | 16.233 | 4.999 | 25.531 | 39.168 | 61.604 | 42.748 |
| YOLOv8s | 1920×1088 | 2.162 | 30.579 | 5.373 | 40.317 | 24.803 | 32.702 | 26.237 |
| YOLOv8m | 1920×1088 | 2.165 | 79.551 | 5.014 | 88.947 | 11.243 | 12.571 | 11.530 |
| YOLOv8l | 1920×1088 | 2.162 | 135.756 | 5.326 | 145.509 | 6.872 | 7.366 | 6.981 |
| YOLOv8x | 1920×1088 | 2.170 | 223.876 | 5.118 | 233.423 | 4.284 | 4.467 | 4.326 |
| YOLOv8n | 2560×1440 | 8.140 | 33.108 | 6.578 | 50.085 | 19.966 | 30.204 | 20.909 |
| YOLOv8s | 2560×1440 | 8.142 | 61.266 | 6.570 | 78.238 | 12.781 | 16.322 | 13.162 |
| YOLOv8m | 2560×1440 | 8.146 | 153.623 | 6.569 | 170.697 | 5.858 | 6.509 | 5.940 |
| YOLOv8l | 2560×1440 | 8.165 | 253.028 | 8.626 | 273.026 | 3.663 | 3.952 | 3.706 |
| YOLOv8x | 2560×1440 | 8.149 | 410.832 | 9.351 | 431.384 | 2.318 | 2.434 | 2.335 |

验证范围为静态 batch-1 COCO80 检测。动态尺寸、不同类别契约和其他任务需要独立验证。部分图片可能返回零个检测。数据集上的精度需用 mAP 评估。

## 附录：从 PT 模型导出 ONNX

在 Python 环境安装 Ultralytics 并导出 YOLOv8 Detect 权重：

```bash
python3 -m pip install ultralytics==8.4.30 onnx onnxruntime onnxslim
python3 -c 'from ultralytics.cfg import entrypoint; entrypoint()' export \
  model=yolov8s.pt format=onnx imgsz=640 batch=1 opset=18 \
  dynamic=False simplify=True nms=False
```

矩形尺寸按高度、宽度顺序传入，例如 1280×1024 使用 `imgsz=1024,1280`。已验证的导出采用静态 FP32 NCHW 输入及通道优先的检测输出。保持 batch 为 1 并关闭内嵌 NMS，由 RPP 完成检测筛选。[Ultralytics 导出参数](https://docs.ultralytics.com/modes/export/)
