<a id="english"></a>

# RPP-Accelerated YOLOv8

[English](#english) | [中文](#chinese)

![XDL Logo](docs/logo/logo_color_horizontal.png)

## What This Project Does

Run YOLOv8 object detection on RPP hardware. Input is a Host image, I420 or NV12 frame; output is detections in source-image coordinates and optional rendered images/original-size RGB. Color conversion, preprocessing, model execution and NMS run on the device.

| Input | Entry | Preprocessing | Guide |
|---|---|---|---|
| Image | `scripts/run.sh --demo rgb` | OpenCV BGR → RGB, resize, normalize | [RGB](demos/rgb_image/README.md) |
| I420 | `scripts/run.sh --demo yuv` | Y/U/V → RGB, resize, normalize | [I420](demos/yuv_frame/README.md) |
| NV12 | `scripts/nv12_run.sh` | Y/UV → RGB, aspect-preserving letterbox, normalize | [NV12](demos/nv12/README.md) |
| Exported Graph IR | `yolov8_graph_ir_demo` | Replay the exported processing graph | [Graph IR](demos/graph_ir/README.md) |

## Quick Start

Linux, CMake ≥3.16.3, C++17, the RPP CUDA toolchain, matching OpenRT/driver files under `/usr/local/rpp`, and OpenCV core/imgproc/imgcodecs. Python verification uses NumPy, OpenCV and ONNX. `/usr/local/rpp/bin/rpp_server` must be running before device work; start it in another terminal only if it is not already running.

Supply a static batch-1 detection ONNX: FP32 NCHW `[1,3,H,W]`, output `[1,4+classes,N]` or `[1,N,4+classes]`, no embedded NMS. General examples use COCO80 at640×640. NV12 examples use the frame/model mappings below. Models are not downloaded or distributed with the source.

```bash
bash scripts/build.sh --tests
```

`--tests` builds every demo and verification target in `build`. For demos only, use `--nv12` to include NV12; a plain build includes RGB/I420, the generic entry and Graph IR.

Script paths are resolved from the current project root, including relative model/input/output arguments, regardless of the calling directory. Explicit absolute arguments are supported.

Choose the command for your input:

```bash
# Image: supply a static YOLOv8 detection model.
bash scripts/run.sh --demo rgb --model /path/to/yolov8s.onnx \
  --trace off --warmup 1 --loops 3 --output-dir results/quickstart-rgb

# I420: use the supplied 1280x720 frame.
bash scripts/run.sh --demo yuv --model /path/to/yolov8s.onnx \
  --trace off --warmup 1 --loops 3 --output-dir results/quickstart-i420

# NV12: this fixture requires a 1024x768 model.
bash scripts/nv12_run.sh --build-dir build \
  -m /path/to/yolov8s_1024x768.onnx -i assets/nv12/bus_1024x768.nv12 \
  --width 1024 --height 768 --warmup 1 --loops 3 \
  --output-dir results/quickstart-nv12
```

Use a new NV12 output directory on each run. Image/I420 results are `channel_0.jpg`; NV12 writes `detections.csv` and, with RGB enabled by default, `rgb.chw`, `rgb.png` and `detections.jpg`. The log confirms measured frame count and latency. Paths above are relative to the repository root.

## Test Existing Code

```bash
# Host input/data/operator checks; no model is required.
bash scripts/nv12_test.sh --build build

# Device preprocessing and synthetic postprocessing; no model is required.
bash scripts/test.sh --build build --module preprocess --output results/test-preprocess
bash scripts/test.sh --build build --module postprocess --output results/test-postprocess

# Full regression: a 640x640 COCO80 model and all four NV12 models are required.
bash scripts/test.sh --build build --model /path/to/yolov8s.onnx \
  --models /path/to/nv12-models --module all --output results/test-all
```

Full regression writes `report.md`, `checks.json` and per-case logs. Exit0 means the requested checks met their expectations; otherwise inspect the produced report. Choose a new `--output` directory on each run. For only the four NV12 models, use `bash scripts/nv12_test.sh --build build --models /path/to/nv12-models --device`. Module selection and manual commands: [verification guide](tools/validation/regression/README.md).

## Measure Performance

```bash
mkdir -p results/performance
bash scripts/benchmark.sh --demo rgb --model /path/to/yolov8s.onnx \
  --warmup 1 --loops 100 --csv results/performance/rgb.csv
bash scripts/nv12_benchmark.sh --build-dir build \
  -m /path/to/yolov8s_1024x768.onnx -i assets/nv12/bus_1024x768.nv12 \
  --width 1024 --height 768 --rgb-output off --csv results/performance/nv12.csv

# Four models, one warmup and 100 measured frames each; generates report.md.
python3 scripts/nv12_benchmark_models.py --build build --weights /path/to/nv12-models \
  --rgb-output off --output results/performance-four-models
```

General timing includes H2D, preprocessing, model, NMS, D2H and Host parsing. NV12 additionally separates H2D, fused engine (including preprocessing), NMS and D2H. Model build, warmup and file output are excluded. Keep RGB return and trace settings consistent when comparing runs.

## Integrate Into Your Application

After running the matching input demo, reuse the Pipeline API instead of the CLI:

1. Keep the source tree and use its CMake targets from your application.
2. Select the RPP device, initialize one pipeline per worker and warm it once.
3. Pass each frame to `runRgb`, `runI420` or `yolov8_nv12::Pipeline::run`; consume the returned detections/RGB.
4. Deploy the required libraries, NMS module, model and matching SDK.

[API and integration guide](docs/api/README.md) provides a complete CMake project, runnable NV12 code, BGR integration and buffer/lifetime rules. [Graph IR](demos/graph_ir/README.md) covers export and driver-only replay.

## Source Layout

| Path | Purpose |
|---|---|
| `demos/` | CLI entries: RGB, I420, NV12, shared CLI and Graph IR |
| `src/yolov8/` | Reusable Pipeline API, input/result types, labels and rendering |
| `rpp/` | Preprocessing, inference, postprocessing and graph construction |
| `rpp/postprocess/yolov8_rpp_nms/` | Project-owned NMS source and kernel module |
| `scripts/` | Build, run, test, benchmark and export commands |
| `tools/validation/` | Current verification sources and runners |
| `assets/` | Image, I420 and NV12 test fixtures |
| `docs/api/` | Integration examples and deployment dependencies |
| `third_party/argparse/` | CLI parser dependency |
| `weights/` | User-supplied local models |
| `build/`, `results/` | Generated binaries and test output |

General flow: `demos/common` → `YoloV8Pipeline` → RPP modules. The default CLI fuses preprocessing/YOLO/classic NMS/collect; separate execution is also available. NV12 uses fused preprocessing/YOLO/output conversion followed by same-stream project NMS. [Module architecture](rpp/README.md).

## NV12 Test Data And Models

Fixtures are under `assets/nv12/`; data hashes and model names are defined by `manifest.json`.

| NV12 frame | Visible size | Model file |
|---|---|---|
| `bus_1024x768.nv12` | 1024×768 | `yolov8s_1024x768.onnx` |
| `bus_1280x1024.nv12` | 1280×1024 | `yolov8s_1280x1024.onnx` |
| `bus_1920x1080.nv12` | 1920×1080 | `yolov8s_1920x1088.onnx` |
| `bus_2560x1440.nv12` | 2560×1440 | `yolov8s_2560x1440.onnx` |

1920×1080 is the visible frame size,1920×1088 the model tensor size; letterbox adds4 rows above/below. Sample images preserve aspect ratio. Test execution does not perform dataset-level mAP evaluation.

An export command for that model contract:

```bash
yolo export model=yolov8s.pt format=onnx imgsz=1088,1920 batch=1 opset=13 dynamic=False nms=False
```

Validate the chosen exporter/opset against the target SDK. Ultralytics `imgsz` uses height,width order.

## Further Reading

[Documentation](docs/README.md) · [Shared CLI options](demos/common/README.md) · [Trace](src/perf/README.md) · [Release notes](ReleaseNote.md)

---

<a id="chinese"></a>

# RPP加速YOLOv8

[English](#english) | [中文](#chinese)

![XDL Logo](docs/logo/logo_color_horizontal.png)

## 项目做什么

在RPP硬件上执行YOLOv8目标检测。输入为Host图片、I420或NV12帧；输出为原图坐标检测结果，可选保存标注图片或回传原尺寸RGB。颜色转换、前处理、模型推理和NMS均在设备执行。

| 输入 | 入口 | 前处理 | 详细说明 |
|---|---|---|---|
| 图片 | `scripts/run.sh --demo rgb` | OpenCV BGR转RGB、缩放、归一化 | [RGB](demos/rgb_image/README.md) |
| I420 | `scripts/run.sh --demo yuv` | Y/U/V转RGB、缩放、归一化 | [I420](demos/yuv_frame/README.md) |
| NV12 | `scripts/nv12_run.sh` | Y/UV转RGB、等比letterbox、归一化 | [NV12](demos/nv12/README.md) |
| 已导出的Graph IR | `yolov8_graph_ir_demo` | 回放导出时的处理图 | [Graph IR](demos/graph_ir/README.md) |

## 快速开始

需要Linux、CMake≥3.16.3、C++17、RPP CUDA工具链、`/usr/local/rpp`中配套的OpenRT/驱动文件及OpenCV core/imgproc/imgcodecs。Python验证使用NumPy/OpenCV/ONNX。设备执行前应已运行 `/usr/local/rpp/bin/rpp_server`；服务未运行时在另一终端启动，已有服务不重复启动。

提供静态batch1检测ONNX：FP32 NCHW `[1,3,H,W]`输入、`[1,4+classes,N]`或`[1,N,4+classes]`输出，无内置NMS。通用示例使用640×640 COCO80模型；NV12使用下方尺寸映射。源码不下载或分发模型。

```bash
bash scripts/build.sh --tests
```

脚本中的项目路径及相对模型/输入/输出参数统一以当前项目根目录为基准，不依赖调用目录；支持显式传入绝对路径。

`--tests`在build目录构建全部demo和验证目标。只构建demo时，可用 `--nv12`增加NV12入口；不加开关则构建RGB/I420、通用入口和Graph IR。

按输入选择运行命令：

```bash
# 图片：提供静态YOLOv8检测模型。
bash scripts/run.sh --demo rgb --model /path/to/yolov8s.onnx \
  --trace off --warmup 1 --loops 3 --output-dir results/quickstart-rgb

# I420：使用工程内1280×720测试帧。
bash scripts/run.sh --demo yuv --model /path/to/yolov8s.onnx \
  --trace off --warmup 1 --loops 3 --output-dir results/quickstart-i420

# NV12：此测试帧对应1024×768模型。
bash scripts/nv12_run.sh --build-dir build \
  -m /path/to/yolov8s_1024x768.onnx -i assets/nv12/bus_1024x768.nv12 \
  --width 1024 --height 768 --warmup 1 --loops 3 \
  --output-dir results/quickstart-nv12
```

每次NV12运行使用新的输出目录。图片/I420输出为 `channel_0.jpg`；NV12输出 `detections.csv`，默认开启RGB时还输出 `rgb.chw`、`rgb.png`及 `detections.jpg`。日志打印正式帧数和延迟。以上路径均以工程根目录为基准。

## 用现有代码做测试

```bash
# Host输入、数据和算子检查，不需要模型。
bash scripts/nv12_test.sh --build build

# 设备前处理和合成后处理验证，不需要模型。
bash scripts/test.sh --build build --module preprocess --output results/test-preprocess
bash scripts/test.sh --build build --module postprocess --output results/test-postprocess

# 完整回归：需要640×640 COCO80模型及全部四个NV12模型。
bash scripts/test.sh --build build --model /path/to/yolov8s.onnx \
  --models /path/to/nv12-models --module all --output results/test-all
```

完整回归输出 `report.md`、`checks.json`和各用例日志；退出0表示所选检查满足预期，否则以生成报告为准。每次使用新的--output目录。只验收四个NV12模型，可执行 `bash scripts/nv12_test.sh --build build --models /path/to/nv12-models --device`。模块选择和手动命令见[验证说明](tools/validation/regression/README.md)。

## 测量性能

```bash
mkdir -p results/performance
bash scripts/benchmark.sh --demo rgb --model /path/to/yolov8s.onnx \
  --warmup 1 --loops 100 --csv results/performance/rgb.csv
bash scripts/nv12_benchmark.sh --build-dir build \
  -m /path/to/yolov8s_1024x768.onnx -i assets/nv12/bus_1024x768.nv12 \
  --width 1024 --height 768 --rgb-output off --csv results/performance/nv12.csv

# 四模型各预热1次、正式100次，生成report.md。
python3 scripts/nv12_benchmark_models.py --build build --weights /path/to/nv12-models \
  --rgb-output off --output results/performance-four-models
```

通用计时包含H2D、前处理、模型、NMS、D2H和Host解析；NV12另打印H2D、融合engine（含前处理）、NMS和D2H。构建、预热和结果写盘不计入正式帧时间。比较性能时保持RGB回传与trace设置一致。

## 测试后如何集成

先用对应输入的demo跑通，再复用Pipeline接口接入业务程序：

1. 保持源码树完整，通过CMake复用已有库目标。
2. 选择RPP设备，每个工作线程初始化一个Pipeline并预热。
3. 逐帧调用runRgb、runI420或NV12 Pipeline::run，使用返回的检测结果/RGB。
4. 部署依赖库、NMS模块、模型及配套SDK。

[API与集成指南](docs/api/README.md)给出完整CMake、可运行NV12代码、BGR调用和缓冲区/生命周期说明。[Graph IR指南](demos/graph_ir/README.md)提供导图及仅驱动回放方式。

## 源码结构

| 路径 | 职责 |
|---|---|
| `demos/` | RGB、I420、NV12、共享CLI和Graph IR入口 |
| `src/yolov8/` | 可复用Pipeline API、输入/结果结构、类别表和绘图 |
| `rpp/` | 前处理、推理、后处理和构图 |
| `rpp/postprocess/yolov8_rpp_nms/` | 工程内NMS源码与kernel模块 |
| `scripts/` | 构建、运行、验证、性能和导图命令 |
| `tools/validation/` | 当前验证源码和执行器 |
| `assets/` | 图片、I420和NV12测试数据 |
| `docs/api/` | 集成示例和部署依赖 |
| `third_party/argparse/` | CLI解析依赖 |
| `weights/` | 用户自行提供的本地模型 |
| `build/`、`results/` | 生成的二进制和测试结果 |

通用链路：demos/common→YoloV8Pipeline→RPP模块；默认CLI融合前处理/YOLO/classic NMS/collect，也可独立执行。NV12使用前处理/YOLO/输出转换融合engine，再同stream调用工程内NMS。见[模块架构](rpp/README.md)。

## NV12测试数据和模型

数据位于assets/nv12，哈希与模型文件名以manifest.json为准。

| NV12测试帧 | 有效尺寸 | 模型文件 |
|---|---|---|
| `bus_1024x768.nv12` | 1024×768 | `yolov8s_1024x768.onnx` |
| `bus_1280x1024.nv12` | 1280×1024 | `yolov8s_1280x1024.onnx` |
| `bus_1920x1080.nv12` | 1920×1080 | `yolov8s_1920x1088.onnx` |
| `bus_2560x1440.nv12` | 2560×1440 | `yolov8s_2560x1440.onnx` |

1920×1080是有效帧尺寸，1920×1088是模型tensor尺寸；letterbox上下各补4行。样本按等比缩放生成。当前测试不执行带标注数据集mAP评估。

符合此模型契约的导出示例：

```bash
yolo export model=yolov8s.pt format=onnx imgsz=1088,1920 batch=1 opset=13 dynamic=False nms=False
```

导出工具与opset需针对目标SDK验证；Ultralytics的imgsz顺序为高、宽。

## 详细资料

[文档导航](docs/README.md) · [共享CLI参数](demos/common/README.md) · [Trace](src/perf/README.md) · [发布说明](ReleaseNote.md)
