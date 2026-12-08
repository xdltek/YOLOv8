<a id="english"></a>

# RPP-Accelerated YOLOv8 Application

Language switch: click [English](#english) or [中文](#chinese) to jump to the corresponding section.

![XDL Logo](docs/logo/logo_color_horizontal.png)

This repository is a C++ demo for running a YOLOv8 object detection model through OpenRT on RPP accelerator hardware.
It helps users quickly build the project, run inference with default settings, and reuse the source code for edge inference applications.

Branch `1.6.12` is qualified with SDK 1.6.12.1 for static COCO80 YOLOv8n/s/m/l/x detection at 640×640, 1280×1024, 1920×1088, and 2560×1440. See [Validated Models](#validated-models) for the exact contracts, performance data, and numerical boundaries.

**Table Of Contents**

- [Quick Start](#quick-start)
- [Repository Layout](#repository-layout)
- [Demo Guides](#demo-guides)
- [Documentation](#documentation)
- [Prerequisites](#prerequisites)
- [How to Build](#how-to-build)
- [How to Run](#how-to-run)
- [Direct Binary Usage](#direct-binary-usage)
- [Processing Workflow](#processing-workflow)
- [Key Source Files](#key-source-files)
- [Reusable Components](#reusable-components)
- [How to Adapt This Demo](#how-to-adapt-this-demo)
- [Known Limitations](#known-limitations)
- [Troubleshooting](#troubleshooting)
- [Validated Models](#validated-models)
- [Appendix: Export ONNX From a PT Model](#appendix-export-onnx-from-a-pt-model)

## Quick Start

Run from the repository root. Building does not require an ONNX model. This repository does not include or download model files; provide a supported model when running inference.

```shell
scripts/build.sh
scripts/run.sh --model /path/to/yolov8_model.onnx
```

Successful execution should print warmup-stable stage timing and FPS for the RGB and YUV demos, and generate rendered images under `build/output`.

The standard scripts are:

| Script | Purpose |
|---|---|
| `scripts/build.sh` | Cleans previous build outputs, configures CMake, and builds the project without downloading a model. |
| `scripts/run.sh` | Runs all demos by default, or one selected demo with configurable model, input, output, and loop count. |
| `scripts/benchmark.sh` | Runs all demos by default with repeated measured loops and saves a full log automatically. |

Common first checks:

```shell
scripts/run.sh --model /path/to/model.onnx --demo rgb
scripts/run.sh --model /path/to/model.onnx --demo yuv
scripts/benchmark.sh --model /path/to/model.onnx
```

`scripts/run.sh` resolves paths from the repository root and runs `rgb` and `yuv` serially unless one workload is selected. Each workload executable is a separate process and initializes its own in-memory execution plan. Pass the model through `-m/--model`; when that option is omitted, the script uses `weights/yolov8s.onnx` only if the user has placed that local file there. Reference inputs come from `build/assets`, and rendered images are written to `build/output`. If `/usr/local/rpp/bin/rpp_server` exists, the script ensures it is running before launch and writes its log to `build/logs/rpp_server.log`.

`scripts/benchmark.sh` saves the full console log to `build/logs/benchmark_<demo>_<timestamp>.log`.

## Repository Layout

### Application Architecture

```text
                         +-----------------------------+
                         | scripts/                    |
                         | build, run, and benchmark   |
                         +--------------+--------------+
                                        |
                    +-------------------+-------------------+
                    |                                       |
                    v                                       v
        +---------------------------+           +---------------------------+
        | demos/rgb_image           |           | demos/yuv_frame           |
        | RGB/BGR application entry |           | I420 application entry    |
        +-------------+-------------+           +-------------+-------------+
                      |                                       |
                      +-------------------+-------------------+
                                          |
                                          v
                         +----------------+----------------+
                         | src/yolov8/YoloV8Pipeline       |
                         | application composition and API |
                         +----------------+----------------+
                                          |
                                          |
                                          v
+-------------------------+    +-------------------------+    +-------------------------+
| rpp/preprocess          | -> | rpp/inference           | -> | rpp/postprocess         |
| H2D, padding bands,     |    | SRAM-planned 1/2/3      |    | class filter, selected  |
| resize/color, FP32 NCHW |    | in-memory BF16 stages   |    | DFL, opt_nms, D2H       |
+-------------------------+    +-------------------------+    +------------+------------+
                                                                          |
                                                                          v
                                                         +----------------+----------------+
                                                         | src/yolov8 visualization/report |
                                                         | draw, save, latency, and FPS     |
                                                         +---------------------------------+
```

### Directory Tree

```text
YOLOv8/
├── CMakeLists.txt                  # Root build definition
├── scripts/                        # Build, run, and benchmark commands
├── demos/
│   ├── rgb_image/                  # RGB/BGR executable and guide
│   └── yuv_frame/                  # I420 executable and guide
├── src/
│   ├── yolov8/                     # Pipeline, types, labels, drawing, reporting
│   ├── perf/                       # Optional Perfetto trace integration
│   └── utils/                      # Shared CLI, logging, and buffer helpers
├── rpp/
│   ├── preprocess/                 # RPP input preprocessing and kernels
│   ├── inference/                  # Model-independent OpenRT wrapper
│   └── postprocess/                # YOLOv8 decode, compact, and opt_nms
├── third_party/
│   ├── argparse/                   # Command-line parser dependency
│   └── rpp_nms_opt/                # Project-local optimized NMS implementation
├── tools/validation/               # Model-contract and numerical checks
├── assets/                         # Sample RGB image and I420 frame
├── weights/                        # Optional local models; ignored by Git
├── docs/                           # Public API and design documentation
├── README.md                       # Build, run, integration, and validation guide
└── ReleaseNote.md                  # Release history and validation changes
```

The repository does not distribute or track ONNX models. Building never downloads or verifies a model. Pass an external file with `-m/--model`, or optionally place a local `weights/yolov8s.onnx` for the script fallback. Detailed module contracts are documented under [`rpp/`](rpp/README.md), [`src/yolov8/`](src/yolov8/README.md), and the two workload guides.

## Demo Guides

The root README explains the shared build and architecture. Each executable has its own guide with its input format, command-line options, workflow, and expected output:

- [RGB image demo](demos/rgb_image/README.md): RGB/BGR image demo guide.
- [I420 YUV frame demo](demos/yuv_frame/README.md): I420 YUV frame demo guide.

## Documentation

- [Project documentation](docs/README.md): public documentation entry.
- [API documentation](docs/api/README.md): reusable API index.
- [RPP acceleration modules](rpp/README.md): RPP module guide.
- [Performance trace helper](src/perf/README.md): perf trace guide.
- [Release notes](ReleaseNote.md): project release notes.

## Prerequisites

Before building this demo, make sure the following dependencies are available:

- Linux development environment
- CMake `>= 3.16.3`
- A compiler with C++17 support
- OpenCV with the components required by this project
- OpenRT installed under `/usr/local/rpp`
- Runtime libraries required by the target RPP accelerator card environment

If your OpenRT installation path is different, update the corresponding path settings in `CMakeLists.txt`.

## How to Build

Run the following command from the repository root:

```shell
scripts/build.sh
```

The build does not require, download, or verify an ONNX model. A supported model is required only when running inference or a benchmark.

After the build completes successfully, the executables should be available at:

```shell
build/bin/yolov8_rgb_image_demo
build/bin/yolov8_yuv_frame_demo
```

Build outputs are grouped as:

```text
build/bin/      demo executables
build/lib/      libyolov8_core.so, librpp_inference.so, librpp_yolo_preprocess.so, librpp_yolov8_postprocess.so, and helper libraries
build/assets/   copied sample inputs
build/output/   rendered detection images
build/trace/    optional rpp_perf traces
build/logs/     script and benchmark logs
```

## How to Run

Run demos from the repository root after building the project. The release package does not contain an ONNX model. Use `-m/--model`, or locally place the optional fallback at `weights/yolov8s.onnx`.

```shell
scripts/run.sh --model /path/to/model.onnx
```

By default, `scripts/run.sh` runs the RGB and YUV demos serially. Use `--demo rgb` or `--demo yuv` when running a single demo or passing a custom input/output path.

Benchmark runs require the same explicit model selection:

```shell
scripts/benchmark.sh --model /path/to/model.onnx
scripts/benchmark.sh --model /path/to/model.onnx --demo rgb --loop 20
scripts/benchmark.sh --model /path/to/model.onnx --demo yuv --loop 20
```

Each script supports `-h` and `--help`.

Use `--bf16-input` with either script to test an in-memory BF16 input binding on
SDK 1.6.12.1. Preprocessing writes a two-byte NCHW element directly to the
inference input buffer. FP32 is the default input binding. The three-engine
SRAM plan automatically uses FP32 even when BF16 input is requested. OpenRT
uses BF16 inference in both modes.

The preprocessing SRAM plan uses the decoded source size and the engine's
input dimensions and dtype. For aligned I420 outputs, one kernel generates all
three RGB planes. If the full tensor exceeds 22 MiB together with the source,
the kernel writes a band of rows per plane and one pitched copy places the band
in the NCHW input buffer. Exact 2× enlargement reuses one color conversion for
each 2×2 output block. RGB uses channel partitioning when the full tensor
exceeds the budget. The benchmark sources are 1023×687 RGB and 1280×720 I420.

## Direct Binary Usage

The scripts are the recommended first-use entry point because they resolve paths, protect the `rpp_server` startup flow, and keep SDK-generated temporary files inside the build directory. To run the binaries directly, use the build directory as the working directory:

```shell
cd build

bin/yolov8_rgb_image_demo \
  -m /path/to/yolov8_model.onnx \
  -i assets/test.jpg \
  -o output/output_rgb.jpg \
  -l 1

bin/yolov8_yuv_frame_demo \
  -m /path/to/yolov8_model.onnx \
  -i assets/test_0.yuv \
  --yuv-width 1280 \
  --yuv-height 720 \
  -o output/output_yuv.jpg \
  -l 1
```

When running binaries directly, make sure `rpp_server` is already running if the installed RPP environment requires it.

### In-Memory OpenRT Engine

At process startup, the application parses the complete original ONNX graph and builds its BF16 execution plan in memory. Profiles whose planned frontier and planar-output footprint is within the validated SRAM and numerical gates use one engine. Wider profiles use two device-connected engines; profiles whose later backbone peak also exceeds the planning gate use three. The complete live DAG frontier is retained in device DDR, and each frontier tensor is exposed through bounded BF16 bindings. The initialized engine set remains resident in the `YoloV8Pipeline` instance and is reused for every frame processed by that instance. The customer ONNX file is not rewritten, and no persistent engine file is required or generated.

Engine construction is excluded from the reported per-frame latency. Production integrations should initialize one long-lived pipeline and submit frames to it continuously instead of recreating the pipeline for every frame.

For full command-line options and expected output, see the per-demo guides:

- [RGB image demo](demos/rgb_image/README.md): RGB/BGR image demo guide.
- [I420 YUV frame demo](demos/yuv_frame/README.md): I420 YUV frame demo guide.

## Processing Workflow

```text
+---------------------------+       +---------------------------+
| demos/rgb_image/main.cpp  |       | demos/yuv_frame/main.cpp  |
| Decode RGB/BGR image      |       | Read packed I420 frame    |
+-------------+-------------+       +-------------+-------------+
              |                                   |
              +-----------------+-----------------+
                                |
                                v
              +-----------------------------------+
              | src/yolov8/YoloV8Pipeline        |
              | Init once; warmup once; run loops|
              +-----------------+-----------------+
                                |
                                v
              +-----------------------------------+
              | rpp/preprocess/RppYoloPreprocessor|
              | one H2D to DDR -> DDR to SRAM     |
              | -> padding bands + resize/color   |
              | -> normalize -> NCHW input buffer |
              +-----------------+-----------------+
                                |
                                v
              +-----------------------------------+
              | rpp/inference/RppInferEngine      |
              | Build SRAM-planned BF16 execution |
              | one, two, or three device engines |
              +-----------------+-----------------+
                                |
                                v
              +-----------------------------------+
              | rpp/postprocess/                  |
              | YoloV8Postprocessor               |
              | class filter -> stable index scan |
              | -> selected-only DFL/row pack     |
              | -> opt_nms -> restore/compact     |
              +-----------------+-----------------+
                                |
                                v
              +-----------------------------------+
              | One compact result D2H            |
              | Draw, save, and report latency/FPS|
              +-----------------------------------+
```

Each measured frame follows one fixed host/device transfer path:

```text
Host input -- one H2D --> device DDR -> RPP preprocess in SRAM -> OpenRT SRAM-planned inference -> RPP postprocess/opt_nms -- one compact D2H --> Host detections
```

## Key Source Files

- `src/yolov8/yolo_pipeline.h` and `src/yolov8/yolo_pipeline.cpp`
  Reusable YOLOv8 application pipeline.
- `src/yolov8/detection_types.h`
  Shared detection, letterbox, config, and timing data structures.
- `src/yolov8/labels.cpp`
  Embedded COCO 80-class labels.
- `src/yolov8/visualization.cpp`
  Detection drawing and image output helpers.
- `rpp/inference/rpp_infer_engine.h`
  Model-agnostic OpenRT inference wrapper.
- `rpp/preprocess/rpp_yolo_preprocessor.h`
  RGB/BGR and I420 input preprocessing wrapper.
- `rpp/postprocess/rpp_yolov8_postprocessor.h`
  SRAM-bounded YOLOv8 DFL decode, candidate compaction, project-local `opt_nms`, and compact result generation.

## Reusable Components

- `YoloV8Pipeline`
  Application-facing pipeline for RGB/BGR image and packed I420 frame input.
- `RppInferEngine`
  Generic OpenRT ONNX inference wrapper.
- `RppYoloPreprocessor`
  RPP preprocessing wrapper for resize, letterbox, color conversion, and normalization.
- `YoloV8Postprocessor`
  YOLOv8 decode, filtering, and NMS result conversion.
- `PerfTraceSession`
  Optional trace session helper for perf-enabled builds.

## How to Adapt This Demo

For a new YOLOv8-style application:

1. Keep the standard build/run scripts as the outer entry points.
2. Pass the external ONNX model path with `--model`.
3. Confirm the model output layout is compatible with `YoloV8Postprocessor`.
4. Add input-specific loading code in a demo executable if RGB/BGR image or I420 frame input is not enough.
5. Keep model labels, visualization, and reporting in `src/yolov8/` or the demo layer, not inside the generic inference wrapper.

## Known Limitations

- Release qualification covers the static COCO80 detection contracts listed under [Validated Models](#validated-models). Dynamic shapes, non-detection tasks, custom-class heads, and unlisted resolutions require separate validation.
- Supported output heads contain four pixel-space `xywh` channels followed by class scores, without embedded NMS.
- The repository does not distribute, download, or verify ONNX model files.
- BF16 inference can move low-confidence detections across the configured `0.25` threshold. See [Validated Models](#validated-models) for the sample regression checks. Dataset-level accuracy equivalence requires an mAP evaluation.
- Reported performance is reference validation data. Revalidate it on the target hardware and software stack.

## Troubleshooting

- If no model is present, rerun with `scripts/run.sh --model /path/to/model.onnx` or the equivalent benchmark option.
- If the demo executable is missing, build first with `scripts/build.sh`.
- If the model is rejected, verify that its static input/output shapes match the contracts documented below and that embedded NMS is disabled.
- If the selected build directory was produced by another CMake generator, rerun `scripts/build.sh --build-dir <dir>`; the script cleans only generated build outputs.
- If the installed environment requires `rpp_server`, inspect `<build-dir>/logs/rpp_server.log` after a launch failure.

## Validated Models

### SDK 1.6.12.1 validation matrix

Validation covers static, simplified COCO80 YOLOv8n/s/m/l/x detection models at four fixed input resolutions. The 640×640 profile uses the integrated detection output. Larger profiles expose regression and class planes from three scales for RPP candidate filtering, DFL decode, packing, and project-local `opt_nms`. Split heads generate result records from the selected indices after NMS.

| Model family | Input tensor | ONNX output | RGB | I420 |
|---|---|---|:---:|:---:|
| YOLOv8n/s/m/l/x | `[1,3,640,640]` | `[1,84,8400]` | PASS | PASS |
| YOLOv8n/s/m/l/x | `[1,3,1024,1280]` | `[1,84,26880]` | PASS | PASS |
| YOLOv8n/s/m/l/x | `[1,3,1088,1920]` | `[1,84,42840]` | PASS | PASS |
| YOLOv8n/s/m/l/x | `[1,3,1440,2560]` | `[1,84,75600]` | PASS | PASS |

All 20 models passed on both RGB and I420, for 40 workload combinations. Model input tensors, raw inference outputs, detection JSON, and rendered images were byte-identical to the OpenRT baseline before this postprocessing optimization. Replaying fixed inference tensors also confirmed identical classes, confidence scores, box coordinates, and output order. The equivalence check covers the supplied samples. Dataset-level mAP requires separate evaluation. Both builds returned zero detections for YOLOv8m 2560×1440 I420.

Measurements use SDK 1.6.12.1 with the RPP clock at 920 MHz, the default FP32 input binding, BF16 OpenRT inference, and Perfetto disabled. The decoded RGB sample is 1023×687 and the I420 sample is 1280×720. Each result is the average of 20 measured frames after one full-pipeline warmup.

#### SDK 1.6.12.1 RGB performance

| Model | Preprocess | OpenRT inference | Postprocess | End-to-end | End-to-end FPS | OpenRT model FPS | Accelerator compute FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n 640×640 | 0.488 ms | 3.326 ms | 2.389 ms | 8.741 ms | 114.410 | 300.661 | 161.212 |
| YOLOv8s 640×640 | 0.492 ms | 5.118 ms | 2.467 ms | 10.635 ms | 94.033 | 195.402 | 123.808 |
| YOLOv8m 640×640 | 0.492 ms | 13.730 ms | 2.725 ms | 19.742 ms | 50.653 | 72.832 | 59.004 |
| YOLOv8l 640×640 | 0.495 ms | 23.677 ms | 2.733 ms | 29.677 ms | 33.696 | 42.235 | 37.168 |
| YOLOv8x 640×640 | 0.485 ms | 39.367 ms | 2.728 ms | 45.320 ms | 22.065 | 25.402 | 23.486 |
| YOLOv8n 1280×1024 | 0.961 ms | 9.513 ms | 4.173 ms | 17.158 ms | 58.280 | 105.116 | 68.273 |
| YOLOv8s 1280×1024 | 0.957 ms | 19.316 ms | 4.339 ms | 27.367 ms | 36.540 | 51.769 | 40.631 |
| YOLOv8m 1280×1024 | 0.960 ms | 48.940 ms | 4.466 ms | 57.126 ms | 17.505 | 20.433 | 18.394 |
| YOLOv8l 1280×1024 | 0.963 ms | 80.700 ms | 4.467 ms | 88.905 ms | 11.248 | 12.392 | 11.610 |
| YOLOv8x 1280×1024 | 0.967 ms | 133.433 ms | 4.494 ms | 141.646 ms | 7.060 | 7.494 | 7.200 |
| YOLOv8n 1920×1088 | 2.988 ms | 16.473 ms | 4.986 ms | 27.140 ms | 36.846 | 60.704 | 40.903 |
| YOLOv8s 1920×1088 | 2.989 ms | 30.734 ms | 5.024 ms | 41.528 ms | 24.080 | 32.537 | 25.808 |
| YOLOv8m 1920×1088 | 2.986 ms | 79.754 ms | 5.175 ms | 90.754 ms | 11.019 | 12.539 | 11.375 |
| YOLOv8l 1920×1088 | 2.984 ms | 136.589 ms | 5.227 ms | 147.635 ms | 6.773 | 7.321 | 6.906 |
| YOLOv8x 1920×1088 | 2.994 ms | 224.611 ms | 5.148 ms | 235.601 ms | 4.244 | 4.452 | 4.296 |
| YOLOv8n 2560×1440 | 4.737 ms | 33.461 ms | 6.480 ms | 47.546 ms | 21.032 | 29.885 | 22.382 |
| YOLOv8s 2560×1440 | 4.741 ms | 61.738 ms | 6.690 ms | 75.983 ms | 13.161 | 16.198 | 13.667 |
| YOLOv8m 2560×1440 | 4.742 ms | 154.071 ms | 6.692 ms | 168.332 ms | 5.941 | 6.491 | 6.042 |
| YOLOv8l 2560×1440 | 4.734 ms | 253.405 ms | 6.532 ms | 267.527 ms | 3.738 | 3.946 | 3.778 |
| YOLOv8x 2560×1440 | 4.750 ms | 411.610 ms | 6.507 ms | 425.773 ms | 2.349 | 2.429 | 2.365 |

#### SDK 1.6.12.1 I420 performance

| Model | Preprocess | OpenRT inference | Postprocess | End-to-end | End-to-end FPS | OpenRT model FPS | Accelerator compute FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n 640×640 | 0.672 ms | 3.278 ms | 2.400 ms | 8.477 ms | 117.968 | 305.027 | 157.480 |
| YOLOv8s 640×640 | 0.673 ms | 5.105 ms | 2.497 ms | 10.269 ms | 97.378 | 195.900 | 120.861 |
| YOLOv8m 640×640 | 0.672 ms | 13.529 ms | 2.691 ms | 19.154 ms | 52.207 | 73.916 | 59.200 |
| YOLOv8l 640×640 | 0.676 ms | 23.579 ms | 2.783 ms | 29.307 ms | 34.121 | 42.410 | 36.984 |
| YOLOv8x 640×640 | 0.670 ms | 39.246 ms | 2.692 ms | 44.897 ms | 22.273 | 25.480 | 23.470 |
| YOLOv8n 1280×1024 | 1.167 ms | 9.432 ms | 4.205 ms | 16.891 ms | 59.205 | 106.016 | 67.545 |
| YOLOv8s 1280×1024 | 1.171 ms | 19.111 ms | 4.253 ms | 26.852 ms | 37.241 | 52.326 | 40.758 |
| YOLOv8m 1280×1024 | 1.168 ms | 48.742 ms | 4.212 ms | 56.321 ms | 17.756 | 20.516 | 18.477 |
| YOLOv8l 1280×1024 | 1.167 ms | 80.494 ms | 4.318 ms | 88.206 ms | 11.337 | 12.423 | 11.631 |
| YOLOv8x 1280×1024 | 1.159 ms | 133.057 ms | 4.405 ms | 140.847 ms | 7.100 | 7.516 | 7.214 |
| YOLOv8n 1920×1088 | 3.186 ms | 16.389 ms | 5.066 ms | 26.888 ms | 37.191 | 61.015 | 40.583 |
| YOLOv8s 1920×1088 | 3.190 ms | 30.640 ms | 5.068 ms | 41.149 ms | 24.302 | 32.637 | 25.708 |
| YOLOv8m 1920×1088 | 3.188 ms | 79.705 ms | 5.152 ms | 90.288 ms | 11.076 | 12.546 | 11.358 |
| YOLOv8l 1920×1088 | 3.186 ms | 136.265 ms | 5.193 ms | 146.881 ms | 6.808 | 7.339 | 6.914 |
| YOLOv8x 1920×1088 | 3.184 ms | 224.242 ms | 5.254 ms | 234.894 ms | 4.257 | 4.459 | 4.298 |
| YOLOv8n 2560×1440 | 2.566 ms | 33.353 ms | 6.684 ms | 44.891 ms | 22.276 | 29.982 | 23.473 |
| YOLOv8s 2560×1440 | 2.577 ms | 61.622 ms | 6.351 ms | 72.912 ms | 13.715 | 16.228 | 14.174 |
| YOLOv8m 2560×1440 | 2.573 ms | 154.092 ms | 6.291 ms | 165.235 ms | 6.052 | 6.490 | 6.137 |
| YOLOv8l 2560×1440 | 2.564 ms | 252.715 ms | 6.433 ms | 264.086 ms | 3.787 | 3.957 | 3.821 |
| YOLOv8x 2560×1440 | 2.563 ms | 411.270 ms | 6.550 ms | 422.689 ms | 2.366 | 2.431 | 2.379 |

End-to-end timing spans input transfer through host result parsing, including H2D, preprocessing, inference, postprocessing, compact-result D2H, and runtime overhead. Engine construction and visualization run outside the timed interval. OpenRT model FPS uses inference time. Accelerator compute FPS uses the sum of preprocessing, inference, and postprocessing.

## Appendix: Export ONNX From a PT Model

### Export requirements

Export a YOLOv8 **detection** model with the following contract:

| Setting | Required value |
|---|---|
| Input | FP32 NCHW `[1,3,H,W]`; release-qualified at 640×640, 1280×1024, 1920×1088, and 2560×1440 |
| Output | FP32 `[1,4+classes,N]` or `[1,N,4+classes]` |
| Batch size | `1` |
| Input dimensions | Static |
| ONNX opset | `18` for the qualified model matrix |
| Graph simplification | Enabled |
| Embedded NMS | Disabled; this application performs fused RPP NMS |

> **Important:** Do not export with `dynamic=True` or `nms=True`. Classification, segmentation, pose, oriented-box, and end-to-end NMS outputs use different contracts and require separate postprocessing.

### Install Ultralytics and export

The following procedure mirrors the YOLOv5 export workflow and works for official or custom-trained YOLOv8 `.pt` detection weights:

```bash
git clone https://github.com/ultralytics/ultralytics.git
cd ultralytics
python3 -m pip install -e .
python3 -m pip install onnx onnxruntime onnxslim

yolo export \
  model=yolov8n.pt \
  format=onnx \
  imgsz=640 \
  batch=1 \
  opset=18 \
  dynamic=False \
  simplify=True \
  nms=False
```

Replace `yolov8n.pt` with `yolov8s.pt`, `yolov8m.pt`, `yolov8l.pt`, `yolov8x.pt`, or the path to a custom-trained detection checkpoint. Ultralytics writes the ONNX file beside the PT model. The file can remain outside this repository.

### Why this differs from YOLOv5

The README structure follows the YOLOv5 application, but the upstream exporters are model-family specific. Classic YOLOv5 uses `python export.py --include onnx`; YOLOv8 uses the Ultralytics `yolo export` interface. For YOLOv8, `yolo export` is preferred because it applies the current YOLOv8-specific export logic and options. Do not run a YOLOv8 checkpoint through the YOLOv5 `export.py` script. For a reproducible release, pin the Ultralytics tag or commit used for export instead of relying on an unversioned latest checkout.

### Verify the exported contract

Run the ONNX checker and print the external tensor shapes before using the model:

```bash
python3 - <<'PY'
import onnx

path = "/path/to/yolov8n.onnx"
model = onnx.load(path, load_external_data=False)
onnx.checker.check_model(model)

def shape(value):
    return [dimension.dim_value or dimension.dim_param for dimension in value.type.tensor_type.shape.dim]

print("inputs:", [(value.name, shape(value)) for value in model.graph.input])
print("outputs:", [(value.name, shape(value)) for value in model.graph.output])
print("ONNX check: PASS")
PY
```

For a standard COCO model, the output contains four pixel-space `xywh` channels followed by 80 class-score channels. Ultralytics uses height followed by width for a two-value `imgsz`:

| Display resolution (W×H) | Export argument | Input tensor | Output tensor |
|---|---|---|---|
| 640×640 | `imgsz=640` | `[1,3,640,640]` | `[1,84,8400]` |
| 1280×1024 | `imgsz=1024,1280` | `[1,3,1024,1280]` | `[1,84,26880]` |
| 1920×1088 | `imgsz=1088,1920` | `[1,3,1088,1920]` | `[1,84,42840]` |
| 2560×1440 | `imgsz=1440,2560` | `[1,3,1440,2560]` | `[1,84,75600]` |

Custom-class detection heads use `[1,4+classes,N]`, but require separate release validation. COCO class names are displayed automatically.

Run the exported model with:

```bash
scripts/run.sh \
  --demo rgb \
  --model /path/to/yolov8n.onnx
```

---

<a id="chinese"></a>

# RPP 加速 YOLOv8 应用

语言切换：点击 [English](#english) 或 [中文](#chinese) 跳转到对应语言章节。

![XDL Logo](docs/logo/logo_color_horizontal.png)

本仓库是一个 C++ YOLOv8 目标检测 demo，通过 OpenRT 在 RPP 加速器硬件上运行。它用于帮助用户快速构建工程、使用默认配置运行推理，并复用源码开发边缘推理应用。

`1.6.12` 分支已在 SDK 1.6.12.1 上完成资格验证，支持 640×640、1280×1024、1920×1088 和 2560×1440 下的静态 COCO80 YOLOv8n/s/m/l/x 检测模型。准确的模型契约、性能数据和数值边界见[已验证模型](#已验证模型)。

**目录**

- [快速开始](#快速开始)
- [仓库结构](#仓库结构)
- [Demo 指南](#demo-指南)
- [文档导航](#文档导航)
- [环境依赖](#环境依赖)
- [如何构建](#如何构建)
- [如何运行](#如何运行)
- [直接执行二进制](#直接执行二进制)
- [处理流程](#处理流程)
- [关键源码](#关键源码)
- [可复用组件](#可复用组件)
- [如何适配此 Demo](#如何适配此-demo)
- [已知限制](#已知限制)
- [故障排查](#故障排查)
- [已验证模型](#已验证模型)
- [附录：从 PT 模型导出 ONNX](#附录从-pt-模型导出-onnx)

## 快速开始

从仓库根目录执行。编译不需要 ONNX 模型。本仓库不包含也不会下载模型文件；运行推理时需提供受支持的模型。

```shell
scripts/build.sh
scripts/run.sh --model /path/to/yolov8_model.onnx
```

执行成功后，应打印 RGB 和 YUV demo 的阶段耗时与 FPS，并在 `build/output` 下生成绘制后的图片。

标准脚本如下：

| 脚本 | 用途 |
|---|---|
| `scripts/build.sh` | 清理旧构建产物、配置 CMake 并构建工程，不下载模型。 |
| `scripts/run.sh` | 默认运行全部 demo，也可选择单个 demo 并配置模型、输入、输出和 loop 次数。 |
| `scripts/benchmark.sh` | 默认对全部 demo 执行多轮测量，并自动保存完整日志。 |

常用首次检查：

```shell
scripts/run.sh --model /path/to/model.onnx --demo rgb
scripts/run.sh --model /path/to/model.onnx --demo yuv
scripts/benchmark.sh --model /path/to/model.onnx
```

`scripts/run.sh` 会从仓库根目录解析路径；未显式选择 workload 时会串行运行 `rgb` 和 `yuv`。两个 workload 可执行程序是独立进程，各自初始化自己的内存执行计划。通常通过 `-m/--model` 指定模型；省略该参数时，仅当用户已自行放置 `weights/yolov8s.onnx`，脚本才使用该本地 fallback。参考输入从 `build/assets` 读取，绘制结果写入 `build/output`。如果存在 `/usr/local/rpp/bin/rpp_server`，脚本会在启动前确保服务运行，并把日志写入 `build/logs/rpp_server.log`。

`scripts/benchmark.sh` 会把完整控制台日志保存到 `build/logs/benchmark_<demo>_<timestamp>.log`。

## 仓库结构

### 应用结构框图

```text
                         +-----------------------------+
                         | scripts/                    |
                         | 编译、运行和性能测试入口    |
                         +--------------+--------------+
                                        |
                    +-------------------+-------------------+
                    |                                       |
                    v                                       v
        +---------------------------+           +---------------------------+
        | demos/rgb_image           |           | demos/yuv_frame           |
        | RGB/BGR 应用入口          |           | I420 应用入口             |
        +-------------+-------------+           +-------------+-------------+
                      |                                       |
                      +-------------------+-------------------+
                                          |
                                          v
                         +----------------+----------------+
                         | src/yolov8/YoloV8Pipeline       |
                         | 应用组装与可复用 API            |
                         +----------------+----------------+
                                          |
                                          |
                                          v
+-------------------------+    +-------------------------+    +-------------------------+
| rpp/preprocess          | -> | rpp/inference           | -> | rpp/postprocess         |
| H2D、padding 区域清零、 |    | SRAM 规划的 1/2/3 engine|    | 类别筛选、命中候选 DFL、|
| 缩放/颜色转换、FP32 NCHW|    | 内存常驻 BF16 engine    |    | opt_nms、紧凑结果 D2H   |
+-------------------------+    +-------------------------+    +------------+------------+
                                                                          |
                                                                          v
                                                         +----------------+----------------+
                                                         | src/yolov8 可视化与性能报告     |
                                                         | 绘制、保存、延迟和 FPS          |
                                                         +---------------------------------+
```

### 目录结构

```text
YOLOv8/
├── CMakeLists.txt                  # 根构建配置
├── scripts/                        # 编译、运行和 benchmark 命令
├── demos/
│   ├── rgb_image/                  # RGB/BGR 可执行程序和指南
│   └── yuv_frame/                  # I420 可执行程序和指南
├── src/
│   ├── yolov8/                     # Pipeline、类型、标签、绘制和报告
│   ├── perf/                       # 可选 Perfetto trace 集成
│   └── utils/                      # CLI、日志和 buffer 公共工具
├── rpp/
│   ├── preprocess/                 # RPP 输入前处理及 kernel
│   ├── inference/                  # 模型无关 OpenRT 封装
│   └── postprocess/                # YOLOv8 解码、压缩和 opt_nms
├── third_party/
│   ├── argparse/                   # 命令行解析依赖
│   └── rpp_nms_opt/                # 工程内置优化 NMS 实现
├── tools/validation/               # 模型契约和数值验证工具
├── assets/                         # RGB 示例图片和 I420 示例帧
├── weights/                        # 可选本地模型，Git 默认忽略
├── docs/                           # API、设计和性能文档
├── README.md                       # 编译、运行、集成和验证指南
└── ReleaseNote.md                  # 发布历史和验证变更
```

仓库不发布或跟踪 ONNX 模型，编译过程不会下载或校验模型。运行时通过 `-m/--model` 指定外部文件；也可以自行放置本地 `weights/yolov8s.onnx` 作为脚本 fallback。模块详细契约见 [`rpp/`](rpp/README.md)、[`src/yolov8/`](src/yolov8/README.md) 和两个 workload 指南。

## Demo 指南

根 README 说明共享构建方式和整体架构。每个可执行 demo 都有自己的说明，包含输入格式、命令行选项、执行流程和预期输出：

- [RGB 图片 demo](demos/rgb_image/README.md)：RGB/BGR 图片 demo 指南。
- [I420 YUV 帧 demo](demos/yuv_frame/README.md)：I420 YUV 帧 demo 指南。

## 文档导航

- [项目文档](docs/README.md)：公开文档入口。
- [API 文档](docs/api/README.md)：可复用 API 索引。
- [RPP 加速模块](rpp/README.md)：RPP 模块指南。
- [性能 trace 辅助模块](src/perf/README.md)：perf trace 指南。
- [发布说明](ReleaseNote.md)：项目发布说明。

## 环境依赖

构建前请确认环境中具备：

- Linux 开发环境
- CMake `>= 3.16.3`
- 支持 C++17 的编译器
- 工程所需 OpenCV 组件
- OpenRT 安装在 `/usr/local/rpp`
- 目标 RPP 加速卡环境所需运行时库

如果 OpenRT 安装路径不同，请更新 `CMakeLists.txt` 中的对应路径配置。

## 如何构建

从仓库根目录执行：

```shell
scripts/build.sh
```

编译不需要、不会下载、也不会校验 ONNX 模型。只有执行推理或 benchmark 时才需要提供受支持的模型。

构建成功后，可执行文件位于：

```shell
build/bin/yolov8_rgb_image_demo
build/bin/yolov8_yuv_frame_demo
```

构建产物分组如下：

```text
build/bin/      demo 可执行文件
build/lib/      libyolov8_core.so、librpp_inference.so、librpp_yolo_preprocess.so、librpp_yolov8_postprocess.so 以及辅助库
build/assets/   复制后的示例输入
build/output/   绘制后的检测图片
build/trace/    可选 rpp_perf trace
build/logs/     脚本和 benchmark 日志
```

## 如何运行

构建完成后，从仓库根目录运行 demo。发布包不包含 ONNX 模型；可以使用 `-m/--model`，或自行把可选 fallback 放到 `weights/yolov8s.onnx`。

SDK 1.6.12.1 下，两种脚本都可通过 `--bf16-input` 测试内存中的 BF16 输入绑定。前处理直接写出每元素两字节的 NCHW 张量。默认输入绑定为 FP32。三段引擎 SRAM 方案收到 BF16 输入请求时会自动使用 FP32。两种模式的 OpenRT 推理均使用 BF16。

前处理按解码后的源帧尺寸、引擎输入尺寸和数据类型规划 SRAM。对满足对齐要求的 I420 输出，一个 kernel 同时生成三个 RGB 平面。如果源帧加完整输出张量超出 22 MiB，则按行分块，每块通过一次带步长的拷贝写入 NCHW 输入缓冲区。恰好放大 2 倍时，2×2 输出像素共用一次颜色转换。RGB 的完整张量超出预算时按通道处理。基准测试使用 1023×687 RGB 和 1280×720 I420。

```shell
scripts/run.sh --model /path/to/model.onnx
```

默认情况下，`scripts/run.sh` 串行运行 RGB 和 YUV demo。需要单独运行一个 demo 或传入自定义输入/输出路径时，使用 `--demo rgb` 或 `--demo yuv`。

Benchmark 同样需要显式指定模型：

```shell
scripts/benchmark.sh --model /path/to/model.onnx
scripts/benchmark.sh --model /path/to/model.onnx --demo rgb --loop 20
scripts/benchmark.sh --model /path/to/model.onnx --demo yuv --loop 20
```

每个脚本都支持 `-h` 和 `--help`。

## 直接执行二进制

推荐首次使用标准脚本，因为脚本会解析路径、处理 `rpp_server` 启动流程，并将 SDK 生成的临时文件限制在构建目录。需要直接执行二进制时，请以构建目录作为工作目录：

```shell
cd build

bin/yolov8_rgb_image_demo \
  -m /path/to/yolov8_model.onnx \
  -i assets/test.jpg \
  -o output/output_rgb.jpg \
  -l 1

bin/yolov8_yuv_frame_demo \
  -m /path/to/yolov8_model.onnx \
  -i assets/test_0.yuv \
  --yuv-width 1280 \
  --yuv-height 720 \
  -o output/output_yuv.jpg \
  -l 1
```

如果直接运行二进制，请确认当前 RPP 环境需要的 `rpp_server` 已经启动。

### 内存常驻 OpenRT Engine

应用在进程启动时解析完整原生 ONNX 图，并在内存中构建 BF16 执行计划。经规划的 frontier 与 planar 输出满足 SRAM 和数值门槛时使用单 engine；较宽的 profile 使用两个 device engine；后续 backbone 峰值仍超过规划门槛时使用三个。完整的活跃 DAG frontier 保留在 device DDR，每个 frontier tensor 通过有界 BF16 binding 暴露。初始化后的 engine 集合常驻于 `YoloV8Pipeline` 实例，并被该实例处理的所有帧持续复用。应用不会改写客户 ONNX，也不需要或生成持久化 engine 文件。

报告的单帧延迟不包含 engine 构建时间。生产集成应初始化一个长生命周期 pipeline 并持续向其提交帧，避免为每一帧重新创建 pipeline。

完整命令行选项和预期输出见 demo 级文档：

- [RGB 图片 demo](demos/rgb_image/README.md)：RGB/BGR 图片 demo 指南。
- [I420 YUV 帧 demo](demos/yuv_frame/README.md)：I420 YUV 帧 demo 指南。

## 处理流程

```text
+---------------------------+       +---------------------------+
| demos/rgb_image/main.cpp  |       | demos/yuv_frame/main.cpp  |
| 解码 RGB/BGR 图片         |       | 读取 packed I420 帧       |
+-------------+-------------+       +-------------+-------------+
              |                                   |
              +-----------------+-----------------+
                                |
                                v
              +-----------------------------------+
              | src/yolov8/YoloV8Pipeline        |
              | 初始化一次、warmup 一次、循环执行|
              +-----------------+-----------------+
                                |
                                v
              +-----------------------------------+
              | rpp/preprocess/RppYoloPreprocessor|
              | 一次 H2D 到 DDR -> DDR 到 SRAM   |
              | -> padding 区域清零 + 缩放/转换  |
              | -> 归一化 -> NCHW 输入 binding    |
              +-----------------+-----------------+
                                |
                                v
              +-----------------------------------+
              | rpp/inference/RppInferEngine      |
              | 构建 SRAM 规划的 BF16 执行路径   |
              | 一、二或三个 device engine       |
              +-----------------+-----------------+
                                |
                                v
              +-----------------------------------+
              | rpp/postprocess/                  |
              | YoloV8Postprocessor               |
              | 类别筛选 -> 稳定索引扫描          |
              | -> 仅命中候选 DFL/行打包          |
              | -> opt_nms -> 坐标恢复/结果压缩   |
              +-----------------+-----------------+
                                |
                                v
              +-----------------------------------+
              | 一次紧凑结果 D2H                  |
              | 绘制、保存并报告 latency/FPS      |
              +-----------------------------------+
```

每个测量帧遵循固定的 Host/Device 传输路径：

```text
Host 输入 -- 一次 H2D --> device DDR -> SRAM 内 RPP 前处理 -> OpenRT SRAM 规划推理 -> RPP 后处理/opt_nms -- 一次紧凑 D2H --> Host 检测结果
```

## 关键源码

- `src/yolov8/yolo_pipeline.h` 和 `src/yolov8/yolo_pipeline.cpp`
  可复用 YOLOv8 应用 pipeline。
- `src/yolov8/detection_types.h`
  共享检测结果、letterbox、配置和计时数据结构。
- `src/yolov8/labels.cpp`
  内置 COCO 80 类标签。
- `src/yolov8/visualization.cpp`
  检测框绘制和图片输出辅助。
- `rpp/inference/rpp_infer_engine.h`
  模型无关的 OpenRT 推理封装。
- `rpp/preprocess/rpp_yolo_preprocessor.h`
  RGB/BGR 和 I420 输入前处理封装。
- `rpp/postprocess/rpp_yolov8_postprocessor.h`
  受 SRAM 边界约束的 YOLOv8 DFL 解码、候选压缩、工程内置 `opt_nms` 和紧凑结果生成。

## 可复用组件

- `YoloV8Pipeline`
  面向 RGB/BGR 图片和 packed I420 帧输入的应用层 pipeline。
- `RppInferEngine`
  通用 OpenRT ONNX 推理封装。
- `RppYoloPreprocessor`
  用于 resize、letterbox、颜色转换和归一化的 RPP 前处理封装。
- `YoloV8Postprocessor`
  YOLOv8 decode、过滤和 NMS 结果转换。
- `PerfTraceSession`
  perf 构建中使用的可选 trace session 辅助。

## 如何适配此 Demo

适配新的 YOLOv8 应用时：

1. 保留标准 build/run 脚本作为外部入口。
2. 通过 `--model` 传入外部 ONNX 模型路径。
3. 确认模型输出 layout 与 `YoloV8Postprocessor` 兼容。
4. 如果 RGB/BGR 图片或 I420 帧输入不满足需求，在 demo 可执行入口中添加新的输入加载逻辑。
5. 将模型标签、可视化和报告逻辑保留在 `src/yolov8/` 或 demo 层，不放入通用推理封装。

## 已知限制

- 发布资格验证范围仅覆盖[已验证模型](#已验证模型)中列出的静态 COCO80 检测合同；动态 shape、非检测任务、自定义类别 head 和未列出的分辨率需要单独验证。
- 支持的输出 head 由 4 个像素坐标 `xywh` 通道和类别分数组成，不包含内嵌 NMS。
- 仓库不分发、下载或校验 ONNX 模型文件。
- BF16 推理可能使低置信度目标跨越当前 `0.25` 阈值。样例回归结果见[已验证模型](#已验证模型)。统计意义上的精度等价需要数据集级 mAP 评估。
- 文档中的性能数据为参考验证结果，请在目标硬件和软件栈上重新验证。

## 故障排查

- 本地没有模型时，使用 `scripts/run.sh --model /path/to/model.onnx` 或对应 benchmark 参数重新运行。
- demo 可执行文件不存在时，先执行 `scripts/build.sh`。
- 模型被拒绝时，确认静态输入/输出 shape 与下文契约一致，并确认未内嵌 NMS。
- 所选 build 目录由其他 CMake generator 生成时，重新执行 `scripts/build.sh --build-dir <dir>`；脚本只清理生成的构建产物。
- 当前环境需要 `rpp_server` 时，启动失败后检查 `<build-dir>/logs/rpp_server.log`。

## 已验证模型

### SDK 1.6.12.1 验证矩阵

验证覆盖四种固定输入分辨率的静态、简化 COCO80 YOLOv8n/s/m/l/x 检测模型。640×640 使用集成检测输出。较大分辨率的执行计划提供三个尺度的回归和类别平面，由 RPP 完成候选筛选、DFL 解码、候选打包与工程内置 `opt_nms`。拆分检测头在 NMS 后根据选中索引生成结果记录。

| 模型系列 | 输入张量 | ONNX 输出 | RGB | I420 |
|---|---|---|:---:|:---:|
| YOLOv8n/s/m/l/x | `[1,3,640,640]` | `[1,84,8400]` | PASS | PASS |
| YOLOv8n/s/m/l/x | `[1,3,1024,1280]` | `[1,84,26880]` | PASS | PASS |
| YOLOv8n/s/m/l/x | `[1,3,1088,1920]` | `[1,84,42840]` | PASS | PASS |
| YOLOv8n/s/m/l/x | `[1,3,1440,2560]` | `[1,84,75600]` | PASS | PASS |

全部 20 个模型在 RGB 和 I420 上通过，共 40 组。与本次后处理优化前的 OpenRT 基线相比，模型输入张量、原始推理输出、检测 JSON 和可视化图均逐字节一致。固定推理张量的重复回放也验证了类别、置信度、框坐标和输出顺序一致。结果一致性覆盖所附样例，数据集级 mAP 需要单独评估。 YOLOv8m 2560×1440 I420 样例在两个版本中均返回零个检测。

在 SDK 1.6.12.1、RPP 920 MHz 上测试。使用默认 FP32 输入绑定和 BF16 OpenRT 推理，关闭 Perfetto。RGB 样例解码后为 1023×687，I420 样例为 1280×720。每项延迟为完整流水线热身 1 帧后正式测量 20 帧的平均值。

#### SDK 1.6.12.1 RGB 性能

| 模型 | 前处理 | OpenRT 推理 | 后处理 | 端到端 | 端到端 FPS | OpenRT 模型 FPS | 加速计算 FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n 640×640 | 0.488 ms | 3.326 ms | 2.389 ms | 8.741 ms | 114.410 | 300.661 | 161.212 |
| YOLOv8s 640×640 | 0.492 ms | 5.118 ms | 2.467 ms | 10.635 ms | 94.033 | 195.402 | 123.808 |
| YOLOv8m 640×640 | 0.492 ms | 13.730 ms | 2.725 ms | 19.742 ms | 50.653 | 72.832 | 59.004 |
| YOLOv8l 640×640 | 0.495 ms | 23.677 ms | 2.733 ms | 29.677 ms | 33.696 | 42.235 | 37.168 |
| YOLOv8x 640×640 | 0.485 ms | 39.367 ms | 2.728 ms | 45.320 ms | 22.065 | 25.402 | 23.486 |
| YOLOv8n 1280×1024 | 0.961 ms | 9.513 ms | 4.173 ms | 17.158 ms | 58.280 | 105.116 | 68.273 |
| YOLOv8s 1280×1024 | 0.957 ms | 19.316 ms | 4.339 ms | 27.367 ms | 36.540 | 51.769 | 40.631 |
| YOLOv8m 1280×1024 | 0.960 ms | 48.940 ms | 4.466 ms | 57.126 ms | 17.505 | 20.433 | 18.394 |
| YOLOv8l 1280×1024 | 0.963 ms | 80.700 ms | 4.467 ms | 88.905 ms | 11.248 | 12.392 | 11.610 |
| YOLOv8x 1280×1024 | 0.967 ms | 133.433 ms | 4.494 ms | 141.646 ms | 7.060 | 7.494 | 7.200 |
| YOLOv8n 1920×1088 | 2.988 ms | 16.473 ms | 4.986 ms | 27.140 ms | 36.846 | 60.704 | 40.903 |
| YOLOv8s 1920×1088 | 2.989 ms | 30.734 ms | 5.024 ms | 41.528 ms | 24.080 | 32.537 | 25.808 |
| YOLOv8m 1920×1088 | 2.986 ms | 79.754 ms | 5.175 ms | 90.754 ms | 11.019 | 12.539 | 11.375 |
| YOLOv8l 1920×1088 | 2.984 ms | 136.589 ms | 5.227 ms | 147.635 ms | 6.773 | 7.321 | 6.906 |
| YOLOv8x 1920×1088 | 2.994 ms | 224.611 ms | 5.148 ms | 235.601 ms | 4.244 | 4.452 | 4.296 |
| YOLOv8n 2560×1440 | 4.737 ms | 33.461 ms | 6.480 ms | 47.546 ms | 21.032 | 29.885 | 22.382 |
| YOLOv8s 2560×1440 | 4.741 ms | 61.738 ms | 6.690 ms | 75.983 ms | 13.161 | 16.198 | 13.667 |
| YOLOv8m 2560×1440 | 4.742 ms | 154.071 ms | 6.692 ms | 168.332 ms | 5.941 | 6.491 | 6.042 |
| YOLOv8l 2560×1440 | 4.734 ms | 253.405 ms | 6.532 ms | 267.527 ms | 3.738 | 3.946 | 3.778 |
| YOLOv8x 2560×1440 | 4.750 ms | 411.610 ms | 6.507 ms | 425.773 ms | 2.349 | 2.429 | 2.365 |

#### SDK 1.6.12.1 I420 性能

| 模型 | 前处理 | OpenRT 推理 | 后处理 | 端到端 | 端到端 FPS | OpenRT 模型 FPS | 加速计算 FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n 640×640 | 0.672 ms | 3.278 ms | 2.400 ms | 8.477 ms | 117.968 | 305.027 | 157.480 |
| YOLOv8s 640×640 | 0.673 ms | 5.105 ms | 2.497 ms | 10.269 ms | 97.378 | 195.900 | 120.861 |
| YOLOv8m 640×640 | 0.672 ms | 13.529 ms | 2.691 ms | 19.154 ms | 52.207 | 73.916 | 59.200 |
| YOLOv8l 640×640 | 0.676 ms | 23.579 ms | 2.783 ms | 29.307 ms | 34.121 | 42.410 | 36.984 |
| YOLOv8x 640×640 | 0.670 ms | 39.246 ms | 2.692 ms | 44.897 ms | 22.273 | 25.480 | 23.470 |
| YOLOv8n 1280×1024 | 1.167 ms | 9.432 ms | 4.205 ms | 16.891 ms | 59.205 | 106.016 | 67.545 |
| YOLOv8s 1280×1024 | 1.171 ms | 19.111 ms | 4.253 ms | 26.852 ms | 37.241 | 52.326 | 40.758 |
| YOLOv8m 1280×1024 | 1.168 ms | 48.742 ms | 4.212 ms | 56.321 ms | 17.756 | 20.516 | 18.477 |
| YOLOv8l 1280×1024 | 1.167 ms | 80.494 ms | 4.318 ms | 88.206 ms | 11.337 | 12.423 | 11.631 |
| YOLOv8x 1280×1024 | 1.159 ms | 133.057 ms | 4.405 ms | 140.847 ms | 7.100 | 7.516 | 7.214 |
| YOLOv8n 1920×1088 | 3.186 ms | 16.389 ms | 5.066 ms | 26.888 ms | 37.191 | 61.015 | 40.583 |
| YOLOv8s 1920×1088 | 3.190 ms | 30.640 ms | 5.068 ms | 41.149 ms | 24.302 | 32.637 | 25.708 |
| YOLOv8m 1920×1088 | 3.188 ms | 79.705 ms | 5.152 ms | 90.288 ms | 11.076 | 12.546 | 11.358 |
| YOLOv8l 1920×1088 | 3.186 ms | 136.265 ms | 5.193 ms | 146.881 ms | 6.808 | 7.339 | 6.914 |
| YOLOv8x 1920×1088 | 3.184 ms | 224.242 ms | 5.254 ms | 234.894 ms | 4.257 | 4.459 | 4.298 |
| YOLOv8n 2560×1440 | 2.566 ms | 33.353 ms | 6.684 ms | 44.891 ms | 22.276 | 29.982 | 23.473 |
| YOLOv8s 2560×1440 | 2.577 ms | 61.622 ms | 6.351 ms | 72.912 ms | 13.715 | 16.228 | 14.174 |
| YOLOv8m 2560×1440 | 2.573 ms | 154.092 ms | 6.291 ms | 165.235 ms | 6.052 | 6.490 | 6.137 |
| YOLOv8l 2560×1440 | 2.564 ms | 252.715 ms | 6.433 ms | 264.086 ms | 3.787 | 3.957 | 3.821 |
| YOLOv8x 2560×1440 | 2.563 ms | 411.270 ms | 6.550 ms | 422.689 ms | 2.366 | 2.431 | 2.379 |

端到端时间包括 H2D、前处理、推理、后处理、紧凑结果 D2H、Host 结果解析和运行时开销，计时窗口从输入传输到结果解析，模型构建与可视化位于窗口之外。OpenRT 模型 FPS 按推理时间计算，加速计算 FPS 按前处理、推理和后处理时间之和计算。

## 附录：从 PT 模型导出 ONNX

### 导出要求

YOLOv8 **目标检测**模型必须按以下契约导出：

| 配置项 | 必需值 |
|---|---|
| 输入 | FP32 NCHW `[1,3,H,W]`；640×640、1280×1024、1920×1088 和 2560×1440 已完成发布资格验证 |
| 输出 | FP32 `[1,4+类别数,N]` 或 `[1,N,4+类别数]` |
| Batch size | `1` |
| 输入维度 | 静态 |
| ONNX opset | 资格验证模型矩阵统一使用 `18` |
| 图简化 | 启用 |
| 内嵌 NMS | 禁用；本应用执行融合 RPP NMS |

> **重要：** 不要使用 `dynamic=True` 或 `nms=True`。分类、分割、姿态、旋转框以及端到端 NMS 模型具有不同的输出契约，需要单独适配后处理。

### 安装 Ultralytics 并导出

以下流程与 YOLOv5 导出方式一致，适用于官方或自定义训练的 YOLOv8 `.pt` 检测模型：

```bash
git clone https://github.com/ultralytics/ultralytics.git
cd ultralytics
python3 -m pip install -e .
python3 -m pip install onnx onnxruntime onnxslim

yolo export \
  model=yolov8n.pt \
  format=onnx \
  imgsz=640 \
  batch=1 \
  opset=18 \
  dynamic=False \
  simplify=True \
  nms=False
```

可将 `yolov8n.pt` 替换为 `yolov8s.pt`、`yolov8m.pt`、`yolov8l.pt`、`yolov8x.pt`，或自定义训练检测权重的路径。Ultralytics 会在 PT 模型所在目录生成 ONNX 文件，该文件可以保留在仓库外部。

### 为什么与 YOLOv5 不同

README 的章节结构与 YOLOv5 应用保持一致，但上游导出工具与模型系列相关。经典 YOLOv5 使用 `python export.py --include onnx`；YOLOv8 使用 Ultralytics 的 `yolo export` 接口。对于 YOLOv8，优先使用 `yolo export`，因为它包含当前 YOLOv8 专属的导出逻辑和参数。不要使用 YOLOv5 的 `export.py` 导出 YOLOv8 checkpoint。准备可复现发布时，应固定用于导出的 Ultralytics tag 或 commit，不要依赖未固定版本的最新代码。

### 验证导出契约

使用模型前，运行 ONNX checker 并打印外部 tensor shape：

```bash
python3 - <<'PY'
import onnx

path = "/path/to/yolov8n.onnx"
model = onnx.load(path, load_external_data=False)
onnx.checker.check_model(model)

def shape(value):
    return [dimension.dim_value or dimension.dim_param for dimension in value.type.tensor_type.shape.dim]

print("inputs:", [(value.name, shape(value)) for value in model.graph.input])
print("outputs:", [(value.name, shape(value)) for value in model.graph.output])
print("ONNX check: PASS")
PY
```

标准 COCO 模型的输出包含 4 个像素坐标 `xywh` 通道和 80 个类别分数通道。Ultralytics 的双值 `imgsz` 顺序为高、宽：

| 显示分辨率（宽×高） | 导出参数 | 输入 tensor | 输出 tensor |
|---|---|---|---|
| 640×640 | `imgsz=640` | `[1,3,640,640]` | `[1,84,8400]` |
| 1280×1024 | `imgsz=1024,1280` | `[1,3,1024,1280]` | `[1,84,26880]` |
| 1920×1088 | `imgsz=1088,1920` | `[1,3,1088,1920]` | `[1,84,42840]` |
| 2560×1440 | `imgsz=1440,2560` | `[1,3,1440,2560]` | `[1,84,75600]` |

自定义类别检测 head 使用 `[1,4+类别数,N]`，但需要单独完成发布验证。COCO 类别名称会自动显示。

使用以下命令运行导出的模型：

```bash
scripts/run.sh \
  --demo rgb \
  --model /path/to/yolov8n.onnx
```
