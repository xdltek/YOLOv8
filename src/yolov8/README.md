<a id="english"></a>

# YOLOv8 Application Module

Language switch: click [English](#english) or [中文](#chinese) to jump to the corresponding section.

## Responsibilities

Compose modules, validate model geometry/options, restore coordinates and expose results; keep drawing/file I/O outside measured loops.

## Main API

`YoloV8Pipeline::init/runRgb/runI420/runtimeConfig/rgbHostBuffer/rgbHostBytes`; `yolov8_nv12::Pipeline` for full-size NV12 inputs; visualization helpers.

## Default Configuration

General API defaults Separate/FusedKernel; CLI explicitly chooses FusedNetwork/RppNetwork. General score.25, IoU.45, agnostic true, topk512, opt-off. NV12 defaults class-aware, balanced NMS and max300; actual model dimensions derive from ONNX.

## Input And Output Contract

OpenCV images are BGR Host buffers; packed I420 carries visible and storage sizes. General RGB buffers are borrowed until the next run/reinit/destruction. NV12 accepts Host-visible plane spans and returns owning result buffers. Detection coordinates map to the visible source image.

## Timing Contract

General CLI measures the complete pipeline call with file reads/build/warmup/output excluded. NV12 stage events separate boundary transfers from fused preprocessing/model and external NMS. Multi-channel FPS uses the shared measurement window.

## Call Flow

Workload CLI → common entry → pipeline → RPP modules → compact results → optional render/write. [Shared CLI](../../demos/common/README.md).

## Module Boundary

Do not move camera capture, dataset evaluation or SDK internals into this application composition layer. Verification commands are documented in [module regression](../../tools/validation/regression/README.md).

---

<a id="chinese"></a>

# YOLOv8 应用模块

语言切换：点击 [English](#english) 或 [中文](#chinese) 跳转到对应语言章节。

`YoloV8Pipeline` 组合 RPP 前处理、模型与后处理，输出 `std::vector<Detection>`；坐标已经按 stretch 或 letterbox 还原到原图。

## 初始化与默认值

`init(const YoloV8PipelineOptions&, const std::vector<std::string>& class_names)` 校验执行模式并初始化。C++ options 默认 `ExecutionMode::Separate`、`PreprocessBackend::FusedKernel`；统一 Demo 显式改为 FusedNetwork/RppNetwork。配置默认 score=0.25、IoU=0.45、class-agnostic=true、Top-K=512，模型元数据决定实际输入尺寸和类别数。

融合模式要求 network 前处理、`inference_count=1`。`onnx_opt` 默认为false，可独立启用；`yolo_nms` 默认为Classic；`rgb_host_output` 默认为Disabled。

## 帧接口与所有权

- `runRgb(image, detections, times)` 接受 OpenCV BGR Host 图像；非连续输入在运行前复制。
- `runI420(data, bytes, width, height, detections, times, storage_width=0, storage_height=0)` 接受 Y/U/V 连续存储；0表示使用有效尺寸，存储尺寸须满足平面布局约束。
- `runtimeConfig()` 返回初始化后校验的模型配置。
- `rgbHostBuffer()` / `rgbHostBytes()` 在 I420 early/after 成功执行后提供原尺寸 RGB CHW UINT8。指针由 Pipeline 持有，下一次执行、init 或销毁可覆盖/释放；需跨帧保留时自行复制。

每个线程使用独立 Pipeline，借用缓冲区在所属 worker 中读取，不跨线程共享可写实例。可视化由 `draw_detections()` 等工具完成。

## 计时

`YoloV8StageTimes` 提供阶段字段及 H2D/D2H 字节数。融合执行通过 `fused_execution` 和 `fused_graph_ms` 表示整个输入输出区间，不对各阶段强行拆分；`rgb_d2h_bytes` 已包含在 `output_d2h_bytes` 中，不能重复累加。

统一 Demo 对 `runRgb/runI420` 外层使用 Host 时钟，CSV 为完整循环时间，保存结果不计入。多路总 FPS 使用同步测量窗口，不能简单相加逐路FPS。完整使用方式见[统一 Demo](../../demos/common/README.md)。
