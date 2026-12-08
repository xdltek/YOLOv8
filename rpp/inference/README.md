<a id="english"></a>

# RPP Inference Module

Language switch: click [English](#english) or [中文](#chinese) to jump to the corresponding section.

This module wraps OpenRT inference for YOLOv8-compatible ONNX models.

## Responsibilities

- Parse the ONNX model.
- Build an SRAM-planned in-memory BF16 execution path from the complete ONNX graph at process startup.
- Select one, two, or three device-connected engines from frontier tensor shapes and SRAM gates.
- Own model input and output binding buffers.
- Queue inference on the caller-provided RPP stream.
- Expose model input shape, output shape, and tensor data types to the pipeline.

## Main API

- `RppInferEngine::init()`
  Builds an in-memory BF16 engine from ONNX and allocates its bindings.
- `RppInferEngine::enqueue()`
  Queues one inference pass using the current input binding and execution stream.
- `RppInferEngine::getInputDeviceBuffer()`
  Returns the device buffer consumed by preprocessing.
- `RppInferEngine::getOutputDeviceBuffer()`
  Returns the device buffer consumed by postprocessing.

## Input And Output

- Input: YOLOv8-compatible ONNX model path.
- Input binding: FP32 model input tensor.
- Output binding: FP32 normalized rows for integrated 640×640 output, or six BF16 regression/class planes for larger split-head profiles.

## Main Files

- `rpp_infer_engine.h`
- `rpp_infer_engine.cpp`

## Reuse Notes

Reuse this module when the model can be loaded through the same OpenRT ONNX flow. Keep model-specific preprocessing, postprocessing, labels, and visualization outside this module.

The planned engine set remains owned by `RppInferEngine` and is reused until that object is destroyed. Multi-engine paths retain the complete live DAG frontier in device DDR and do not transfer intermediate tensors to Host. At 2560×1440, the verified YOLOv8l profile uses two engines and YOLOv8x uses three; selection is based on tensor shapes rather than model filenames. The customer ONNX file is not rewritten, and no persistent engine file is required or generated.

---

<a id="chinese"></a>

# RPP 推理模块

语言切换：点击 [English](#english) 或 [中文](#chinese) 跳转到对应语言章节。

本模块封装 YOLOv8 兼容 ONNX 模型在 OpenRT 上的推理流程。

## 模块职责

- 解析 ONNX 模型。
- 在进程启动时从完整 ONNX 图构建经过 SRAM 规划的内存常驻 BF16 执行路径。
- 根据 frontier tensor shape 和 SRAM 门槛自动选择一、二或三个 device 连接的 engine。
- 管理模型输入和输出 binding buffer。
- 在调用方提供的 RPP stream 上提交推理。
- 向 pipeline 暴露模型输入尺寸、输出尺寸和 tensor 数据类型。

## 主要 API

- `RppInferEngine::init()`
  从 ONNX 构建内存常驻 BF16 engine，并分配 binding。
- `RppInferEngine::enqueue()`
  使用当前输入 binding 和执行 stream 提交一次推理。
- `RppInferEngine::getInputDeviceBuffer()`
  返回前处理写入的 device buffer。
- `RppInferEngine::getOutputDeviceBuffer()`
  返回后处理读取的 device buffer。

## 输入输出

- 输入：YOLOv8 兼容 ONNX 模型路径。
- 输入 binding：FP32 模型输入 tensor。
- 输出 binding：640×640 集成输出使用 FP32 标准行；更大的拆分 head 使用六路 BF16 regression/class plane。

## 主要文件

- `rpp_infer_engine.h`
- `rpp_infer_engine.cpp`

## 复用说明

当模型可以通过相同的 OpenRT ONNX 流程加载时，可复用本模块。模型相关的前处理、后处理、标签和可视化逻辑应放在本模块之外。

规划得到的 engine 集合由 `RppInferEngine` 持有，并持续复用到该对象销毁。多 engine 路径在 device DDR 中保留完整活跃 DAG frontier，不把中间 tensor 传回 Host。2560×1440 下，已验证的 YOLOv8l 使用两个 engine，YOLOv8x 使用三个；选择依据是 tensor shape，而不是模型文件名。应用不会改写客户 ONNX，也不需要或生成持久化 engine 文件。
