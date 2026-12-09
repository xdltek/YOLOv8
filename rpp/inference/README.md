<a id="english"></a>

# OpenRT Inference Module

Language switch: click [English](#english) or [中文](#chinese) to jump to the corresponding section.

## Responsibilities

Own model/network construction, bindings, execution contexts and streams. Reuse engines across frames; geometry changes rebuild the affected fused graph. No disk engine cache is loaded.

## Main API

`RppInferEngine::init(bool, DataType)`, `execute()`, input/output buffer and shape queries; `RppFusedEngine::init/run`; NV12 `yolov8_nv12::Pipeline(Options)/run`.

## Input And Output

Separate model input is FLOAT or BF16 according to its producer, raw output FLOAT. General fused engine consumes Host image/I420 and returns compact detections; optional I420 RGB early/after output is borrowed. NV12 produces owning detection/RGB results.

## Main Files

`rpp_infer_engine.*`, `rpp_fused_engine.*`, `rpp_onnx_build_config.h`, `nv12_pipeline.cpp`; shared graph construction lives in `rpp/graph`.

## Reuse Notes

`onnx_opt` defaults off. Enabling it requests YOLOV8M_CONV_SWISH_FUSE. Do not combine opt-on with custom fusion config. Contexts must be destroyed before the streams they retain; shut down workers before trace/runtime teardown.

---

<a id="chinese"></a>

# OpenRT 推理模块

语言切换：点击 [English](#english) 或 [中文](#chinese) 跳转到对应语言章节。

## 独立模型：RppInferEngine

`init(bool onnx_opt = false, infer1::DataType input_type = infer1::DataType::kFLOAT)` 解析 ONNX、设置输入类型、构建 BF16 engine、创建 context 并分配 binding。network 前处理由 Pipeline 传入 `kBF`；旧 letterbox 传入 `kFLOAT`。模型输出 binding 为 FLOAT。

`execute()` 消费当前输入 binding。`getInputDeviceBuffer()`、`getOutputDeviceBuffer()` 提供设备指针；形状、类型由初始化后的模型元数据查询。每次 init 先释放旧资源再冷构建，帧间复用内存 engine，不加载磁盘缓存。

## 融合图：RppFusedEngine

`init(options)` 保存模型和执行配置，首帧根据源格式/尺寸构图；`run()` 完成输入暂存/H2D、图执行、紧凑结果回传及原图坐标恢复。源几何或存储布局变化会重建。

构图流程：解析 ONNX → 拼接前处理 → 将模型输入消费者接到 BF16 特征 → 移除原模型输入/原始输出 → 拼接 classic nmspre/NMS/collect 或 SDK YOLO NMS → 按需标记原尺寸 RGB 输出 → 构建/捕获执行图。

early RGB 使用 `setBindingHostOutput()` 绑定 pinned 缓冲区，图内异步分支回传，尾部等待完成。`setOutputSramReleaseAfter()` 保留共享 RGB SRAM 到前处理特征完成，保护与 resize 的共用关系。`rgbHostBuffer()` 是借用指针，成功执行后可读，下一帧、重建或销毁可能覆盖/释放。

## 构建配置与生命周期

两种模式共用 `rpp_onnx_build_config.h`。`onnx_opt` 默认关闭；启用卷积/Swish优化时不能同时指定自定义 fusion config。配置通过唯一临时目录传入，构建结束后删除。

先同步，再销毁 context、engine 及其依赖资源，最后销毁自有 stream。调用者提供的 stream 必须保持有效到 context 销毁之后。进程退出时先清理所有 worker，再关闭 trace 和 Runtime，最后恢复私有 SDK 配置。

用法见[统一 Demo](../../demos/common/README.md)；驱动加载路径见[Graph IR Demo](../../demos/graph_ir/README.md)。
