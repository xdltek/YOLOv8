# OpenRT Inference / OpenRT 推理

`RppInferEngine::init()` builds the in-memory execution plan from the supplied ONNX. It selects one, two, or three engines from the model's tensor shapes and SRAM budget. `enqueue()` submits one inference on the caller's RPP stream.

The default input binding is linear BF16 for static three-channel CHW. Callers can retain the original FP32 input binding. The integrated head exposes FP32 detection rows through `getOutputDeviceBuffer()`. Split heads expose six BF16 buffers through `getPlanarDflOutputDeviceBuffers()`.

Stages pass the necessary intermediate tensors through device DDR. An aligned final slice can write directly into the next stage's binding, and earlier slices use guarded buffers. The three-stage backbone reserves a guarded first output slot for SDK 1.6.12.1 tiled writeback compatibility.

`RppInferEngine::init()` 从用户提供的 ONNX 构建内存执行计划，按模型张量形状和 SRAM 预算选择一段、两段或三段引擎。`enqueue()` 在调用方提供的 RPP stream 上提交一次推理。

静态三通道 CHW 默认使用线性 BF16 输入绑定，调用方可选择原 FP32 输入绑定。集成检测头通过 `getOutputDeviceBuffer()` 提供 FP32 检测行，拆分头通过 `getPlanarDflOutputDeviceBuffers()` 提供六路 BF16 缓冲区。

各段通过设备 DDR 传递所需的中间张量。对齐的末片可直接写入下游绑定，其他分片通过独立保护缓冲区写回。三段 backbone 保留带保护空间的首路输出槽，用于 SDK 1.6.12.1 分块写回兼容。

[Inference API / 推理接口](rpp_infer_engine.h)
