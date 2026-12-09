# RPP Execution Modules / RPP 执行模块

The application runs preprocess, inference, decode, and NMS on RPP. The host supplies one decoded frame and receives one compact detection packet per inference.

前处理、推理、解码与 NMS 在 RPP 上执行。每次推理由 Host 提交一帧并读取一份紧凑检测结果。

| Module / 模块 | Responsibility / 职责 |
| --- | --- |
| [Preprocess / 前处理](preprocess/README.md) | Input transfer, letterbox, color conversion, and NCHW normalization / 输入传输、letterbox、颜色转换和 NCHW 归一化 |
| [Inference / 推理](inference/README.md) | In-memory OpenRT plan, device binding ownership, and stage execution / 内存 OpenRT 计划、设备绑定管理和推理执行 |
| [Postprocess / 后处理](postprocess/README.md) | Candidate filtering, DFL decode, `opt_nms`, and compact output transfer / 候选筛选、DFL 解码、`opt_nms` 和紧凑结果回传 |

The modules share an ordered device stream. Intermediate tensors use device DDR and SRAM. Start with [`YoloV8Pipeline`](../src/yolov8/README.md) for a reusable complete pipeline.

模块使用同一条有序设备流，中间张量在设备 DDR 和 SRAM 中传递。集成完整流水线请参见 [`YoloV8Pipeline`](../src/yolov8/README.md)。
