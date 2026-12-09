<a id="english"></a>

# RPP Acceleration Modules

Language switch: click [English](#english) or [中文](#chinese) to jump to the corresponding section.

## Directory Layout

`preprocess/`, `inference/`, and `postprocess/` implement hardware processing stages. `graph/` contains shared graph construction and module export. Project-local NMS sources are under `rpp/postprocess/yolov8_rpp_nms`.

## Call Flow

```text
scripts/build.sh / run.sh / benchmark.sh / test.sh
        │
        ├── demos/rgb_image ─┐
        ├── demos/yuv_frame ─┼─ demos/common ─ src/yolov8/YoloV8Pipeline
        └── yolov8_demo ─────┘                         │
                       rpp/preprocess → inference → postprocess
                       (fused engine or separate execution)

        demos/nv12 → yolov8_nv12::Pipeline → NV12/letterbox + YOLO engine
                                           → local RPP NMS → Host results

        demos/graph_ir → exported graph + driver → raw output tensors
```

## Data Movement

General fused inference uploads Host input and downloads compact detections plus optional original-size RGB. Separate stages keep intermediates on device. NV12 packs valid rows on Host, uploads once, executes fused preprocessing/model, then device NMS and D2H.

## Postprocess Contract

General classic uses SDK nmspre/NMS plus project collect; optional addYoloNms requires a matching SDK and is unavailable in the tested installation. NV12 uses the namespaced project-local NMS with balanced/performance/accuracy policies.

## Timing Ownership

General fused timing is a whole run interval. NV12 separately reports H2D, fused engine (including preprocessing), NMS, D2H and end-to-end; event intervals include scheduling/DMA. Host output encoding is outside measured loops.

## Reuse Guidance

Use the Pipeline API and respect borrowed buffer/stream lifetimes; see [API](../docs/api/README.md).

## Module Responsibilities

Host decodes files and parses/restores compact records; the device executes color conversion, resize/letterbox, normalization, model and NMS. No CPU NMS was added.

---

<a id="chinese"></a>

# RPP 加速模块

语言切换：点击 [English](#english) 或 [中文](#chinese) 跳转到对应语言章节。

Demo 通过 `src/yolov8/YoloV8Pipeline` 调用硬件模块；图片解码、画框、编码和 CSV 写入在 CPU 上进行。

```mermaid
flowchart LR
    A[Host 图片或 I420] -->|H2D| B[前处理]
    subgraph F[默认：同一融合 engine]
      B --> C[YOLO 模型]
      C --> D[NMS 与选中记录]
      B -->|可选：I420 转 RGB 后独立 DMA| E[Host RGB]
    end
    D -->|紧凑 D2H| G[Host 检测结果]
```

| 模块 | 职责 |
|---|---|
| [graph](graph/yolo_network_builder.h) | 向同一 network 拼接前后处理；共享构图实现 |
| [inference](inference/README.md) | 融合 engine 与独立 ONNX engine；绑定、捕获及资源管理 |
| [preprocess](preprocess/README.md) | 输入布局、I420 转换、resize、SDK BF16 归一化及大图切分 |
| [postprocess](postprocess/README.md) | classic nmspre/NMS、collect；融合模式可选 SDK YOLO NMS |

独立模式分别执行前处理、模型和后处理，设备中间张量不进行全量 Host 往返。默认融合模式将这些阶段放入同一个 network 构建 engine，由图调度 kernel 与 DMA。early RGB 是可选输出分支，不改变模型输入尺寸。

当前输入输出限制与计时口径见各模块说明，构建策略见[工程指南](../README.md)，应用接口见[API索引](../docs/api/README.md)。
