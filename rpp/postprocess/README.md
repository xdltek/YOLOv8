<a id="english"></a>

# YOLOv8 Postprocessing Module

Language switch: click [English](#english) or [中文](#chinese) to jump to the corresponding section.

## Responsibilities

Decode classic detection-head layout, apply score/NMS and collect selected records on the device.

## Output Contract

General classic record:16 bytes, BF16 box/score and INT32 class, max128 results. Legacy SDK candidate Top-K is fixed512. Fused classic D2H copies count plus128 records; separate copies only valid records. NV12 returns float original-image xyxy, default score.25/IoU.45/max300/class-aware/balanced.

## CPU Boundary

Host parses compact output, restores/clips coordinates and removes empty boxes; it does not execute NMS. Graph IR replay outputs raw model-coordinate tensors, without drawing/restoration.

## Main API

`YoloV8Postprocessor::init/run`, shared appendPostprocess and `yolov8_rpp_nms::Nms::record`. NV12 NMS source/ASM and ABI provenance are under `rpp/postprocess/yolov8_rpp_nms` and build locally.

---

<a id="chinese"></a>

# YOLOv8 后处理模块

语言切换：点击 [English](#english) 或 [中文](#chinese) 跳转到对应语言章节。

输入为静态 YOLOv8 detection head：4个框通道紧随 class score，不包含单独 objectness。框为模型坐标 cx/cy/w/h。Pipeline 校验输出布局并推导类别数；分割、姿态、旋转框和含内嵌 NMS 的模型需要另外适配。

## classic

RPP 上执行转置/类型转换、nmspre、分数筛选、NMS 及选中记录收集。默认候选 Top-K 512，`--nms-topk 1..4096` 可调；最终最多128框，对应当前业务使用限制。

每条选中记录16字节：4个 BF16 框坐标、BF16 score、对齐及 INT32 class ID。完整 boxes/scores/indices 保留在设备端。

| 路径 | 结果 D2H |
|---|---|
| 整网融合 | 4字节 count + 固定128×16字节记录区，共2052字节/帧 |
| 独立后处理 | 4字节 count + K×16字节有效记录，K≤128；零框只复制 count |

独立路径 `YoloV8Postprocessor::run()` 的统计含收集及所需 SRAM/DDR 搬运，不是纯 DMA 耗时。融合图不能从整图耗时直接拆出 NMS 时间；算子比较需包含 classic 的 nmspre 并保持相同融合条件。

## SDK YOLO NMS

`--nms performance|balanced|accuracy` 仅用于融合模式，需开启 `YOLO_ENABLE_YOLO_NMS`。engine 直接调用 `addYoloNms(raw, params)`，设置类别数、无 objectness、输入布局、score/IoU 阈值、class_agnostic 及 SDK policy。

| CLI | SDK policy | 取舍 |
|---|---|---|
| performance | kPERFORMANCE | 较小候选预算，优先性能 |
| balanced | kBALANCED | 中间候选预算 |
| accuracy | kACCURACY | 较大候选预算，保留更多候选 |

应用不自行覆盖各 policy 的 bucket 参数，具体配置由匹配版本 SDK 决定。bucket 预筛选减少后续 greedy IoU 的候选数，不同预算可能改变结果；accuracy 名称不表示已完成 mAP 验收。`--nms-topk` 的非默认设置仅适用于 classic。

新输出为 INT32 count 和 FLOAT `[capacity,6]`：x1,y1,x2,y2,score,class。统一推理 Demo 先读取 count，再读取有效记录；容量取 SDK 实际 binding，不沿用 classic 的128条记录上限。Graph IR 回放按导出 tensor 容量复制输出，两者传输字节数可能不同。

## Host 边界

CPU 只解析选中记录，复核分数、还原源图坐标、裁剪并过滤空框，不执行模型 decode 或 NMS。Graph IR 回放只输出模型坐标，不绘图或还原原图坐标。

构建与策略运行命令见[统一 Demo](../../demos/common/README.md)；后处理验证使用 `scripts/test.sh --module postprocess`，整网严格一致性验证使用 `--module inference`。
