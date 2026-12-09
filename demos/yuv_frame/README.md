<a id="english"></a>

# I420 YUV Frame YOLOv8 Demo

Language switch: click [English](#english) or [中文](#chinese) to jump to the corresponding section.

## What This Demo Covers

This workload entry shares the generic CLI and Pipeline and selects its default input format. Multi-channel, separate/fused, trace, CSV, verification and optional RGB features remain available where applicable.

## Build

```bash
bash scripts/build.sh
```

Executable: `build/bin/yolov8_yuv_frame_demo`.

## Run

```bash
bash scripts/run.sh --demo yuv --model /path/to/model.onnx --trace off --warmup 1 --loops 3
```

Script sample: `build/assets/test_0.yuv`. A model is required; scripts do not start the server.

## Arguments

Shared arguments and defaults: [common CLI](../common/README.md). This entry defaults input-format to i420. Set visible/storage dimensions correctly; script defaults visible1280×720. Use `--help` for the full binary interface. Output is opt-in.

## Execution Flow

I420 planes → RGB CHW → resize/normalize → YOLO → NMS/collect. Default graph fuses preprocessing/model/classic NMS. The pipeline can also execute separate engines.

## Output

Console timing/count, optional rendered images, CSV and detections; I420 may return original RGB CHW through early/after mode. Rendering happens after measurement.

## Related Documents

[Root guide](../../README.md), [API](../../docs/api/README.md), [validation](../../tools/validation/regression/README.md).

## Reuse Notes

Opt defaults off.

---

<a id="chinese"></a>

# I420 YUV 帧 YOLOv8 Demo

语言切换：点击 [English](#english) 或 [中文](#chinese) 跳转到对应语言章节。

## 这个 Demo 包含什么

入口复用通用CLI和Pipeline，并选择对应的默认输入格式。保留多路、独立/融合执行、trace、CSV和严格结果校验。

## 构建

```bash
bash scripts/build.sh
```

产物：`build/bin/yolov8_yuv_frame_demo`。

## 运行

```bash
bash scripts/run.sh --demo yuv --model /path/to/model.onnx --trace off --warmup 1 --loops 3
```

默认样本：build/assets/test_0.yuv。需要外部模型和已运行server，脚本不自动启动服务。

## 参数

完整参数、默认值见[共享CLI](../common/README.md)。入口默认input-format=i420；脚本默认有效尺寸1280×720，可独立指定存储尺寸。图片/CSV输出须显式启用，--help列出全部参数。

## 执行流程

I420 planes → RGB CHW → resize/normalize → YOLO → NMS/collect。默认是当前融合图，也可切换独立执行。

## 输出

打印性能与检测数量；按需保存末帧图片、CSV及检测记录。I420可选择early/after回传原尺寸RGB CHW。画框写盘不计入性能。

## 相关文档

[工程指南](../../README.md)、[API](../../docs/api/README.md)、[模块回归](../../tools/validation/regression/README.md)。

## 复用说明

opt默认关闭。
