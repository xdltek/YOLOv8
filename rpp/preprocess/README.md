<a id="english"></a>

# RPP Preprocessing Module

Language switch: click [English](#english) or [中文](#chinese) to jump to the corresponding section.

## Responsibilities

General network path: layout/color → UINT8 resize → SDK Identity BF16 → SDK Scale 1/255. Default stretch/nearest differs from the retained FLOAT letterbox kernel backend. NV12 uses a separate aspect-preserving letterbox path.

## Supported Formats

General: RGB/BGR HWC, RGB CHW, packed I420 with separate visible/storage dimensions. NV12: Host Y/UV planes with independent strides/offsets. NV21 and BT.709 are unsupported. Limited/full BT.601 is selectable.

## Main API

`RppNetworkPreprocessor::init/run`, `RppYoloPreprocessor::init` and preprocessing entry points, graph append helpers and plugins. Run `scripts/test.sh --module preprocess` for independent pixel and guard checks.

## Reuse Notes

Bindings must match BF16/FLOAT element widths. General I420 original-RGB return is limited to visible≤1920×1080/storage≤1920×1088. NV12 preserves source geometry and supports the four manifest mappings. Verify actual SDK/plugin resize selection in the log.

---

<a id="chinese"></a>

# RPP 前处理模块

语言切换：点击 [English](#english) 或 [中文](#chinese) 跳转到对应语言章节。

## 当前默认：network stretch

`RppNetworkPreprocessor` 与融合 engine 共用 `graph/yolo_network_builder.cpp`：

```text
图片 BGR/RGB HWC → RGB CHW UINT8 ─┐
I420 Y/U/V → RGB CHW UINT8 ──────┴→ Resize UINT8
                                    → SDK Identity BF16 → SDK Scale BF16 ×1/255
```

独立与融合 network 输出均为 CHW BF16，每元素2字节；独立调用者须提供相同类型和足够字节数的模型输入 binding。640×640×3 的输出为2,457,600字节。Scale 系数由 FP32 权重提供，张量输入和输出仍为 BF16。

`--resize-mode nearest|linear` 默认为 nearest，stretch 横纵轴独立缩放，不保留 letterbox 边框。nearest 使用 HALF_PIXEL/HALF_DOWN。

| `--resize-impl` | 行为 |
|---|---|
| auto | nearest 且生产者工作集≤20 MiB 时可用 SDK；融合图还要求源≤1920×1080、目标≤640×640，否则使用可分块插件 |
| sdk | 仅 nearest，工作集超过20 MiB时报错 |
| plugin | nearest/linear 使用插件，支持切分；linear 始终使用插件 |

启动日志 `[RESIZE]` 打印实际选择及 producer_bytes，判断分流需同时考虑源布局、存储尺寸、目标尺寸与执行模式。

## 大图与存储布局

I420 以独立 Y/U/V tensor 绑定同一连续 DDR 帧内偏移，支持可见尺寸与偶数存储尺寸分别指定。`YoloYUV2RGBPlugin` 支持宽度切分、U/V半分辨率坐标和绝对 SRAM 地址；无需让完整4K输入与 RGB 同时驻留 SRAM。HWC→CHW 大工作区使用条带处理。

支持 RGB/BGR HWC、RGB CHW、I420；通用接口不支持NV12/NV21；NV12专用接口见[相机帧 Demo](../../demos/nv12/README.md)。`--yuv-range limited|full` 默认为 limited。普通推理支持 UHD 4K；完整 RGB Host 输出另有限制：有效≤1920×1080、存储≤1920×1088，且统一 Demo 要求 I420 融合执行。

RGB early 在颜色转换之后通过图内 DMA 分支复制原尺寸 UINT8 CHW；类型转换和归一化只作用于模型输入，不改变回传 RGB。见[RGB 回传用法](../../demos/common/README.md)。

## 兼容路径：letterbox kernel

`RppYoloPreprocessor` 保留旧 letterbox、格式转换和归一化 kernel，输出 FLOAT，每元素4字节。在统一 Demo 中需指定 `--execution-mode separate --preprocess-backend fused`。此处 fused 指旧前处理 kernel 后端，不是整网融合模式。

两条路径的几何变换不同，性能或单帧检测比较不能直接代表数据集精度等价。network 使用 SDK BF16归一化。

## 资源和验证

前处理仅在内存中构建并跨帧复用；context 先于自有 stream 释放。独立像素检查按 BF16 位值或线性 UINT8 量化区间验证，输出按实际数据类型读取。

```bash
cmake -S . -B build -DYOLO_BUILD_PREPROCESS_TESTS=ON
cmake --build build -j4
./build/bin/yolov8_preprocess_verify
./build/bin/yolov8_preprocess_verify --4k
```

当前整网检查入口见[集成验证](../../tools/validation/demo_integration/README.md)。
