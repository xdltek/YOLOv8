<a id="english"></a>

# RPP Postprocess Module

Language switch: click [English](#english) or [中文](#chinese) to jump to the corresponding section.

This module converts YOLOv8 detection output into source-coordinate detection records.

## Responsibilities

- Resolve qualified static YOLOv8 detection layouts.
- Consume either an integrated FP32 detection tensor or six BF16 regression/class planes from the three YOLOv8 scales.
- Apply the class threshold and stable index scan, decode DFL only for score-qualified rows, pack those rows, and run the project-local `opt_nms` implementation on RPP.
- Restore selected pixel-space `xywh` boxes to source coordinates on RPP and return one fixed-size compact result packet.

## Output Contract

The supported detection head contains four box channels followed directly by class-score channels; YOLOv8 has no separate objectness column:

```text
[x, y, w, h, class_scores...]
```

Validated contracts include:

| Input | Output | Classes |
|---|---|---:|
| `[1,3,640,640]` | `[1,84,8400]` | 80 |
| `[1,3,1024,1280]` | `[1,84,26880]` | 80 |
| `[1,3,1088,1920]` | `[1,84,42840]` | 80 |
| `[1,3,1440,2560]` | `[1,84,75600]` | 80 |

The qualified release scope is static COCO80 detection. Classification, segmentation, pose, oriented-box, custom-class, dynamic-shape, and embedded-NMS outputs require separate postprocessing and validation.

For split DFL heads, all three class planes remain in one temporary SRAM workspace from threshold filtering through candidate packing. Class filtering preserves scale-major spatial order, and the full-anchor box tensor is never materialized. Only qualified rows receive FP32 DFL decode. One fused row kernel and one record kernel pack candidates across all three scales before direct SRAM handoff to fixed-capacity `opt_nms`. The planned preparation workspace is 7,193,600 bytes at 1280×1024, 11,431,424 bytes at 1920×1088, and 20,129,920 bytes at 2560×1440. Each active workspace remains below the 22 MiB application planning limit.

## CPU Boundary

Class filtering, stable index generation, selected-row DFL decode, row packing, NMS, class recovery, coordinate restoration, and result compaction execute on RPP. The host receives one fixed-size packet containing only the result header and compact detection records. There is no CPU decode or NMS fallback.

## Main API

- `YoloV8Postprocessor::init()` validates the model contract, compiles the project-local `opt_nms` plan, and allocates persistent device/host result buffers.
- `YoloV8Postprocessor::run()` executes the SRAM-bounded device path and performs one compact result D2H.

---

<a id="chinese"></a>

# RPP 后处理模块

语言切换：点击 [English](#english) 或 [中文](#chinese) 跳转到对应语言章节。

本模块将 YOLOv8 检测输出转换为源图坐标下的检测记录。

## 模块职责

- 解析已验证的静态 YOLOv8 检测布局。
- 接收集成的 FP32 检测 tensor，或来自 YOLOv8 三个尺度的六路 BF16 regression/class 平面。
- 在 RPP 上先完成类别阈值筛选和稳定索引扫描，仅对置信度命中的行执行 DFL 解码和行打包，再运行工程内置 `opt_nms`。
- 在 RPP 上将像素坐标 `xywh` 检测框恢复到源图坐标，并返回一个固定大小的紧凑结果包。

## 输出契约

支持的检测 head 由 4 个框通道和紧随其后的类别分数通道组成；YOLOv8 不包含独立 objectness 通道：

```text
[x, y, w, h, class_scores...]
```

已验证契约如下：

| 输入 | 输出 | 类别数 |
|---|---|---:|
| `[1,3,640,640]` | `[1,84,8400]` | 80 |
| `[1,3,1024,1280]` | `[1,84,26880]` | 80 |
| `[1,3,1088,1920]` | `[1,84,42840]` | 80 |
| `[1,3,1440,2560]` | `[1,84,75600]` | 80 |

本版本的合格范围为静态 COCO80 检测。分类、分割、姿态、旋转框、自定义类别、动态 shape 和内嵌 NMS 输出需要单独适配和验证。

对于拆分 DFL head，三路 class plane 从阈值筛选到候选打包始终保留在同一块临时 SRAM workspace。类别筛选保持 scale-major 空间顺序，不再物化全 anchor 框 tensor；仅对命中行执行 FP32 DFL 解码，并通过一次融合行 kernel 和一次记录 kernel 完成三尺度候选打包，然后在 SRAM 内直接交接给固定容量的 `opt_nms`。规划准备 workspace 在 1280×1024 下为 7,193,600 字节、1920×1088 下为 11,431,424 字节、2560×1440 下为 20,129,920 字节；每个活跃 workspace 均低于应用的 22 MiB 规划上限。

## CPU 边界

类别筛选、稳定索引生成、命中行 DFL 解码、行打包、NMS、类别恢复、坐标恢复和结果压缩均在 RPP 上执行。Host 仅接收一个包含结果头和紧凑检测记录的固定大小结果包，不存在 CPU decode 或 NMS fallback。

## 主要 API

- `YoloV8Postprocessor::init()` 校验模型契约、编译工程内置 `opt_nms` 计划，并分配持久的 device/host 结果 buffer。
- `YoloV8Postprocessor::run()` 执行受 SRAM 边界约束的 device 路径，并完成一次紧凑结果 D2H。
