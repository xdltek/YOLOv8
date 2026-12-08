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

Both paths build a stable list of score-qualified source rows before packing candidates. Each packing block writes eight candidate buckets, including zero rows for empty slots and bucket neighbours. Integrated FP32 heads gather the selected rows directly and keep FP32 coordinates and scores for result records.

Split DFL heads keep the three class planes in SRAM through candidate packing. Regression logits are gathered from their original scales into a compact plane, and a single FP32 DFL kernel decodes the candidate boxes into the handoff workspace. At initialization, RPP builds a BF16 sigmoid lookup table using the same sigmoid and rounding as the candidate path. Each frame loads the table into the SRAM scratch space released by regression gathering. After NMS selects rows, the result kernel reads their rounded class scores and restores their FP32 boxes to source coordinates. The planned preparation workspace is 7,293,952 bytes at 1280×1024, 11,404,032 bytes at 1920×1088, and 20,084,864 bytes at 2560×1440. At 2560×1440, preparation and the candidate handoff together use 20.11 MiB against the 22 MiB planning limit.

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

两条路径均按原始顺序生成通过置信度筛选的源行索引，再按索引打包。每个打包工作组写入八个候选桶，同时将空槽和桶内相邻行写零。集成 FP32 head 直接收集命中行，并以 FP32 保存结果记录中的框坐标和置信度。

拆分 DFL head 的三路类别平面保留在 SRAM 直到候选打包。各尺度的回归 logits 按候选索引收集到紧凑平面，再由一个 kernel 执行 FP32 DFL 解码并将框写入交接区。RPP 在初始化时用候选打包原有的 Sigmoid 运算和舍入规则生成 BF16 查找表，每帧在回归收集完成后复用其 SRAM 暂存区。结果 kernel 根据 NMS 的选中索引读取舍入后的类别分数，并将 FP32 框恢复到源图坐标。1280×1024、1920×1088 和 2560×1440 的准备区分别为 7,293,952、11,404,032 和 20,084,864 字节。2560×1440 的准备区与候选交接区合计 20.11 MiB，低于 22 MiB 规划上限。

## CPU 边界

类别筛选、稳定索引生成、命中行 DFL 解码、行打包、NMS、类别恢复、坐标恢复和结果压缩均在 RPP 上执行。Host 仅接收一个包含结果头和紧凑检测记录的固定大小结果包，不存在 CPU decode 或 NMS fallback。

## 主要 API

- `YoloV8Postprocessor::init()` 校验模型契约、编译工程内置 `opt_nms` 计划，并分配持久的 device/host 结果 buffer。
- `YoloV8Postprocessor::run()` 执行受 SRAM 边界约束的 device 路径，并完成一次紧凑结果 D2H。
