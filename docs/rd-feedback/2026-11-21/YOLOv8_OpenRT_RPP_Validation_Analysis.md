# YOLOv8 OpenRT/RPP 兼容性、精度与性能验证分析报告

日期：2026-11-22

目标读者：OpenRT/RppRT 研发、图编译器研发、Kernel 研发、驱动/运行时研发、FAE

对应代码：YOLOv8 `b568dfb4c2ff13e926c174dfb16e74f61c021180`

> **结论：** 当前 YOLOv8 demo 已建立一条基本可运行的 RPP 前处理、OpenRT 推理和 RPP NMS 链路，但尚不具备对多模型、多分辨率的客户级兼容性承诺条件。历史上标记为 `PASS` 的 15 个规格主要通过了 ONNX 静态检查、engine 构建、样例图运行和延迟测量，没有完成标准数据集 mAP、原始 tensor 对比、序列化前后等价性、长时稳定性及更大分辨率边界验证。因此应将当前状态从“已全面支持”调整为“有条件支持，需 SDK 整改和完整认证”。

## 1. 目的和范围

本报告用于向研发反馈以下问题：

- YOLOv8 detect ONNX 的实际支持边界，以及为何现有 smoke test 不能代表客户级兼容性。
- 基于 16 TFLOPS BF16 名义算力和 `16×0.92=14.72 TFLOPS` 修正算力的理论下限、实测延迟和算力效率。
- 前处理、推理图、算子融合、Kernel 碎片化、SRAM 分配和 NMS 的性能/精度问题。
- engine 序列化/反序列化、Perfetto 性能采集和运行时资源管理问题。
- 已完成的尝试、当前保留方案、未闭环项及建议的研发实现目标。

本报告仅覆盖 YOLOv8 目标检测输出，不将 segmentation、pose、OBB、classification、动态 shape 或内嵌 NMS 模型纳入当前支持范围。

## 2. 验证状态定义

| 级别 | 定义 | 当前证据 |
|---|---|---|
| L0 静态合同 | ONNX checker、opset、输入输出 shape/type 符合要求 | 15/15 `PASS` |
| L1 构建 | OpenRT 可从原始 ONNX 构建 engine | 已有多模型历史记录，但原始构建日志不完整 |
| L2 功能 smoke | 单张 RGB/YUV 可运行，输出图存在，样例检测非空 | 部分 `PASS`；曾出现 1280×1024 YUV 零检测 |
| L3 tensor 等价 | CPU/ONNX Runtime、fresh engine、cached engine 原始输出在公差内等价 | `FAIL/未完成`；cached engine 曾产生功能性差异 |
| L4 精度 | 标准/客户数据集 mAP 和 per-class 指标达标 | `SKIP`；无可复现 mAP 报告 |
| L5 性能 | warmup + 多轮测量，perf 关闭，有环境和原始日志 | YOLOv8s 640/1280 证据较完整；其他模型原始日志缺失 |
| L6 稳定性 | 大模型、长时、反复初始化、资源释放可靠 | `FAIL`；观察到 SRAM OOM、event 耗尽和 stream timeout |

> **重要：** 现有 README 中的 `PASS` 应理解为历史工程 smoke/性能记录，不应解读为 L0–L6 均通过。

## 3. 测试环境和证据源

| 项目 | 配置/证据 | 状态 |
|---|---|---|
| OS | Ubuntu 20.04.6 LTS, Linux 5.15.0-139-generic, x86_64 | PASS |
| OpenRT header version | `0.0.1 build 1` | PASS |
| RPP driver package | `xdl-rpp-dkms 2.0.17.0` | PASS |
| 代码 | `b568dfb`, branch `main` | PASS |
| BF16 名义峰值 | 16 TFLOPS，由用户提供 | 待研发确认峰值定义 |
| 修正峰值 | 14.72 TFLOPS (`16×0.92`) | 用于补充估算 |
| 可见 SRAM region | `0x17b8000 = 24,870,912 bytes = 23.72 MiB` | PASS |
| 主要性能日志 | `build/logs/benchmark_all_*.log` | 部分完整 |
| Runtime 服务日志 | `build/logs/rpp_server.log` | PASS |
| Perfetto | 用户截图和记录的 21.56 ms/1540 slices；原始 trace 当前未保留 | 部分证据 |
| 静态模型分析 | ONNX 1.20.1 + ONNX Tool，本地 15 个 detect ONNX | PASS |

性能数据不包含 engine 初始化和可视化。当 `perf_to_file=1` 时，采集开销会显著改变延迟，因此该模式下的 demo wall time 不能作为发布性能。

## 4. 当前模型合同和静态盘点

当前 demo 要求：

```text
Input : FP32 NCHW [1, 3, H, W], static shape
Output: FP32 [1, 4+C, N] or [1, N, 4+C]
Box   : pixel-space xywh
Score : C class scores, no objectness column
NMS   : not embedded in ONNX
Batch : 1
```

15 个本地 detect ONNX 均通过静态 shape/opset 分析。模型 n/s/m/l/x、640/1280 和 80/601 类别不会导致 demo 按模型名分支；尺寸、类别数和 candidate 数均从 binding shape 推导。这一设计方向正确，但 SDK 图编译、精度和资源规划尚未达到同样的泛化程度。

| 系列 | 模型 | Params (M) | ONNX Tool Forward_MACs (GMAC) | 输出 | Opset |
|---|---|---:|---:|---|---:|
| COCO 640 | n | 3.152 | 4.891 | `[1,84,8400]` | 17 |
| COCO 640 | s | 11.157 | 15.243 | `[1,84,8400]` | 17 |
| COCO 640 | m | 25.886 | 41.128 | `[1,84,8400]` | 17 |
| COCO 640 | l | 43.668 | 85.128 | `[1,84,8400]` | 17 |
| COCO 640 | x | 68.201 | 132.084 | `[1,84,8400]` | 17 |
| OIV7 640 | n | 3.493 | 5.899 | `[1,605,8400]` | 17 |
| OIV7 640 | s | 11.358 | 15.948 | `[1,605,8400]` | 17 |
| OIV7 640 | m | 26.188 | 42.112 | `[1,605,8400]` | 17 |
| OIV7 640 | l | 44.070 | 86.393 | `[1,605,8400]` | 17 |
| OIV7 640 | x | 68.702 | 133.628 | `[1,605,8400]` | 17 |
| COCO 1280×1024 | n | 3.286 | 15.652 | `[1,84,26880]` | 18 |
| COCO 1280×1024 | s | 11.291 | 48.777 | `[1,84,26880]` | 18 |
| COCO 1280×1024 | m | 26.020 | 131.608 | `[1,84,26880]` | 18 |
| COCO 1280×1024 | l | 43.803 | 272.409 | `[1,84,26880]` | 18 |
| COCO 1280×1024 | x | 68.335 | 422.668 | `[1,84,26880]` | 18 |

`Forward_MACs` 是 ONNX Tool 的统计口径，包含部分 elementwise 工作量，不等价于硬件上全部可以按 MAC 峰值执行的计算。例如 YOLOv8s 1280×1024 的总 Forward_MACs 为 48.777 GMAC，其中 Conv 约 45.852 GMAC。

## 5. 理论性能和实测性能

### 5.1 计算方法

本报告使用常见口径 `1 MAC = 2 FLOPs`：

```text
theoretical_latency_ms = 2 × GMAC / TFLOPS
effective_TFLOPS       = 2 × GMAC / measured_latency_ms
peak_efficiency        = theoretical_latency_ms / measured_latency_ms
```

该理论值是极度理想化的下限，未计入 elementwise、Softmax、Resize、Concat、Transpose、内存访问、Kernel 启动、尾块利用率和同步。

### 5.2 历史测量与峰值效率

| 模型 | GMAC | 理论 @16T (ms) | 理论 @14.72T (ms) | 历史实测 inference (ms) | 效率 @16T | 效率 @14.72T |
|---|---:|---:|---:|---:|---:|---:|
| n 640 COCO | 4.891 | 0.611 | 0.665 | 3.491 | 17.5% | 19.0% |
| s 640 COCO | 15.243 | 1.905 | 2.071 | 5.418 | 35.2% | 38.2% |
| m 640 COCO | 41.128 | 5.141 | 5.588 | 14.575 | 35.3% | 38.3% |
| l 640 COCO | 85.128 | 10.641 | 11.566 | 24.427 | 43.6% | 47.4% |
| x 640 COCO | 132.084 | 16.510 | 17.946 | 39.632 | 41.7% | 45.3% |
| n 640 OIV7 | 5.899 | 0.737 | 0.802 | 5.133 | 14.4% | 15.6% |
| s 640 OIV7 | 15.948 | 1.993 | 2.167 | 6.797 | 29.3% | 31.9% |
| m 640 OIV7 | 42.112 | 5.264 | 5.722 | 16.367 | 32.2% | 35.0% |
| l 640 OIV7 | 86.393 | 10.799 | 11.738 | 26.360 | 41.0% | 44.5% |
| x 640 OIV7 | 133.628 | 16.704 | 18.156 | 41.703 | 40.1% | 43.5% |
| n 1280×1024 | 15.652 | 1.957 | 2.127 | 12.473 | 15.7% | 17.1% |
| s 1280×1024 | 48.777 | 6.097 | 6.627 | 22.504 | 27.1% | 29.4% |
| m 1280×1024 | 131.608 | 16.451 | 17.882 | 53.078 | 31.0% | 33.7% |
| l 1280×1024 | 272.409 | 34.051 | 37.012 | 82.287 | 41.4% | 45.0% |
| x 1280×1024 | 422.668 | 52.833 | 57.428 | 137.005 | 38.6% | 41.9% |

> **证据限制：** 表中全模型数据来自当前 README/AI_Log 的历史 20-loop 记录；当前仅 YOLOv8s 640 和 1280×1024 保留了较完整的原始 benchmark 日志。对外或用于回归门限前，必须重新采集全部模型的原始证据。

### 5.3 YOLOv8s 1280×1024 重点数据

Perf 关闭时：

| 路径 | Preprocess | Inference | Postprocess | End-to-end | Detections |
|---|---:|---:|---:|---:|---:|
| RGB，20-loop | 4.617 ms | 22.392 ms | 6.580 ms | 33.588 ms | 14 |
| YUV，20-loop | 5.404 ms | 22.265 ms | 6.437 ms | 34.106 ms | 待核对 |

单帧历史记录中，RGB fresh build 为 14 detections，同一 ONNX 的 YUV cached engine 曾为 0 detections。这一结果说明“可执行”不等于“原始输出正确”。

## 6. 前处理分析

当前 RGB/YUV 仅在格式转换 Kernel 上分支，随后都生成 FP32 NCHW 并进入同一推理管线。这是必要的输入适配，不是模型特例。

当前数据路径：

```text
Host input
  -> pinned host staging
  -> device DDR
  -> full input copied to SRAM
  -> format conversion + letterbox + normalization into full FP32 model tensor in SRAM
  -> full FP32 tensor copied SRAM -> device DDR binding
  -> stream synchronize
```

主要问题：

1. 1280×1024 FP32 NCHW 模型输入单独需要 `1280×1024×3×4 = 15 MiB` SRAM。
2. 前处理同时保留 source input SRAM 和 model input SRAM，对更大分辨率很快超过可见 23.72 MiB 边界。
3. 每帧后 pipeline 主动 `releaseSramBuffers()`，降低与推理/后处理的竞争，但导致跨帧 SRAM workspace 无法真正复用，并增加分配/释放压力。
4. Host→DDR→SRAM→DDR 包含整张图/整个 tensor 的物理搬运，没有 tile streaming 或直写 inference binding。
5. 前、推理、后处理没有共享一个持久 stream，每阶段创建/销毁或同步 stream，不利于跨阶段重叠。

建议研发实现：

- 支持 tile-based preprocess，不在 SRAM 中同时存放完整 source 和完整 FP32 model tensor。
- 支持 preprocess Kernel 直接写 engine binding DDR，或使用双缓冲 tile 完成 SRAM/DDR 流水。
- pipeline 级复用 stream/event/workspace，避免每帧资源建立和全局同步。
- 为每个 shape 输出编译期 SRAM peak/liveness 报告，在构建时失败，而不是执行时才 OOM。

## 7. 推理图、融合和 Kernel 分析

### 7.1 YOLOv8s 1280×1024 ONNX 图特征

| Operator | Node count | 静态工作量/含义 |
|---|---:|---|
| Conv | 64 | 约 45.852 GMAC |
| Sigmoid | 58 | 约 2.748G element operations |
| Mul | 58 | SiLU 的乘法部分 |
| Split | 8 | C2f 分支 |
| Concat | 17 | C2f/PAN 数据汇聚 |
| Resize | 2 | neck upsample |
| Softmax | 1 | DFL |
| Transpose | 1 | detect output layout |

BatchNorm 已折叠到 Conv 权重，但 SiLU 仍以 `Sigmoid + Mul` 存在。如果编译器未将 `Conv + bias + Sigmoid + Mul` 融合为一个 producer kernel，中间 activation 将被物化并产生 SRAM/DDR 搬运。

### 7.2 Perfetto 可见 Kernel 证据

用户截图中选中的单次 device 区间约 21.37–21.56 ms，两个 device queue 上约 1540 个 slices。主要项：

| Kernel/function | Count | Summed duration |
|---|---:|---:|
| DtoS | 341 | 4.470 ms |
| `conv_3x3x32_tn4_mac8` | 35 | 3.948 ms |
| StoD | 84 | 2.241 ms |
| `mish_f16_f32_f16_all` | 92 | 2.080 ms |
| `conv_3x3x32_tn2_mac8` | 19 | 1.989 ms |
| `conv_1x1x32_tn4_mac8` | 59 | 1.870 ms |
| `mem_copy_2d_align_f16_f16_all` | 16 | 0.613 ms |

`DtoS`/`StoD` 为 device DDR↔SRAM 搬运，不是 demo 打印的 Host H2D/D2H。两者合计约 6.711 ms，已接近 14.72 TFLOPS 下的全模型理论计算下限 6.627 ms。这表明当前首要瓶颈是中间 tensor 搬运、碎片化和尾块利用率，而不是简单的卷积 MAC 数量。

重点观察：

- 约 1540 slices/帧对 64 个 Conv 节点来说明显过于碎片化。
- 92 个 `mish_f16_f32_f16_all` 与 ONNX 的 SiLU `Sigmoid+Mul` 数量接近，显示 activation 未被完整吸收到 Conv producer 中。
- `tn1/tn2` 路径表明小 tile/尾 tile 比例高，对 batch 1 和非 640 的尺寸尤其不利。
- Resize、Split、Concat、Transpose 形成天然融合边界，如果 layout 规则不统一，会额外引入 copy/padding/layout kernels。

### 7.3 精度策略问题

当前推理仅设置全局 `BuilderFlag::kBF16`，demo 没有对每层实际精度、融合区域和 fallback 进行可见化，也没有显式要求 DFL `Softmax + expectation + box decode` 使用 FP32。风险包括：

- DFL Softmax 在 BF16 下可能改变尾部概率和框坐标。
- NMS 前将原始 FP32 输出整体 cast 到 BF16，可能改变 score threshold 附近的候选顺序和 IoU 比较。
- “融合后可运行”不代表“融合前后 tensor 等价”。当前无 layer-wise dump 来定位首个偏差层。

### 7.4 已尝试和最终保留的策略

| 阶段 | 目的 | 结果/决策 |
|---|---|---|
| 全局 FP32 baseline | 先确认原始 ONNX 在设备上的功能/精度上限 | 缺少可复用的完整日志和 mAP 证据，当前不能标记 PASS |
| Conv BF16 + DFL/box decode FP32 | 保留主干性能，保护 DFL 精度 | 是正确的目标精度策略，但当前 demo/SDK 未能稳定、透明地按区域实施和验证 |
| 按融合/编译错误拆图 | 绕过不支持的融合或大工作集 | 会引入应用级中间 tensor 输入输出、精度边界和更多 copy/sync；不适合对客户发布 |
| 从完整 ONNX 构建内存 engine | 不改客户 ONNX，不在 demo 拆模型 | 当前保留方案；每个 pipeline 进程初始化一次，帧间复用 |
| 禁用 disk engine cache | 规避 cached engine 与 fresh engine 输出不等价 | 当前保留方案；牺牲启动时间，根因仍需 SDK 修复 |

应用层不应再通过删除 DFL、切割 ONNX 或按 n/s/m/l/x 增加分支来回避 SDK 问题。正确的产品目标是：用户仍提供一个原生完整 ONNX，编译器内部完成精度分区、分块、spill 和调度。

## 8. 建议的编译器内部分区

下列分区是 SDK 内部编译/调度目标，不是将客户 ONNX 拆成多个文件：

```text
Partition A: Stem + early backbone C2f
  - Conv + bias + SiLU local fusion
  - tile-local SRAM residency

Partition B: late backbone + SPPF
  - keep Conv/activation producer-consumer chains
  - spill only at proven liveness boundaries

Partition C: PAN/FPN neck
  - Resize/Concat are explicit scheduling boundaries
  - normalize layout to avoid transpose/copy between following Conv blocks

Partition D: detection head Conv branches
  - BF16 convolution
  - avoid materializing Sigmoid/Mul when safe

Partition E: DFL + box decode precision island
  - FP32 Softmax, expectation and box decode
  - emit FP32 boxes/scores or a validated mixed-precision representation

Partition F: device postprocess
  - transpose/layout normalization
  - score threshold + ArgMax(class_id, score)
  - compact candidates
  - class-agnostic NMS
  - gather compact [x1,y1,x2,y2,score,class_id]
```

每个 partition 必须有静态 liveness/SRAM peak 预算。如果工作集超过 SRAM，应在编译期用 tile/spill 规划解决，不应在运行时重复申请直到 OOM。

## 9. SRAM 和运行时资源问题

### 9.1 已观察错误

`rpp_server.log` 存在以下可复用错误证据：

```text
allcate SRAM with size 0xfb4b0 failed
rpp_vas_malloc: out of memory
sramAlloc: failed to allocate memory

allcate SRAM with size 0x89d000 failed
rpp_vas_malloc: out of memory
sramAlloc: failed to allocate memory
```

`0xfb4b0` 约 0.982 MiB，`0x89d000` 约 8.613 MiB。即使单次请求小于 23.72 MiB，由于同时存活 buffer、碎片、未及时释放或工作集规划不合理，仍然可以失败。

其他关联证据：

```text
GraphExec ... launch enables SRAM spill (sram_bo_nr=6);
extra StoD/DtoS copies may reduce graph performance.

local event(glb_graph_event) out of resources
graphInstantiate: Failed to create graphexec
stream synchronization timeout ... errno 110
```

这些日志表明问题不仅是模型太大，还包含 graph event 生命周期、失败回滚、SRAM node 管理和 timeout 恢复问题。

### 9.2 对更大尺寸的影响

当前前处理使用完整 FP32 model tensor SRAM，仅输出 tensor 所需空间为：

```text
bytes = H × W × 3 × 4
```

- 1280×1024：15.00 MiB。
- 1280×1280：18.75 MiB，再加 source buffer 已非常接近/超过边界。
- 1600×1600：29.30 MiB，单独 model tensor 已超过当前 SRAM region。

因此在没有 tile preprocess 和编译器 liveness 规划前，不能宣称支持任意更大尺寸。

## 10. 后处理和 NMS 问题

当前后处理图：

```text
FP32 [C,N]
 -> transpose [N,C]
 -> full tensor cast to BF16
 -> slice boxes [N,4] and scores [N,C]
 -> ReduceMax over C for agnostic NMS
 -> NMS returns indices/count
 -> copy ALL boxes and ALL class scores to host
 -> host scans C scores again to recover class_id
 -> restore coordinates
```

这一实现避免了 CPU NMS，但仍存在三个明显问题：

1. **D2H 不 compact。** 1280×1024 COCO 需要回传约 4.5 MiB 的 BF16 boxes/scores，demo 实测打印约 4620 KiB。
2. **OIV7 放大。** 601 类、8400 candidates 的 scores 单独约 9.63 MiB，与 OIV7 后处理历史 13–15 ms 对应。
3. **ArgMax 重复。** device 上做 ReduceMax，host 上再遍历全类别找 class_id；为获取 class_id 付出了全 scores D2H 代价。

建议的设备端后处理：

```text
transpose/layout
 -> threshold + ArgMax(score, class_id)
 -> compact candidates
 -> agnostic NMS on compact scores
 -> gather only selected boxes/scores/class_ids
 -> D2H compact records only
```

建议将 D2H 从 MiB 级降到 `max_detections × compact_record`，200 个结果应远小于 64 KiB。坐标恢复可保留在 host，但 boxes 建议至少在 NMS/gather 前保持 FP32，或先通过数据集证明 BF16 不导致 mAP 下降。

## 11. Engine cache 正确性问题

历史证据：

- YOLOv8s 640×640 使用 cached engine 时 RGB/YUV 均能获得检测结果。
- YOLOv8s 1280×1024 在同一次 `run.sh` 中，RGB fresh build 得到 14 detections，YUV 复用序列化 engine 后得到 0 detections。
- engine 文件 checksum 只能证明文件完整，不能证明反序列化后执行计划与 fresh engine 语义等价。
- YOLOv5 cached engine 正常说明不是所有 engine cache 都失效，更可能是 YOLOv8 高分辨率图上的图/精度/调度状态序列化问题。

当前 demo 已禁用 disk engine cache，从完整 ONNX 构建一个内存 engine 并在 pipeline 生命周期内复用。这是短期安全 workaround，不是 SDK 根因修复。

研发需要完成以下最小复现：

```text
ONNX build -> fresh engine execute -> serialize
           -> deserialize -> cached engine execute
           -> compare every output tensor before postprocess
```

对比必须使用同一份已保存的 FP32 模型输入 tensor，不能用 RGB/YUV 前处理差异替代 engine 对比。

## 12. Perfetto 评估问题

### 12.1 21.56 ms 与 49.7 ms 不是 warmup 重复计算

- Perfetto 截图中选中的 device 执行区间约 21.37–21.56 ms，与 perf 关闭后 demo 的 21.620–21.805 ms 接近。
- `perf_to_file=1` 时 demo 报告的 46–50 ms 主要是 tracing/instrumentation 改变了运行时行为，不是简单地把 warmup 和 measured frame 相加。
- Perfetto 中多 queue slices 可能重叠，对 slices 的 duration 求和不等于实际 wall time。应使用明确的 inference range/correlation ID 做 SQL 聚合。

### 12.2 采集稳定性

已观察到 trace 写入完成后的 teardown 异常：

```text
Trace written into the output file
terminate called after throwing an instance of 'hydrazine::Exception'
Rpp Driver Error - driver::rppCtxGetCurrent ... driver not initialized
```

这一问题不一定破坏已生成的 `.pftrace`，但会让 demo 以 abort/core dump 退出，无法进入自动化性能验证。

### 12.3 需要的 profiler 改进

- 增加 warmup/measured frame 的 range ID 和 frame ID，避免手工拖选时间区间。
- 输出每个 fusion group 的原始 ONNX node 映射、实际精度、kernel 名、tile 参数、SRAM peak/spill bytes、DDR bytes、queue 和 correlation ID。
- 增加自动 Perfetto SQL/摘要 JSON，分开 wall time、sum duration、overlap duration 和队列并行度。
- 修复 trace session 停止与 RPP context 销毁顺序，保证正常退出。
- profiling 开销应单独报告，性能基线始终在 perf 关闭时采集。

## 13. Root cause 分类

### 13.1 已证实

1. **验证闭环不完整。** 已有 `PASS` 不包含 mAP、tensor parity、长时稳定性和更大 shape 边界。
2. **数据搬运占比高。** Perfetto 中 DtoS+StoD 约 6.711 ms，且服务日志明确报告 SRAM spill。
3. **Kernel 过度碎片化。** 单次推理约 1540 slices，activation/copy/layout kernel 数量较高。
4. **后处理回传全量 tensor。** 实现和 demo 打印均显示 1280 COCO 约 4.5 MiB D2H，OIV7 更高。
5. **SRAM/运行时资源失败。** 已记录 OOM、event out of resources、graphInstantiate 失败和 stream timeout。
6. **Profiler 显著扰动性能。** perf 关闭约 21.8 ms，开启后 demo wall time 约 49.7 ms。
7. **cached/fresh engine 曾出现功能性差异。** 高分辨率 YUV 曾由非空变为零检测。

### 13.2 强假设，需研发用工具确认

1. `Conv + SiLU` 融合不完整，导致 activation 物化和额外搬运。
2. DFL/Softmax/box decode 的 BF16 或融合重写导致精度偏差。
3. engine 反序列化未完整恢复高分辨率 YOLOv8 的精度/调度/常量状态。
4. 失败路径的 SRAM node/event 释放不完整，导致后续初始化和执行资源耗尽。
5. 非对齐尺寸和通道尾块触发 `tn1/tn2` 低效 kernel 选择。

## 14. 研发实现目标

### P0：正确性和可观测性

- 提供 FP32 全图基线，并支持 layer/tensor dump。
- 实现并验证 `Conv BF16 + DFL/box decode FP32`，不要求客户修改 ONNX。
- 完成 fresh vs serialized/deserialized engine 原始输出对比工具和自动回归。
- engine 编译时输出 layer precision/fusion/partition/SRAM plan 报告。
- 修复 profiler teardown abort 和资源失败后的回滚/释放。

### P1：稳定性和资源规划

- 构建时检查每个 partition 的 SRAM peak，提前切分/tile/spill，禁止执行时无界重试分配。
- 支持更大输入的 tile preprocess，取消完整 FP32 input tensor 必须常驻 SRAM 的限制。
- 复用 graph/stream/event/workspace，完成 1000 次初始化/销毁和 24 h 连续运行。

### P2：性能优化

- 完整融合 `Conv + bias + SiLU`，减少 activation 物化。
- C2f/PAN 块内跨算子 tile residency，减少 StoD/DtoS。
- 优化 `tn1/tn2` 尾块 kernel 和 layout 选择。
- 实现 device ArgMax + compact + NMS + gather，不回传全 scores tensor。

## 15. 建议验收标准

| 类别 | 指标 | 建议门限 |
|---|---|---|
| 静态合同 | 支持的 detect ONNX | batch 1, static FP32 NCHW, `[1,4+C,N]`, no embedded NMS |
| tensor 等价 | fresh vs cached raw output | cosine similarity ≥ 0.9999，统计误差门限由研发基于 BF16 确认 |
| 精度 | BF16 mixed precision vs FP32 | COCO mAP50-95 下降 ≤ 0.5 个百分点（拟定） |
| RGB/YUV 一致性 | 同一解码图像的检测结果 | 在可解释的色彩/量化公差内一致 |
| 稳定性 | 连续帧 | 24 h，无 OOM、timeout、event leak、crash |
| 反复初始化 | build/destroy | 1000 次，资源占用无单调增长 |
| YOLOv8s 1280 推理 | 阶段目标 | 首期 ≤18 ms；stretch ≤15 ms（非客户承诺） |
| Kernel 碎片 | device slices | 较当前基线减少 ≥30% |
| SRAM/DDR 搬运 | StoD+DtoS duration/bytes | 较当前基线减少 ≥30% |
| NMS D2H | compact results | <64 KiB/frame，不回传全 scores |
| Profiler | 进程退出 | trace 可读且 exit code 0，无 core dump |

所有性能门限必须在 perf 关闭时，经至少 10 次 warmup + 100 次 measured frames 统计 P50/P90/P99；不应只报告 1 次或平均值。

## 16. 建议的完整回归矩阵

| 维度 | 覆盖 |
|---|---|
| 模型规模 | YOLOv8 n/s/m/l/x |
| 类别数 | COCO 80、OIV7 601、客户自定义 1/2/非对齐类别数 |
| 输入 shape | 320、640、960、1280×1024、1280×1280，以及一个明确超出边界的负向用例 |
| 输入格式 | RGB/BGR HWC、I420；同源图像对比 |
| 精度 | FP32、全 BF16、Conv BF16 + DFL FP32 |
| engine 状态 | fresh in-memory、serialized/deserialized、重启 server 后复用 |
| 运行时 | 单帧、100-loop、24 h、1000 次 init/destroy |
| profiling | perf off baseline、host+device trace、device-only trace |
| 结果 | raw tensor、decode 前后、NMS 后、mAP、延迟、内存/资源趋势 |

## 17. 当前可发布边界

在 SDK 整改和完整认证前，建议对外描述为：

- 提供 YOLOv8 static detect ONNX 参考应用和已测规格。
- 已进行 640×640 和 1280×1024 的工程 smoke/性能测量。
- 客户模型需要在目标 SDK/驱动/固件上执行精度和稳定性验证。
- 不承诺任意分辨率、任意 YOLOv8 任务、动态 shape、内嵌 NMS 或未验证的精度保持。
- disk engine cache 暂不作为 YOLOv8 客户路径，直到序列化等价性问题关闭。

## 18. 证据索引

| 证据 | 路径/来源 |
|---|---|
| 当前推理构建 | `rpp/inference/rpp_infer_engine.cpp` |
| 当前前处理 | `rpp/preprocess/rpp_yolo_preprocessor.cpp` |
| 当前 transpose/slice/NMS | `rpp/postprocess/rpp_yolov8_postprocessor.cpp` |
| 20-loop 性能日志 | `build/logs/benchmark_all_*.log` |
| SRAM/OOM/spill/event/timeout | `build/logs/rpp_server.log` |
| SRAM region | `/tmp/rpp/meminfo.ini` |
| 历史开发记录 | `AI_Log.md`, Git commits `4cdc714`, `b72e0da`, `880753d`, `adce241` |
| cached engine 零检测 | 用户提供的 640/1280 RGB/YUV 运行日志 |
| Perfetto kernel 分布 | 用户提供的 Perfetto 截图；原始 trace 待重新保留 |

## 19. 人工复核项

- [ ] 确认 16 TFLOPS 是 BF16 FLOPS 还是 MAC/s，以及 0.92 系数的官方含义。
- [ ] 锁定 SDK、driver、firmware、板卡频率和温度/功耗配置。
- [ ] 为全部模型重新保留原始 benchmark、engine build 和 accuracy 日志。
- [ ] 用类别正确的 label map 完成 OIV7 精度验证。
- [ ] 确认错误日志与具体模型/shape/correlation ID 的一对一关联。
- [ ] 审批拟定的 mAP、延迟、Kernel 数和 D2H 验收门限。
