# YOLOv8 NMS 参考验证设计

## 1. 目的

本设计为 YOLOv8 Detect 后处理建立一套可重复、机器可读的 NMS 诊断参考，用于区分以下问题：

- FP32 与 BF16 边界量化造成的 score、排序或 IoU 差异；
- 标准 Greedy NMS 与“对所有高分候选抑制”的 Fast-NMS 类语义差异；
- 推理 Head 已经发生的数值漂移；
- 输出 Layout、阈值、类别策略、Letterbox 恢复或候选容量合同错误；
- 26880、33600、42840 Anchor 下的容量和索引边界问题。

该参考仅用于 Host 侧离线验证，不替换产品运行时的 RPP `opt_nms`。

> **重要：** 单张图片或合成 Case 只能证明实现一致性，不能证明模型精度不变。对外发布“精度不变”前仍需使用代表性数据集完成 mAP 验证。

## 2. 范围

### 2.1 包含范围

- YOLOv8 Detect 集成输出：`[1, 4+C, N]`、`[1, N, 4+C]` 及去掉 Batch 维的等价形式；
- FP32 Head 或以 `uint16` 原始位保存的 BF16 Head；
- COCO 等单标签 best-class 解码；
- Class-agnostic 和 class-aware NMS；
- FP32/BF16 与 Greedy/all-higher 四种诊断参考；
- 当前应用 JSON 与四种参考之间的类别、IoU、score 对比；
- 候选容量溢出检查和根因分类；
- 640×640、1280×1024、1920×1088 对应的大 Anchor 合同验证。

### 2.2 不包含范围

- Segment、Pose、Classification 或 OBB；
- Host NMS 产品回退；
- 替换或修改当前 RPP `opt_nms`；
- 从六个分离的 DFL regression/class 平面直接解码。分离平面必须先按当前 DFL、Sigmoid 和坐标合同重建为 `[N, 4+C]`；
- 通过合成 Case 声明 mAP、客户数据集精度或最终性能结论。

## 3. 设计约束

产品运行时继续满足以下约束：

| 约束 | 要求 |
|---|---|
| ONNX | 保持客户提供的完整原生 ONNX 语义 |
| NMS | 使用项目内 RPP `opt_nms`，不使用 Host NMS |
| SRAM | 物理 24 MiB，设计预算不超过 22 MiB |
| 数据驻留 | Preprocess、Inference、DFL/Decode、NMS、Gather、坐标恢复在设备侧执行 |
| 传输 | 每帧一个输入 H2D、一个固定容量紧凑结果 D2H |
| 同步 | 不增加 count/index D2H 或由其产生的隐藏 Host 同步 |
| 精度 | 不把 FP32 存储误表述为恢复 BF16 计算已经损失的精度 |

离线验证工具不属于产品 E2E 性能路径，其 Host 计算时间不能计入或替代 RPP 后处理性能。

## 4. 环境基线

| 组件 | 版本/状态 | 来源 |
|---|---|---|
| RPP SDK | 1.6.12.1，构建时间 `20261203_194059` | `/usr/local/rpp/doc/creation_timestamp.txt` |
| YOLOv8 分支 | `1.6.12` | 当前仓库 |
| 设计基线 Commit | `deb58d5c1785` | 当前仓库 |
| Python | 3.13.11 | 本机验证 |
| NumPy | 2.4.2 | 本机验证 |
| 设备运行验证 | 待确认 | 需要设备恢复后执行 |

## 5. 输入与输出

### 5.1 Canonical Head

所有参考算法使用统一的 FP32 Canonical Head：

```text
rows: [N, 4 + C]
row : [center_x, center_y, width, height, class_0, ..., class_C-1]
class values: probability, not logits
```

`nms_reference.py` 接受：

- `.npy`：一个 Head 数组；
- `.npz`：只包含一个 Head 数组；
- `.bin`：FP32 或 BF16 原始数据，必须同时指定行数、维度和 Layout。

BF16 `.bin` 必须以 `uint16` 保存 BF16 原始位，不能先转换为 FP16。

### 5.2 应用输出

可选的应用结果使用当前 demo JSON 合同：

```json
{
  "detections": [
    {
      "class_id": 0,
      "confidence": 0.93,
      "box": [204, 286, 179, 396]
    }
  ]
}
```

### 5.3 机器可读报告

报告包含：

- Head shape、类别数、阈值和类别策略；
- FP32/BF16 阈值后的候选数；
- 候选容量是否溢出；
- 四种参考的选择数量、原始行号和检测记录；
- 应用结果与各参考的一对一类别/IoU/score 对比；
- 诊断类别及验证范围声明；
- 输入文件路径和 SHA-256。

## 6. 参考算法

### 6.1 四参考矩阵

| 名称 | 输入数值 | 抑制集合 | 用途 |
|---|---|---|---|
| `fp32_greedy` | 原始 FP32 | 仅已选框 | ONNX/标准 NMS 语义基准 |
| `bf16_greedy` | RNE BF16 后转 FP32 | 仅已选框 | 识别 BF16 边界影响 |
| `fp32_all_higher` | 原始 FP32 | 所有更高分候选 | 识别 Fast-NMS 类链式抑制 |
| `bf16_all_higher` | RNE BF16 后转 FP32 | 所有更高分候选 | 逼近 BF16 `opt_nms` 诊断语义 |

BF16 转换使用 round-to-nearest-even，与当前设备 Kernel 的 FP32→BF16 转换策略对齐。相同 score 使用稳定排序，保持原始 Anchor 行号顺序。

### 6.2 Greedy 与 all-higher 的关键差异

对链式框 `A-B-C`，若 `A` 与 `B` 重叠、`B` 与 `C` 重叠，但 `A` 与 `C` 不重叠：

```text
Greedy:
A selected -> B suppressed -> C compares with selected A -> C selected

all-higher:
A accepted -> B suppressed -> C still compares with higher-score B -> C suppressed
```

因此 Greedy 结果为 2，all-higher 结果为 1。该 Case 用于明确区分语义，不能用“检测数量接近”替代。

### 6.3 阈值与类别规则

- score 条件为 `score >= threshold`，与当前候选压缩 Kernel 一致；
- best-class 在每行执行，完全相同的 score 选择最小 class ID；
- 默认与 demo 一致，使用 class-agnostic NMS；
- class-aware 模式只抑制同类别框；
- IoU 抑制条件为 `IoU > threshold`。

## 7. 数据流

```text
FP32 ORT Head -------------------------------+
                                               |
BF16 Engine Head -> Canonical [N,4+C] --------+--> four references
                                               |       |
Application compact JSON ----------------------+       +--> one-to-one match
                                                       |
Model/input/config hash -------------------------------+--> JSON report
                                                               |
                                                               +--> root-cause category
```

产品运行时数据流保持不变：

```text
one H2D -> RPP preprocess -> OpenRT inference -> DFL/decode
        -> stable candidate compaction -> opt_nms -> gather/restore
        -> one fixed compact D2H
```

## 8. 根因分类规则

| 诊断类别 | 触发条件 | 后续动作 |
|---|---|---|
| `candidate_capacity_overflow` | 阈值后候选数大于容量 | 调整自适应容量/分区，不允许静默截断 |
| `all_higher_suppression_semantics` | 仅匹配 all-higher 参考 | 记录 Fast-NMS 语义差异；需要标准 Greedy 时由 SDK/RPP 提供高性能策略 |
| `bf16_boundary_difference` | 匹配 BF16 Greedy，不匹配 FP32 Greedy | 检查 score、IoU、DFL/Softmax 精度边界 |
| `bf16_and_all_higher_difference` | 仅匹配 BF16 all-higher | 同时检查 BF16 和 NMS 抑制语义 |
| `upstream_inference_or_contract_difference` | 四种参考均不匹配 | 比较 Engine 原始 Head、DFL、Layout、Sigmoid、Letterbox 和阈值合同 |
| `no_observable_nms_difference` | 四种参考均匹配 | 当前样本没有暴露数值或语义差异，不代表数据集无差异 |
| `ambiguous_multiple_reference_match` | 部分参考同时匹配 | 保留原始行号和 tensor，扩大边界 Case 后再判断 |

该分类是诊断提示，不是自动 Root Cause 结论。

## 9. 合成验证矩阵

| Case | 验证目标 | 预期 |
|---|---|---|
| `suppression_chain` | Greedy 与 all-higher | 2 vs 1 |
| `iou_vs_distance_iou` | IoU 与距离类指标语义 | 按 IoU 抑制 |
| `threshold` | `>=0.25` 及 BF16 阈值跨越 | FP32 2，BF16 3 |
| `class_tie` | BF16 后类别并列 | 稳定选择最小 class ID |
| `class_policy` | Agnostic 与 class-aware | 1 vs 2 |
| `over_output_capacity` | 结果容量上限 | 稳定保留前 200 个结果 |
| `border` | 图片边界裁剪 | 不输出负尺寸框 |
| `letterbox` | Pad/Scale 坐标恢复 | 恢复至源图坐标 |
| `empty` | 零候选 | 输出 0 个结果 |
| `large_26880` | 1280×1024 Anchor 合同 | 稀疏候选稳定通过 |
| `large_33600` | 扩展大 Anchor 合同 | 稀疏候选稳定通过 |
| `large_42840` | 1920×1088 Anchor 合同 | 稀疏候选稳定通过 |

合成大 Anchor Case 仅验证 Shape、索引和稀疏容量，不证明真实大模型精度或 SRAM 执行通过。

### 9.1 当前 Host 验证证据

2026-12-07 在上述环境完成以下不依赖 RPP 设备的验证：

| 检查 | 结果 | 说明 |
|---|---|---|
| Python 单元测试 | PASS，15/15 | 覆盖 NMS 语义、BF16、容量、Layout、Letterbox、大 Anchor、Tensor 对比和六路 DFL 重建 |
| 确定性 Fixture 生成 | PASS，12 个 Case | 每个 NPZ 均记录 SHA-256 和四参考 Count |
| 15 个 ONNX 静态合同 | PASS，15/15 | n/s/m/l/x × 三种分辨率的输出和 stride-8 regression shape |
| 42840 Anchor CLI | PASS | FP32/BF16 候选 8，无容量溢出 |

真实 YOLOv8n ONNX 的 FP32 ORT Head 可被参考工具正确规范化：

| 模型 Shape | ORT 输出 | FP32 Greedy | BF16 Greedy | FP32 all-higher | BF16 all-higher | 容量 |
|---|---|---:|---:|---:|---:|---|
| 640×640 | `[1,84,8400]` | 14 | 14 | 13 | 13 | PASS |
| 1280×1024 | `[1,84,26880]` | 13 | 13 | 13 | 13 | PASS |
| 1920×1088 | `[1,84,42840]` | 15 | 15 | 15 | 15 | PASS |

640×640 的 `14 vs 13` 再现了 Greedy 与 all-higher 的语义差异。此表是相同单图上的 Host 参考结果，不是 RPP 应用验证、性能结果或数据集 mAP。

使用工作区已保留的 n640 应用 JSON 进行离线诊断时，应用的 13 个结果同时匹配 FP32/BF16 all-higher 参考，不匹配两个 Greedy 参考，分类为 `all_higher_suppression_semantics`。在 `IoU >= 0.90`、`score abs <= 0.04` 的诊断门限下，FP32 all-higher 的最小匹配 IoU 为 `0.91485`，最大 score 绝对差为 `0.00674`。该结果解释当前样例的 `14 vs 13`，但仍不能替代数据集 mAP。

### 9.2 当前设备矩阵证据

SDK 1.6.12.1 环境在 2026-12-07 完成 n/s/m/l/x × 640×640、1280×1024、1920×1088 × RGB/I420 的单图验证：

| 检查 | 结果 | 说明 |
|---|---|---|
| 可运行性 | PASS，30/30 | 均完成 Engine 构建、Warmup、测量和渲染，无 SRAM/Queue 错误 |
| 非空检测 | PASS，30/30 | 每个组合均产生至少一个检测 |
| 严格单图框级 Gate | PASS，24/30 | `IoU >= 0.90` 且 `score abs <= 0.04`，四参考中至少一个匹配 |
| 应用 vs 原始 BF16 Engine Head | PASS | 对有代表性的失败项重建六路 DFL 后，应用结果与 Engine Head 参考匹配 |
| 候选容量 | PASS | 未观察到 2816 候选容量溢出 |

六个严格 Gate 未通过项中，三个仅是小框 IoU 或 score 门限差异；另外三个在 FP32 ORT 中比 BF16 Engine 多一个框。原始六路输出证明丢失发生在推理输出、早于设备 DFL/NMS：

| Case | FP32 ORT | BF16 Engine/Application | 越界目标 |
|---|---:|---:|---|
| 1920×1088 s RGB | 14 | 13 | class 0，`0.2555 -> 0.2451` |
| 1920×1088 l I420 | 2 | 1 | class 38，`0.3082 -> 0.2490` |
| 1920×1088 x RGB | 16 | 15 | class 74，`0.2590 -> 0.2295` |

这三项是 BF16 Engine 相对 FP32 ORT 的置信度阈值跨越，不是 `opt_nms`、DFL 索引或候选容量错误。将 Detect 末端卷积直接输出 FP32 的实验在首次 enqueue 时被 SDK 拒绝，错误为 `conv_opt_kernel_params does not support output DNN data type ... DNN_DATA_FLOAT`；请求 FP32 计算但保持 BF16 输出可运行，但上述分数不变。因此未保留该实验实现，也未降低产品置信度阈值。

## 10. 使用方法

### 10.1 运行单元测试

```bash
python3 -m unittest tools/validation/test_nms_reference.py -v
```

验收条件：15 个 Case 全部显示 `ok`。

### 10.2 生成确定性合成 Head

```bash
python3 tools/validation/nms_reference.py generate-fixtures \
  --output-dir build/validation/nms_reference/fixtures
```

输出的 `manifest.json` 包含每个压缩 NPZ 的 SHA-256 和四参考检测数量。

### 10.3 分析 FP32 `[C,N]` Head

```bash
python3 tools/validation/nms_reference.py analyze-head \
  --head /path/to/yolov8_head.npy \
  --layout cn \
  --source-width 1280 \
  --source-height 720 \
  --model-width 1280 \
  --model-height 1024 \
  --application-json build/validation/application.json \
  --report build/validation/nms_reference/report.json
```

### 10.4 分析 BF16 原始 Head

```bash
python3 tools/validation/nms_reference.py analyze-head \
  --head /path/to/yolov8_head_bf16.bin \
  --head-dtype bf16 \
  --layout nc \
  --rows 42840 \
  --dimensions 84 \
  --report build/validation/nms_reference/bf16_42840.json
```

### 10.5 直接运行 ONNX FP32 参考并诊断应用 JSON

```bash
python3 tools/validation/nms_reference.py analyze-onnx \
  --model /path/to/yolov8n_640x640_sim.onnx \
  --input assets/test.jpg \
  --format rgb \
  --application-json build/validation/n640_rgb.json \
  --report build/validation/n640_rgb_nms_reference.json
```

I420 输入额外提供源帧尺寸：

```bash
python3 tools/validation/nms_reference.py analyze-onnx \
  --model /path/to/yolov8n_1280x1024_sim.onnx \
  --input assets/test_0.yuv \
  --format i420 \
  --input-width 1280 \
  --input-height 720 \
  --application-json build/validation/n1280_yuv.json \
  --report build/validation/n1280_yuv_nms_reference.json
```

### 10.6 重建并诊断六路 BF16 DFL 输出

应用使用 `--dump-inference-prefix` 生成 debug-only 输入、六路输出和 manifest 后运行：

```bash
python3 tools/validation/nms_reference.py analyze-onnx \
  --model /path/to/yolov8s_1920x1088_sim.onnx \
  --input build/assets/test.jpg \
  --format rgb \
  --application-json build/validation/application.json \
  --engine-input build/validation/raw.model_input.fp32.bin \
  --engine-split-manifest build/validation/raw.manifest.json \
  --report build/validation/full_reference.json
```

该开关默认关闭，并在测量循环之外增加 D2H，仅用于定位问题，不得用于发布性能数据。

## 11. 发布验证流程

对每个发布模型和输入类型保留以下证据：

1. 模型、输入、SDK 和应用 Commit 的 SHA-256/版本；
2. FP32 ONNX Runtime Head；
3. BF16 Engine 原始 Head 或分离 DFL 平面及其重建记录；
4. 四参考 JSON；
5. 应用紧凑输出 JSON 和渲染图；
6. 一对一检测对比报告；
7. 一次 Warmup 加至少 20 次测量的性能 JSON；
8. RGB 与 I420 YUV；
9. n/s/m/l/x × 640×640、1280×1024、1920×1088；
10. 代表性数据集 mAP，而不仅是单图 Count/IoU。

要求：

- Integer、Index、Count 合同精确一致；
- 图分割或 IR 等价验证的目标 IoU 至少 0.99，除非产品合同另有批准；
- 候选容量不得溢出，不允许静默截断；
- 最大模型和最大分辨率必须通过首次运行与重复运行；
- E2E 性能只能在精度 Gate 通过后发布。

## 12. 后续实现接口

### P0：接入当前 Engine 原始输出（已完成）

- 提供 Debug-only 原始 Head/DFL dump；
- Dump 不进入默认性能路径；
- 记录 dtype、shape、layout、byte count 和 SHA-256；
- 六平面 DFL 重建复用当前 Kernel 的 DFL、Sigmoid、Scale/Stride 合同。

### P1：自动模型矩阵（单图手工编排已完成，自动化待完成）

- 自动执行 15 个 detect 模型的 RGB/YUV 单图一致性；
- 将失败归类为 inference、precision、NMS、geometry 或 capacity；
- 设备故障、超时或 SRAM 错误立即停止，不自动重启服务或复位设备。

### P2：SDK/RPP NMS 能力

研发侧目标接口应同时满足：

- 至少支持 42840 Anchors；
- 在 22 MiB SRAM 预算内工作；
- 支持明确的 Greedy/accuracy 策略；
- 保留 `opt_nms` 的设备驻留和紧凑输出；
- 不增加 count D2H 或中间 Host 同步；
- 在相同 raw Head 上通过本设计的 selection index 和检测结果对比。

## 13. 风险与限制

- 当前工具支持集成 `[N,4+C]` Head 和 debug manifest 描述的六路 BF16 DFL 平面；
- BF16 Engine 与 FP32 ORT 的差异可能来自模型内部，不应归因于 NMS；
- all-higher 是用于识别链式抑制的诊断模型，不声明与所有 `opt_nms` 内部细节逐位等价；
- 合成大 Anchor Case 不覆盖真实激活分布、SRAM 峰值或性能；
- 当前 30/30 设备可运行性已验证，但 24/30 严格单图 Gate 不能替代数据集 mAP。

## 14. AI 辅助边界

| 项目 | AI 可协助 | 必须人工审核 |
|---|---|---|
| 参考算法与测试脚本 | 是 | 是 |
| 合成 Case | 是 | 是 |
| 根因分类建议 | 是 | 是 |
| SDK API/Kernel 行为结论 | 否 | 是 |
| 性能结论 | 否 | 是 |
| 客户精度与发布承诺 | 否 | 是 |

## 15. Review Checklist

- [ ] 确认发布模型的输出是 probability，不是 logits。
- [ ] 确认 RGB/YUV Letterbox 与工具参数完全一致。
- [ ] 确认 `>=` 阈值、IoU `>` 抑制和 class-agnostic 默认值。
- [ ] 确认 BF16 dump 使用原始 `uint16` 位而不是 FP16。
- [ ] 确认候选容量溢出作为失败处理。
- [ ] 确认未把 Host 参考加入产品运行时。
- [ ] 确认没有新增第二次 D2H 或 count/index Host 同步。
- [ ] 完成真实模型矩阵和数据集 mAP 后再声明精度状态。
- [ ] SDK/API、硬件能力、性能和最终客户发布内容完成人工审核。
