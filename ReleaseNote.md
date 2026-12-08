# Release Notes

## SDK 1.6.12.1 Optimization Update (Branch 1.6.12)

| Item | Value |
|---|---|
| Application release | 1.6.12 |
| Release date | 2026-12-08 |
| SDK | 1.6.12.1 (`xdl_sdk_1.6.12.1_x86_64_debian.run`) |
| Scope | Static COCO80 YOLOv8 detection |

This update reduces YOLOv8 preprocessing, inference-stage, and postprocessing overhead without changing the customer ONNX graph. Preprocessing initializes only the actual letterbox padding bands before writing resized RGB/I420 content. The inference planner selects one, two, or three device-connected engines from frontier tensor shapes and SRAM gates. For split DFL heads, RPP retains all three class planes in SRAM, applies the class threshold and stable index scan before DFL, then decodes only qualified rows. One fused row kernel and one record kernel pack all three scales. The full-anchor decoded-box tensor and full `[N,84]` row tensor are no longer materialized before `opt_nms`.

- Qualified scope: COCO80 YOLOv8n/s/m/l/x detection at 640×640, 1280×1024, 1920×1088, and 2560×1440. All 20 RGB profiles completed one warmup plus 20 measured frames; all 40 RGB/I420 functional workload combinations completed without SRAM or queue failure.
- Numerical regression: the first 30 RGB/I420 detection JSON files remained byte-identical to the accepted selected-only DFL baseline at commit `15aea8e`. Frozen 1920×1088 YOLOv8n RGB and I420 results from commit `8f93c25` also remained byte-identical. The 2560×1440 family passed the documented FP32-reference single-input checks.
- Inference planning: all 640×640 profiles use one integrated-output engine. Larger profiles use the smallest validated one-, two-, or three-engine plan. At 2560×1440, YOLOv8l uses two engines and YOLOv8x uses three, with the `model.4`, `model.6`, and `model.9` live frontier retained in device DDR. Every mode is created from the original ONNX without a derived model, Host intermediate, or persistent engine file.
- Preprocessing: Host input still performs one H2D into device DDR. RPP copies the required source/output partition into SRAM, clears only the top/bottom/left/right letterbox bands, and writes the resized normalized content. The complete model tensor is no longer cleared on every frame.
- SRAM planning: split-head preparation uses 7,193,600 bytes at 1280×1024, 11,431,424 bytes at 1920×1088, and 20,129,920 bytes at 2560×1440. The largest active postprocessing workspace remains within the 22 MiB application planning limit.
- Performance: the updated warmup-plus-20-frame RGB measurements for all 20 profiles are published in `README.md`. End-to-end results span 13.248 ms for YOLOv8n 640×640 through 438.413 ms for YOLOv8x 2560×1440 in the qualified environment.
- Boundary contract: preprocessing still performs one input H2D per frame, postprocessing still performs one compact-result D2H, and the project-local `opt_nms` implementation remains in use.
- Timing visibility: the report now separates class filter/scan, selected-row DFL decode, selected-row packing, `opt_nms`, gather, restore/compact, and runtime residual time.

> **Review required:** Performance values are reference measurements from the qualified SDK 1.6.12.1 environment with Perfetto file tracing disabled. Revalidate dataset-level mAP and target-system performance before customer deployment claims.

> **2560×1440 numerical boundary:** On the supplied RGB image, YOLOv8x matched all 13 FP32 detections at `score >= 0.30` with minimum IoU 0.9715. On the supplied I420 frame it matched FP32 at `score >= 0.35`; the FP32-only lower-score detection was 0.3179. These results do not replace dataset-level mAP validation.

## Previous Release: RPP-Accelerated YOLOv8 Application V2.0

| Item | Value |
|---|---|
| Release version | V2.0 |
| Target code | Historical V2.0 baseline |
| Validation | Clean build and RGB/I420 YUV functional validation passed |

### Validated Models

Fifteen static FP32 detection profiles were validated: COCO and OIV7 YOLOv8n/s/m/l/x at 640×640, plus COCO YOLOv8n/s/m/l/x at 1280×1024. RGB application validation passed for all profiles; the 1280×1024 family also passed the I420 YUV application.

Complete 640×640 and 1280×1024 performance tables are published in `README.md`. The table below summarizes the 1280×1024 COCO measurements.

| Model | End-to-end latency | FPS | Status |
|---|---:|---:|---|
| YOLOv8n | 23.088 ms | 43.313 | PASS |
| YOLOv8s | 33.471 ms | 29.876 | PASS |
| YOLOv8m | 64.480 ms | 15.509 | PASS |
| YOLOv8l | 93.323 ms | 10.716 | PASS |
| YOLOv8x | 148.337 ms | 6.741 | PASS |

These measurements are reference results from the validated RPP environment. Performance may vary with the accelerator, SDK, driver, firmware, and operating conditions.

### Added

- Added modular OpenRT/RPP execution components:
  - `rpp/inference/RppInferEngine` for ONNX parsing, OpenRT engine creation, binding buffer ownership, and synchronous inference.
  - `rpp/preprocess/RppYoloPreprocessor` and RPP kernels for RGB/BGR image and I420 YUV frame preprocessing.
  - `rpp/postprocess/YoloV8Postprocessor` for a fused RPP transpose, BF16 cast, box/class slicing, and OpenRT `addNMS` graph.
- Added reusable YOLOv8 application components under `src/yolov8/`.
- Added shared utility components under `src/utils/`.
- Added optional `src/perf/PerfTraceSession` for `rpp_perf` trace capture.
- Added standard scripts under `scripts/` for build, run, and benchmark workflows.
- Added public documentation entries under `docs/` and module README files.
- Added `weights/.gitkeep` so the local model directory exists while ONNX files remain ignored by Git.
- Added detailed README coverage for the root project, demos, RPP modules, OpenRT inference, YOLOv8 application layer, utilities, performance trace helper, and API index.
- Added dedicated bilingual preprocess and postprocess module README files to match the YOLOv5 package structure.
- Added in-memory BF16 engine initialization from the complete ONNX graph. One initialized pipeline reuses the same engine for all frames processed during its lifetime.
- Added YOLOv5-style stage banners, progress display, performance reports, and separate end-to-end/OpenRT inference FPS output.

### Changed

- Standardized release history as `ReleaseNote.md`.
- Standardized reusable helpers under `src/utils/`.
- Standardized the inference wrapper under `rpp/inference/`.
- Moved logo assets to `docs/logo/`.
- Moved the sample RGB image to `assets/test.jpg`.
- Updated CMake to build `rpp_inference` and use the V2.0 directory layout.
- Decoupled building from model availability: `scripts/build.sh` no longer downloads or verifies ONNX files.
- Updated run and benchmark workflows to accept an external ONNX path through `-m/--model`, with an optional user-provided `weights/yolov8s.onnx` fallback matching YOLOv5 behavior; the release itself still contains no model.
- Updated demo binary options to match the YOLOv5 convention: required `-m/--model`, `-i/--input`, `-o/--output`, and configurable loop count.
- Updated inference initialization to build directly from the supplied ONNX model. The application does not create or load persistent engine files.
- Updated public documentation to use `ReleaseNote.md`, OpenRT naming, and current YOLOv8 module names consistently.
- Updated `.gitignore` coverage for build outputs, generated runtime artifacts, and user-provided ONNX/model files.
- Added validated 1280×1024 YOLOv8n/s/m/l/x model contracts and measured RGB performance.

### Fixed

- Corrected I420 YUV detection with the validated 1280×1024 YOLOv8 output contract.
- Ensured RGB and I420 YUV workloads use the complete original ONNX graph without modifying the customer model.
- Ensured an initialized `YoloV8Pipeline` reuses its in-memory engine across warmup and measured frames.

### Removed

- Removed the root `build.sh` entry in favor of `scripts/build.sh`.
- Removed the old `doc/` layout after moving public documentation under `docs/`.

---

## SDK 1.6.12.1 优化更新（1.6.12 分支）

| 项目 | 内容 |
|---|---|
| 应用版本 | 1.6.12 |
| 发布日期 | 2026-12-08 |
| SDK | 1.6.12.1（`xdl_sdk_1.6.12.1_x86_64_debian.run`） |
| 范围 | 静态 COCO80 YOLOv8 检测 |

本次更新在不改写客户 ONNX 图的前提下，降低 YOLOv8 前处理、推理 stage 和后处理开销。前处理在写入 resize 后的 RGB/I420 内容前，只初始化实际 letterbox padding 区域。推理规划器根据 frontier tensor shape 和 SRAM 门槛自动选择一、二或三个 device 连接的 engine。对于拆分 DFL head，RPP 将三路 class plane 保留在 SRAM 中，先执行类别阈值筛选和稳定索引扫描，再仅对命中行执行 DFL 解码，并通过一次融合行 kernel 和一次记录 kernel 完成三尺度打包。进入 `opt_nms` 前不再物化全 anchor 解码框 tensor 和完整 `[N,84]` 行 tensor。

- 验证范围：640×640、1280×1024、1920×1088 和 2560×1440 下的 COCO80 YOLOv8n/s/m/l/x 检测模型。20 个 RGB 规格均完成一次 warmup 和 20 帧正式测量，40 个 RGB/I420 功能 workload 组合均完成运行，未发生 SRAM 或 Queue 错误。
- 数值回归：前 30 个 RGB/I420 检测 JSON 均与提交 `15aea8e` 的已接受 selected-only DFL 基线逐字节一致；冻结提交 `8f93c25` 的 1920×1088 YOLOv8n RGB 和 I420 结果也继续保持逐字节一致。2560×1440 系列通过文档所述的单输入 FP32 参考检查。
- 推理规划：640×640 全系列使用一个集成输出 engine；更大规格使用已验证可通过的最小一、二或三 engine 方案。2560×1440 下 YOLOv8l 使用两个 engine，YOLOv8x 使用三个，并在 device DDR 中保留 `model.4`、`model.6` 和 `model.9` 的活跃 frontier。所有模式都从原生 ONNX 创建，不生成派生模型、Host 中间数据或持久化 engine 文件。
- 前处理：Host 输入仍只执行一次 H2D 到 device DDR；RPP 将所需 source/output partition 搬入 SRAM，仅清零 top/bottom/left/right letterbox 区域并写入 resize、归一化后的内容，不再逐帧清空完整模型 tensor。
- SRAM 规划：拆分 head 准备 workspace 在 1280×1024 下为 7,193,600 字节、1920×1088 下为 11,431,424 字节、2560×1440 下为 20,129,920 字节；最大的活跃后处理 workspace 仍低于应用的 22 MiB 规划上限。
- 性能：20 个规格更新后的 warmup + 20 帧 RGB 测量数据见 `README.md`。合格环境下的端到端结果从 YOLOv8n 640×640 的 13.248 ms 到 YOLOv8x 2560×1440 的 438.413 ms。
- 边界契约：每帧前处理仍只有一次输入 H2D，后处理仍只有一次紧凑结果 D2H，并继续使用工程内置 `opt_nms` 实现。
- 计时可见性：性能报告现在分别展示类别筛选/扫描、命中行 DFL、命中行打包、`opt_nms`、gather、坐标恢复/压缩和 runtime residual。

> **需要复核：** 性能数据来自关闭 Perfetto 文件追踪的 SDK 1.6.12.1 合格环境，仅作为参考。对外进行客户部署声明前，仍需重新验证数据集级 mAP 和目标系统性能。

> **2560×1440 数值边界：** 对所提供 RGB 图片，YOLOv8x 在 `score >= 0.30` 时与 FP32 的 13 个检测全部匹配，最小 IoU 为 0.9715；对所提供 I420 帧，在 `score >= 0.35` 时与 FP32 匹配，FP32 独有的较低分检测置信度为 0.3179。这些结果不能替代数据集级 mAP 验证。

## 历史版本：RPP 加速 YOLOv8 应用 V2.0

| 项目 | 内容 |
|---|---|
| 发布版本 | V2.0 |
| 目标代码 | 历史 V2.0 基线 |
| 验证状态 | 干净构建以及 RGB/I420 YUV 功能验证已通过 |

### 已验证模型

共 15 个静态 FP32 检测规格通过验证：640×640 下的 COCO 和 OIV7 YOLOv8n/s/m/l/x，以及 1280×1024 下的 COCO YOLOv8n/s/m/l/x。全部规格均通过 RGB 应用验证；1280×1024 系列同时通过 I420 YUV 应用验证。

完整的 640×640 和 1280×1024 性能表见 `README.md`。下表汇总 1280×1024 COCO 测量结果。

| 模型 | 端到端耗时 | FPS | 状态 |
|---|---:|---:|---|
| YOLOv8n | 23.088 ms | 43.313 | PASS |
| YOLOv8s | 33.471 ms | 29.876 | PASS |
| YOLOv8m | 64.480 ms | 15.509 | PASS |
| YOLOv8l | 93.323 ms | 10.716 | PASS |
| YOLOv8x | 148.337 ms | 6.741 | PASS |

这些数据是已验证 RPP 环境下的参考结果；实际性能可能随加速卡、SDK、驱动、固件和运行条件变化。

### 新增

- 新增模块化 OpenRT/RPP 执行组件：
  - `rpp/inference/RppInferEngine`：负责 ONNX 解析、OpenRT engine 创建、binding buffer 管理和同步推理。
  - `rpp/preprocess/RppYoloPreprocessor` 及 RPP kernel：负责 RGB/BGR 图片和 I420 YUV 帧前处理。
  - `rpp/postprocess/YoloV8Postprocessor`：负责融合的 RPP 转置、BF16 转换、框/类别切分和 OpenRT `addNMS` 图。
- 新增 `src/yolov8/` 可复用 YOLOv8 应用组件。
- 新增 `src/utils/` 公共工具组件。
- 新增 `src/perf/PerfTraceSession`，用于采集可选 `rpp_perf` trace。
- 新增 `scripts/` 标准构建、运行和 benchmark 入口。
- 新增 `docs/` 公开文档入口和模块 README。
- 新增 `weights/.gitkeep`，保留本地模型目录，同时继续忽略 ONNX 模型文件。
- 新增根目录、demo、RPP 模块、OpenRT 推理、YOLOv8 应用层、工具、性能 trace 辅助和 API 索引的详细 README 覆盖。
- 新增独立的双语前处理和后处理模块 README，与 YOLOv5 软件包结构保持一致。
- 新增从完整 ONNX 图构建内存常驻 BF16 engine 的初始化流程。同一个 pipeline 实例在其生命周期内为所有帧复用该 engine。
- 新增与 YOLOv5 一致的阶段 banner、进度显示、性能报告，以及独立的端到端/OpenRT 推理 FPS。

### 变更

- 发布记录统一命名为 `ReleaseNote.md`。
- 可复用 helper 统一放在 `src/utils/`。
- 推理封装统一放在 `rpp/inference/`。
- logo 资源移动到 `docs/logo/`。
- RGB 示例图片移动到 `assets/test.jpg`。
- CMake 更新为构建 `rpp_inference` 并使用 V2.0 目录布局。
- 编译流程与模型可用性解耦：`scripts/build.sh` 不再下载或校验 ONNX 文件。
- 运行和 benchmark 流程支持通过 `-m/--model` 指定外部 ONNX 路径，并与 YOLOv5 一致地支持用户自行放置的 `weights/yolov8s.onnx` fallback；发布包本身仍不包含模型。
- demo 二进制参数与 YOLOv5 约定对齐：必须提供 `-m/--model`，输入使用 `-i/--input`，输出使用 `-o/--output`，并支持配置 loop 次数。
- 推理初始化改为直接从用户提供的 ONNX 模型构建；应用不会创建或加载持久化 engine 文件。
- 公开文档统一使用 `ReleaseNote.md`、OpenRT 命名和当前 YOLOv8 模块名称。
- `.gitignore` 更新为覆盖构建产物、生成的运行产物以及用户提供的 ONNX/模型文件。
- 新增已验证的 1280×1024 YOLOv8n/s/m/l/x 模型契约和 RGB 实测性能。

### 修复

- 修复已验证 1280×1024 YOLOv8 输出契约下的 I420 YUV 检测。
- 确保 RGB 和 I420 YUV 工作负载使用完整原生 ONNX 图，不修改用户模型。
- 确保已初始化的 `YoloV8Pipeline` 在 warmup 和正式测量帧之间持续复用内存 engine。

### 移除

- 移除根目录 `build.sh`，统一使用 `scripts/build.sh`。
- 移除旧 `doc/` 布局，公开文档统一放在 `docs/`。
