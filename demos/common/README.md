<a id="english"></a>

# Shared Inference CLI

Language switch: click [English](#english) or [中文](#chinese) to jump to the corresponding section.

Generic, RGB and I420 entries share `infer_main.cpp`. `yolov8_demo` remains the auto-format compatibility binary; the RGB/I420 entry files only supply program and format defaults. All options and existing behavior below remain available.

## Build

```bash
bash scripts/build.sh --tests
```

## Run

```bash
build/bin/yolov8_demo -m /path/to/model.onnx -i assets/test.jpg --trace off --loops 3 --warmup 1
```

## Arguments

Model/input are required by direct binaries; loops100, warmup20, single channel, fused-network/rpp-network, nearest stretch, BF16, classic NMS, opt-off, trace-on, RGB disabled. Use `--help` for all options. Script `--demo rgb|yuv|all` selects workload-specific samples.

## Execution Flow

Every channel owns a pipeline on its worker thread. Setup/warmup/output are excluded from measured loops. The same strict result comparator is retained.

## Output

Optional image, frame/summary CSV, detection CSV, RGB CHW and Graph IR export; no CPU NMS.

---

<a id="chinese"></a>

# 共享推理 CLI

语言切换：点击 [English](#english) 或 [中文](#chinese) 跳转到对应语言章节。

`yolov8_demo` 共用一套输入、worker、计时和输出流程，支持单路与多路。各路共享同一输入和模型，每个 worker 独立持有 pipeline；构建/预热串行，正式测量同步启动。

## 参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `-m, --model` | 必填 | ONNX 模型 |
| `-i, --input` | 必填 | 图片或 I420 文件 |
| `--input-format` | auto | auto/image/i420，兼容 rgb；.yuv/.i420 自动识别为 I420 |
| `--channels` | 1 | 1～64路；使用相同模型和输入 |
| `-l, --loops` | 100 | 每路正式循环次数；兼容 --loop |
| `--warmup` | 20 | 每路预热次数，可为0；另有一次未计时初始执行完成构建/捕获 |
| `--device` | 0 | RPP 设备编号 |
| `--yuv-width/height` | 0 | I420 必须指定有效宽高 |
| `--yuv-storage-width/height` | 有效尺寸 | I420 存储尺寸，须为偶数；读取首个完整存储帧 |
| `--execution-mode` | fused-network | fused-network/separate |
| `--preprocess-backend` | rpp-network | rpp-network 为 stretch；fused 为旧 letterbox，要求 separate |
| `--resize-mode` | nearest | nearest/linear |
| `--resize-impl` | auto | auto/sdk/plugin；SDK仅用于nearest，auto按尺寸及工作区分流 |
| `--yuv-range` | limited | limited/full |
| `--rgb-d2h` | none | none/early/after；early/after要求I420及融合模式 |
| `--nms` | classic | classic/performance/balanced/accuracy |
| `--nms-topk` | 512 | 仅classic，候选数1～4096；classic最终最多128条记录 |
| `--class-agnostic` | on | on/off |
| `--score / --iou` | 0.25 / 0.45 | 阈值，严格位于(0,1) |
| `--onnx-opt` | off | on/off；构建时启用卷积/Swish融合优化 |
| `--trace` | on | on/off；性能测试指定off |
| `--trace-dir` | /tmp/rpp | 进程共享一个显式trace窗口，退出时打印文件路径 |
| `--verify-results` | 关闭 | 比较每帧及跨路框、类别和分数的稳定性 |
| `--output-dir` | 空 | 每路最后一帧图片：channel_0.jpg等 |
| `-o, --output` | 空 | 单路图片路径，与output-dir互斥 |
| `--detections-output` | 空 | 最后一帧检测CSV：channel,class_id,score,x,y,width,height |
| `--csv` | 空 | 逐帧CSV：channel,frame,full_pipeline_ms |
| `--summary-csv` | 空 | 每路帧数、延迟、FPS和H2D/D2H字节数 |
| `--rgb-output` | 空 | 保存RPP RGB CHW UINT8，要求early/after；多路文件追加.channel_N |
| `--export-ir-dir` | 空 | 单路融合图导出目录 |
| `--fusion-config` | 空 | 可选融合配置，与onnx-opt on互斥 |

## 前处理、回传与计时

独立及融合 network 都使用 `Resize(UINT8) → SDK Identity(BF16) → SDK Scale(1/255, BF16)`，独立推理直接绑定BF16模型输入。旧letterbox后端保持FLOAT接口。

普通推理前处理支持包括4K在内的大尺寸输入；完整RPP RGB回传当前限制为有效尺寸≤1920×1080、存储≤1920×1088。early模式在颜色转换后启动图内RGB回传，与后续计算重叠；after模式在整图后回传，供性能对照。每路拥有独立RGB缓冲区。

图片输入以原图绘制。I420指定early/after时，使用RPP转换的RGB作为背景；none模式保存图片时，在计时结束后通过CPU进行I420→BGR转换。full-range和存储补齐均适配。画框、CPU布局转换、图片编码与所有文件输出均在测量结束后执行。

每个正式循环计入Host输入暂存、H2D、前处理、YOLO、NMS、检测结果及启用的RGB D2H、同步和Host检测解码。构建、首次捕获、预热、输入文件读取及输出保存不计入。`--csv`统一采用Host完整循环耗时，多路包含设备排队；总FPS按所有路的测量窗口计算。trace和逐帧结果校验可能影响吞吐，纯性能测试请关闭。

一个进程只开启一次trace：所有worker完成并销毁pipeline后，主线程关闭trace并清理Runtime。私有SDK配置仅关闭自动trace，不修改系统配置。

## 常用命令

```bash
# 单路图片，默认开启trace。
./build/bin/yolov8_demo -m yolov8s.onnx -i assets/test.jpg \
  --warmup 0 --loops 3 --output-dir /tmp/yolo-image

# 多路完整流水线性能。
./build/bin/yolov8_demo -m yolov8s.onnx -i assets/test.jpg \
  --channels 4 --warmup 20 --loops 100 --trace off \
  --csv /tmp/yolo-timing.csv --summary-csv /tmp/yolo-summary.csv

# I420提前RGB回传；将early改为after进行对照。
./build/bin/yolov8_demo -m yolov8s.onnx -i assets/test_0.yuv \
  --yuv-width 1280 --yuv-height 720 --channels 2 --rgb-d2h early \
  --output-dir /tmp/yolo-i420 --rgb-output /tmp/yolo-rgb.chw
```

## RPPRT master 兼容

旧 master 使用 classic，构建时指定 `YOLO_RPPRT_COMPAT=MASTER`，固定Top-K 512、最多128框；33600/42840 anchors不在该兼容路径支持范围，源输入4K与此限制不同。默认AUTO根据安装SDK检测兼容模式；可用CMake参数 `-DYOLO_RPPRT_COMPAT=MASTER -DYOLO_ENABLE_YOLO_NMS=OFF` 显式选择旧接口。头文件、库和kernel模板须来自同一SDK。

## 新 YOLO NMS

新NMS需要配套SDK；开启后仍使用同一个`yolov8_demo`入口。

```bash
cmake -S . -B build-yolo-nms \
  -DRppRT_DIR=/path/to/matching-sdk -DYOLO_ENABLE_YOLO_NMS=ON
cmake --build build-yolo-nms --target yolov8_demo -j4
export LD_LIBRARY_PATH=/path/to/matching-sdk/lib:/usr/local/rpp/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export RPPRT_KERNEL_ROOT=/path/to/matching-sdk/assembler
./build-yolo-nms/bin/yolov8_demo -m yolov8s.onnx -i assets/test.jpg \
  --nms balanced --trace off --output-dir /tmp/yolo-balanced
```

classic默认候选512、最多128条16字节选中记录。新NMS按策略进行bucket筛选及greedy IoU，回传count及有效的FP32 xyxy/score/class记录，不沿用classic的128条上限。三种策略可能改变检测结果，结果一致性对比不等于带标注mAP评估。

后处理合成验证使用 `scripts/test.sh --module postprocess`；整网接口和严格一致性验证使用 `--module inference`。

## 导出和回放

只允许单路融合模式导图：

```bash
bash scripts/export_fused_ir.sh ./build/bin/yolov8_demo \
  -m yolov8s.onnx -i assets/test.jpg --loops 1 --warmup 0 --trace off \
  --export-ir-dir /tmp/yolo-ir
```

随后将实际`run_*/generation_*`目录交给 [Graph IR 回放 Demo](../graph_ir/README.md)。导图时指定 `--rgb-d2h early` 可保存完整提前回传分支。回放 Demo 默认 `--rgb-d2h auto` 会为其重新绑定当前进程的 pinned Host RGB 缓冲区，复用原图分支并避免重复 RGB D2H；也可显式指定 `--rgb-d2h early` 检查该能力。

## 集成验证

当前可运行检查见 [tools/validation/demo_integration](../../tools/validation/demo_integration/README.md)，覆盖两种构建、单/多路、结果输出、失败清理及 Graph IR RGB 回放。结果稳定性另加 `--verify-results` 检查，不计算数据集 mAP。
