<a id="english"></a>

# Graph IR Export And Replay Demo

Language switch: click [English](#english) or [中文](#chinese) to jump to the corresponding section.

## What This Demo Covers

Export current fused execution graphs and replay through the driver without ONNX import. Preserve inspect, verify, input replacement, early RGB Host rebinding and trace.

## Build

Root build includes this binary; a driver-only standalone CMake build is also supported.

## Run

```bash
build/bin/yolov8_graph_ir_demo --ir-dir /path/to/generation --inspect
build/bin/yolov8_graph_ir_demo --ir-dir /path/to/generation --verify --warmup 1 --loops 3 --output /tmp/replay-new
```

## Arguments

`--verify` compares snapshots and cannot combine with input replacement; RGB mode must match the exported graph. Trace defaults off.

## Execution Flow

Load metadata/modules/weights/bindings → instantiate graph → upload input → graph launch → download/synchronize. Early outputs are rebound to current pinned buffers.

## Output

Raw output tensors and timing, without detection drawing or original-image restoration.

## Reuse Notes

Keep the complete generation directory; do not redistribute only a JSON or one module.

---

<a id="chinese"></a>

# Graph IR 导出与回放 Demo

语言切换：点击 [English](#english) 或 [中文](#chinese) 跳转到对应语言章节。

`yolov8_graph_ir_demo` 直接读取 YOLOv8 `--export-ir-dir` 生成的单个
`run_*/generation_*` 目录，无需 fused-graph-tool manifest、ONNX、RPPRT 或插件宿主库。
运行端仍需配套驱动服务、驱动库和图中引用的 kernel module、权重与输入文件。

## 构建

从 YOLOv8 工程根目录：

```bash
cmake -S demos/graph_ir -B /tmp/yolov8-ir-build
cmake --build /tmp/yolov8-ir-build -j4
```

这是独立的 C++17 / urpp 构建入口，不配置 CUDA、OpenCV 或 ONNX parser。
常规工程构建也包含 `build/bin/yolov8_graph_ir_demo`。

## 导出并回放

先用正常构建出的单路 Demo 导出融合图：

```bash
bash scripts/export_fused_ir.sh ./build/bin/yolov8_demo \
  -m ./yolov8s.onnx -i ./assets/test.jpg \
  --preprocess-backend rpp-network --execution-mode fused-network \
  --trace off --warmup 0 --loops 1 --export-ir-dir /tmp/yolov8-graph-ir
```

统一推理 Demo 自动准备进程私有 SDK 配置并管理显式 trace。导图示例关闭 trace；默认 trace 开启。使用 `export_fused_ir.sh` 保留 kernel module 导出支持。

从 `[GRAPH IR] Exported ...` 输出中取得实际 generation 目录：

```bash
IR_DIR=/tmp/yolov8-graph-ir/run_XXXXXX/generation_1_1023x687

/tmp/yolov8-ir-build/bin/yolov8_graph_ir_demo \
  --ir-dir "$IR_DIR" --inspect

/tmp/yolov8-ir-build/bin/yolov8_graph_ir_demo \
  --ir-dir "$IR_DIR" --warmup 1 --loops 10 --verify \
  --output /tmp/yolov8-ir-replay-result
```

`--inspect` 初始化驱动并查询图描述，检查输入/权重文件，不实例化或执行设备图；
因此也要求服务可连接。`--verify` 在每个预热帧和计时帧结束后，将全部输出与导出
快照逐字节比较，不一致则返回非零。首次使用可先采用默认输入执行验证。
`--output` 必须指向尚不存在的目录，避免覆盖已有结果。

## 输入与输出

默认从张量描述的 persist 文件恢复全部输入，包括图像张量、最大输出数和 NMS 阈值；
权重仅在初始化时上传一次。RGB 和 I420 图采用同一回放流程，Y/U/V 输入分别恢复。

替换输入时，提供与导出张量尺寸和布局完全一致的原始二进制文件：

```bash
/tmp/yolov8-ir-build/bin/yolov8_graph_ir_demo \
  --ir-dir "$IR_DIR" --input preprocess_input=/path/to/frame.bin \
  --warmup 1 --loops 100 --output /tmp/yolov8-ir-new-input
```

`--input NAME=FILE` 可重复指定。RGB 文件需与原图构图方式一致（RGB/BGR、HWC/CHW）；
I420 图分别使用 `preprocess_y`、`preprocess_u`、`preprocess_v`，包括实际存储补齐。
本程序不解码 JPEG/PNG，也不对输入重采样。改变输入尺寸或布局须重新导图。
替换输入时不允许同时开启与原始快照对照的 `--verify`。

输出包括：

- 控制台：张量信息、NMS 数量、选中记录、平均/P50/P95 耗时与 FPS。
- `output_count.bin`、`selected_records.bin`：最后一个计时帧的原始输出。
- `detections.csv`：最后一帧的类别、分数、cx/cy/w/h。
- `timing.csv`：逐帧完整输入输出耗时。

检测框统一输出模型坐标中的中心点、宽、高。classic按16字节混合BF16记录解码；新YOLO NMS根据Graph IR的FLOAT `[capacity,6]`描述解码xyxy/score/class，再转换为中心点和宽高。
不做主机 NMS、类别名称映射或原图坐标还原。NMS 原始计数超过 collect 容量时，
按图中实际 records 容量截取；容量来自图描述，兼容历史 200 条及当前 128 条导出。

计时包含全部输入 H2D、图执行、全部输出 D2H 和最终 stream 同步；
不包含加载、实例化、权重准备、磁盘读取、CSV 写入、检测记录解码和快照比较。
程序复用公共的进程私有 SDK 配置机制，关闭自动 trace，避免追踪影响计时；
不改写 SDK 全局配置，也不重启服务。
它是独立回放程序的性能口径，不能直接视为视频解码或多路视频系统吞吐。

## 资源与生命周期

传入 generation 目录而非外层 run 目录。保留整个目录及图中引用的所有资源。
绝对 tensor persist 路径优先使用 generation 目录中的同名文件，支持完整目录搬迁；
kernel module 路径仍按 Graph IR 自身的引用解析。

执行顺序是：加载图 → 实例化 → 权重上传 → 重复输入/执行/输出 → 同步 →
销毁图实例和图文档 → 释放主机缓冲区、stream、context → 退出驱动。
图由 `rppGraphLaunch` 提交，使用公开 Graph IR 描述查询及内存地址接口。

## 代码说明

源码采用英文注释。执行流程和资源生命周期见本指南，接口概览见
[API文档](../../docs/api/README.md)。

## RGB 提前回传

现在支持直接复用原始导出图中的提前 RGB D2H 分支。无需解析 ONNX、构建 RPPRT engine 或手工重建 kernel 依赖。

先在导出时包含 RGB 提前回传：

```bash
bash scripts/export_fused_ir.sh ./build/bin/yolov8_demo \
  -m yolov8s.onnx -i assets/test_0.yuv \
  --yuv-width 1280 --yuv-height 720 --rgb-d2h early \
  --warmup 0 --loops 1 --trace off --export-ir-dir /tmp/yolo-rgb-ir
```

使用实际 generation 目录回放：

```bash
./build/bin/yolov8_graph_ir_demo \
  --ir-dir /tmp/yolo-rgb-ir/run_XXXXXX/generation_1_1280x720 \
  --rgb-d2h early --warmup 2 --loops 100 --verify \
  --output /tmp/yolo-rgb-replay
```

`--output` 目录中增加原尺寸 `preprocess_rgb.bin`，格式为 RGB CHW UINT8；同时保存检测结果及计时。该目录须不存在。CPU可以在最终同步后访问RGB；程序仍不编码图片。

| 参数 | 行为 |
|---|---|
| `--rgb-d2h auto` | 默认。存在匹配的捕获Host分支时启用early，否则沿用整图后输出复制；普通无RGB图照常回放 |
| `--rgb-d2h early` | 要求图包含`preprocess_rgb`及提前Host回传分支；缺失时明确报错 |
| `--rgb-d2h after` | 使用不含提前Host分支的RGB导出图，在整图后复制RGB；包含early分支的图会报错，避免两次RGB回传 |
| `--trace on/off` | 回放默认off；开启时记录设备时序并打印文件路径 |
| `--trace-dir DIR` | 默认`/tmp/rpp` |

early图导出时保存了独立DMA分支及完成事件。回放程序为当前进程分配pinned Host缓冲区，通过`rppGraphIRBindMemory()`绑定HOST内存符号，再实例化图；启动前验证唯一RGB D2H节点的源地址及完整传输长度。最终复制循环跳过RGB，只额外回传检测输出。原有图完成事件同时等待计算与图内RGB回传，不会提前释放Host缓冲区。

当前适配统一Demo导出的单个RGB Host输出，要求该图只有一个根HOST内存、大小与RGB输出一致。支持有效尺寸最高1920×1080和存储补齐；其他自定义Host布局不进行猜测绑定。未导出RGB的图需要重新导出；`after`图若需early，也需使用`--rgb-d2h early`重新导出以保留对应依赖分支。原始文件不会被修改。

验证时可追加：

```bash
--trace on --trace-dir /tmp/yolo-ir-rgb-trace
```

trace采用可选`rpp_perf`支持；独立构建时可用`-DYOLO_IR_TRACE_SUPPORT=OFF`保留仅驱动依赖。该构建仍支持提前RGB回传，只是不接受`--trace on`。未使用RPPRT或Runtime进行回放。

当前集成检查见 [tools/validation/demo_integration](../../tools/validation/demo_integration/README.md)。性能测量请关闭 trace 和快照比较。
