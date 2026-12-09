<a id="english"></a>

# NV12 Camera-Frame YOLOv8 Demo

Language switch: click [English](#english) or [中文](#chinese) to jump to the corresponding section.

## What This Demo Covers

Host-visible NV12 planes with independent strides, valid/storage dimensions, aspect-preserving letterbox, fused preprocessing/YOLO/output conversion, same-stream external device NMS and optional original-size RGB return. No camera capture or zero-copy import is included.

## Build

```bash
bash scripts/build.sh --tests
```

## Run

```bash
bash scripts/nv12_run.sh --build-dir build -m weights/yolov8s_1920x1088.onnx -i assets/nv12/bus_1920x1080.nv12 --width 1920 --height 1080 --warmup 1 --loops 3 --rgb-output off
```

## Arguments

Default score.25, IoU.45, max300, class-aware, balanced, BT.601 limited. CLI flags and the C++ `Options` structure expose these settings. RGB defaults on.

## Execution Flow

Pack valid Host rows → H2D → fused color/letterbox/model engine → local RPP NMS → optional RGB/results D2H.1920×1080 maps to1920×1088 with4 rows top/bottom.

## Output

Owning original-size RGB CHW and float original-image detections; benchmark stage CSV/MD. Fusion engine time includes preprocessing but excludes boundary transfers and external NMS.

---

<a id="chinese"></a>

# NV12 相机帧 YOLOv8 Demo

语言切换：点击 [English](#english) 或 [中文](#chinese) 跳转到对应语言章节。

本应用提供独立入口 `yolov8_nv12_demo`，保留原 `yolov8_demo` 的行为。前处理与YOLO在一个RPPRT engine中执行，BF16 row-major检测头写入DDR后，在同一stream调用 `yolov8_rpp_nms::Nms::record()`，最后回传检测记录及可选原尺寸RGB。不是单个包含NMS的RPPRT engine，也没有CPU NMS。

## 输入与输出约定

- 模型：静态batch=1、FP32 CHW/NCHW输入、`[1,4+classes,N]` 检测输出，无内置NMS。针对客户4档YOLOv8s，导出版本8.4.30、opset13。SDK省略batch维度时也接受。
- `yolov8_nv12::Nv12Frame` 接受Host可读的独立Y、UV地址、各自可访问字节数及独立行stride。宽高为**有效图像尺寸**，偶数，当前宽64..8190、高2..8192。NV12的UV顺序为U/V，不支持NV21。
- 相机端必须保证提交期间两平面内容不被改写。接口不接管相机buffer；`run()`同步返回后可复用。客户仍需确认真实stride、有效区域、颜色标准以及buffer映射方式。
- 输入处理在Host将有效行复制到pinned连续暂存区，去除padding，不在CPU进行颜色转换。未实现相机采集、DMABUF/物理地址导入或零拷贝。
- 颜色默认BT.601 limited；`--yuv-range full`切换BT.601 full。BT.709目前不支持，不能只切换range代替矩阵。
- 有效尺寸等于模型尺寸时**旁路resize**；否则等比双线性缩放、居中补114到实际模型输入大小。1920×1080 → 1920×1088时gain=1、上下各补4行，图像内容不缩放。缩放后的UINT8舍入与OpenCV允许1级差异，BF16及NMS精度仍需单独验收。
- `Result::geometry`记录统一gain、内容尺寸、left/top。检测框先减去left/top，再除以gain并裁剪到有效图像边界；不会用不同横纵比例还原。
- 当前非同尺寸letterbox插件要求完整RGB输入＋输出合计≤20 MiB；四档映射均满足。其他大尺寸组合超限时初始化明确报错，不能假设已具备通用分块letterbox。
- `Result::rgb`：原始有效尺寸的RGB CHW UINT8、无框、无存储padding，每帧由Result拥有，可跨帧保留。`Options::return_rgb=false`可关闭D2H。RGB在整网/NMS之后回传，不包含提前回传接口。
- `Result::detections`：浮点原图xyxy坐标。结果按score降序，过滤空框后应用最大框数限制。

## 构建

需要当前RPP编译工具链、运行库、匹配的运行服务、OpenCV和CMake。RPPRT、driver等现有库直接链接安装目录；后处理源码已移植到 `rpp/postprocess/yolov8_rpp_nms/`，随本项目构建，**不依赖外部参考仓库、不安装或覆盖/usr/local/rpp**。

```bash
bash scripts/build.sh --tests
```

产物在 `build/bin` 和 `build/lib`。交付时应一并保留 `libyolov8_rpp_nms.so` 与同目录 `yolov8_rpp_nms_kernel.o`；不能只复制应用程序。头文件及RPPRT库来自 `RppRT_DIR`（当前默认 `/usr/local/rpp`），不要混入其他版本头文件。

构建使用 `scripts/build.sh` 的Release增量逻辑。`nv12_run.sh`和`nv12_benchmark.sh`可通过 `--build-dir`指定其他目录；省略仍使用 `build-nv12`。完整分模块验证见[回归说明](../../tools/validation/regression/README.md)。

## 测试数据

`assets/nv12/` 提供官方Ultralytics `bus.jpg` 缩放后的4档PNG与NV12：1024×768、1280×1024、1920×1080、2560×1440。来源、源图SHA256、逐文件SHA256、转换版本、等比缩放/补边参数及实际模型尺寸见 `manifest.json`。

```bash
python3 scripts/prepare_nv12_data.py
```

脚本先将官方图片等比缩放并居中填114到各相机画幅，再使用OpenCV生成BT.601 limited I420，再交错U/V形成NV12，同时生成可再生的RGB CHW参考文件。缩放样本只用于功能和重复性验证，不是带标注精度测试集，也不能证明客户相机画面精度。

相机有效尺寸与模型输入分别记录，不能用模型尺寸推断相机有效高度：

| 实际输入 W×H | 模型输入 W×H | RPP几何处理 |
|---|---|---|
| 1024×768 | 1024×768 | 旁路 |
| 1280×1024 | 1280×1024 | 旁路 |
| 1920×1080 | 1920×1088 | 上下各补4行114 |
| 2560×1440 | 2560×1440 | 旁路 |

模型尺寸从ONNX读取，不通过文件名或固定32倍数自行猜测。`--storage-height`只描述内存布局，不能用它代替实际模型补边。

## 运行

```bash
bash scripts/nv12_run.sh --build-dir build \
  -m /path/to/models/yolov8s_1024x768.onnx \
  -i assets/nv12/bus_1024x768.nv12 --width 1024 --height 768 \
  --output-dir /tmp/nv12-1024-new
```

输出目录必须不存在。保存 `rgb.chw`、`rgb.png`、`detections.jpg` 和 `detections.csv`。关闭RGB时只保存检测CSV，不在CPU重建背景。原始NV12文件读取首个完整存储帧，循环运行同一帧，不读取视频流。

存储补齐示例（仅表达布局，不代表客户真实相机配置）：

```bash
bash scripts/nv12_run.sh --build-dir build -m MODEL.onnx -i CAMERA.nv12 \
  --width 1920 --height 1080 --y-stride 2048 --uv-stride 2048 \
  --storage-height 1088 --uv-offset 2228224
```

文件默认UV偏移为 `y_stride * storage_height`，默认Y/UV stride为有效宽度；`--uv-offset`允许Y平面与UV平面之间存在间隙。独立两块相机内存通过C++接口传入。先完成进程配置和设备选择；完整CMake及初始化代码见[API与集成](../../docs/api/README.md)。帧调用如下：

```cpp
yolov8_nv12::Options options;
options.model = model_path;
yolov8_nv12::Pipeline pipeline(options); // 每个工作线程独立持有
yolov8_nv12::Nv12Frame frame{y, uv, y_bytes, uv_bytes, width, height, y_stride, uv_stride};
yolov8_nv12::Result result = pipeline.run(frame);
// result.rgb由调用者持有，不是下一帧会覆盖的借用指针。
```

## 客户调参位置

默认值定义在 `src/yolov8/nv12_pipeline.h` 的 `yolov8_nv12::Options`；CLI覆盖入口在 `demos/nv12/main.cpp`。

| CLI | 默认 | 修改含义 |
|---|---|---|
| `--score` | 0.25 | 置信度阈值，(0,1) |
| `--iou` | 0.45 | NMS阈值，(0,1) |
| `--max-detections` | 300 | 最终回传框数，1..4096，且不能超过实际NMS输出容量 |
| `--class-agnostic` | off | on为跨类别抑制；off为同类别抑制 |
| `--nms-policy` | balanced | performance/balanced/accuracy，候选预算通常约1024/2048/4096，实际以日志为准 |
| `--rgb-output` | on | 关闭原尺寸RGB回传以测量纯检测吞吐 |
| `--yuv-range` | limited | limited/full；矩阵均为BT.601 |
| `--device` | 0 | 设备编号 |
| `--loops / --warmup` | 10 / 1 | 正式帧数/预热帧数；首次构建执行计入第1次预热。warmup=0时仍有1次不计时setup帧 |
| `--csv` | 空 | 逐帧完整Host循环耗时输出 |

`max-detections`不是候选预算，不能靠增大它恢复Bucket Top1筛掉的候选。精度验收需使用客户标注数据，并与相同颜色/几何/阈值的官方参考比较。BF16和Bucket Top1不保证逐框等价。

## 验证与性能

批量测试 `weights/` 内4个模型，每模型**预热1次、正式100次**，自动选择对应NV12数据：

```bash
python3 scripts/nv12_benchmark_models.py --build build --weights /path/to/nv12-models \
  --output results/nv12-run-new --rgb-output off
```

日志使用 `[TIMING]`，逐帧CSV和MD报告同时拆分端到端、H2D、融合engine、NMS和D2H。这里“纯推理”采用融合engine口径，包含前处理/letterbox、YOLO和输出布局转换，排除Host↔设备搬运及NMS；不是独立YOLO网络的kernel活跃时间。设备阶段使用同一stream的timing-enabled event，包含阶段内部调度间隙和engine内部DMA。D2H包含开启的原尺寸RGB与NMS结果缓冲区下载。

默认输出到 `results/nv12-benchmark-时间戳/`。`report.md`包含4模型汇总、实际帧数、平均/P50/P95延迟、FPS及100行逐帧耗时表；每模型目录保留 `frames.csv`、完整日志和末帧结果。1080P数据使用1920×1080，对应1920×1088模型。模型/数据先全部预检，设备执行串行；失败即停，报告标记失败及未执行项，不覆盖已有目录。默认RGB回传开启，报告注明计时范围，不进行mAP评估。

```bash
# Host：独立平面、stride、长度/保护区、四档NMS规划、数据哈希、OpenCV参考、模型结构
bash scripts/nv12_test.sh --build build --models /path/to/models

# 设备：串行像素kernel验证 + 四模型紧凑/补齐NV12整网与原尺寸RGB比较
bash scripts/nv12_test.sh --build build --models /path/to/models --device

bash scripts/nv12_benchmark.sh --build-dir build -m MODEL.onnx -i FRAME.nv12 \
  --width 1024 --height 768 --csv /tmp/nv12-timing.csv
```

测试失败即停，不重启服务或复位板卡。默认SDK自动trace使用进程私有配置关闭，不修改系统配置。诊断时可给demo传入 `--sdk-perf on --rgb-output off`，使其读取 `RPP_CFG_FILE` 指定的配置或 `/usr/local/rpp/etc/rpp_syscfg.ini`；该开关不会自行修改INI。启用 `perf_to_file=1`、`perf_mode=0` 前应备份INI，并确保SDK自带 `rpp_perf_service traced` 正在运行，测试后恢复配置。perf会显著增加Host计时，采集结果不能直接当作正常FPS。Host完整循环计时包含有效行暂存、H2D、融合计算、布局转换、NMS、启用的RGB与检测D2H及CPU解析；读取文件、构建、预热、画图和写文件不计入。`Result::total_ms`同样不含首次构建。

## 交付检查

- 四档engine构建、真实设备执行、RGB逐字节比较及补齐布局检测一致性通过后，才能标为功能验收通过。
- 确认客户相机有效/存储尺寸、stride、UV偏移、内存所有权和BT.601/709。
- 带标注mAP、客户性能目标、多路并发、相机驱动接入仍需独立验收。
- 参考[模块回归说明](../../tools/validation/regression/README.md)及对应运行报告的实际验证状态；不能将Host PASS表述为设备PASS。

## 集成与部署

直接复用 `yolov8_nv12::Pipeline`，初始化一次后逐帧调用。`Options`设置模型和阈值，`Nv12Frame`描述实际相机内存，`Result`持有原图坐标检测和可选RGB。完整示例见[API与集成](../../docs/api/README.md)。

后处理源码位于[工程内NMS模块](../../rpp/postprocess/yolov8_rpp_nms/README.md)。部署时保留工程动态库，并将 `libyolov8_rpp_nms.so` 与 `yolov8_rpp_nms_kernel.o`放在同一目录；目标机器安装配套SDK、驱动和OpenCV。构建目录可通过 `--build-dir`指定，本文统一使用build。
