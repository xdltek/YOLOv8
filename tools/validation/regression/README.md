# 模块回归与手动复测

本页面向工程验收和开发复测。客户按所用功能选择NV12、Graph IR或性能模块即可；完整回归与合成用例不是运行demo的前置条件。工具交付范围见[验证工具](../README.md)。

从工程根目录执行。当前保留通用推理、NV12、Graph IR全部功能；回归脚本不启动/重启 `rpp_server`，不复位板卡，不修改系统INI。设备用例应独占设备、串行执行。Python需要当前测试使用的OpenCV、NumPy和ONNX包。

## 统一构建

```bash
# Release，包含全部demo（含兼容入口）及全部回归目标。
bash scripts/build.sh --tests

# 若需要SDK外的应用层perf编译支持，使用单独构建目录。
bash scripts/build.sh --tests --perf --build-dir /tmp/yolo-build-perf
```

`build.sh` 是唯一维护的完整项目构建脚本；默认目录为 `build`，采用增量构建，固定 `CMAKE_BUILD_TYPE=Release`。`--nv12`增加NV12入口，`--tests`同时启用NV12和前处理/后处理/融合测试。每次调用显式设置这些开关，省略开关会将对应项设为OFF；同一目录应重复使用相同选项。不会删除旧二进制，是否启用目标以本次配置为准。

`scripts/nv12_build.sh`保留为兼容包装，等价于 `scripts/build.sh --build-dir build-nv12 --nv12`；可以追加 `--tests`、`--perf`或覆盖 `--build-dir`，仅调用统一CMake构建逻辑。两入口默认目录不同，使用时请指定对应的 `--build` / `--build-dir`。

若旧目录使用另一种CMake generator或源码目录，CMake会明确拒绝；请选择新目录，脚本不自动清除缓存或结果。默认不编译测试时无需 `--tests`。Graph IR仅依赖驱动的独立CMake构建仍保留，见[Graph IR说明](../../../demos/graph_ir/README.md)。


## 准备服务和模型

```bash
# 只检查进程；若已有服务，不重复启动。
pgrep -af /usr/local/rpp/bin/rpp_server
# 确认未运行时，在另一个终端以前台方式启动，保留该终端。
/usr/local/rpp/bin/rpp_server

# 使用标准静态640x640、COCO80 YOLOv8检测模型，替换为实际路径。
model=/path/to/yolov8s.onnx
```

NV12四模型默认位于 `weights/`，文件名必须与 `assets/nv12/manifest.json` 匹配。1080P有效输入为1920×1080，模型为1920×1088。不要用模型高度替代相机有效高度。

设备命令应在可以访问宿主机RPP服务的终端执行；应用和服务的Perfetto socket配置应一致；runner使用默认 `/tmp/perfetto-consumer`、`/tmp/perfetto-producer`，不要继承其他测试设置的私有socket环境变量。

## 一键回归与分模块重测

```bash
# --output必须是不存在的新目录；重复执行请换目录。
bash scripts/test.sh --build build --model "$model" --models weights \
  --module all --output results/manual-all-01

# 单独复测一个模块：将host换成下表模块名。
bash scripts/test.sh --build build --models /path/to/nv12-models --module host --output results/manual-host-01
bash scripts/test.sh --build build --model "$model" --module inference \
  --output results/manual-inference-01
```

| 模块 | 验证内容 | 额外参数 / 验收点 |
|---|---|---|
| `host` | ABI/汇编来源/样本哈希和模型映射、拓扑保护、报告单测、脚本参数单测、全部CLI帮助 | 不提交设备工作；需提供四个NV12模型以检查结构 |
| `preprocess` | RGB/BGR及I420像素、nearest SDK/plugin、4K布局、归一化及guard | 与独立参考比较，通过时子程序退出0 |
| `postprocess` | 紧凑收集、stream/错误恢复/析构、26880 anchors的Host/graph收集 | 含class-aware与agnostic，均要求退出0 |
| `inference` | 固定输入原始输出重复性、融合/独立路径各30正式帧、opt开关、两路径严格比较、提前RGB回传 | 必须 `--model`；数值差异仍报FAIL |
| `nv12` | 颜色/letterbox、四模型紧凑与补齐布局、原尺寸RGB逐字节、检测CSV布局一致性 | `--models`指向四模型；不是逐帧稳定性或mAP验收 |
| `graph` | plain/early图分别导出、inspect、校验回放 | 必须 `--model`；不依赖inference模块先通过 |
| `scripts` | benchmark默认/显式on/off/等号写法、NV12自定义build目录 | 必须 `--model`；on生成trace |
| `integration` | 图片/I420多路、RGB early/after、坏模型与输出错误清理、Graph IR替换输入等 | 必须 `--model`；普通子进程失败继续记录，工件断言失败停止 |
| `performance` | 四模型各1预热/100正式帧、CSV、图片与MD报告 | `--models`，RGB回传开启；按执行与帧数验收 |

`scripts` / `integration`模块需要trace collector；runner仅在默认consumer socket不存在时启动自己的 `rpp_perf_service traced`，退出时清理自己创建的进程和socket。已有collector会复用，不会停止。

顶层输出 `report.md`、`checks.json` 和各用例日志，JSON记录完整命令、实际/预期退出码和耗时。全部执行项符合预期才退出0；普通失败会继续其他模块，最终退出1。超时、崩溃和设备故障停止并写 `STOP.txt`，报告标为FAIL/未完成。预期失败的参数/错误清理用例以预期退出码判定。当前安装SDK不支持的 `addYoloNms`正向用例不在默认矩阵，不应据此宣称已通过。

## 单独执行底层验证器

无需跑整个模块时，可直接执行下列命令。设备环境要求同上。

```bash
# 前处理：像素及SDK/plugin nearest对比。
build/bin/yolov8_preprocess_verify
build/bin/yolov8_preprocess_verify --resize-ab
build/bin/yolov8_preprocess_verify --4k

# 后处理：收集器和生命周期。
build/bin/yolov8_collect_verify
build/bin/yolov8_postprocess_lifecycle_verify
build/bin/yolov8_large_anchors_verify --anchors 26880 --suite all --loops 2 \
  --path graph-collect --mode class-aware

# 原始模型：一次上传固定BF16输入，31次运行，验证输入未改写和输出逐位一致。
build/bin/yolov8_model_repeat_verify "$model" off
build/bin/yolov8_model_repeat_verify "$model" on

# 通用demo：正式帧与初始setup/warmup结果严格比较。
build/bin/yolov8_demo -m "$model" -i assets/test.jpg --trace off \
  --onnx-opt off --execution-mode fused-network --warmup 1 --loops 30 --verify-results

# 融合/独立路径：框、类别、置信度均要求严格一致。
build/bin/yolov8_fusion_verify "$model" assets/test.jpg 1023 687 rgb nearest 0 0 1

# NV12 Host与设备验收；设备版含全部四尺寸tight/padded。
bash scripts/nv12_test.sh --build build --models weights
bash scripts/nv12_test.sh --build build --models weights --device

# 仅四模型性能报告。
python3 scripts/nv12_benchmark_models.py --build build --weights weights \
  --output results/manual-perf-01 --rgb-output on

# 单独采集benchmark trace；使用新目录。
bash scripts/benchmark.sh --build-dir build -m "$model" -i assets/test.jpg \
  --warmup 1 --loops 3 --trace on --trace-dir /tmp/yolo-manual-trace
```

单独运行最后一个trace命令前，需在另一终端启动 `/usr/local/rpp/bin/rpp_perf_service traced`，或使用 `--module scripts`由runner管理collector。NV12运行/性能包装现支持 `--build-dir build`，省略时仍使用兼容目录 `build-nv12`。底层NV12验证器会在临时目录比较RGB与检测，退出后清理；如需保留逐帧CSV与末帧图片，使用performance模块。

Graph IR无需重推ONNX时，可使用已有导出目录：

```bash
build/bin/yolov8_graph_ir_demo --ir-dir /path/to/generation_directory --inspect
build/bin/yolov8_graph_ir_demo --ir-dir /path/to/generation_directory \
  --verify --warmup 1 --loops 3 --output /tmp/yolo-replay-new
```

`--verify`比较导出快照，输入替换与verify不能同时使用；early RGB图采用auto或early回传模式，不能强制after。图目录应完整保留kernel/权重/输入/元数据，不可仅复制一个JSON。
