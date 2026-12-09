<a id="english"></a>

# Validation Tools

Language switch: click [English](#english) or [中文](#chinese) to jump to the corresponding section.

## Intended Audience

These tools can ship with the source project, but they are validation tools, not inference runtime dependencies. Customers should start with the demo commands in the root README.

| Use | Entry | Audience |
|---|---|---|
| NV12 input/layout and four-model acceptance | `scripts/nv12_test.sh --build build --models weights --device` | Customer integration and acceptance; requires a test-enabled build and device service |
| Graph IR export/replay acceptance | `scripts/test.sh --build build --model /path/to/yolov8s.onnx --module graph --output results/graph-new` | Customers integrating Graph IR |
| Four-model performance report | `scripts/nv12_benchmark_models.py --help` | Customer performance measurement |
| Module/integration/full regression runner | `regression/verify.py`, `demo_integration/verify.py` through `scripts/test.sh` | Optional engineering acceptance; select the modules used by the application |
| Script/report unit tests and synthetic C++ fixtures | `test_scripts.py`, `benchmark_report_test.py`, remaining C++ sources | Development checks for scripts, pixels, topology, resource lifecycle and numerical behavior |

Keep the C++ fixtures when building with `--tests`: CMake references them. A runtime deployment only needs the application, required libraries/kernel module and application data; it does not need `tools/validation`. Do not run every development fixture as a prerequisite for normal inference.

## Path Rules

Project resources and relative command-line paths are resolved from the current project root, independent of the calling directory. Explicit absolute arguments remain supported. SDK tools are found through PATH or the selected build configuration. Perfetto socket names are the SDK communication endpoints, not development-host resource paths.

## Entry Points

```bash
bash scripts/build.sh --tests
bash scripts/test.sh --build build --model /path/to/yolov8s.onnx \
  --models /path/to/nv12-models --module all --output results/validation-new
```

Use [module regression](regression/README.md) for individual modules and manual commands. [Integration](demo_integration/README.md) covers the combined demo and Graph IR workflows. [NV12 verification](nv12/verify.py) checks input layouts, operator ABI/source hashes, pixels and the four model mappings.

## Verification Sources

| Directory | Coverage |
|---|---|
| `regression` | Module runner and script argument/unit checks |
| `demo_integration` | Image/I420, channels, outputs, cleanup and Graph IR |
| `nv12` | Host input contract, NMS planning, device pixels, four models and report evidence |
| `network_preprocess` | Pixel/reference checks and preprocessing benchmark |
| `normalize_fusion` | Normalization and guard checks |
| `postprocess_compare` | Compact selected-record collection |
| `large_anchors` | Large-anchor synthetic postprocessing |
| `cleanup400` | Postprocessor stream and resource lifecycle |
| `master_compat` | SDK compatibility graph topology |
| `early_rgb` | Original-size early/after RGB output |
| `fusion` | Separate/fused output comparison |
| `onnx_opt` | Optimization modes and fixed-input raw-output repeatability |

Build targets are defined in the root CMake and `demos/nv12/CMakeLists.txt`. Generated logs, CSV, JSON, trace and image outputs belong in the selected result directory. Validation source files do not require stored measurement results.

---

<a id="chinese"></a>

# 验证工具

语言切换：点击 [English](#english) 或 [中文](#chinese) 跳转到对应语言章节。

## 提供对象

这些工具可随源码交付，但属于验证工具，不是推理运行时依赖。客户首次使用应从根目录README中的demo命令开始。

| 用途 | 入口 | 提供对象 |
|---|---|---|
| NV12输入/布局及四模型验收 | `scripts/nv12_test.sh --build build --models weights --device` | 客户集成和验收；需要启用测试的构建及设备服务 |
| Graph IR导出/回放验收 | `scripts/test.sh --build build --model /path/to/yolov8s.onnx --module graph --output results/graph-new` | 需要集成Graph IR的客户 |
| 四模型性能报告 | `scripts/nv12_benchmark_models.py --help` | 客户性能测试 |
| 分模块/集成/完整回归 | 通过 `scripts/test.sh` 调用 `regression/verify.py`、`demo_integration/verify.py` | 可选工程验收，按应用实际使用的模块选择 |
| 脚本/报告单测及合成C++用例 | `test_scripts.py`、`benchmark_report_test.py`、其余C++源码 | 开发专项检查：脚本、像素、拓扑、资源生命周期和数值行为 |

启用 `--tests` 构建时需保留这些C++用例，CMake引用了它们。运行部署只需要应用、必要库/kernel模块及业务数据，不需要 `tools/validation`。正常推理无需先跑全部开发专项用例。

## 路径规则

项目资源和命令行相对路径统一以当前项目根目录为基准，不依赖启动脚本的工作目录；支持显式传入绝对路径。SDK工具通过PATH或所选构建配置定位。Perfetto socket名称属于SDK通信端点，不是开发主机资源路径。

## 验证入口

```bash
bash scripts/build.sh --tests
bash scripts/test.sh --build build --model /path/to/yolov8s.onnx \
  --models /path/to/nv12-models --module all --output results/validation-new
```

分模块与手动命令见[模块回归](regression/README.md)。[集成验证](demo_integration/README.md)覆盖组合demo和Graph IR流程。[NV12验收](nv12/verify.py)检查布局、算子ABI/来源哈希、像素及四模型映射。

## 验证源码

| 目录 | 验证内容 |
|---|---|
| `regression` | 分模块执行器、脚本参数及单测 |
| `demo_integration` | 图片/I420、多路、输出、错误清理和Graph IR |
| `nv12` | Host输入契约、NMS规划、设备像素、四模型和报告证据 |
| `network_preprocess` | 前处理像素参考比较和基准 |
| `normalize_fusion` | 归一化和保护区 |
| `postprocess_compare` | 紧凑选中记录收集 |
| `large_anchors` | 大候选数合成后处理 |
| `cleanup400` | 后处理stream与资源生命周期 |
| `master_compat` | SDK兼容构图 |
| `early_rgb` | 原尺寸RGB early/after回传 |
| `fusion` | 独立/融合输出比较 |
| `onnx_opt` | 优化开关及固定输入原始输出重复性 |

构建目标由根CMake和 `demos/nv12/CMakeLists.txt` 定义。运行日志、CSV、JSON、trace及图片写入所选结果目录；验证源码不依赖已保存的测量结果。
