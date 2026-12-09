<a id="english"></a>

# Release Notes

Language switch: click [English](#english) or [中文](#chinese) to jump to the corresponding section.

## Current Version

- RGB and I420 workload entries share the generic CLI and `YoloV8Pipeline`; the generic entry supports automatic input-format detection.
- General inference supports fused or separate execution, multiple channels, optional original-size I420 RGB return, trace and CSV output.
- NV12 input supports independent Host-visible planes and strides, aspect-preserving letterbox, fused preprocessing/model execution, same-stream device NMS and optional original-size RGB return.
- Graph IR supports export, inspection, replay verification, input replacement, early RGB binding and a driver-only standalone build.
- `scripts/build.sh` provides Release incremental builds. `scripts/test.sh` provides serial module regression with machine-readable checks and Markdown reports.
- `scripts/benchmark.sh` defaults trace off and honors explicit trace options.
- Scripts resolve project resources and relative arguments from the current project root. Four-model reports work from source archives without Git metadata; NV12 benchmark defaults can be overridden.
- Verification covers 10 script tests, 3 report tests, 9 Host checks, 8 device script checks, 6 Graph IR checks, and four NV12 models with one warmup and 100 measured frames each.

Build/run instructions are in the [project guide](README.md). Verification commands and failure criteria are in [module regression](tools/validation/regression/README.md).

---

<a id="chinese"></a>

# 发布说明

语言切换：点击 [English](#english) 或 [中文](#chinese) 跳转到对应语言章节。

## 当前版本

- RGB与I420入口共用CLI和 `YoloV8Pipeline`；通用入口支持输入格式自动识别。
- 通用推理支持融合/独立执行、多路、可选I420原尺寸RGB回传、trace和CSV输出。
- NV12支持Host可读独立平面和stride、等比letterbox、前处理/模型融合、同stream设备NMS及可选原尺寸RGB回传。
- Graph IR支持导出、检查、校验回放、输入替换、early RGB绑定和仅驱动独立构建。
- `scripts/build.sh`提供Release增量构建；`scripts/test.sh`提供串行模块回归、检查明细和Markdown报告。
- `scripts/benchmark.sh`默认关闭trace，支持显式trace参数。
- 脚本统一从当前项目根目录定位资源及相对参数；无Git信息的源码包也可生成四模型报告，NV12性能默认参数支持覆盖。
- 已验证10项脚本单测、3项报告单测、9项Host检查、8项设备脚本检查、6项Graph IR检查，以及四个NV12模型各1次预热、100次正式推理。

构建与运行见[工程指南](README.md)，复测命令和失败判定见[模块回归](tools/validation/regression/README.md)。
