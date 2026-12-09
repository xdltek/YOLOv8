<a id="english"></a>

# Performance Trace Helper

Language switch: click [English](#english) or [中文](#chinese) to jump to the corresponding section.

## Files

`perf_trace_session.*` and macros provide optional Host scopes. Explicit trace owners live in `demos/common/explicit_driver_trace.h`, `sdk_benchmark_config.h` and `demos/graph_ir/driver_trace.h`.

## Build Configuration

`YOLO_ENABLE_RPP_PERF` controls optional Host instrumentation. General CLI explicit `--trace` remains usable when it is OFF. Standalone Graph IR can remove trace support via `YOLO_IR_TRACE_SUPPORT=OFF`.

## CMake Integration

Use `scripts/build.sh --tests --perf --build-dir /tmp/yolo-perf-build`; link installed rpp_perf/urpp, preserving per-process lifetime order.

## Demo Behavior

General CLI defaults trace on, benchmark off, Graph IR off. NV12 uses its explicit SDK-perf switch. A matching collector must run. SDK automatic tracing is disabled using a private config, without editing global INI.

## Call Flow

Start trace → create worker pipelines → run → destroy workers/contexts → close trace → close runtime → restore private configuration.

## Driver API Records

Explicit windows collect driver/device records with the runtime still alive. Inspect the actual [TRACE] saved path and nonempty file; a running server alone does not prove capture succeeded.

## Module Integration

Do not start competing trace windows; collector sockets must match server/client. Module regression manages only its own collector.

## Scope Naming

Keep current layer/module scope names; stage event intervals contain scheduling gaps and engine DMA, not only kernel-active time.

## Notes

Use trace off for performance baselines. Do not add trace capture time to untraced results or claim mAP from benchmark success.

---

<a id="chinese"></a>

# 性能 Trace 辅助

语言切换：点击 [English](#english) 或 [中文](#chinese) 跳转到对应语言章节。

## Demo 显式驱动 Trace

统一推理 Demo 默认 `--trace on`；Graph IR 回放默认 `--trace off`。两者均支持 `--trace-dir DIR`，默认为 `/tmp/rpp`，退出时打印实际文件路径。运行服务及 Perfetto traced 收集服务需可用。

```bash
./build/bin/yolov8_demo -m yolov8s.onnx -i assets/test.jpg \
  --warmup 1 --loops 10 --trace on --trace-dir /tmp/yolo-trace
```

`demos/common/explicit_driver_trace.h` 为整个推理进程创建一个窗口，通过 `rppLogsDumpToTraceWindows()` 收集设备记录。多路共享窗口，各 worker 释放资源后才关闭。Graph IR 使用 `demos/graph_ir/driver_trace.h`，窗口在驱动 context 有效时关闭。

每次运行使用私有 SDK 配置关闭自动 trace，避免窗口冲突；不修改系统配置。不应仅根据 rpp_server 开启记录推断客户端已经生成文件，应检查程序打印的保存路径。

## 可选 Host scope

`src/perf` 的 PerfTraceSession / PERF_SCOPE 是库内可选 Host 埋点。`YOLO_ENABLE_RPP_PERF` 控制这部分编译集成，不控制统一 Demo 的 `--trace` 开关：即使该 CMake 选项 OFF，统一 Demo 仍可显式记录设备 trace。

回放可独立构建并用 `-DYOLO_IR_TRACE_SUPPORT=OFF` 去掉显式 rpp_perf 依赖；该构建支持 early RGB，但拒绝 `--trace on`。

## 测量口径

纯性能测试使用 `--trace off`；逐帧一致性检查也应单独进行。trace 中计算与 DMA 的重叠、SRAM/DDR 搬运及等待关系用于定位时序，trace 开启时的耗时不作为无追踪基准。

推理完整循环计时见[应用接口](../yolov8/README.md)，驱动回放计时见[Graph IR指南](../../demos/graph_ir/README.md)。
