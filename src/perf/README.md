# Perfetto Trace / Perfetto 追踪

Build with the optional SDK tracing integration and run a short capture / 启用 SDK 追踪集成并运行短采集

```bash
bash scripts/build.sh --build-dir build-perf --perf
bash scripts/run.sh --build-dir build-perf --model /path/to/model.onnx --demo rgb
```

The integration writes a `.pftrace` file to `build-perf/trace` when the SDK Perfetto service is running. Open that file in Perfetto UI. SDK-wide tracing configured in `/usr/local/rpp/etc/rpp_syscfg.ini` follows the SDK's `perf_path_linux` setting.

On SDK 1.6.12.1, a traced process may exit with a driver cleanup error after saving the trace. Use the default build with SDK tracing disabled for performance measurements.

In Perfetto, the application scope `yolov8_pipeline_inference_stage` covers Host submission through OpenRT `enqueue`. Device queue slices show kernel and transfer activity. The console's OpenRT inference latency uses the elapsed time between the pipeline stream's inference boundary events.

SDK 的 Perfetto 服务运行时，应用将 `.pftrace` 写入 `build-perf/trace`，可在 Perfetto UI 中打开。通过 `/usr/local/rpp/etc/rpp_syscfg.ini` 配置的 SDK 全局追踪使用 SDK 的 `perf_path_linux` 路径。

SDK 1.6.12.1 的追踪进程可能在保存文件后因驱动清理错误异常退出。测量性能时使用默认构建并关闭 SDK 全局追踪。

Perfetto 中的应用范围 `yolov8_pipeline_inference_stage` 覆盖 Host 调用 OpenRT `enqueue` 提交的过程。设备队列切片显示 kernel 和搬运活动。控制台的 OpenRT 推理耗时使用流水线 stream 上两个推理边界事件的时间差。
