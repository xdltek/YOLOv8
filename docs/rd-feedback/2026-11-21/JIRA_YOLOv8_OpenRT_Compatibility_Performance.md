# Jira 任务：YOLOv8 OpenRT/RppRT 多模型兼容性、精度与性能闭环

## Summary

**[OpenRT/RppRT][YOLOv8] 修复高分辨率/大模型的精度、engine 序列化等价性、SRAM 资源和 Kernel 融合性能问题**

## Issue Type / Priority

- Type: Epic / Bug + Performance Improvement
- Priority: P0 correctness, P1 stability, P2 performance
- Components: OpenRT ONNX parser, graph compiler, mixed precision, engine serializer/runtime, RppRT graph scheduler, SRAM planner, NMS, profiler
- Affects Version: OpenRT header `0.0.1 build 1`, RPP driver `2.0.17.0`
- Reference application: YOLOv8 commit `b568dfb4c2ff13e926c174dfb16e74f61c021180`

## Description

YOLOv8 static detection ONNX 已在 demo 中建立统一的 RPP preprocess、OpenRT inference 和 RPP transpose/slice/NMS 路径。现有 15 个模型规格通过了不同程度的静态检查、engine 构建、样例运行和性能 smoke，但后续验证发现这些结果不足以支撑客户级兼容性：

- YOLOv8s 1280×1024 曾出现 fresh engine RGB 有 14 个检测，cached engine YUV 为 0 个检测的功能性差异。
- 当前 workaround 是禁用 disk engine cache，每个 pipeline 进程从完整 ONNX 构建一个内存 engine；问题未在 SDK serializer/deserializer 内部根治。
- YOLOv8s 1280×1024 为 48.777 GMAC，16 TFLOPS 理论下限约 6.10 ms，实测约 22.3–22.5 ms，名义峰值效率约 27%。
- Perfetto 中单帧约 1540 device slices，DtoS+StoD 约 6.711 ms，存在明显的 kernel 碎片化、activation 未充分融合和 SRAM/DDR 搬运。
- RPP server 已记录 SRAM allocation OOM、SRAM spill、event out of resources、graphInstantiate failure 和 stream timeout。可见 SRAM region 约 23.72 MiB。
- 当前 NMS 虽在设备端执行，但仍回传全部 boxes 和 class scores。1280 COCO 约 4.5 MiB/frame，OIV7 约 9.7 MiB/frame，导致明显的后处理延迟。
- `perf_to_file=1` 会将推理 wall time 从约 21.8 ms 扰动到约 49.7 ms，trace 写入后还可能因 RPP context 销毁顺序异常而 abort。
- 现有验证未完成 FP32 baseline、fresh/cached raw tensor parity、DFL FP32 mixed precision、标准 mAP、24 h 稳定性和更大 shape 边界。

详细证据、表格和接受标准见同目录的 `YOLOv8_OpenRT_RPP_Validation_Analysis.md`。

## Reproduction

### Baseline inference

```bash
cd /home/azurengine/xdl_github/YOLOv8
bash scripts/benchmark.sh \
  -m /home/azurengine/xdl_github/ultralytics/exported_models/yolov8s_1280x1024.onnx \
  -d all \
  -l 20
```

Expected baseline with perf disabled:

```text
RGB  inference: approximately 22.3-22.5 ms
YUV  inference: approximately 22.2-22.5 ms
Postprocess: approximately 6.4-6.6 ms
```

### Perfetto

Enable in `/usr/local/rpp/etc/rpp_syscfg.ini`:

```ini
[perf]
perf_to_file=1
perf_mode=0
perf_events_num=2000000
perf_path_linux="/tmp/rpp"
```

Restart `rpp_server`, run one warmup plus one measured frame, and open the generated `.pftrace` in Perfetto. Preserve the raw trace before restarting the server or running another capture.

### Engine serialization equivalence

Create an SDK-side reproducer that performs:

```text
fixed input.f32
  -> build complete ONNX engine
  -> execute and dump output_fresh.f32
  -> serialize engine
  -> destroy builder/engine/context
  -> deserialize engine in a new runtime/context
  -> execute the same input.f32
  -> dump output_cached.f32
  -> compare tensor statistics and decoded detections
```

Do not include RGB/YUV preprocessing in this minimum reproducer.

## Observed Result

1. Actual inference is 3.4–3.7× the 16 TFLOPS ideal lower bound for YOLOv8s 1280×1024.
2. Device trace contains high DtoS/StoD duration and approximately 1540 slices/frame.
3. Serialized/deserialized YOLOv8 high-resolution engine has produced output behavior different from a fresh engine.
4. Large/high-resolution workloads can produce SRAM OOM, graph event exhaustion, graph instantiation failure and stream timeouts.
5. NMS path transfers full score tensors to host and rescans classes on CPU.
6. Perfetto capture changes measured latency substantially and can abort during teardown.

## Expected Result

- One complete customer ONNX file is accepted without application-side graph splitting or model-specific branches.
- Fresh and serialized/deserialized engines produce equivalent raw outputs and detections for the same input.
- Compiler exposes and honors a mixed-precision policy: convolution BF16; DFL Softmax/expectation/box decode FP32.
- Compiler performs safe fusion and tile/SRAM planning without runtime OOM or resource leaks.
- Device postprocess returns compact detections; full `[N,C]` score tensors are not copied to host.
- Profiler produces a trace with frame/range correlation IDs, does not corrupt performance baselines, and exits cleanly.
- Supported model/shape matrix passes raw tensor comparison, mAP, 24 h stability and performance acceptance.

## Root Cause

### Confirmed contributors

- Validation criteria previously stopped at build/smoke/latency and did not require tensor/mAP/stability closure.
- Excessive intermediate DDR↔SRAM movement and kernel fragmentation.
- Full score tensor D2H in postprocess.
- Runtime SRAM spill/OOM and graph resource exhaustion.
- Profiling overhead and trace teardown lifecycle bug.

### Engineering hypotheses requiring SDK confirmation

- Incomplete `Conv + bias + SiLU` fusion materializes activations and increases memory traffic.
- DFL/Softmax/box decode or postprocess BF16 conversion causes accuracy-sensitive deviations.
- Engine serializer/deserializer does not restore all graph precision, scheduling, constant or workspace state for the high-resolution YOLOv8 graph.
- Failure rollback leaks or incorrectly releases SRAM nodes/events, causing subsequent graph initialization/execution failures.
- Tile selection creates too many `tn1/tn2` tail kernels for non-aligned/high-resolution shapes.

The application cannot prove the internal SDK root cause because it has no layer precision, fusion-group, partition, liveness, serialized-plan or intermediate-tensor introspection API.

## Implementation Goals

### P0 Correctness

1. Add a complete-FP32 engine mode and layer/tensor dump facility.
2. Add SDK-controlled mixed precision: Conv BF16 and DFL/box decode FP32, without modifying or splitting customer ONNX.
3. Fix engine serialization/deserialization equivalence and add raw-output regression tests.
4. Export layer-to-kernel mapping, actual precision, fusion group and partition boundaries.
5. Fix profiler teardown and all failure-path resource cleanup.

### P1 Stability and compatibility

1. Add compile-time SRAM liveness/peak planning and deterministic tile/spill partitioning.
2. Add tile-based preprocessing so a complete FP32 model input is not required to reside in SRAM.
3. Reuse streams/events/workspaces and pass 1000 init/destroy cycles plus 24 h continuous inference.
4. Define a supported static-shape envelope and fail early with an actionable diagnostic outside that envelope.

### P2 Performance

1. Fuse `Conv + bias + SiLU` and reduce activation materialization.
2. Keep producer/consumer tiles resident across C2f/PAN blocks where liveness permits.
3. Optimize `tn1/tn2` tail kernels and layout selection.
4. Implement device threshold + ArgMax + compact + NMS + gather.
5. Reduce kernel slices and StoD/DtoS duration by at least 30% from the current trace baseline.

## Acceptance Criteria

- [ ] Fresh vs deserialized raw output cosine similarity ≥ 0.9999; absolute/relative tolerances approved by numerical engineering.
- [ ] COCO mAP50-95 degradation from FP32 baseline ≤ 0.5 percentage point for the proposed mixed-precision mode.
- [ ] YOLOv8 n/s/m/l/x at 640 and 1280×1024 pass RGB and I420 tensor/detection comparison.
- [ ] OIV7 601-class models pass with the correct label map and no full score D2H.
- [ ] At least one shape larger than 1280×1024 is validated, or the compiler rejects it before execution with an exact SRAM/workspace diagnostic.
- [ ] 24 h continuous inference completes without OOM, event exhaustion, timeout, crash or monotonically increasing resource usage.
- [ ] 1000 engine/context init-destroy cycles complete without resource leakage.
- [ ] YOLOv8s 1280×1024 inference reaches ≤18 ms initial target; ≤15 ms stretch target.
- [ ] Device slices/frame and StoD+DtoS duration each reduce by ≥30% from the retained baseline trace.
- [ ] NMS D2H is <64 KiB/frame and contains only compact selected records.
- [ ] Perfetto trace contains frame/range IDs and the application exits with code 0.
- [ ] All tests retain model hash, input tensor, engine build log, raw outputs, decoded JSON, benchmark JSON and `.pftrace` as artifacts.

## Attachments / Evidence

- `YOLOv8_OpenRT_RPP_Validation_Analysis.md`
- `YOLOv8_OpenRT_RPP_Validation_Analysis.pptx`
- Repository `build/logs/benchmark_all_*.log`
- Repository `build/logs/rpp_server.log`
- User-provided RGB/YUV run logs and Perfetto screenshot
- Raw `.pftrace`: **TBD, must be recaptured and attached**
