# YOLOv8s 1280×1024 OpenRT/RPP Performance Analysis

Date: 2026-11-17

## Scope and evidence

- Model: external `yolov8s.onnx`
- Input: `1×3×1280×1024`, FP32 ONNX input
- Output: `1×84×26880`
- Runtime precision: BF16 engine
- Measured inference wall time with performance tracing disabled: 21.620–21.805 ms
- Perfetto selected device interval: approximately 21.37 ms
- Claimed BF16 peak: `16 × 0.92 TFLOPS = 14.72 TFLOPS`
- ONNX static analysis: ONNX Tool 1.0.1
- Device evidence: `/tmp/rpp/rpp_trace_7838.pftrace`

> **Important:** “BF17” is interpreted as BF16. Performance conclusions require human review against the accelerator's official peak definition and clock configuration.

## Static workload

| Item | Result |
|---|---:|
| Parameters | 11.291 M |
| Total forward work | 48.777 GMAC |
| Convolution work | 45.852 GMAC |
| Approximate FLOPs (`2 FLOPs/MAC`) | 97.555 GFLOPs |
| Theoretical lower bound at 14.72 TFLOPS | 6.627 ms |
| Measured inference | 21.620 ms |
| Effective throughput | 4.512 TFLOPS |
| Peak efficiency | 30.65% |

If one incorrectly treats one MAC as one FLOP, the reported efficiency becomes 15.3%. This document uses the conventional `1 MAC = 2 FLOPs` definition.

## ONNX operator inventory

| Operator | Nodes | Static work |
|---|---:|---:|
| Conv | 64 | 45.852 GMAC |
| Sigmoid | 58 | 2.748 G element-ops |
| Mul | 58 | 0.084 G element-ops |
| Softmax | 1 | 0.062 G element-ops |
| MaxPool | 3 | 0.025 G element-ops |
| Other shape/dataflow operators | 49 | Small arithmetic, potentially material movement |

Batch normalization is already folded into convolution weights and biases. SiLU remains represented as separate `Sigmoid + Mul` nodes. Runtime traces show separate activation, copy, padding, transpose, and convolution kernels, so graph-level folding has not eliminated the main memory and launch overheads.

## Kernel evidence

The Perfetto selection contains approximately 1540 slices over two device tracks and a 21.56 ms summed wall duration. Major visible entries include:

| Kernel/function | Count | Duration |
|---|---:|---:|
| DtoS | 341 | 4.470 ms |
| `conv_3x3x32_tn4_mac8` | 35 | 3.948 ms |
| StoD | 84 | 2.241 ms |
| `mish_f16_f32_f16_all` | 92 | 2.080 ms |
| `conv_3x3x32_tn2_mac8` | 19 | 1.989 ms |
| `conv_1x1x32_tn4_mac8` | 59 | 1.870 ms |
| `mem_copy_2d_align_f16_f16_all` | 16 | 0.613 ms |

`DtoS` and `StoD` are device DDR/SRAM transfers, not host input/output copies. Their large share, together with copy, padding, layout conversion, and activation kernels, indicates a memory-movement and launch-fragmentation bottleneck rather than a pure MAC throughput bottleneck.

## Root causes

1. High-resolution input increases activation volume by 3.2× relative to 640×640.
2. Convolution and SiLU are not fully fused at runtime; activation materializes intermediate tensors.
3. Frequent DDR↔SRAM movement reduces arithmetic intensity.
4. Split, concat, resize, padding, transpose, and layout conversion introduce copy kernels.
5. `tn1` and `tn2` convolution variants expose small/edge tiles with lower compute utilization.
6. Approximately 1540 device slices per inference create substantial launch and scheduling overhead.
7. Single-frame batch-1 inference provides limited opportunity to amortize setup and transfer costs.

## Optimization priorities

1. Correctness gate: resolve zero detections and validate output semantics/mAP before changing kernels.
2. Fuse `Conv + bias + SiLU` so Sigmoid/Mul/Mish intermediates are not written to DDR.
3. Fuse producer/consumer chains across C2f blocks and keep tiles resident in SRAM.
4. Standardize the internal tensor layout and remove avoidable transpose, padding, and copy conversions.
5. Tune convolution tile selection for `tn1/tn2` tails; improve channel alignment and kernel packing.
6. Replace per-layer synchronization with graph-level scheduling; overlap transfer and compute where dependencies allow.
7. Add a static workspace/memory plan to reuse buffers and reduce allocation/copy operations.
8. Evaluate INT8 only after BF16 graph/memory optimization and accuracy validation.

## Proposed acceptance plan

| Phase | Change | Primary metrics | Engineering target |
|---|---|---|---|
| Baseline | 20-loop BF16, perf disabled | latency, FPS, detections | Reproducible baseline |
| Fusion | Conv+SiLU and adjacent elementwise fusion | activation kernels, DDR traffic | Activation launches substantially reduced |
| Memory | SRAM residency and layout cleanup | DtoS/StoD/copy duration | Transfer duration reduced by ≥30% |
| Kernel | Tail-tile and convolution tuning | `tn1/tn2` time, compute utilization | Inference below 18 ms initially |
| Stretch | Combined graph/kernel optimization | end inference, effective TFLOPS | 15 ms / approximately 44% peak efficiency |

Targets are engineering objectives, not guarantees. Final acceptance requires 20-loop statistics, identical detection outputs, and accuracy validation on an annotated dataset.
