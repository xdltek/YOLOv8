# YOLOv8 Validation Tools

The validation tools compare model and application behavior without changing the product runtime.

## NMS reference matrix

`nms_reference.py` evaluates an integrated YOLOv8 detect head with four deterministic references:

- FP32 greedy NMS;
- BF16 greedy NMS;
- FP32 all-higher suppression;
- BF16 all-higher suppression.

It also checks the 2816-candidate capacity and can compare the four references with a demo detection JSON. The resulting category is a diagnostic hint, not a dataset accuracy conclusion.

Run the self-contained checks:

```bash
python3 -m unittest tools/validation/test_nms_reference.py -v
```

Generate deterministic fixtures, including 26880/33600/42840-anchor cases:

```bash
python3 tools/validation/nms_reference.py generate-fixtures \
  --output-dir build/validation/nms_reference/fixtures
```

Analyze an FP32 `[C,N]` head and compare it with the application output:

```bash
python3 tools/validation/nms_reference.py analyze-head \
  --head /path/to/head.npy \
  --layout cn \
  --source-width 1280 \
  --source-height 720 \
  --model-width 1280 \
  --model-height 1024 \
  --application-json build/validation/application.json \
  --report build/validation/nms_reference/report.json
```

Raw BF16 files must contain `uint16` BF16 bits and require their tensor contract:

```bash
python3 tools/validation/nms_reference.py analyze-head \
  --head /path/to/head_bf16.bin \
  --head-dtype bf16 \
  --layout nc \
  --rows 42840 \
  --dimensions 84 \
  --report build/validation/nms_reference/bf16_42840.json
```

Run the FP32 ONNX reference directly and classify an application result:

```bash
python3 tools/validation/nms_reference.py analyze-onnx \
  --model /path/to/yolov8n_640x640_sim.onnx \
  --input assets/test.jpg \
  --format rgb \
  --application-json build/validation/n640_rgb.json \
  --report build/validation/n640_rgb_nms_reference.json
```

For a high-resolution model that exposes six planar BF16 DFL bindings, enable
the debug-only application dump and pass its manifest directly to the same
analysis. The tool reconstructs the three regression/class scales, applies DFL
and Sigmoid, and analyzes the packed BF16 head:

```bash
python3 tools/validation/nms_reference.py analyze-onnx \
  --model /path/to/yolov8s_1920x1088_sim.onnx \
  --input build/assets/test.jpg \
  --format rgb \
  --application-json build/validation/application.json \
  --engine-input build/validation/raw.model_input.fp32.bin \
  --engine-split-manifest build/validation/raw.manifest.json \
  --report build/validation/full_reference.json
```

The raw dump is outside the measured loop and disabled by default. It adds
debug D2H traffic and must not be enabled for performance publication.

See the [NMS reference design](../../docs/design/YOLOv8_NMS_Reference_Design.md) for semantics, root-cause categories, runtime boundaries, and release gates.

## Existing tools

- `compare_onnx_detections.py`: compare application JSON with one FP32 ONNX Runtime greedy reference.
- `compare_detection_json.py`: compare two application-format detection JSON files.
- `verify_model_contracts.py`: verify the static detect tensor contracts of the supplied model matrix.

The comparison is single-input implementation evidence. It is not a dataset
mAP result or an accuracy-unchanged release claim.
