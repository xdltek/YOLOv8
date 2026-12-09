# C++ API / C++ 接口

| Interface / 接口 | Use / 用途 |
| --- | --- |
| [`YoloV8Pipeline`](../../src/yolov8/README.md) | Initialize and reuse the full detection pipeline / 初始化并复用检测流水线 |
| [`RppYoloPreprocessor`](../../rpp/preprocess/README.md) | Prepare the model input on RPP / 在 RPP 上准备模型输入 |
| [`RppInferEngine`](../../rpp/inference/README.md) | Build and enqueue the OpenRT execution plan / 构建并提交 OpenRT 执行计划 |
| [`YoloV8Postprocessor`](../../rpp/postprocess/README.md) | Decode, filter, and return detection records / 解码、筛选并返回检测记录 |
