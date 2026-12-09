# YOLOv8 C++ Pipeline / YOLOv8 C++ 流水线

Use `YoloV8Pipeline` to initialize one model and process frames repeatedly. It owns the RPP stream and its preprocess, OpenRT inference, and postprocess resources. The default input binding is BF16 for supported static NCHW models. Set `YoloV8PipelineOptions::use_bf16_input` to `false` to retain the FP32 ONNX input.

使用 `YoloV8Pipeline` 初始化一次模型并连续处理帧。实例管理 RPP stream 及前处理、OpenRT 推理、后处理资源。支持的静态 NCHW 模型默认使用 BF16 输入绑定。将 `YoloV8PipelineOptions::use_bf16_input` 设为 `false` 可保留 ONNX 的 FP32 输入。

```cpp
YoloV8Pipeline pipeline;
YoloV8PipelineOptions options;
options.model_path = model_path;
const auto& labels = coco80_class_labels();
if (!pipeline.init(options, labels)) {
    return false;
}

std::vector<Detection> detections;
YoloV8StageTimes times;
if (!pipeline.runRgb(bgr_image, detections, &times)) {
    return false;
}
```

Call `runI420` for contiguous Y, U, and V planes with even source dimensions. Run calls on the same pipeline sequentially. Detection boxes use source-image pixel coordinates. Optional stage timings cover one frame. For the complete integration, see [the pipeline header](yolo_pipeline.h) and [the shared runner](../../demos/common/run_demo.cpp).

紧凑排列的 Y、U、V 平面使用 `runI420`，源帧尺寸需为偶数。同一 pipeline 实例应顺序处理帧。检测框采用源图像素坐标，可选的分段耗时针对单帧。完整集成见[接口头文件](yolo_pipeline.h)和[公共运行器](../../demos/common/run_demo.cpp)。
