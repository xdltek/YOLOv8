# I420 Frame Demo / I420 帧 Demo

Provide one packed frame with a full-resolution Y plane followed by U and V planes at half width and height. Set the even source dimensions explicitly when they differ from 1280×720.

输入为一帧紧凑 I420 数据，依次包含全尺寸 Y 平面、半宽半高 U 和 V 平面。源帧尺寸需为偶数，尺寸与 1280×720 不同时请显式指定。

```bash
bash scripts/run.sh --model /path/to/model.onnx --demo yuv \
  --input /path/to/frame.yuv --yuv-width 1280 --yuv-height 720 \
  --output /path/to/result.jpg
```

RPP converts I420 to normalized RGB for inference. OpenCV creates a BGR image for rendering only. With the RPP server running, the workload can also be launched directly.

RPP 将 I420 转为归一化 RGB 供推理使用，OpenCV 的 BGR 转换仅用于绘图。RPP 服务已运行时也可直接执行。

```bash
build/bin/yolov8_yuv_frame_demo -m /path/to/model.onnx \
  -i build/assets/test_0.yuv --yuv-width 1280 --yuv-height 720 \
  -o build/output/output_yuv.jpg -l 1
```

[Run options and benchmark / 运行参数和性能测试](../../README.md#run-options)
