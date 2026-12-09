# RGB Image Demo / RGB 图片 Demo

From the repository root / 在仓库根目录运行

```bash
bash scripts/run.sh --model /path/to/model.onnx --demo rgb \
  --input /path/to/image.jpg --output /path/to/result.jpg
```

OpenCV decodes the image into BGR. RPP resizes, letterboxes, reorders, and normalizes the pixels for the model. The application saves the final measured frame with detection boxes overlaid.

OpenCV 将图片解码为 BGR，RPP 完成缩放、letterbox、通道重排和归一化。应用将最后一帧的检测框绘制到结果图。

The script starts the RPP server if needed. With the server running, the same workload can be launched directly / 脚本按需启动 RPP 服务。服务已运行时可直接执行

```bash
build/bin/yolov8_rgb_image_demo -m /path/to/model.onnx \
  -i build/assets/test.jpg -o build/output/output_rgb.jpg -l 1
```

[Run options and benchmark / 运行参数和性能测试](../../README.md#run-options)
