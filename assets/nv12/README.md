# NV12功能测试帧

源图：Ultralytics v8.3.0官方样例 [bus.jpg](https://github.com/ultralytics/ultralytics/blob/v8.3.0/ultralytics/assets/bus.jpg)。源项目许可见该版本的 [LICENSE](https://github.com/ultralytics/ultralytics/blob/v8.3.0/LICENSE)。

`manifest.json`记录来源、源图及4档NV12的SHA256和布局。PNG由原图等比双线性缩放并居中补114到相机画幅，保持内容宽高比；NV12为BT.601 limited、紧凑Y+UV；不带标注。

运行 `python3 scripts/prepare_nv12_data.py` 可重新生成4档PNG/NV12与不纳入Git的 `*.rgb.chw` 数值参考。完整使用方式见 `demos/nv12/README.md`。

实际输入尺寸为1024×768、1280×1024、1920×1080、2560×1440。1080P样本不是1088行；它绑定1920×1088模型，由设备前处理上下各补4行。`manifest.json`中的width/height与model_width/model_height分别描述有效输入和模型输入，image_preparation记录原图到相机画幅的缩放和补边。
