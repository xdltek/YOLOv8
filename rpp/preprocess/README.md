# RPP Preprocess / RPP 前处理

`RppYoloPreprocessor` accepts packed BGR, RGB, or I420 input. It transfers the source frame once, then applies center letterbox, color conversion, and `[0,1]` normalization. It writes normalized RGB in NCHW order to the input buffer supplied by OpenRT. Both linear BF16 and FP32 bindings are supported.

The workspace is chosen from the source shape and binding size. RGB can write channels separately when the full tensor exceeds the SRAM budget. I420 can process bands of rows and copy each band into the model input with the correct stride. In the row-tiled I420 path, exact 2× enlargement uses bilinear interpolation on converted RGB samples. Only the padding regions are cleared.

`RppYoloPreprocessor` 接收紧凑 BGR、RGB 或 I420 输入。源帧提交一次，随后执行居中 letterbox、颜色转换和 `[0,1]` 归一化。输出为归一化的 RGB，按 NCHW 排列并写入 OpenRT 提供的线性 BF16 或 FP32 缓冲区。

工作区由源帧形状和输入绑定大小决定。完整张量超过 SRAM 预算时，RGB 可按通道写回，I420 可按行带处理并按步长写入模型缓冲区。I420 行分块路径在恰好放大 2 倍时，对转换后的 RGB 像素使用双线性插值。只有实际 padding 区域需要清零。

See [`rpp_yolo_preprocessor.h`](rpp_yolo_preprocessor.h) for the frame and timing interfaces.
