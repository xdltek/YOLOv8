# RPP Postprocess / RPP 后处理

`YoloV8Postprocessor` consumes FP32 detection rows from integrated heads or six BF16 regression and class planes from split heads. In the split path, it filters class scores before DFL and decodes only the selected rows. Both paths compact candidates, run the bundled `opt_nms`, restore source-image coordinates, and transfer one compact packet to the host.

`YoloV8Postprocessor` 接收集成头的 FP32 检测行，或拆分头的六路 BF16 回归和分类平面。拆分路径先按类别置信度过滤，再对命中行执行 DFL。两条路径均在 RPP 上压缩候选、执行随附的 `opt_nms`、恢复源图坐标，并向 Host 回传一份紧凑结果。

The demo uses a 0.25 confidence threshold, a 0.45 IoU threshold, and class-agnostic NMS. It returns up to 300 detections. The optimized NMS path reports an error if the 2,816-candidate workspace capacity is exceeded.

Demo 的置信度阈值为 0.25，IoU 阈值为 0.45，采用类别无关 NMS，最多返回 300 条检测。候选数超过 2,816 条工作区容量时，应用报告错误。

The postprocess span includes candidate preparation, `opt_nms`, fused result assembly, and the intervals between them. `opt_nms core` starts after the NMS workspace is ready. The result assembly span includes the internal SRAM-to-DDR writeback. The packet download is timed separately.

后处理时间窗涵盖候选准备、`opt_nms`、融合结果整理及它们之间的间隔。`opt_nms core` 从 NMS 工作区就绪后开始计时。结果整理时间包含 SRAM 到 DDR 的内部写回，结果包回传单独计时。

See [`rpp_yolov8_postprocessor.h`](rpp_yolov8_postprocessor.h) for the configuration, output, and timing interfaces.
