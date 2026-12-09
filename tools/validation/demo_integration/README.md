# 统一 Demo 集成验证

验证图片/I420、四路trace、双路early/after RGB及检测一致性、补齐/full-range、独立与融合模式、linear/opt、结果文件、失败清理和原始Graph IR导出回放、提前RGB Host重绑定及替换输入后的回传刷新。所有设备测试串行；普通子进程校验失败记录后继续，最终退出1；超时/设备故障或依赖工件断言失败停止。不操作服务或设备复位。输出目录必须不存在。

```bash
python3 tools/validation/demo_integration/verify.py --build build --model /path/to/yolov8s.onnx --output /tmp/yolo-demo-check-new
```

增加`--nms-build build-yolo-nms`验证四种NMS策略及新NMS执行图回放；脚本从该构建的`CMakeCache.txt`读取`RppRT_DIR`，在子进程中设置匹配的assembler及库路径；对应目录须保留。当前SDK不提供新NMS时省略该参数。测试只检查结果一致性与协议，不计算mAP。

历史目录中引用旧Demo名称、旧归一化切换参数或固定历史检测数量的脚本，依赖对应历史版本；当前入口验收使用本目录脚本。原始历史报告、命令和测量数据保留。
