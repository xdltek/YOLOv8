# YOLOv8 NMS Reference Design

## 1. 目的

说明classic和NV12本地设备NMS的数据流、输入输出及验证边界。

## 2. 范围

静态YOLOv8检测头，无objectness；通用classic与可选SDK接口、NV12本地NMS，原图坐标恢复和紧凑D2H。

## 3. 设计约束

NMS在设备执行；Host只解析紧凑记录并恢复、裁剪原图坐标。工程内算子使用独立符号和kernel模块命名。

## 4. 环境基线

安装库位于/usr/local/rpp。当前无addYoloNms；legacy classic topk固定512。环境必须记录SDK、驱动、模型和输入哈希。

## 5. 输入与输出

通用输入为模型FLOAT检测头，内部BF16；classic16字节选中记录、最多128框。NV12为BF16 row-major头、浮点原图xyxy结果，默认最大300。

## 6. 参考算法

已有合成后处理验证器提供独立参考；两路径严格检测比较仍为诊断，不代表已达成逐位等价。当前验证工具未包含FP32 ONNX Runtime及数据集mAP评估。

## 7. 数据流

通用融合前处理→YOLO→classic NMS/collect；NV12融合前处理/模型/布局转换→同stream外部本地NMS→紧凑结果/可选RGB回传。

## 8. 根因分类规则

分开检查原始模型重复性、前处理像素、候选/索引、NMS及坐标恢复。固定输入且输入未改写仍有原始输出变化时，不归因于Host结果排序。

## 9. 合成验证矩阵

26880 anchors，Host/graph收集×class-aware/agnostic，随机/边界/零候选及guard检查，见postprocess模块。

## 10. 使用方法

```bash
bash scripts/build.sh --tests
bash scripts/test.sh --module postprocess --output results/nms-check-new
```

## 11. 发布验证流程

先做Host/来源/ABI，后做像素、合成NMS、固定输入、跨路径、四模型布局及Graph IR；数值失败保留，最后进行独立精度验收。

## 12. 验证工具边界

当前工具包括合成后处理验证、固定输入原始输出重复性和融合/独立检测比较。阈值、候选预算、class-aware、IoU及坐标约定必须与被测路径一致。

## 13. 结果判定

按验证器的实际退出码和报告判定。固定输入重复性、跨路径一致性及精度评估分别记录；执行成功不能替代数值或精度验收。

## 14. Review Checklist

人工复核模型契约、阈值/候选策略、SDK接口与模块版本、数据布局/生命周期及实际日志。
