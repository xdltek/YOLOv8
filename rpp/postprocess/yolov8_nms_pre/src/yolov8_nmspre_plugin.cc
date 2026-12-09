/**
 * @file yolov8_nmspre_plugin.cc
 * @brief OpenRT plugin implementation for YOLOv8 PreNMS tensor rearrangement.
 */
#include "yolov8_nmspre_plugin.h"
#include "yolov8_nmspre_kernel.cuh"

#include <cassert>

const char *YoloV8NMSPREPlugin::getPluginType() const {
    return "YoloV8NMSPREPlugin";
}

const char *YoloV8NMSPREPlugin::getPluginVersion() const {
    return "1";
}

int YoloV8NMSPREPlugin::getNbOutputs() const {
    return 2;
}

infer1::Dims YoloV8NMSPREPlugin::getOutputDimensions(int index, const infer1::Dims *inputs, int nbInputDims) {
    infer1::Dims dims{};
    if (nbInputDims != 1 || index < 0)
    {
        dims.nbDims = 0;
        dims.d[0] = 0;
    }
    else
    {
        int box_num = inputs[0].d[0];
        int class_num = inputs[0].d[1] - 4;
        if(is_tanspose_)
        {
            box_num = inputs[0].d[1];
            class_num = inputs[0].d[0] - 4;
        }
        switch (index)
        {
        case 0:
            dims.nbDims = 2;
            dims.d[0] = box_num;
            dims.d[1] = 4;
            break;
        case 1:
            dims.nbDims = 2;
            dims.d[0] = box_num;
            dims.d[1] = class_num;
            break;
        default:
            break;
        }
    }

    return dims;
}

bool YoloV8NMSPREPlugin::supportsFormat(infer1::DataType type, infer1::PluginFormat format) const {
    return ((type == infer1::DataType::kFLOAT || type == infer1::DataType::kINT8 || type == infer1::DataType::kBF) && format == infer1::PluginFormat::kLINEAR);
}

void YoloV8NMSPREPlugin::configureWithFormat(const infer1::Dims *inputDims, int nbInputs, const infer1::Dims *outputDims,
                                        int nbOutputs, infer1::DataType type, infer1::PluginFormat format, int maxBatchSize) {
    const infer1::Dims& input_dims = inputDims[0];
    height_ = input_dims.d[0];
    width_ = input_dims.d[1];
    if (input_dims.d[0] * input_dims.d[1] > kSramSize)
    {
        assert(false);
    }
}

int YoloV8NMSPREPlugin::initialize() {
    return 0;
}

void YoloV8NMSPREPlugin::terminate() {

}

size_t YoloV8NMSPREPlugin::getWorkspaceSize(int maxBatchSize) const {
    return 0;
}

int YoloV8NMSPREPlugin::enqueue(int32_t batchSize, const void *const *inputs, void *const *outputs, void *workspace,
                           rtStream_t stream) {
    RearrangeMatrix(stream, (const float*)inputs[0], width_, height_, is_tanspose_, type_size_, obj_threshold_, nms_threshold_, max_class_ = 200, outputs[0], outputs[1]);
    return 0;
}

void YoloV8NMSPREPlugin::setParams(float obj_threshold, float nms_threshold, int max_class, bool transpose, int type_size) {
    obj_threshold_ = obj_threshold;
    nms_threshold_ = nms_threshold;
    max_class_ = max_class;
    is_tanspose_ = transpose;
    type_size_ = type_size;
}

size_t YoloV8NMSPREPlugin::getSerializationSize() const {
    return 0;
}

void YoloV8NMSPREPlugin::serialize(void *buffer) const {

}

void YoloV8NMSPREPlugin::destroy() {
}

infer1::IPluginV2 *YoloV8NMSPREPlugin::clone() const {
    auto* plugin = new YoloV8NMSPREPlugin();
    plugin->setHeight(height_);
    plugin->setWidth(width_);
    plugin->setParams(obj_threshold_, nms_threshold_, max_class_, is_tanspose_, type_size_);
    plugin->setPluginNamespace(namespace_.c_str());
    return plugin;
}

void YoloV8NMSPREPlugin::setPluginNamespace(const char *pluginNamespace) {
    namespace_ = pluginNamespace;
}

const char *YoloV8NMSPREPlugin::getPluginNamespace() const {
    return namespace_.c_str();
}

const char *YoloV8NMSPREPluginCreator::getPluginName() const {
    return plugin_name_.c_str();
}

const char *YoloV8NMSPREPluginCreator::getPluginVersion() const {
    return "1";
}

const infer1::PluginFieldCollection *YoloV8NMSPREPluginCreator::getFieldNames() {
    return &field_collection_;
}

infer1::IPluginV2 *YoloV8NMSPREPluginCreator::createPlugin(const char *name, const infer1::PluginFieldCollection *fc) {
    auto* plugin = new YoloV8NMSPREPlugin();
    field_collection_ = *fc;
    plugin_name_ = name;
    return plugin;
}

infer1::IPluginV2 *
YoloV8NMSPREPluginCreator::deserializePlugin(const char *name, const void *serialData, size_t serialLength) {
    auto plugin = new YoloV8NMSPREPlugin();
    plugin_name_ = name;
    return plugin;
}

void YoloV8NMSPREPluginCreator::setPluginNamespace(const char *pluginNamespace) {
    namespace_ = pluginNamespace;
}

const char *YoloV8NMSPREPluginCreator::getPluginNamespace() const {
    return namespace_.c_str();
}
