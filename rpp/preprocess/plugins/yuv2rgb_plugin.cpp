#include "yuv2rgb_plugin.h"
#include "yuv2rgb_kernel.cuh"
#include <cstdint>
#include <cstring>

namespace
{
/// Resolve the visible RGB height within the configured storage plane.
int activeRgbHeight(int codedHeight)
{
    if (codedHeight == 1088)
        return 1080;
    if (codedHeight == 2176)
        return 2160;
    return codedHeight;
}
}

/// Retain plugin parameters and initialize its shape/layout state.
YoloYUV2RGBPlugin::YoloYUV2RGBPlugin(const void *serialData, size_t serialLength)
{
    if (serialData == nullptr ||
        serialLength != kSerializationFieldCount * sizeof(int32_t))
    {
        return;
    }

    int32_t fields[kSerializationFieldCount]{};
    std::memcpy(fields, serialData, sizeof(fields));
    if (fields[0] != kSerializationVersion || fields[1]<=0 || fields[2]<=0 ||
        fields[3]<=0 || fields[4]<=0 || fields[3]>fields[1] || fields[4]!=fields[2] ||
        (fields[1]&1) || (fields[2]&1) || fields[5]<0 || fields[6]<0 ||
        ((fields[5]==0)!=(fields[6]==0)) || (fields[7]!=0 && fields[7]!=1))
    {
        return;
    }

    height_ = fields[1];
    width_ = fields[2];
    output_height_ = fields[5]; output_width_ = fields[6]; full_range_ = fields[7] != 0;
    rgb_height_ = fields[3];
    rgb_width_ = fields[4];
    configured_ = height_ > 0 && width_ > 0 &&
                  rgb_height_ > 0 && rgb_width_ > 0;
    const int64_t inputBytes =
        static_cast<int64_t>(height_) * width_ * 3 / 2;
    const int64_t outputBytes =
        static_cast<int64_t>(rgb_height_) * rgb_width_ * 3;
    tile_fits_sram_ = configured_ &&
                      inputBytes + outputBytes <= SRAM_SIZE;
}

/// Return the plugin identifier used by the SDK registry.
const char *YoloYUV2RGBPlugin::getPluginType() const {
    return "YoloYUV2RGBPlugin";
}

/// Return the plugin ABI version string.
const char *YoloYUV2RGBPlugin::getPluginVersion() const {
    return "2";
}

/// Report the number of output tensors produced by this plugin.
int YoloYUV2RGBPlugin::getNbOutputs() const {
    return 1;
}

/// Validate input ranks and derive the output tensor dimensions.
infer1::Dims YoloYUV2RGBPlugin::getOutputDimensions(int index, const infer1::Dims *inputs, int nbInputDims) {
    infer1::Dims dims{};

    if (inputs == nullptr || nbInputDims != 3 || index != 0 ||
        inputs[0].nbDims != 3 || inputs[1].nbDims != 3 || inputs[2].nbDims != 3 ||
        inputs[0].d[0] != 1 || inputs[1].d[0] != 1 || inputs[2].d[0] != 1 ||
        inputs[0].d[1] != inputs[1].d[1] * 2 ||
        inputs[0].d[1] != inputs[2].d[1] * 2 ||
        inputs[0].d[2] != inputs[1].d[2] * 2 ||
        inputs[0].d[2] != inputs[2].d[2] * 2)
    {
        dims.nbDims = 0;
        return dims;
    }

    dims.nbDims = 3;
    dims.d[0] = 3;
    dims.d[1] = output_height_ > 0 ? output_height_ : activeRgbHeight(inputs[0].d[1]);
    dims.d[2] = output_width_ > 0 ? output_width_ : inputs[0].d[2];

    rgb_height_ = dims.d[1];
    rgb_width_ = dims.d[2];

    return dims;
}

/// Accept only the element types and tensor layout implemented by the kernel.
bool YoloYUV2RGBPlugin::supportsFormat(infer1::DataType type, infer1::PluginFormat format) const {
    return (type == infer1::DataType::kUINT8 && format == infer1::PluginFormat::kLINEAR);
}

/// Validate and cache the tensor geometry used by subsequent enqueue calls.
void YoloYUV2RGBPlugin::configureWithFormat(const infer1::Dims *inputDims, int nbInputs, const infer1::Dims *outputDims,
                                        int nbOutputs, infer1::DataType type, infer1::PluginFormat format, int maxBatchSize) {
    configured_ = false;
    tile_fits_sram_ = false;

    if (inputDims == nullptr || outputDims == nullptr ||
        nbInputs != 3 || nbOutputs != 1 ||
        inputDims[0].nbDims != 3 || inputDims[1].nbDims != 3 || inputDims[2].nbDims != 3 ||
        inputDims[0].d[0] != 1 || inputDims[1].d[0] != 1 || inputDims[2].d[0] != 1 ||
        inputDims[0].d[1] != inputDims[1].d[1] * 2 ||
        inputDims[0].d[1] != inputDims[2].d[1] * 2 ||
        inputDims[0].d[2] != inputDims[1].d[2] * 2 ||
        inputDims[0].d[2] != inputDims[2].d[2] * 2)
    {
        return;
    }

    height_ = inputDims[0].d[1];
    width_ = inputDims[0].d[2];
    rgb_height_ = outputDims[0].d[1];
    rgb_width_ = outputDims[0].d[2];

    if (height_ <= 0 || width_ <= 0 ||
        rgb_height_ <= 0 || rgb_height_ > height_ ||
        rgb_width_ != width_ || (width_ & 1) != 0)
    {
        return;
    }

    const int64_t inputBytes =
        static_cast<int64_t>(inputDims[0].d[1]) * inputDims[0].d[2] +
        static_cast<int64_t>(inputDims[1].d[1]) * inputDims[1].d[2] +
        static_cast<int64_t>(inputDims[2].d[1]) * inputDims[2].d[2];
    const int64_t outputBytes =
        static_cast<int64_t>(rgb_height_) * rgb_width_ * 3;

    tile_fits_sram_ = inputBytes + outputBytes <= SRAM_SIZE;
    configured_ = true;
}

/// Initialize the plugin lifecycle and return zero on success.
int YoloYUV2RGBPlugin::initialize() {
    return 0;
}

/// Finish the plugin lifecycle before object destruction.
void YoloYUV2RGBPlugin::terminate() {

}

/// Report the temporary workspace bytes required by the SDK callback.
size_t YoloYUV2RGBPlugin::getWorkspaceSize(int maxBatchSize) const {
    return 0;
}

/// Submit this plugin kernel on the caller-provided stream.
int YoloYUV2RGBPlugin::enqueue(int32_t batchSize, const void *const *inputs, void *const *outputs, void *workspace,
                           rtStream_t stream) {
    if (!configured_ || !tile_fits_sram_ || inputs == nullptr || outputs == nullptr)
        return -1;

    YoloRPPYUVI420ToRGB(stream, inputs[0], inputs[1], inputs[2],
                   width_, height_, outputs[0], rgb_width_, rgb_height_, full_range_);
    return 0;
}

/// Report the number of bytes in the plugin serialization payload.
size_t YoloYUV2RGBPlugin::getSerializationSize() const {
    return kSerializationFieldCount * sizeof(int32_t);
}

/// Write the plugin configuration to the SDK-provided serialization buffer.
void YoloYUV2RGBPlugin::serialize(void *buffer) const {
    if (buffer == nullptr)
        return;

    const int32_t fields[kSerializationFieldCount] = {
        kSerializationVersion,
        height_,
        width_,
        rgb_height_,
        rgb_width_, output_height_, output_width_, full_range_ ? 1 : 0
    };
    std::memcpy(buffer, fields, sizeof(fields));
}

/// Delete this plugin object through the SDK lifecycle interface.
void YoloYUV2RGBPlugin::destroy() {
    delete this;
}

/// Create an independent plugin instance with the same configuration.
infer1::IPluginV2 *YoloYUV2RGBPlugin::clone() const {
    auto* plugin = new YoloYUV2RGBPlugin();
    plugin->height_ = height_;
    plugin->width_ = width_;
    plugin->rgb_height_ = rgb_height_;
    plugin->rgb_width_ = rgb_width_;
    plugin->output_width_ = output_width_; plugin->output_height_ = output_height_;
    plugin->full_range_ = full_range_;
    plugin->configured_ = configured_;
    plugin->tile_fits_sram_ = tile_fits_sram_;
    plugin->setPluginNamespace(namespace_.c_str());
    return plugin;
}

/// Copy the SDK namespace string into storage owned by this plugin.
void YoloYUV2RGBPlugin::setPluginNamespace(const char *pluginNamespace) {
    namespace_ = pluginNamespace;
}

/// Return the namespace string owned by this plugin.
const char *YoloYUV2RGBPlugin::getPluginNamespace() const {
    return namespace_.c_str();
}

/// Describe whether plugin pointers refer to absolute SRAM addresses.
infer1::PluginIODomain YoloYUV2RGBPlugin::getPluginIODomain() const {
    return infer1::PluginIODomain::kSRAM_ABSOLUTE;
}

/// Report the tensor axes that can be partitioned safely.
bool YoloYUV2RGBPlugin::supportsSplitAxis(infer1::PluginSplitAxis axis) const {
    return axis == infer1::PluginSplitAxis::kWIDTH;
}

/// Map an output tile to the input rows required by the kernel.
infer1::PluginInputSplitRule
YoloYUV2RGBPlugin::getInputSplitRule(int inputIndex) const {
    if (inputIndex == 1 || inputIndex == 2)
        return infer1::PluginInputSplitRule{1, 2, 1, 2};
    return infer1::PluginInputSplitRule{1, 1, 1, 1};
}

/// Return the tile boundary alignment required by the input layout.
int YoloYUV2RGBPlugin::getSplitAlignment(infer1::PluginSplitAxis axis) const {
    // A width split also halves the U/V tile width. CDMA requires every
    // uint8 row transfer to be 64-byte aligned, so the luma/output boundary
    // must be aligned to 2 * 64 pixels.
    return axis == infer1::PluginSplitAxis::kWIDTH ? 128 : 1;
}

/// Reject tile partitions that violate chroma alignment or SRAM capacity.
bool YoloYUV2RGBPlugin::validateSplitFactor(
    infer1::PluginSplitAxis axis,
    int splitFactor,
    const infer1::Dims *inputDims,
    int nbInputs,
    const infer1::Dims *outputDims,
    int nbOutputs) const {
    if (axis != infer1::PluginSplitAxis::kWIDTH ||
        splitFactor < 1 || inputDims == nullptr || outputDims == nullptr ||
        nbInputs != 3 || nbOutputs != 1 ||
        inputDims[0].nbDims != 3 ||
        inputDims[1].nbDims != 3 ||
        inputDims[2].nbDims != 3 ||
        outputDims[0].nbDims != 3 ||
        inputDims[0].d[0] != 1 ||
        inputDims[1].d[0] != 1 ||
        inputDims[2].d[0] != 1 ||
        outputDims[0].d[0] != 3 ||
        inputDims[0].d[1] != inputDims[1].d[1] * 2 ||
        inputDims[0].d[1] != inputDims[2].d[1] * 2 ||
        inputDims[0].d[2] != inputDims[1].d[2] * 2 ||
        inputDims[0].d[2] != inputDims[2].d[2] * 2 ||
        outputDims[0].d[2] != inputDims[0].d[2])
    {
        return false;
    }

    if (splitFactor == 1) {
        const int64_t bytes = int64_t(inputDims[0].d[1]) * inputDims[0].d[2] * 3 / 2 +
                              int64_t(outputDims[0].d[1]) * outputDims[0].d[2] * 3;
        return bytes <= SRAM_SIZE;
    }
    const int fullWidth = outputDims[0].d[2];
    const int alignment = getSplitAlignment(axis);
    for (int i = 0; i < splitFactor; ++i)
    {
        const int start = fullWidth * i / splitFactor;
        const int end = fullWidth * (i + 1) / splitFactor;
        const int tileWidth = end - start;
        if (tileWidth <= 0 || (start & 1) != 0 || (end & 1) != 0 ||
            start % alignment != 0 || end % alignment != 0)
        {
            return false;
        }

        const int64_t inputBytes =
            static_cast<int64_t>(inputDims[0].d[1]) * tileWidth +
            static_cast<int64_t>(inputDims[1].d[1]) * (tileWidth / 2) +
            static_cast<int64_t>(inputDims[2].d[1]) * (tileWidth / 2);
        const int64_t outputBytes =
            static_cast<int64_t>(outputDims[0].d[1]) * tileWidth * 3;
        if (inputBytes + outputBytes > SRAM_SIZE)
            return false;
    }
    return true;
}


/// Set the visible image height used by the color conversion plugin.
void YoloYUV2RGBPlugin::setHeight(int height)
{
    height_ = height;
    rgb_height_ = activeRgbHeight(height);
}

/// Set the visible image width used by the color conversion plugin.
void YoloYUV2RGBPlugin::setWidth(int width)
{
    width_ = width;
    rgb_width_ = width;
}

/// Return the configured visible image height.
int YoloYUV2RGBPlugin::getHeight()
{
   return height_;
}

/// Return the configured visible image width.
int YoloYUV2RGBPlugin::getWidth()
{
    return width_;
}




/// Return the registered plugin creator name.
const char *YoloYUV2RGBPluginCreator::getPluginName() const {
    return plugin_name_.c_str();
}

/// Return the plugin ABI version string.
const char *YoloYUV2RGBPluginCreator::getPluginVersion() const {
    return "2";
}

/// Expose the plugin creator configuration fields to the SDK.
const infer1::PluginFieldCollection *YoloYUV2RGBPluginCreator::getFieldNames() {
    return &field_collection_;
}

/// Construct a plugin instance from SDK-provided field values.
infer1::IPluginV2 *YoloYUV2RGBPluginCreator::createPlugin(const char *name, const infer1::PluginFieldCollection *fc) {
    auto* plugin = new YoloYUV2RGBPlugin();
    field_collection_ = *fc;
    plugin_name_ = name;
    return plugin;
}

/// Reconstruct supported plugin state from the serialized payload.
infer1::IPluginV2 *
YoloYUV2RGBPluginCreator::deserializePlugin(const char *name, const void *serialData, size_t serialLength) {
    auto plugin = new YoloYUV2RGBPlugin(serialData, serialLength);
    if(plugin->getHeight()<=0 || plugin->getWidth()<=0) { delete plugin; return nullptr; }
    plugin->setPluginNamespace(namespace_.c_str());
    (void)name;
    return plugin;
}

/// Copy the SDK namespace string into storage owned by this plugin.
void YoloYUV2RGBPluginCreator::setPluginNamespace(const char *pluginNamespace) {
    namespace_ = pluginNamespace;
}

/// Return the namespace string owned by this plugin.
const char *YoloYUV2RGBPluginCreator::getPluginNamespace() const {
    return namespace_.c_str();
}
