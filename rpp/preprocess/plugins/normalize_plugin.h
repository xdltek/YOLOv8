#pragma once
#include <InferRuntimeCommon.h>
#include "../rpp_network_layout.cuh"
#include <string>

// Keep normalization in the network, using a CUDA kernel to avoid the SDK
// FP32 Scale kernel's BF16 rounding bias (255/255 was observed as 1.00390625).
class YoloNormalizePlugin : public infer1::IPluginV2, public infer1::IPluginV2IODomain
{
public:
    /// Return the plugin identifier used by the SDK registry.
    const char* getPluginType() const ORTNOEXCEPT override { return "YoloNormalizePlugin"; }
    /// Return the plugin ABI version string.
    const char* getPluginVersion() const ORTNOEXCEPT override { return "1"; }
    /// Describe whether plugin pointers refer to absolute SRAM addresses.
    infer1::PluginIODomain getPluginIODomain() const ORTNOEXCEPT override { return infer1::PluginIODomain::kSRAM_ABSOLUTE; }
    /// Report the number of output tensors produced by this plugin.
    int getNbOutputs() const ORTNOEXCEPT override { return 1; }
    /// Validate input ranks and derive the output tensor dimensions.
    infer1::Dims getOutputDimensions(int, const infer1::Dims* inputs, int) ORTNOEXCEPT override { return inputs[0]; }
    /// Accept only the element types and tensor layout implemented by the kernel.
    bool supportsFormat(infer1::DataType type, infer1::PluginFormat format) const ORTNOEXCEPT override {
        return type == infer1::DataType::kFLOAT && format == infer1::PluginFormat::kLINEAR;
    }
    /// Validate and cache the tensor geometry used by subsequent enqueue calls.
    void configureWithFormat(const infer1::Dims* inputs, int, const infer1::Dims*, int,
                             infer1::DataType, infer1::PluginFormat, int) ORTNOEXCEPT override {
        width_ = inputs[0].d[2]; height_ = inputs[0].d[1];
    }
    /// Initialize the plugin lifecycle and return zero on success.
    int initialize() ORTNOEXCEPT override { return 0; }
    /// Finish the plugin lifecycle before object destruction.
    void terminate() ORTNOEXCEPT override {}
    /// Report the temporary workspace bytes required by the SDK callback.
    size_t getWorkspaceSize(int) const ORTNOEXCEPT override { return 0; }
    /// Submit this plugin kernel on the caller-provided stream.
    int enqueue(int32_t, const void* const* inputs, void* const* outputs, void*, rtStream_t stream) ORTNOEXCEPT override {
        launch_network_normalize(stream, inputs[0], outputs[0], width_, height_); return 0;
    }
    // This backend builds in memory only; no serialized engine format is exposed.
    size_t getSerializationSize() const ORTNOEXCEPT override { return 0; }
    /// Write the plugin configuration to the SDK-provided serialization buffer.
    void serialize(void*) const ORTNOEXCEPT override {}
    /// Delete this plugin object through the SDK lifecycle interface.
    void destroy() ORTNOEXCEPT override { delete this; }
    /// Create an independent plugin instance with the same configuration.
    infer1::IPluginV2* clone() const ORTNOEXCEPT override { return new YoloNormalizePlugin(*this); }
    /// Copy the SDK namespace string into storage owned by this plugin.
    void setPluginNamespace(const char* ns) ORTNOEXCEPT override { namespace_ = ns; }
    /// Return the namespace string owned by this plugin.
    const char* getPluginNamespace() const ORTNOEXCEPT override { return namespace_.c_str(); }
private:
    int width_ = 0, height_ = 0;
    std::string namespace_;
};
