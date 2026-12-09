#pragma once
#include <InferRuntimeCommon.h>
#include "../rpp_network_layout.cuh"
#include <string>
#include <numeric>


// The SDK UINT8 linear resize misreads negative half-pixel border coordinates
// on this baseline. Use explicit clamped bilinear sampling for linear mode.
class YoloLinearResizePlugin : public infer1::IPluginV2, public infer1::IPluginV2IODomain, public infer1::IPluginV2SplitExt
{
public:
    /// Retain plugin parameters and initialize its shape/layout state.
    YoloLinearResizePlugin(int width, int height,int iw,int ih,bool nearest=false) : width_(width), height_(height), input_width_(iw), input_height_(ih), full_width_(width), full_height_(height), full_iw_(iw), full_ih_(ih),nearest_(nearest) {}
    /// Return the plugin identifier used by the SDK registry.
    const char* getPluginType() const ORTNOEXCEPT override { return nearest_?"YoloNearestResizePlugin":"YoloLinearResizePlugin"; }
    /// Return the plugin ABI version string.
    const char* getPluginVersion() const ORTNOEXCEPT override { return "1"; }
    /// Describe whether plugin pointers refer to absolute SRAM addresses.
    infer1::PluginIODomain getPluginIODomain() const ORTNOEXCEPT override { return infer1::PluginIODomain::kSRAM_ABSOLUTE; }
    /// Report the number of output tensors produced by this plugin.
    int getNbOutputs() const ORTNOEXCEPT override { return 1; }
    /// Validate input ranks and derive the output tensor dimensions.
    infer1::Dims getOutputDimensions(int, const infer1::Dims*, int) ORTNOEXCEPT override {
        return infer1::Dims{3,{3,height_,width_}};
    }
    /// Accept only the element types and tensor layout implemented by the kernel.
    bool supportsFormat(infer1::DataType type, infer1::PluginFormat format) const ORTNOEXCEPT override {
        return type == infer1::DataType::kUINT8 && format == infer1::PluginFormat::kLINEAR;
    }
    /// Validate and cache the tensor geometry used by subsequent enqueue calls.
    void configureWithFormat(const infer1::Dims* inputs, int, const infer1::Dims* outputs, int,
                             infer1::DataType, infer1::PluginFormat, int) ORTNOEXCEPT override {
        input_width_ = inputs[0].d[2]; input_height_ = inputs[0].d[1];
        width_=outputs[0].d[2];height_=outputs[0].d[1];
    }
    /// Initialize the plugin lifecycle and return zero on success.
    int initialize() ORTNOEXCEPT override { return 0; }
    /// Finish the plugin lifecycle before object destruction.
    void terminate() ORTNOEXCEPT override {}
    /// Report the temporary workspace bytes required by the SDK callback.
    size_t getWorkspaceSize(int) const ORTNOEXCEPT override { return 0; }
    /// Submit this plugin kernel on the caller-provided stream.
    int enqueue(int32_t, const void* const* inputs, void* const* outputs, void*, rtStream_t stream) ORTNOEXCEPT override {
        if(nearest_)launch_network_nearest_resize(stream,inputs[0],outputs[0],input_width_,input_height_,width_,height_);
        else launch_network_linear_resize(stream,inputs[0],outputs[0],input_width_,input_height_,width_,height_,full_iw_>3000 || full_ih_>1500);
        return 0;
    }
    /// Report the number of bytes in the plugin serialization payload.
    size_t getSerializationSize() const ORTNOEXCEPT override { return 0; }
    /// Write the plugin configuration to the SDK-provided serialization buffer.
    void serialize(void*) const ORTNOEXCEPT override {}
    /// Delete this plugin object through the SDK lifecycle interface.
    void destroy() ORTNOEXCEPT override { delete this; }
    /// Create an independent plugin instance with the same configuration.
    infer1::IPluginV2* clone() const ORTNOEXCEPT override { return new YoloLinearResizePlugin(*this); }
    /// Copy the SDK namespace string into storage owned by this plugin.
    void setPluginNamespace(const char* ns) ORTNOEXCEPT override { namespace_ = ns; }
    /// Return the namespace string owned by this plugin.
    const char* getPluginNamespace() const ORTNOEXCEPT override { return namespace_.c_str(); }
    /// Report the tensor axes that can be partitioned safely.
    bool supportsSplitAxis(infer1::PluginSplitAxis axis) const ORTNOEXCEPT override {
        if(full_iw_<full_width_ || full_ih_<full_height_)return false;
        const bool height_axis=std::gcd(full_iw_,full_width_)<8 && std::gcd(full_ih_,full_height_)>=8;
        return axis==(height_axis?infer1::PluginSplitAxis::kHEIGHT:infer1::PluginSplitAxis::kWIDTH);
    }
    /// Map an output tile to the input rows required by the kernel.
    infer1::PluginInputSplitRule getInputSplitRule(int) const ORTNOEXCEPT override {
        return infer1::PluginInputSplitRule{full_iw_,full_width_,full_ih_,full_height_};
    }
    /// Return the tile boundary alignment required by the input layout.
    int getSplitAlignment(infer1::PluginSplitAxis) const ORTNOEXCEPT override { return 1; }
    /// Reject tile partitions that violate chroma alignment or SRAM capacity.
    bool validateSplitFactor(infer1::PluginSplitAxis axis,int factor,const infer1::Dims* in,int ni,
                             const infer1::Dims* out,int no) const ORTNOEXCEPT override {
        if(!supportsSplitAxis(axis) || factor<1 || !in || !out || ni!=1 || no!=1)return false;
        const int d=axis==infer1::PluginSplitAxis::kWIDTH?2:1;
        for(int i=0;i<factor;++i) {
            int first=out[0].d[d]*i/factor,end=out[0].d[d]*(i+1)/factor;
            if(end<=first || (int64_t(first)*in[0].d[d])%out[0].d[d] ||
               (int64_t(end)*in[0].d[d])%out[0].d[d])return false;
            int left=int64_t(first)*in[0].d[d]/out[0].d[d];
            int right=int64_t(end)*in[0].d[d]/out[0].d[d];
            const int other=d==2?1:2;
            if(int64_t(right-left)*in[0].d[other]*3+int64_t(end-first)*out[0].d[other]*3>(int64_t(20)<<20))return false;
        }
        return true;
    }
private:
    int width_, height_, input_width_ = 0, input_height_ = 0;
    int full_width_,full_height_,full_iw_,full_ih_;
    bool nearest_=false;
    std::string namespace_;
};
