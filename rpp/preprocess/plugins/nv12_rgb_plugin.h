#pragma once
#include <InferRuntimeCommon.h>
#include <cstring>
#include <string>
#include "nv12_rgb_kernel.cuh"

// Two independently scheduled planes. Host padding is removed before H2D.
class YoloV8Nv12RgbPlugin : public infer1::IPluginV2,
                          public infer1::IPluginV2IODomain,
                          public infer1::IPluginV2SplitExt {
public:
    /// Retain plugin parameters and initialize its shape/layout state.
    explicit YoloV8Nv12RgbPlugin(bool full = false) : full_(full) {}
    /// Return the plugin identifier used by the SDK registry.
    const char* getPluginType() const noexcept override { return "YoloV8Nv12RgbPlugin"; }
    /// Return the plugin ABI version string.
    const char* getPluginVersion() const noexcept override { return "1"; }
    /// Report the number of output tensors produced by this plugin.
    int getNbOutputs() const noexcept override { return 1; }
    /// Validate input ranks and derive the output tensor dimensions.
    infer1::Dims getOutputDimensions(int, const infer1::Dims* in, int n) noexcept override {
        if (n != 2 || !in || in[0].nbDims != 3 || in[1].nbDims != 3 ||
            in[0].d[0] != 1 || in[1].d[0] != 1 ||
            in[0].d[1] != in[1].d[1]*2 || in[0].d[2] != in[1].d[2]) return {};
        return infer1::Dims{3,{3,in[0].d[1],in[0].d[2]}};
    }
    /// Accept only the element types and tensor layout implemented by the kernel.
    bool supportsFormat(infer1::DataType t, infer1::PluginFormat f) const noexcept override {
        return t == infer1::DataType::kUINT8 && f == infer1::PluginFormat::kLINEAR;
    }
    /// Validate and cache the tensor geometry used by subsequent enqueue calls.
    void configureWithFormat(const infer1::Dims* in, int ni, const infer1::Dims* out, int no,
                             infer1::DataType, infer1::PluginFormat, int) noexcept override {
        valid_ = ni==2 && no==1 && in && out && in[0].d[1]==2*in[1].d[1] &&
            in[0].d[2]==in[1].d[2] && out[0].d[1]==in[0].d[1] &&
            out[0].d[2]==in[0].d[2];
        if (valid_) { w_=in[0].d[2]; h_=in[0].d[1]; }
    }
    /// Initialize the plugin lifecycle and return zero on success.
    int initialize() noexcept override { return 0; }
    /// Finish the plugin lifecycle before object destruction.
    void terminate() noexcept override {}
    /// Report the temporary workspace bytes required by the SDK callback.
    size_t getWorkspaceSize(int) const noexcept override { return 0; }
    /// Submit this plugin kernel on the caller-provided stream.
    int enqueue(int32_t, const void* const* in, void* const* out, void*, rtStream_t s) noexcept override {
        if (!valid_ || w_<64 || w_>8191 || (w_&1) || (h_&1) ||
            size_t(w_)*h_*9/2 > (size_t(20)<<20)) return 1;
        // OpenRT supplies absolute SRAM pointers and height tiles aligned to NV12 chroma rows.
        launch_yolov8_nv12_rgb(s,in[0],in[1],out[0],w_,h_,full_);
        return 0;
    }
    // Raw Graph IR exports capture the kernel; engine serialization is unsupported.
    size_t getSerializationSize() const noexcept override { return sizeof(int); }
    /// Write the plugin configuration to the SDK-provided serialization buffer.
    void serialize(void* p) const noexcept override { int f=full_;std::memcpy(p,&f,sizeof(f)); }
    /// Delete this plugin object through the SDK lifecycle interface.
    void destroy() noexcept override { delete this; }
    /// Create an independent plugin instance with the same configuration.
    infer1::IPluginV2* clone() const noexcept override { return new YoloV8Nv12RgbPlugin(*this); }
    /// Copy the SDK namespace string into storage owned by this plugin.
    void setPluginNamespace(const char* s) noexcept override { ns_=s?s:""; }
    /// Return the namespace string owned by this plugin.
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
    /// Describe whether plugin pointers refer to absolute SRAM addresses.
    infer1::PluginIODomain getPluginIODomain() const noexcept override {
        return infer1::PluginIODomain::kSRAM_ABSOLUTE;
    }
    /// Report the tensor axes that can be partitioned safely.
    bool supportsSplitAxis(infer1::PluginSplitAxis a) const noexcept override {
        return a==infer1::PluginSplitAxis::kHEIGHT;
    }
    /// Map an output tile to the input rows required by the kernel.
    infer1::PluginInputSplitRule getInputSplitRule(int i) const noexcept override {
        return infer1::PluginInputSplitRule{1,1,1,i==1?2:1};
    }
    /// Return the tile boundary alignment required by the input layout.
    int getSplitAlignment(infer1::PluginSplitAxis) const noexcept override { return 2; }
    /// Reject tile partitions that violate chroma alignment or SRAM capacity.
    bool validateSplitFactor(infer1::PluginSplitAxis a,int f,const infer1::Dims* in,int ni,
                              const infer1::Dims* out,int no) const noexcept override {
        if (!supportsSplitAxis(a) || f<1 || ni!=2 || no!=1 || !in || !out) return false;
        for(int i=0;i<f;++i) {
            int first=in[0].d[1]*i/f,last=in[0].d[1]*(i+1)/f;
            if ((first&1) || (last&1) || last<=first ||
                size_t(last-first)*in[0].d[2]*9/2 > (size_t(20)<<20)) return false;
        }
        return true;
    }
private:
    int w_=0,h_=0;
    bool full_=false,valid_=false;
    std::string ns_;
};
