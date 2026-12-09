#pragma once
#include <InferRuntimeCommon.h>
#include <cstring>
#include <string>
#include "nv12_rgb_kernel.cuh"

class YoloV8Nv12LetterboxPlugin : public infer1::IPluginV2,
                                 public infer1::IPluginV2IODomain {
public:
    /// Retain plugin parameters and initialize its shape/layout state.
    YoloV8Nv12LetterboxPlugin(int ow,int oh,int rw,int rh,int left,int top)
        : ow_(ow),oh_(oh),rw_(rw),rh_(rh),left_(left),top_(top) {}
    /// Return the plugin identifier used by the SDK registry.
    const char* getPluginType() const noexcept override { return "YoloV8Nv12LetterboxPlugin"; }
    /// Return the plugin ABI version string.
    const char* getPluginVersion() const noexcept override { return "1"; }
    /// Report the number of output tensors produced by this plugin.
    int getNbOutputs() const noexcept override { return 1; }
    /// Validate input ranks and derive the output tensor dimensions.
    infer1::Dims getOutputDimensions(int,const infer1::Dims*,int) noexcept override {
        return infer1::Dims{3,{3,oh_,ow_}};
    }
    /// Accept only the element types and tensor layout implemented by the kernel.
    bool supportsFormat(infer1::DataType t,infer1::PluginFormat f) const noexcept override {
        return t==infer1::DataType::kUINT8 && f==infer1::PluginFormat::kLINEAR;
    }
    /// Validate and cache the tensor geometry used by subsequent enqueue calls.
    void configureWithFormat(const infer1::Dims* in,int ni,const infer1::Dims* out,int no,
        infer1::DataType,infer1::PluginFormat,int) noexcept override {
        valid_=in&&out&&ni==1&&no==1&&in[0].nbDims==3&&in[0].d[0]==3&&
            out[0].d[1]==oh_&&out[0].d[2]==ow_;
        if(valid_){iw_=in[0].d[2];ih_=in[0].d[1];}
    }
    /// Initialize the plugin lifecycle and return zero on success.
    int initialize() noexcept override { return 0; }
    /// Finish the plugin lifecycle before object destruction.
    void terminate() noexcept override {}
    /// Report the temporary workspace bytes required by the SDK callback.
    size_t getWorkspaceSize(int) const noexcept override { return 0; }
    /// Submit this plugin kernel on the caller-provided stream.
    int enqueue(int32_t,const void* const* in,void* const* out,void*,rtStream_t s) noexcept override {
        if(!valid_||iw_<=0||ih_<=0||ow_<64||ow_>8191||rw_<=0||rh_<=0||
           left_<0||top_<0||left_+rw_>ow_||top_+rh_>oh_||
           (size_t(iw_)*ih_+size_t(ow_)*oh_)*3>(size_t(20)<<20))return 1;
        // Read/write the complete CHW tensors in SRAM; resize and padding share one launch.
        launch_yolov8_nv12_letterbox(s,in[0],out[0],iw_,ih_,ow_,oh_,rw_,rh_,left_,top_);
        return 0;
    }
    /// Report the number of bytes in the plugin serialization payload.
    size_t getSerializationSize() const noexcept override { return 6*sizeof(int); }
    /// Write the plugin configuration to the SDK-provided serialization buffer.
    void serialize(void* p) const noexcept override {
        const int fields[]={ow_,oh_,rw_,rh_,left_,top_};std::memcpy(p,fields,sizeof(fields));
    }
    /// Delete this plugin object through the SDK lifecycle interface.
    void destroy() noexcept override { delete this; }
    /// Create an independent plugin instance with the same configuration.
    infer1::IPluginV2* clone() const noexcept override { return new YoloV8Nv12LetterboxPlugin(*this); }
    /// Copy the SDK namespace string into storage owned by this plugin.
    void setPluginNamespace(const char* s) noexcept override { ns_=s?s:""; }
    /// Return the namespace string owned by this plugin.
    const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }
    /// Describe whether plugin pointers refer to absolute SRAM addresses.
    infer1::PluginIODomain getPluginIODomain() const noexcept override {
        return infer1::PluginIODomain::kSRAM_ABSOLUTE;
    }
private:
    int ow_,oh_,rw_,rh_,left_,top_,iw_=0,ih_=0;
    bool valid_=false;
    std::string ns_;
};
