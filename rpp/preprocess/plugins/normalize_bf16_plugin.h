#pragma once
#include <InferRuntimeCommon.h>
#include "../rpp_network_layout.cuh"
#include <string>

// Mixed UINT8/BF16 I/O keeps both FP32 intermediates out of the fused graph.
class YoloNormalizeBF16Plugin : public infer1::IPluginV2IOExt, public infer1::IPluginV2IODomain {
public:
    /// Retain plugin parameters and initialize its shape/layout state.
    explicit YoloNormalizeBF16Plugin(int elements):elements_(elements){}
    /// Return the plugin identifier used by the SDK registry.
    const char* getPluginType()const noexcept override{return "YoloNormalizeBF16Plugin";}
    /// Return the plugin ABI version string.
    const char* getPluginVersion()const noexcept override{return "1";}
    /// Describe whether plugin pointers refer to absolute SRAM addresses.
    infer1::PluginIODomain getPluginIODomain()const noexcept override{return infer1::PluginIODomain::kSRAM_ABSOLUTE;}
    /// Report the number of output tensors produced by this plugin.
    int getNbOutputs()const noexcept override{return 1;}
    /// Validate input ranks and derive the output tensor dimensions.
    infer1::Dims getOutputDimensions(int,const infer1::Dims* in,int)noexcept override{return in[0];}
    /// Report the output storage type required by this plugin.
    infer1::DataType getOutputDataType(int,const infer1::DataType*,int)const noexcept override{return infer1::DataType::kBF;}
    /// Validate every input/output type and format combination for this plugin.
    bool supportsFormatCombination(int p,const infer1::PluginTensorDesc* d,int ni,int no)const noexcept override{
        return ni==1&&no==1&&p>=0&&p<2&&d[p].format==infer1::TensorFormat::kLINEAR&&
               d[p].type==(p==0?infer1::DataType::kUINT8:infer1::DataType::kBF);
    }
    /// Report whether one output is shared across batch entries.
    bool isOutputBroadcastAcrossBatch(int,const bool*,int)const noexcept override{return false;}
    /// Report whether this plugin accepts a broadcast input tensor.
    bool canBroadcastInputAcrossBatch(int)const noexcept override{return false;}
    /// Accept SDK tensor descriptors and configure the plugin execution contract.
    void configurePlugin(const infer1::PluginTensorDesc* in,int,const infer1::PluginTensorDesc*,int)noexcept override{
        elements_=1;for(int i=0;i<in[0].dims.nbDims;++i)elements_*=in[0].dims.d[i];
    }
    /// Initialize the plugin lifecycle and return zero on success.
    int initialize()noexcept override{return elements_>0&&elements_%2==0?0:1;}
    /// Finish the plugin lifecycle before object destruction.
    void terminate()noexcept override{}
    /// Report the temporary workspace bytes required by the SDK callback.
    size_t getWorkspaceSize(int)const noexcept override{return 0;}
    /// Submit this plugin kernel on the caller-provided stream.
    int enqueue(int,const void*const* in,void*const* out,void*,rtStream_t stream)noexcept override{
        return int(launch_network_normalize_bf16(stream,in[0],out[0],elements_));
    }
    /// Report the number of bytes in the plugin serialization payload.
    size_t getSerializationSize()const noexcept override{return 0;}
    /// Write the plugin configuration to the SDK-provided serialization buffer.
    void serialize(void*)const noexcept override{}
    /// Delete this plugin object through the SDK lifecycle interface.
    void destroy()noexcept override{delete this;}
    /// Create an independent plugin instance with the same configuration.
    infer1::IPluginV2Ext* clone()const noexcept override{return new YoloNormalizeBF16Plugin(*this);}
    /// Copy the SDK namespace string into storage owned by this plugin.
    void setPluginNamespace(const char* name)noexcept override{namespace_=name?name:"";}
    /// Return the namespace string owned by this plugin.
    const char* getPluginNamespace()const noexcept override{return namespace_.c_str();}
private:
    // Initialize from the known model shape: this SDK may omit configurePlugin.
    int elements_;
    std::string namespace_;
};
