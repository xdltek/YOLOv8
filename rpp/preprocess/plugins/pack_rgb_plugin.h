#pragma once
#include <InferRuntimeCommon.h>
#include "../rpp_network_layout.cuh"
#include <string>
class YoloPackRGBPlugin : public infer1::IPluginV2, public infer1::IPluginV2IODomain, public infer1::IPluginV2SplitExt {
public:
 /// Retain plugin parameters and initialize its shape/layout state.
 YoloPackRGBPlugin(int w,int h,bool bgr):w_(w),h_(h),bgr_(bgr){}
 /// Return the plugin identifier used by the SDK registry.
 const char* getPluginType()const noexcept override{return "YoloPackRGBPlugin";}
 /// Return the plugin ABI version string.
 const char* getPluginVersion()const noexcept override{return "1";}
 /// Describe whether plugin pointers refer to absolute SRAM addresses.
 infer1::PluginIODomain getPluginIODomain()const noexcept override{return infer1::PluginIODomain::kSRAM_ABSOLUTE;}
 /// Report the number of output tensors produced by this plugin.
 int getNbOutputs()const noexcept override{return 1;}
 /// Validate input ranks and derive the output tensor dimensions.
 infer1::Dims getOutputDimensions(int,const infer1::Dims* d,int)noexcept override{return infer1::Dims{3,{3,d[0].d[1],d[0].d[2]/3}};}
 /// Accept only the element types and tensor layout implemented by the kernel.
 bool supportsFormat(infer1::DataType t,infer1::PluginFormat f)const noexcept override{return t==infer1::DataType::kUINT8 && f==infer1::PluginFormat::kLINEAR;}
 /// Validate and cache the tensor geometry used by subsequent enqueue calls.
 void configureWithFormat(const infer1::Dims*,int,const infer1::Dims* o,int,infer1::DataType,infer1::PluginFormat,int)noexcept override{h_=o[0].d[1];w_=o[0].d[2];}
 /// Initialize the plugin lifecycle and return zero on success. Finish the plugin lifecycle before object destruction.
 int initialize()noexcept override{return 0;}void terminate()noexcept override{}
 /// Report the temporary workspace bytes required by the SDK callback.
 size_t getWorkspaceSize(int)const noexcept override{return 0;}
 /// Submit this plugin kernel on the caller-provided stream.
 int enqueue(int,const void*const* in,void*const* out,void*,rtStream_t s)noexcept override{launch_network_pack_rgb(s,in[0],out[0],w_,h_,bgr_);return int(rtGetLastError());}
 /// Report the number of bytes in the plugin serialization payload. Write the plugin configuration to the SDK-provided serialization buffer.
 size_t getSerializationSize()const noexcept override{return 0;}void serialize(void*)const noexcept override{}
 /// Delete this plugin object through the SDK lifecycle interface. Create an independent plugin instance with the same configuration.
 void destroy()noexcept override{delete this;}infer1::IPluginV2* clone()const noexcept override{return new YoloPackRGBPlugin(*this);}
 /// Copy the SDK namespace string into storage owned by this plugin. Return the namespace string owned by this plugin.
 void setPluginNamespace(const char* n)noexcept override{ns_=n?n:"";}const char* getPluginNamespace()const noexcept override{return ns_.c_str();}
 /// Report the tensor axes that can be partitioned safely.
 bool supportsSplitAxis(infer1::PluginSplitAxis a)const noexcept override{return a==infer1::PluginSplitAxis::kWIDTH;}
 /// Map an output tile to the input rows required by the kernel.
 infer1::PluginInputSplitRule getInputSplitRule(int)const noexcept override{return {3,1,1,1};}
 /// Return the tile boundary alignment required by the input layout.
 int getSplitAlignment(infer1::PluginSplitAxis)const noexcept override{return 64;}
 /// Reject tile partitions that violate chroma alignment or SRAM capacity.
 bool validateSplitFactor(infer1::PluginSplitAxis a,int f,const infer1::Dims* in,int ni,const infer1::Dims* out,int no)const noexcept override{
  if(!supportsSplitAxis(a)||f<1||ni!=1||no!=1)return false;
  for(int i=0;i<f;++i){int lo=out[0].d[2]*i/f,hi=out[0].d[2]*(i+1)/f;
   if(hi<=lo || (f>1 && (lo%64 || hi%64)) || int64_t(hi-lo)*out[0].d[1]*6>(int64_t(20)<<20))return false;}
  return in[0].d[2]==out[0].d[2]*3;
 }
private:int w_,h_;bool bgr_;std::string ns_;
};
