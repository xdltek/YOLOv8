#pragma once
#include <InferRuntimeCommon.h>
#include "rpp_selected_detections.cuh"
#include "detection_types.h"
#include <string>
#include <algorithm>
// Fixed-capacity records; count is consumed on device. Padding has class_id=-1.
class YoloSelectedCollectPlugin : public infer1::IPluginV2IOExt, public infer1::IPluginV2IODomain {
public:
 /// Retain plugin parameters and initialize its shape/layout state.
 YoloSelectedCollectPlugin(bool agnostic,const infer1::Dims* in):agnostic_(agnostic){getOutputDimensions(0,in,4);}
 /// Return the plugin identifier used by the SDK registry.
 const char* getPluginType()const noexcept override{return "YoloSelectedCollectPlugin";}
 /// Return the plugin ABI version string.
 const char* getPluginVersion()const noexcept override{return "1";}
 /// Describe whether plugin pointers refer to absolute SRAM addresses.
 infer1::PluginIODomain getPluginIODomain()const noexcept override{return infer1::PluginIODomain::kSRAM_ABSOLUTE;}
 /// Report the number of output tensors produced by this plugin.
 int getNbOutputs()const noexcept override{return 1;}
 /// Validate input ranks and derive the output tensor dimensions.
 infer1::Dims getOutputDimensions(int,const infer1::Dims* in,int)noexcept override{
  int n=1;for(int i=0;i<in[2].nbDims-1;++i)n*=in[2].d[i];
  n=std::min(n,kYoloMaxDetections);
  anchors_=in[0].d[0];classes_=in[1].d[1];tuple_=in[2].d[in[2].nbDims-1];capacity_=n;
  valid_=anchors_>0&&classes_>0&&(tuple_==2||tuple_==3)&&capacity_>0;
  return infer1::Dims{2,{n,4}};
 }
 /// Report the output storage type required by this plugin.
 infer1::DataType getOutputDataType(int,const infer1::DataType*,int)const noexcept override{return infer1::DataType::kINT32;}
 /// Validate every input/output type and format combination for this plugin.
 bool supportsFormatCombination(int p,const infer1::PluginTensorDesc* d,int ni,int no)const noexcept override{return ni==4&&no==1&&d[p].format==infer1::TensorFormat::kLINEAR&&d[p].type==(p<2?infer1::DataType::kBF:infer1::DataType::kINT32);}
 /// Report whether one output is shared across batch entries.
 bool isOutputBroadcastAcrossBatch(int,const bool*,int)const noexcept override{return false;}
 /// Report whether this plugin accepts a broadcast input tensor.
 bool canBroadcastInputAcrossBatch(int)const noexcept override{return false;}
 /// Accept SDK tensor descriptors and configure the plugin execution contract.
 void configurePlugin(const infer1::PluginTensorDesc* in,int,const infer1::PluginTensorDesc* out,int)noexcept override{
  anchors_=in[0].dims.d[0];classes_=in[1].dims.d[1];tuple_=in[2].dims.d[in[2].dims.nbDims-1];capacity_=out[0].dims.d[0];
  valid_=anchors_>0&&classes_>0&&(tuple_==2||tuple_==3)&&capacity_>0;
 }
 /// Initialize the plugin lifecycle and return zero on success. Finish the plugin lifecycle before object destruction.
 int initialize()noexcept override{return 0;}void terminate()noexcept override{}
 /// Report the temporary workspace bytes required by the SDK callback.
 size_t getWorkspaceSize(int)const noexcept override{return 0;}
 /// Submit this plugin kernel on the caller-provided stream.
 int enqueue(int,const void*const* in,void*const* out,void*,rtStream_t s)noexcept override{
  if(!valid_)return 1;
  return int(launch_yolov8_collect_graph(s,in[0],in[1],in[2],in[3],out[0],capacity_,anchors_,classes_,tuple_,agnostic_));
 }
 /// Report the number of bytes in the plugin serialization payload. Write the plugin configuration to the SDK-provided serialization buffer.
 size_t getSerializationSize()const noexcept override{return 0;}void serialize(void*)const noexcept override{}
 /// Delete this plugin object through the SDK lifecycle interface. Create an independent plugin instance with the same configuration.
 void destroy()noexcept override{delete this;}infer1::IPluginV2Ext* clone()const noexcept override{return new YoloSelectedCollectPlugin(*this);}
 /// Copy the SDK namespace string into storage owned by this plugin. Return the namespace string owned by this plugin.
 void setPluginNamespace(const char* n)noexcept override{ns_=n?n:"";}const char* getPluginNamespace()const noexcept override{return ns_.c_str();}
private:bool agnostic_,valid_=false;int anchors_=0,classes_=0,tuple_=0,capacity_=0;std::string ns_;
};
