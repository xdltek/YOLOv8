#pragma once
#include <Infer.h>
#include "rpp_network_preprocessor.h"
#include "detection_types.h"
#include "../postprocess/rpp_selected_detections.cuh"
namespace yolograph {
struct PreprocessTensors { infer1::ITensor* feature=nullptr; infer1::ITensor* rgb=nullptr; };
struct PostprocessTensors { infer1::ITensor* boxes=nullptr; infer1::ITensor* scores=nullptr; infer1::ITensor* indices=nullptr; infer1::ITensor* count=nullptr; };
/// Append layout/color conversion, resize and BF16 normalization to the supplied network.
PreprocessTensors appendPreprocess(infer1::INetworkDefinition* network, int w,int h,int sw,int sh,bool is_yuv,int model_width,int model_height,const NetworkPreprocessOptions& options,bool hwc=false,bool bgr=false,bool fused_graph=false);
/// Append YOLO output conversion, candidate filtering and device NMS to the network.
PostprocessTensors appendPostprocess(infer1::INetworkDefinition* network,infer1::ITensor* raw,const YoloV8Config& config);
/// Validate compact selected records and restore source-image detection coordinates.
bool decodeSelected(const YoloV8SelectedDetection* records,int count,const YoloV8Config& config,const LetterboxInfo& geometry,std::vector<Detection>& detections);
}
