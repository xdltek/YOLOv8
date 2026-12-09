#include "rpp_fused_engine.h"
#include "rpp_onnx_build_config.h"
#include "yolo_pipeline.h"
#include "../graph/yolo_network_builder.h"
#include "../postprocess/selected_collect_plugin.h"
#include "logger.h"
#include <OnnxParser.h>
#include <InferRuntime.h>
#include <chrono>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <fstream>
#include <unistd.h>
#include <cmath>
#include <stdexcept>
namespace {
using Clock=std::chrono::steady_clock;
/// Measure elapsed host milliseconds from the supplied timestamp.
double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
/// Throw if an RPP runtime operation did not complete successfully.
void rt(rtError_t e){if(e!=rtSuccess)throw std::runtime_error("RPP runtime error "+std::to_string(int(e)));}
/// Compute the tensor element count from its stored dimensions.
size_t volume(infer1::Dims d){size_t n=1;for(int i=0;i<d.nbDims;++i){if(d.d[i]<=0 || n>std::numeric_limits<size_t>::max()/size_t(d.d[i]))throw std::runtime_error("non-static tensor");n*=d.d[i];}return n;}
/// Return the byte width or allocated byte count of the configured storage.
size_t bytes(infer1::DataType t){switch(t){case infer1::DataType::kFLOAT:case infer1::DataType::kINT32:return 4;case infer1::DataType::kBF:case infer1::DataType::kHALF:return 2;case infer1::DataType::kUINT8:case infer1::DataType::kINT8:return 1;default:throw std::runtime_error("unsupported binding type");}}
/// Encode a scalar FP32 value as truncated BF16 bits.
uint16_t bf(float f){uint32_t n;std::memcpy(&n,&f,4);return uint16_t(n>>16);}
/// Validate the static model contract and derive image size, anchors and classes.
void shape(infer1::INetworkDefinition& n,YoloV8Config& c){
 if(n.getNbInputs()!=1||n.getNbOutputs()!=1)throw std::runtime_error("fusion requires one static RGB ONNX input and one detection output");
 auto* in=n.getInput(0);auto d=in->getDimensions();
 if((d.nbDims!=3&&d.nbDims!=4)||(d.nbDims==4&&d.d[0]!=1)||d.d[d.nbDims-3]!=3||in->getType()!=infer1::DataType::kFLOAT)throw std::runtime_error("fusion requires static batch=1 FLOAT CHW/NCHW model");
 volume(d);c.input_width=d.d[d.nbDims-1];c.input_height=d.d[d.nbDims-2];c.output_dimensions=n.getOutput(0)->getDimensions();c.output_elements=volume(c.output_dimensions);
 std::vector<int> v;for(int i=0;i<c.output_dimensions.nbDims;++i)if(!(c.output_dimensions.d[i]==1&&v.empty()))v.push_back(c.output_dimensions.d[i]);
 if(v.size()!=2||std::min(v[0],v[1])<=4)throw std::runtime_error("unsupported detection output");c.class_count=std::min(v[0],v[1])-4;
}
}
struct RppFusedEngine::Impl {
 YoloV8PipelineOptions options;YoloV8Config cfg;
 std::unique_ptr<infer1::IEngine> engine;std::unique_ptr<infer1::IExecutionContext> context;
 rtStream_t stream=nullptr;void* input=nullptr;void* pinned_input=nullptr;
 std::vector<void*> bindings,allocations,host;
 void* pinned_rgb=nullptr;
 size_t rgb_bytes=0;
 int rgb_index=-1;
 bool rgb_valid=false;
 int w=0,h=0,sw=0,sh=0,fmt=-1,count_index=-1,records_index=-1,capacity=0;size_t input_bytes=0;unsigned generation=0;bool exported=false;std::filesystem::path export_root;
 /// Synchronize before destroying the context and all owned binding allocations.
 void reset(){
  // The captured host branch must finish before its graph, stream or buffers are released.
  if(stream)rtStreamSynchronize(stream);
  rgb_valid=false;pinned_rgb=nullptr;rgb_bytes=0;rgb_index=-1;
  context.reset();engine.reset();if(stream){rtStreamDestroy(stream);stream=nullptr;}for(void* p:allocations)rtFree(p);for(void* p:host)rtFreeHost(p);allocations.clear();host.clear();bindings.clear();input=pinned_input=nullptr;w=h=sw=sh=0;fmt=-1;exported=false;}
 /// Release the resources owned by this Impl object.
 ~Impl(){reset();}
 /// Allocate device memory and register it for engine-owned cleanup.
 void* device(size_t n){void* p=nullptr;rt(rtMalloc(&p,n));allocations.push_back(p);return p;}
 /// Allocate pinned Host memory and register it for engine-owned cleanup.
 void* pinned(size_t n){void* p=nullptr;rt(rtHostAlloc(&p,n,0));host.push_back(p);return p;}
 /// Parse static model metadata without constructing the fused execution engine.
 bool metadata(){
  std::unique_ptr<infer1::IBuilder> b{infer1::createInferBuilder(sample::gLogger.getLogger())};if(!b)return false;
  std::unique_ptr<infer1::INetworkDefinition> n{b->createNetwork()};if(!n)return false;
  std::unique_ptr<onnxparser::IParser> p{onnxparser::createParser(*n,sample::gLogger.getLogger())};
  if(!p||!p->parseFromFile(options.model_path.c_str(),int(infer1::ILogger::Severity::kERROR)))return false;
  shape(*n,cfg);
  if(!std::isfinite(cfg.score_threshold)||!std::isfinite(cfg.nms_threshold)||cfg.score_threshold<0||cfg.score_threshold>1||cfg.nms_threshold<0||cfg.nms_threshold>1)throw std::runtime_error("invalid NMS thresholds");
  if(size_t(cfg.input_width)*cfg.input_height*3>size_t(std::numeric_limits<int>::max()))throw std::runtime_error("model input element count exceeds INT_MAX");
  return true;
 }
 /// Connect preprocessing, the ONNX model and selected-record postprocessing in one engine.
 void build(const PreprocessInput& source){
  reset();const bool yuv=source.format==PreprocessInputFormat::YUV_I420;
  const bool hwc=source.format==PreprocessInputFormat::RGB_HWC||source.format==PreprocessInputFormat::BGR_HWC;
  int iw=source.width,ih=source.height,isw=source.storage_width?source.storage_width:iw,ish=source.storage_height?source.storage_height:ih;
  std::unique_ptr<infer1::IBuilder> b{infer1::createInferBuilder(sample::gLogger.getLogger())};if(!b)throw std::runtime_error("create builder");
  std::unique_ptr<infer1::INetworkDefinition> n{b->createNetwork()};std::unique_ptr<infer1::IBuilderConfig> c{b->createBuilderConfig()};if(!n||!c)throw std::runtime_error("create graph");
  // Parse first so model metadata comes from this same graph. Parser stays alive through build.
  std::unique_ptr<onnxparser::IParser> parser{onnxparser::createParser(*n,sample::gLogger.getLogger())};
  if(!parser||!parser->parseFromFile(options.model_path.c_str(),int(infer1::ILogger::Severity::kERROR)))throw std::runtime_error("parse ONNX");
  shape(*n,cfg);auto* model_input=n->getInput(0);auto* raw=n->getOutput(0);auto model_dims=model_input->getDimensions();
  auto pre_options=options.network_preprocess;
  pre_options.export_rgb=options.rgb_host_output!=RgbHostOutput::Disabled;
  // Attach source-layout conversion and normalization before reconnecting the ONNX input.
  auto pre=yolograph::appendPreprocess(n.get(),iw,ih,isw,ish,yuv,cfg.input_width,cfg.input_height,pre_options,hwc,source.format==PreprocessInputFormat::BGR_HWC,true);
  if(!pre.feature)throw std::runtime_error("append preprocess");
  if(pre_options.export_rgb) {
   if(!pre.rgb)throw std::runtime_error("missing I420 RGB tensor");
   pre.rgb->setAllowedFormats(1U<<int(infer1::TensorFormat::kLINEAR));
   n->markOutput(*pre.rgb);
   // Preserve the shared RGB SRAM allocation through preprocessing, while allowing
   // its complete DDR output and host copy to proceed independently of the model tail.
   if(!infer1::setOutputSramReleaseAfter(*pre.rgb,*pre.feature))
    throw std::runtime_error("cannot set RGB SRAM release boundary");
  }
  auto* feature=pre.feature;
  std::cout<<"[NORMALIZE] SDK Identity UINT8->BF16 + Scale(1/255)"<<std::endl;
  if(model_dims.nbDims==4){auto* r=n->addShuffle(*feature);if(!r)throw std::runtime_error("batch reshape");r->setReshapeDimensions(model_dims);feature=r->getOutput(0);}
  int rewired=0;
  for(int i=0;i<n->getNbLayers();++i){auto* l=n->getLayer(i);for(int j=0;j<l->getNbInputs();++j)if(l->getInput(j)==model_input){l->setInput(j,*feature);++rewired;}}
  if(!rewired)throw std::runtime_error("ONNX input had no consumers");
  n->removeTensor(*model_input);n->unmarkOutput(*raw);
  const bool new_nms=options.yolo_nms!=YoloNmsImplementation::Classic;
  if(new_nms) {
#ifdef YOLO_ENABLE_YOLO_NMS
   infer1::YoloNmsParams params;
   params.num_classes=cfg.class_count;params.has_box_confidence=0;
   const auto d=raw->getDimensions();
   params.input_layout=d.d[d.nbDims-2]==cfg.class_count+4 ? infer1::YoloNmsLayout::kCHANNEL_MAJOR : infer1::YoloNmsLayout::kROW_MAJOR;
   params.score_threshold=cfg.score_threshold;params.iou_threshold=cfg.nms_threshold;
   params.class_agnostic=cfg.agnostic;
   params.policy=options.yolo_nms==YoloNmsImplementation::Performance ? infer1::YoloNmsPolicy::kPERFORMANCE :
                 options.yolo_nms==YoloNmsImplementation::Accuracy ? infer1::YoloNmsPolicy::kACCURACY : infer1::YoloNmsPolicy::kBALANCED;
   auto* nms=n->addYoloNms(*raw,params);
   if(!nms)throw std::runtime_error("addYoloNms failed");
   nms->getOutput(0)->setName("selected_records");nms->getOutput(1)->setName("output_count");
   n->markOutput(*nms->getOutput(0));n->markOutput(*nms->getOutput(1));
#else
   throw std::runtime_error("addYoloNms is unavailable in this build");
#endif
  } else {
  // Append device suppression/collection so preprocessing, YOLO and postprocessing share one engine.
  auto post=yolograph::appendPostprocess(n.get(),raw,cfg);if(!post.count)throw std::runtime_error("append postprocess");
  auto sd=post.scores->getDimensions();
  if(volume(sd)*2>(size_t(20)<<20))throw std::runtime_error("graph collect score tensor exceeds 20 MiB budget; use separate execution");
  infer1::ITensor* in[]={post.boxes,post.scores,post.indices,post.count};infer1::Dims dims[]={post.boxes->getDimensions(),post.scores->getDimensions(),post.indices->getDimensions(),post.count->getDimensions()};
  YoloSelectedCollectPlugin collect(cfg.agnostic,dims);
  auto* out=n->addPluginV2(in,4,collect);if(!out)throw std::runtime_error("append selected collect");
  out->setName("yolo_selected_collect");
  out->setOutputType(0,infer1::DataType::kINT32);out->getOutput(0)->setType(infer1::DataType::kINT32);out->getOutput(0)->setName("selected_records");
  n->markOutput(*out->getOutput(0));n->markOutput(*post.count);
  }
  RppOnnxBuildConfig build_config(true,options.onnx_opt,options.fusion_config);
  n->setConfigFile(build_config.path().c_str());
  b->setMaxBatchSize(1);c->setMaxWorkspaceSize(size_t(1)<<30);c->setFlag(infer1::BuilderFlag::kBF16);
  std::cout<<"[FUSION  ] Cold-building preprocess + YOLO + "<<(new_nms?"YOLO NMS: ":"NMS + collect: ")<<iw<<'x'<<ih<<std::endl;
  engine.reset(b->buildEngineWithConfig(*n,*c));if(!engine)throw std::runtime_error("build fused engine");
  context.reset(engine->createExecutionContext());if(!context)throw std::runtime_error("create fused context");rt(rtStreamCreate(&stream));
  input_bytes=yuv?size_t(isw)*ish*3/2:size_t(iw)*ih*3;input=device(input_bytes);pinned_input=pinned(input_bytes);
  bindings.resize(engine->getNbBindings());int input_count=0,output_count=0;
  for(int i=0;i<engine->getNbBindings();++i){
   std::string name=engine->getBindingName(i);size_t count=volume(engine->getBindingDimensions(i));size_t nbytes=count*bytes(engine->getBindingDataType(i));
   if(name=="preprocess_y"||name=="preprocess_input")bindings[i]=input;
   else if(name=="preprocess_u")bindings[i]=static_cast<unsigned char*>(input)+size_t(isw)*ish;
   else if(name=="preprocess_v")bindings[i]=static_cast<unsigned char*>(input)+size_t(isw)*ish*5/4;
   else if(name=="max_output"||name=="iou_threshold"||name=="score_threshold"){
    bindings[i]=device(nbytes);if(name=="max_output"){int value=kYoloMaxDetections;rt(rtMemcpy(bindings[i],&value,4,rtMemcpyHostToDevice));}
    else{uint16_t value=bf(name=="iou_threshold"?cfg.nms_threshold:cfg.score_threshold);rt(rtMemcpy(bindings[i],&value,2,rtMemcpyHostToDevice));}
   } else if(name=="selected_records"||name=="output_count")bindings[i]=device(std::max(nbytes,size_t(64)));
   else if(name=="preprocess_rgb" && pre_options.export_rgb) {
    if(engine->getBindingDataType(i)!=infer1::DataType::kUINT8 || nbytes!=size_t(iw)*ih*3)
     throw std::runtime_error("RGB binding must be original-size UINT8 CHW");
    bindings[i]=device(nbytes);rgb_index=i;rgb_bytes=nbytes;
   }
   else throw std::runtime_error("unexpected fused binding: "+name);
   if(engine->bindingIsInput(i))++input_count;else ++output_count;
  }
  if(input_count!=((yuv?3:1)+(new_nms?0:3))||output_count!=(pre_options.export_rgb?3:2))throw std::runtime_error("unexpected fused binding count");
  count_index=engine->getBindingIndex("output_count");records_index=engine->getBindingIndex("selected_records");capacity=int(volume(engine->getBindingDimensions(records_index))/(new_nms?6:4));
  std::cout<<"[NMS] implementation="<<(new_nms?"yolo-nms":"classic")<<" capacity="<<capacity<<" class_agnostic="<<cfg.agnostic<<std::endl;
  if(count_index<0||records_index<0||capacity<=0)throw std::runtime_error("invalid NMS output bindings");
  if(new_nms) {
   const auto d=engine->getBindingDimensions(records_index);
   if(d.nbDims!=2||d.d[1]!=6||engine->getBindingDataType(records_index)!=infer1::DataType::kFLOAT||
      engine->getBindingDataType(count_index)!=infer1::DataType::kINT32)
    throw std::runtime_error("YOLO NMS requires FLOAT [capacity,6] and INT32 count outputs");
  }
  pinned(sizeof(int32_t));pinned(size_t(capacity)*(new_nms?6*sizeof(float):sizeof(YoloV8SelectedDetection)));
  if(pre_options.export_rgb) {
   pinned_rgb=pinned(rgb_bytes);
   if(options.rgb_host_output==RgbHostOutput::Early &&
      !infer1::setBindingHostOutput(*context,rgb_index,pinned_rgb,rgb_bytes))
    throw std::runtime_error("early RGB D2H requires a complete unsplit output and fusion extensions");
   std::cout<<"[RGB D2H] mode="<<(options.rgb_host_output==RgbHostOutput::Early?"early":"after")
            <<" bytes="<<rgb_bytes<<" layout=RGB_CHW_UINT8"<<std::endl;
  }
  w=iw;h=ih;sw=isw;sh=ish;fmt=int(source.format);++generation;
 }
 /// Upload one Host frame, execute the fused graph and return source-space detections.
 bool run(const PreprocessInput& src,std::vector<Detection>& output,YoloV8StageTimes* times){
  output.clear();rgb_valid=false;if(times)*times={};
  if(!src.data||src.memory_type!=PreprocessMemoryType::Host||src.width<=0||src.height<=0||src.width>8191||src.height>65535)throw std::runtime_error("invalid fused Host input");
  bool yuv=src.format==PreprocessInputFormat::YUV_I420;
  if(!yuv&&src.format!=PreprocessInputFormat::RGB_CHW&&src.format!=PreprocessInputFormat::RGB_HWC&&src.format!=PreprocessInputFormat::BGR_HWC)throw std::runtime_error("unsupported fused format");
  int isw=src.storage_width?src.storage_width:src.width,ish=src.storage_height?src.storage_height:src.height;
  if(yuv&&(isw<src.width||ish<src.height||isw%2||ish%2||isw>8191||ish>65535))throw std::runtime_error("invalid I420 storage dimensions");
  // Limit this complete-output API before building or launching an unsupported shape.
  if(options.rgb_host_output!=RgbHostOutput::Disabled && (!yuv || src.width>1920 || src.height>1080 || isw>1920 || ish>1088))
   throw std::runtime_error("RGB host output requires I420 up to 1920x1080 (storage up to 1920x1088)");
  size_t needed=yuv?size_t(isw)*ish*3/2:size_t(src.width)*src.height*3;
  if(src.bytes<needed)throw std::runtime_error("truncated fused input");
  if(!engine||w!=src.width||h!=src.height||sw!=isw||sh!=ish||fmt!=int(src.format))build(src);
  // Stage into owned pinned memory before submitting upload and the fused engine on one stream.
  auto start=Clock::now();std::memcpy(pinned_input,src.data,input_bytes);
  rt(rtMemcpyAsync(input,pinned_input,input_bytes,rtMemcpyHostToDevice,stream));
  if(!context->enqueue(1,bindings.data(),stream,nullptr))throw std::runtime_error("fused enqueue");
  // Early RGB D2H is already part of the captured graph; do not copy it again here.
  // AfterGraph is an explicit comparison path with the same RGB output and SRAM hint.
  if(options.rgb_host_output==RgbHostOutput::AfterGraph)
   rt(rtMemcpyAsync(pinned_rgb,bindings[rgb_index],rgb_bytes,rtMemcpyDeviceToHost,stream));
  const bool new_nms=options.yolo_nms!=YoloNmsImplementation::Classic;
  rt(rtMemcpyAsync(host[1],bindings[count_index],4,rtMemcpyDeviceToHost,stream));
  size_t result_bytes=size_t(capacity)*sizeof(YoloV8SelectedDetection);
  int count=0;
  if(new_nms) {
   // Read the count first, then transfer only valid FP32 [x1,y1,x2,y2,score,class] rows.
   rt(rtStreamSynchronize(stream));count=*static_cast<int32_t*>(host[1]);
   if(count<0||count>capacity)throw std::runtime_error("invalid YOLO NMS count");
   result_bytes=size_t(count)*6*sizeof(float);
  }
  if(result_bytes)rt(rtMemcpyAsync(host[2],bindings[records_index],result_bytes,rtMemcpyDeviceToHost,stream));
  // Complete result transfers before decoding Host records or reusing staging memory.
  rt(rtStreamSynchronize(stream));double graph_ms=ms(start);
  if(!new_nms) {
   count=*static_cast<int32_t*>(host[1]);
   const int index_capacity=int(cfg.output_elements/size_t(cfg.class_count+4));
   if(count<0||count>index_capacity)throw std::runtime_error("invalid fused NMS count: "+std::to_string(count));
   count=std::min(count,capacity);
  }
  LetterboxInfo geometry;geometry.source_width=w;geometry.source_height=h;geometry.model_width=geometry.resized_width=cfg.input_width;geometry.model_height=geometry.resized_height=cfg.input_height;geometry.scale_x=float(cfg.input_width)/w;geometry.scale_y=float(cfg.input_height)/h;geometry.scale=geometry.scale_x;
  bool ok=true;
  if(!new_nms)ok=yolograph::decodeSelected(static_cast<const YoloV8SelectedDetection*>(host[2]),count,cfg,geometry,output);
  else {
   const auto* rows=static_cast<const float*>(host[2]);
   for(int i=0;i<count;++i) {
    const float* row=rows+size_t(i)*6;
    for(int j=0;j<6;++j)if(!std::isfinite(row[j]))throw std::runtime_error("nonfinite YOLO NMS output");
    if(row[5]<0||row[5]>=cfg.class_count||row[5]!=std::floor(row[5])||row[4]<0||row[4]>1)
     throw std::runtime_error("invalid YOLO NMS class/score");
    int x0=int(std::clamp(row[0]/geometry.scale_x,0.f,float(w-1)));
    int y0=int(std::clamp(row[1]/geometry.scale_y,0.f,float(h-1)));
    int x1=int(std::clamp(row[2]/geometry.scale_x,0.f,float(w-1)));
    int y1=int(std::clamp(row[3]/geometry.scale_y,0.f,float(h-1)));
    if(x1>x0&&y1>y0)output.push_back({int(row[5]),row[4],{x0,y0,x1-x0,y1-y0}});
   }
  }
  rgb_valid=ok && pinned_rgb;
  if(times){times->fused_execution=true;times->fused_graph_ms=graph_ms;times->input_h2d_bytes=input_bytes;times->rgb_d2h_bytes=rgb_bytes;times->output_d2h_bytes=4+result_bytes+rgb_bytes;times->end_to_end_ms=ms(start);}
  if(!options.export_ir_dir.empty()&&!exported){exported=true;
   if(export_root.empty()) {
    auto root=std::filesystem::absolute(options.export_ir_dir);std::filesystem::create_directories(root);
    std::string pattern=(root/"run_XXXXXX").string();char* created=mkdtemp(pattern.data());
    if(!created)throw std::runtime_error("create unique Graph IR output directory");export_root=created;
   }
   auto dir=export_root/("generation_"+std::to_string(generation)+"_"+std::to_string(w)+"x"+std::to_string(h));
   std::filesystem::create_directories(dir);
   if(!context->exportIR(1,bindings.data(),dir.c_str(),infer1::IRDumpPhase::kAfterInfer))throw std::runtime_error("Graph IR export failed: "+dir.string());
   std::cout<<"[GRAPH IR] Exported "<<dir<<std::endl;
  }
  return ok;
 }
};
/// Create empty owned runtime state for later configuration and execution. Release the resources owned by this RppFusedEngine object.
RppFusedEngine::RppFusedEngine():impl_(new Impl){}RppFusedEngine::~RppFusedEngine()=default;
/// Store validated options and read static model metadata before first-frame graph construction.
bool RppFusedEngine::init(const YoloV8PipelineOptions& options){impl_.reset(new Impl);impl_->options=options;impl_->cfg=options.config;try{return impl_->metadata();}catch(const std::exception& e){std::cerr<<"[FUSION] "<<e.what()<<'\n';return false;}}
/// Return the validated configuration associated with this engine.
const YoloV8Config& RppFusedEngine::config()const{return impl_->cfg;}
/// Upload one Host frame, execute the fused graph and return source-space detections.
bool RppFusedEngine::run(const PreprocessInput& input,std::vector<Detection>& out,YoloV8StageTimes* times){try{return impl_->run(input,out,times);}catch(const std::exception& e){std::cerr<<"[FUSION] "<<e.what()<<'\n';out.clear();if(times)*times={};impl_->reset();return false;}}

/// Borrow the completed original-size RGB buffer until the next run or reset.
const unsigned char* RppFusedEngine::rgbHostBuffer()const {
 return impl_->rgb_valid ? static_cast<const unsigned char*>(impl_->pinned_rgb) : nullptr;
}
/// Return the byte count of the valid borrowed RGB Host buffer.
size_t RppFusedEngine::rgbHostBytes()const {return impl_->rgb_valid ? impl_->rgb_bytes : 0;}
