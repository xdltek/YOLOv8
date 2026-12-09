#include "yolo_pipeline.h"
#include "labels.h"
#include "logger.h"
#include "rpp_network_layout.cuh"
#include "../../../demos/common/sdk_benchmark_config.h"
#include <cstdint>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <tuple>
#include <iostream>
#include <stdexcept>
#include <cstring>
/// Validate a runtime result or test assertion before using its outputs.
static void check(bool v,const char* what){if(!v)throw std::runtime_error(what);}
/// Check truncation bit patterns independently of model execution.
static void verify_bf16(){
 const uint32_t bits[]={0x00000000,0x80000000,0x3f800001,0x3f807fff,0x3f808000,0x3f808001,0x3f80ffff,0xbf80ffff,0x00000001,0x007fffff,0x7f800000,0xff800000,0x7fc12345,0xffc54321,0x3f008081,0x3f7fffff};
 void* in=nullptr;void* out=nullptr;rtStream_t stream=nullptr;
 check(rtSetDevice(0)==rtSuccess,"BF16 device");check(rtMallocSram(&in,sizeof(bits))==rtSuccess,"BF16 input alloc");check(rtMallocSram(&out,sizeof(bits)/2)==rtSuccess,"BF16 output alloc");check(rtStreamCreate(&stream)==rtSuccess,"BF16 stream");
 check(rtMemcpy(in,bits,sizeof(bits),rtMemcpyHostToSram)==rtSuccess,"BF16 upload");
 check(launch_network_bf16_truncate(stream,in,out,16)==rtSuccess,"BF16 launch");check(rtStreamSynchronize(stream)==rtSuccess,"BF16 sync");uint16_t actual[16];check(rtMemcpy(actual,out,sizeof(actual),rtMemcpySramToHost)==rtSuccess,"BF16 download");
 for(int i=0;i<16;++i)if(actual[i]!=uint16_t(bits[i]>>16)){std::cerr<<"BF16 index="<<i<<" actual="<<std::hex<<actual[i]<<" expected="<<(bits[i]>>16)<<std::dec<<"\n";throw std::runtime_error("BF16 truncate bits");}
 check(launch_network_bf16_truncate(stream,in,out,15)!=rtSuccess,"BF16 odd count accepted");
 check(rtStreamDestroy(stream)==rtSuccess,"BF16 stream destroy");rtFreeSram(out);rtFreeSram(in);std::cout<<"PASS BF16 truncation independent bit patterns\n";
}
/// Require equal sorted class, box and confidence records.
static void same(std::vector<Detection> a,std::vector<Detection> b){
 auto key=[](const Detection& d){return std::make_tuple(d.class_id,d.box.x,d.box.y,d.box.width,d.box.height,d.confidence);};
 auto less=[&](const Detection& x,const Detection& y){return key(x)<key(y);};std::sort(a.begin(),a.end(),less);std::sort(b.begin(),b.end(),less);
 if(a.size()!=b.size()){std::cerr<<"counts "<<a.size()<<" vs "<<b.size()<<'\n';throw std::runtime_error("detection counts differ");}
 for(size_t i=0;i<a.size();++i)if(key(a[i])!=key(b[i])){std::cerr<<"record "<<i<<" classes "<<a[i].class_id<<'/'<<b[i].class_id<<" conf "<<a[i].confidence<<'/'<<b[i].confidence<<" boxes "<<a[i].box<<'/'<<b[i].box<<'\n';throw std::runtime_error("detection records differ");}
}
/// Compare separate/fused model results and validate fused execution timing.
int main(int argc,char** argv){try{
 yolo_demo::SdkBenchmarkConfig sdk_config;
 if(argc==2 && std::string(argv[1])=="--bf16-only"){verify_bf16();return 0;}
 ResizeImplementation impl=ResizeImplementation::Auto;
 bool reference_fused=false,onnx_opt=false;
 std::string export_directory;
 while(argc>3) {
  const std::string flag=argv[argc-2],value=argv[argc-1];
  if(flag=="--resize-impl") {
   check(value=="auto"||value=="sdk"||value=="plugin","invalid resize implementation");
   impl=value=="auto"?ResizeImplementation::Auto:(value=="sdk"?ResizeImplementation::Sdk:ResizeImplementation::Plugin);
  } else if(flag=="--reference-mode") {
   check(value=="separate"||value=="fused","invalid reference mode");reference_fused=value=="fused";
  } else if(flag=="--export-ir-dir") {
   export_directory=value;
  } else if(flag=="--onnx-opt") {
   check(value=="on"||value=="off","invalid ONNX opt");onnx_opt=value=="on";
  } else break;
  argc-=2;
 }
 check(argc>=8&&argc<=11,"usage: verify model image width height rgb|yuv nearest|linear padded full agnostic [export-dir]");

 sample::gLogger.setReportableSeverity(infer1::ILogger::Severity::kERROR);
 int w=std::stoi(argv[3]),h=std::stoi(argv[4]);bool yuv=std::string(argv[5])=="yuv";bool padded=std::stoi(argv[7])!=0;
 YoloV8PipelineOptions opt;opt.model_path=argv[1];opt.preprocess_backend=PreprocessBackend::RppNetwork;
 opt.network_preprocess.resize_mode=std::string(argv[6])=="linear"?infer1::ResizeMode::kLINEAR:infer1::ResizeMode::kNEAREST;
 if(argc>8)opt.network_preprocess.full_range=std::stoi(argv[8])!=0;if(argc>9)opt.config.agnostic=std::stoi(argv[9])!=0;
 opt.onnx_opt=onnx_opt;
 if(reference_fused){opt.execution_mode=ExecutionMode::FusedNetwork;}
 YoloV8Pipeline reference,fused;check(reference.init(opt,coco80_class_labels()),"reference init");
 opt.network_preprocess.resize_impl=impl;opt.execution_mode=ExecutionMode::FusedNetwork;if(argc>10)opt.export_ir_dir=argv[10];if(!export_directory.empty())opt.export_ir_dir=export_directory;check(fused.init(opt,coco80_class_labels()),"fused init");
 cv::Mat original=cv::imread(argv[2]);check(!original.empty(),"image read");
 for(int frame=0;frame<4;++frame){
  int iw=frame==3?640:w,ih=frame==3?360:h;cv::Mat image;cv::resize(original,image,cv::Size(iw,ih));if(frame==1)image.setTo(cv::Scalar(0,0,0));
  std::vector<Detection>a,b;YoloV8StageTimes t;
  if(yuv){cv::Mat tight;cv::cvtColor(image,tight,cv::COLOR_BGR2YUV_I420);int sh=padded?((ih+31)/32*32):ih;size_t px=size_t(iw)*ih,stored=size_t(iw)*sh;std::vector<unsigned char> buffer(stored*3/2,173);
   std::memcpy(buffer.data(),tight.data,px);std::memcpy(buffer.data()+stored,tight.data+px,px/4);std::memcpy(buffer.data()+stored*5/4,tight.data+px*5/4,px/4);
   check(reference.runI420(buffer.data(),buffer.size(),iw,ih,a,nullptr,iw,sh),"reference I420");check(fused.runI420(buffer.data(),buffer.size(),iw,ih,b,&t,iw,sh),"fused I420");
  }else{check(reference.runRgb(image,a),"reference RGB");check(fused.runRgb(image,b,&t),"fused RGB");}
  same(a,b);check(t.fused_execution&&t.fused_graph_ms>0&&t.end_to_end_ms>=t.fused_graph_ms,"fused timing");
  std::cout<<"PASS frame="<<frame<<" detections="<<b.size()<<" fused_ms="<<t.fused_graph_ms<<'\n';
 }
 check(fused.init(opt,coco80_class_labels()),"fused reinit");
 std::cout<<"ALL FUSION TESTS PASSED\n";return 0;
 }catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}}
