#include "../../../rpp/graph/yolo_network_builder.h"
#include <iostream>
#include <memory>
#include <stdexcept>

namespace {
/// Validate a runtime result or test assertion before using its outputs.
void check(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
class Logger : public infer1::ILogger {
 /// Return the logger used by this test or runtime wrapper.
 void log(Severity severity,const char* text) override {if(severity<=Severity::kERROR)std::cerr<<text<<'\n';}
};
/// Construct the test network for the selected compatibility/normalization case.
void graph(int anchors,bool agnostic,int topk,bool accepted) {
 Logger logger;
 std::unique_ptr<infer1::IBuilder> builder{infer1::createInferBuilder(logger)};
 check(bool(builder),"create builder");
 std::unique_ptr<infer1::INetworkDefinition> network{builder->createNetwork()};
 check(bool(network),"create network");
 auto* raw=network->addInput("head",infer1::DataType::kFLOAT,infer1::Dims{2,{84,anchors}});
 YoloV8Config config;config.class_count=80;config.agnostic=agnostic;config.nms_topk_limit=topk;
 yolograph::PostprocessTensors tensors;
 bool rejected=false;
 try {tensors=yolograph::appendPostprocess(network.get(),raw,config);}
 catch(const std::runtime_error&) {if(accepted)throw;rejected=true;}
 if(!accepted){check(rejected,"unsupported contract unexpectedly accepted");return;}
 check(tensors.count,"append postprocess");
  infer1::ILayer* nms=nullptr;int copies=0;
  for(int i=0;i<network->getNbLayers();++i) {
   auto* layer=network->getLayer(i);
   if(layer->getType()==infer1::LayerType::kNMS)nms=layer;
   if(layer->getType()==infer1::LayerType::kPLUGIN_V2)++copies;
  }
  check(nms,"missing NMS");
#ifdef YOLO_RPPRT_LEGACY_MASTER
  check(copies==(agnostic?1:2),"incorrect isolation node count");
  check(nms->getInput(0)!=tensors.boxes,"collect boxes still shared directly with NMS");
  check(nms->getInput(0)->getDimensions().d[0]==anchors,"private boxes changed shape");
  if(!agnostic)check(nms->getInput(1)!=tensors.scores,"collect scores still shared directly with NMS");
#else
  check(copies==0,"modern path gained a legacy copy");
  check(nms->getInput(0)==tensors.boxes,"modern NMS input changed");
#endif
}
}
/// Check legacy SDK graph topology and pre-launch parameter rejection without device submission.
int main(){try {
 for(int anchors:{8400,26880})for(bool agnostic:{true,false})graph(anchors,agnostic,512,true);
#ifdef YOLO_RPPRT_LEGACY_MASTER
 for(int anchors:{33600,42840,8401})graph(anchors,true,512,false);
 graph(8400,true,1024,false);
#endif
 std::cout<<"PASS host NMS topology and compatibility guards (no device execution)\n";return 0;
} catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}}
