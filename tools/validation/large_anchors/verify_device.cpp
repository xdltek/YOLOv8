// Single-engine native NMS and compact collect at the customer's anchor counts.
#include "rpp_yolov8_postprocessor.h"
#include "../../../rpp/graph/yolo_network_builder.h"
#include "../../../rpp/postprocess/selected_collect_plugin.h"
#include "../../../rpp/inference/rpp_onnx_build_config.h"
#include "../../../demos/common/sdk_benchmark_config.h"
#include "logger.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace {
/// Validate a runtime result or test assertion before using its outputs.
void check(bool ok,const std::string& message) {if(!ok)throw std::runtime_error(message);}
/// Throw if an RPP runtime operation did not complete successfully.
void rt(rtError_t e,const char* where) {check(e==rtSuccess,std::string(where)+": runtime="+std::to_string(int(e)));}
/// Decode a BF16 bit pattern into an FP32 value.
float fp(uint16_t b) {uint32_t v=uint32_t(b)<<16;float f;std::memcpy(&f,&v,4);return f;}
/// Encode a scalar FP32 value as truncated BF16 bits.
uint16_t bf(float f) {uint32_t b;std::memcpy(&b,&f,4);return uint16_t(b>>16);}
/// Compute the tensor element count from its stored dimensions.
size_t volume(infer1::Dims d) {size_t n=1;for(int i=0;i<d.nbDims;++i){check(d.d[i]>0,"dynamic binding");n*=d.d[i];}return n;}
using Clock=std::chrono::steady_clock;
/// Measure elapsed host milliseconds from the supplied timestamp.
double ms(Clock::time_point t) {return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
using Key=std::tuple<int,int,int,int,int,float>;
/// Build sorted detection keys for strict result comparison.
std::vector<Key> keys(const std::vector<Detection>& rows) {
 std::vector<Key> out;for(const auto& d:rows)out.emplace_back(d.class_id,d.box.x,d.box.y,d.box.width,d.box.height,d.confidence);
 std::sort(out.begin(),out.end());return out;
}
struct Fixture {
 std::string name;int n;bool cn;std::vector<float> values;std::set<int> active;
 /// Allocate and initialize deterministic synthetic model-output storage.
 Fixture(std::string name,int n,bool cn):name(std::move(name)),n(n),cn(cn),values(size_t(n)*84,0.f){}
 /// Resolve a typed workspace/fixture address at the requested offset.
 float& at(int row,int col) {return values[cn?size_t(col)*n+row:size_t(row)*84+col];}
 /// Resolve a typed workspace/fixture address at the requested offset.
 float at(int row,int col)const {return values[cn?size_t(col)*n+row:size_t(row)*84+col];}
 /// Set one synthetic box at the requested anchor location.
 void box(int row,float x,float y,float w=16,float h=16){check(row>=0&&row<n,"fixture index");at(row,0)=x;at(row,1)=y;at(row,2)=w;at(row,3)=h;active.insert(row);}
 /// Set one synthetic class score at the requested anchor location.
 void score(int row,int cls,float value){check(fp(bf(value))==value,"fixture must be BF16 exact");at(row,4+cls)=value;}
};
/// Create synthetic candidate boxes and scores for the selected case.
Fixture fixture(const std::string& name,int n,bool cn) {
 Fixture f(name,n,cn);
 if(name=="empty")return f;
 if(name.rfind("index-",0)==0){int row=std::stoi(name.substr(6));f.box(row,128,128,32,32);f.score(row,79,.75f);return f;}
 if(name=="sparse-tail") {
  std::set<int> ids{0,1,n/2,n-2,n-1};
  for(int i:{26799,26879,26880,32767,32768,33599,33600,42838,42839})if(i<n)ids.insert(i);
  int j=0;for(int i:ids){f.box(i,64+64*(j%16),64+64*(j/16),24,24);f.score(i,j%2?79:j%3,.9375f-j/64.f);++j;}
  f.box(n/3,1100,800);f.score(n/3,79,.1875f);
 } else if(name=="cross-boundary-overlap") {
  int a=n>26880?26879:n/2-1,b=a+1;
  f.box(a,128,128,32,32);f.score(a,79,.9375f);
  f.box(b,128,128,32,32);f.score(b,79,.875f);
  f.box(0,256,256,32,32);f.score(0,3,.8125f);
  f.box(n-1,256,256,32,32);f.score(n-1,79,.75f);
  f.box(n-2,400,400,32,32);f.score(n-2,1,.875f);f.score(n-2,79,.1875f);
  f.box(n/3,560,560,32,32);f.score(n/3,2,.75f);f.score(n/3,79,.1875f);
 } else if(name=="cap-241" || name=="cross-class-cap") {
  int count=name=="cap-241"?241:240;
  for(int i=0;i<count;++i){int row=n-count+i;f.box(row,32+48*(i%20),32+48*(i/20));int cls=name=="cap-241"?79:(i%3==2?79:i%3);f.score(row,cls,fp(uint16_t(0x3e81+i)));}
 } else if(name=="dense-overlap") {
  // Every anchor is above threshold. Identical clusters avoid differing IoU/DIoU
  // and greedy/fast suppression semantics while stressing full candidate count.
  for(int i=0;i<n;++i){int group=i%32;f.box(i,64+48*(group%16),64+48*(group/16));f.score(i,group%2?79:0,.75f);}
 } else throw std::runtime_error("unknown fixture");
 return f;
}
// Independent scalar IoU reference. Fixtures use exact BF16 numbers and only
// identical/disjoint overlaps, so SDK rounding and suppression-chain semantics
// cannot obscure an anchor-index or capacity failure.
std::vector<Detection> reference(const Fixture& f,bool agnostic) {
 struct Candidate {int row,cls;float score;};std::vector<Candidate> candidates;
 for(int row:f.active) {
  if(agnostic){int cls=0;for(int c=1;c<80;++c)if(f.at(row,c+4)>f.at(row,cls+4))cls=c;if(f.at(row,cls+4)>.25f)candidates.push_back({row,cls,f.at(row,cls+4)});}
  else for(int c=0;c<80;++c)if(f.at(row,c+4)>.25f)candidates.push_back({row,c,f.at(row,c+4)});
 }
 std::stable_sort(candidates.begin(),candidates.end(),[](const Candidate& a,const Candidate& b){return a.score>b.score;});
 auto iou=[&](int a,int b){float inter=1,area_a=f.at(a,2)*f.at(a,3),area_b=f.at(b,2)*f.at(b,3);for(int axis=0;axis<2;++axis){float left=std::max(f.at(a,axis)-f.at(a,axis+2)/2,f.at(b,axis)-f.at(b,axis+2)/2);float right=std::min(f.at(a,axis)+f.at(a,axis+2)/2,f.at(b,axis)+f.at(b,axis+2)/2);inter*=std::max(0.f,right-left);}return inter/(area_a+area_b-inter);};
 std::vector<Candidate> keep;int counts[80]={};
 for(const auto& c:candidates){int group=agnostic?0:c.cls;if(counts[group]==kYoloMaxDetections)continue;bool suppressed=false;for(const auto& prev:keep)if((agnostic||c.cls==prev.cls)&&iou(c.row,prev.row)>.45f){suppressed=true;break;}if(!suppressed){keep.push_back(c);++counts[group];}}
 std::vector<Detection> out;
 for(const auto& c:keep){int row=c.row;int x=int(f.at(row,0)-f.at(row,2)/2),y=int(f.at(row,1)-f.at(row,3)/2);out.push_back({c.cls,c.score,cv::Rect(x,y,int(f.at(row,2)),int(f.at(row,3)))});}
 if(out.size()>size_t(kYoloMaxDetections))out.resize(kYoloMaxDetections);
 size_t expected=0;
 if(f.name.rfind("index-",0)==0)expected=1;
 else if(f.name=="sparse-tail")expected=f.active.size()-1;
 else if(f.name=="cross-boundary-overlap")expected=agnostic?4:5;
 else if(f.name=="cap-241")expected=kYoloMaxDetections;
 else if(f.name=="cross-class-cap")expected=kYoloMaxDetections;
 else if(f.name=="dense-overlap")expected=32;
 check(out.size()==expected,"host oracle count "+f.name+": "+std::to_string(out.size()));return out;
}
struct Device {
 /// Initialize the runtime handles required by this fixture or captured graph.
 void* p=nullptr;explicit Device(size_t bytes){rt(rtMalloc(&p,bytes),"input allocate");}
 /// Release the resources owned by this Device object.
 ~Device(){if(p)rtFree(p);}
};
struct GraphCollect {
 std::unique_ptr<infer1::IEngine> engine;std::unique_ptr<infer1::IExecutionContext> context;
 std::vector<void*> device,host,bindings;rtStream_t stream=nullptr;
 int raw=-1,records=-1,count=-1,capacity=0;
 /// Release the resources owned by this GraphCollect object.
 ~GraphCollect(){context.reset();engine.reset();if(stream)rtStreamDestroy(stream);for(void* p:device)rtFree(p);for(void* p:host)rtFreeHost(p);}
 /// Build the fixture graph and bind its synthetic input/output tensors.
 void build(const YoloV8Config& cfg) {
  std::unique_ptr<infer1::IBuilder>b{infer1::createInferBuilder(sample::gLogger.getLogger())};check(bool(b),"graph builder");
  std::unique_ptr<infer1::INetworkDefinition>n{b->createNetwork()};std::unique_ptr<infer1::IBuilderConfig>c{b->createBuilderConfig()};check(n&&c,"graph/config");
  auto* input=n->addInput("head",infer1::DataType::kFLOAT,cfg.output_dimensions);check(input,"graph input");
  auto p=yolograph::appendPostprocess(n.get(),input,cfg);check(p.count,"append native NMS");
  infer1::ITensor* inputs[]={p.boxes,p.scores,p.indices,p.count};infer1::Dims dims[]={p.boxes->getDimensions(),p.scores->getDimensions(),p.indices->getDimensions(),p.count->getDimensions()};
  YoloSelectedCollectPlugin plugin(cfg.agnostic,dims);auto* layer=n->addPluginV2(inputs,4,plugin);check(layer,"graph collect");
  layer->setOutputType(0,infer1::DataType::kINT32);layer->getOutput(0)->setType(infer1::DataType::kINT32);layer->getOutput(0)->setName("records");
  n->markOutput(*layer->getOutput(0));n->markOutput(*p.count);
  RppOnnxBuildConfig build_config(true,false);n->setConfigFile(build_config.path().c_str());
  b->setMaxBatchSize(1);c->setMaxWorkspaceSize(size_t(1)<<30);c->setFlag(infer1::BuilderFlag::kBF16);
  engine.reset(b->buildEngineWithConfig(*n,*c));check(bool(engine),"build native NMS + graph collect engine");context.reset(engine->createExecutionContext());check(bool(context),"graph context");
  rt(rtStreamCreate(&stream),"graph stream");bindings.resize(engine->getNbBindings());
  raw=engine->getBindingIndex("head");records=engine->getBindingIndex("records");count=engine->getBindingIndex("output_count");check(raw>=0&&records>=0&&count>=0,"graph binding indices");
  capacity=int(volume(engine->getBindingDimensions(records))/4);check(capacity>0,"graph capacity");std::cout<<"GRAPH raw_dtype="<<int(engine->getBindingDataType(raw))<<" count_dtype="<<int(engine->getBindingDataType(count))<<" capacity="<<capacity<<std::endl;
  for(int i=0;i<engine->getNbBindings();++i){if(i==raw)continue;std::string name=engine->getBindingName(i);size_t bytes=volume(engine->getBindingDimensions(i))*(engine->getBindingDataType(i)==infer1::DataType::kBF?2:4);void* p=nullptr;rt(rtMalloc(&p,bytes),"graph allocate");device.push_back(p);bindings[i]=p;
   if(name=="max_output"){int value=kYoloMaxDetections;rt(rtMemcpy(p,&value,4,rtMemcpyHostToDevice),"max_output");}
   else if(name=="iou_threshold"||name=="score_threshold"){uint16_t value=bf(name=="iou_threshold"?.45f:.25f);rt(rtMemcpy(p,&value,2,rtMemcpyHostToDevice),"threshold");}
   else check(i==records||i==count,"unexpected graph binding "+name);
  }
  for(size_t bytes:{size_t(4),size_t(capacity)*16}){void* p=nullptr;rt(rtHostAlloc(&p,bytes,0),"graph pinned output");host.push_back(p);}
 }
 /// Execute the prepared fixture and compare its result with the independent reference.
 size_t run(void* input,const YoloV8Config& cfg,const LetterboxInfo& geo,std::vector<Detection>& output) {
  bindings[raw]=input;check(context->enqueue(1,bindings.data(),stream,nullptr),"graph enqueue");
  rt(rtMemcpyAsync(host[0],bindings[count],4,rtMemcpyDeviceToHost,stream),"count D2H");
  rt(rtMemcpyAsync(host[1],bindings[records],size_t(capacity)*16,rtMemcpyDeviceToHost,stream),"records D2H");rt(rtStreamSynchronize(stream),"graph synchronize");
  int selected=*static_cast<int32_t*>(host[0]);check(selected>=0&&selected<=int(cfg.output_elements/84),"invalid graph NMS count "+std::to_string(selected));selected=std::min(selected,capacity);
  auto* rows=static_cast<const YoloV8SelectedDetection*>(host[1]);for(int i=selected;i<capacity;++i)check(rows[i].class_id==-1,"graph padding stale");
  output.clear();check(yolograph::decodeSelected(rows,selected,cfg,geo,output),"graph decode");if(output.size()!=size_t(selected)){std::cerr<<"GRAPH selected="<<selected<<" decoded="<<output.size()<<std::endl;for(int i=0;i<std::min(selected,16);++i)std::cerr<<"record "<<i<<" cls="<<rows[i].class_id<<" score="<<fp(rows[i].confidence)<<" box="<<fp(rows[i].box[0])<<','<<fp(rows[i].box[1])<<','<<fp(rows[i].box[2])<<','<<fp(rows[i].box[3])<<std::endl;}/* Invalid records remain observable as strict comparison failures. */return 4+size_t(capacity)*16;
 }
};
}
/// Run deterministic large-anchor synthetic NMS and collection fixtures.
int main(int argc,char** argv) {try {
 int anchors=0,loops=3,one_index=-1;bool cn=true,agnostic=true,graph=false,dense=false,host_only=false;std::string report,suite="core";
 for(int i=1;i<argc;++i){std::string flag=argv[i];if(flag=="--host-only"){host_only=true;continue;}if(flag=="--dense"){dense=true;continue;}check(i+1<argc,"missing option value");std::string value=argv[++i];
  if(flag=="--anchors")anchors=std::stoi(value);else if(flag=="--loops")loops=std::stoi(value);else if(flag=="--index")one_index=std::stoi(value);else if(flag=="--layout"){check(value=="cn"||value=="nc","invalid layout");cn=value=="cn";}else if(flag=="--mode"){check(value=="agnostic"||value=="class-aware","invalid mode");agnostic=value=="agnostic";}else if(flag=="--path"){check(value=="host-collect"||value=="graph-collect","invalid path");graph=value=="graph-collect";}else if(flag=="--output")report=value;else if(flag=="--suite")suite=value;else throw std::runtime_error("unknown option "+flag);}
 check((anchors==26880||anchors==33600||anchors==42840)&&loops>0,"anchors must be 26880/33600/42840; loops positive");
 std::vector<std::string> names;
 if(suite=="core")names={"sparse-tail","cross-boundary-overlap","empty","sparse-tail"};
 else if(suite=="capacity")names={"cap-241","cross-class-cap"};
 else if(suite=="dense")names={"dense-overlap","empty","sparse-tail"};
 else if(suite=="all")names={"sparse-tail","cross-boundary-overlap","cap-241","cross-class-cap","dense-overlap","empty","sparse-tail"};
 else throw std::runtime_error("suite must be core/capacity/dense/all");
 if(dense&&suite=="core")names.insert(names.begin()+2,"dense-overlap");
 if(one_index>=0){check(one_index<anchors,"index outside head");names={"index-"+std::to_string(one_index)};}
 if(host_only){for(const auto& name:names){auto f=fixture(name,anchors,cn);reference(f,agnostic);}std::cout<<"PASS host fixtures and analytic count checks\n";return 0;}
 yolo_demo::SdkBenchmarkConfig private_config;sample::gLogger.setReportableSeverity(infer1::ILogger::Severity::kERROR);rt(rtSetDevice(0),"set device");
 YoloV8Config cfg;cfg.class_count=80;cfg.agnostic=agnostic;cfg.output_dimensions=cn?infer1::Dims{3,{1,84,anchors}}:infer1::Dims{2,{anchors,84}};cfg.output_elements=size_t(anchors)*84;
 LetterboxInfo geo;geo.source_width=geo.source_height=2048;
 std::ofstream file;if(!report.empty()){file.open(report);check(bool(file),"open report");}
 Device input(cfg.output_elements*4);std::vector<Detection> actual;bool all_equal=true;
 {
  YoloV8Postprocessor post;GraphCollect fused;auto start=Clock::now();
  std::cout<<"BUILD anchors="<<anchors<<" layout="<<(cn?"cn":"nc")<<" mode="<<(agnostic?"agnostic":"class-aware")<<" path="<<(graph?"graph-collect":"host-collect")<<std::endl;
  if(graph)fused.build(cfg);else check(post.init(cfg),"postprocessor init");double build_ms=ms(start);
  if(file)file<<"{\"anchors\":"<<anchors<<",\"classes\":80,\"layout\":\""<<(cn?"cn":"nc")<<"\",\"agnostic\":"<<(agnostic?"true":"false")<<",\"path\":\""<<(graph?"graph-collect":"host-collect")<<"\",\"single_native_nms_engine\":true,\"build_ms\":"<<build_ms<<",\"frames\":[";
  bool first=true;for(int loop=0;loop<loops;++loop)for(const auto& name:names){auto f=fixture(name,anchors,cn);auto expected=reference(f,agnostic);
   rt(rtMemcpy(input.p,f.values.data(),f.values.size()*4,rtMemcpyHostToDevice),"head H2D");start=Clock::now();size_t bytes;
   if(graph)bytes=fused.run(input.p,cfg,geo,actual);else{YoloV8PostprocessProfile profile;check(post.run(input.p,geo,actual,nullptr,&profile),"postprocessor run");bytes=profile.device_to_host_bytes;check(bytes==4+actual.size()*16,"D2H not compact");}
   double elapsed=ms(start);bool equal=keys(actual)==keys(expected);all_equal=all_equal&&equal;
   if(!equal){
    std::cerr<<"MISMATCH fixture="<<name<<" expected="<<expected.size()<<" actual="<<actual.size()<<std::endl;
    auto show=[](const char* label,const Key& k){std::cerr<<label<<" class="<<std::get<0>(k)<<" xywh="<<std::get<1>(k)<<','<<std::get<2>(k)<<','<<std::get<3>(k)<<','<<std::get<4>(k)<<" score="<<std::get<5>(k)<<std::endl;};
    auto e=keys(expected),a=keys(actual);int shown=0;for(const auto& k:e)if(std::find(a.begin(),a.end(),k)==a.end()&&shown++<12)show("MISSING",k);
    shown=0;for(const auto& k:a)if(std::find(e.begin(),e.end(),k)==e.end()&&shown++<12)show("UNEXPECTED",k);
   }
   if(file){if(!first)file<<',';first=false;file<<"{\"loop\":"<<loop<<",\"fixture\":\""<<name<<"\",\"active_anchors\":"<<f.active.size()<<",\"largest_active_index\":"<<(f.active.empty()?-1:*f.active.rbegin())<<",\"expected_count\":"<<expected.size()<<",\"detections\":"<<actual.size()<<",\"exact_equal\":"<<(equal?"true":"false")<<",\"d2h_bytes\":"<<bytes<<",\"postprocess_wall_ms\":"<<elapsed<<'}';file.flush();}
   std::cout<<(equal?"PASS":"MISMATCH")<<" loop="<<loop<<" fixture="<<name<<" count="<<actual.size()<<" last_active="<<(f.active.empty()?-1:*f.active.rbegin())<<" bytes="<<bytes<<std::endl;
  }
  if(file)file<<"],\"status\":\""<<(all_equal?"PASS":"FAIL_NUMERICAL")<<"\"}\n";
 }
 std::cout<<(all_equal?"ALL LARGE ANCHOR CHECKS PASSED":"FAIL numerical consistency")<<"; contexts destroyed before streams/buffers"<<std::endl;return all_equal?0:1;
 }catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<std::endl;return 1;}}
