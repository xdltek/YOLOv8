#include "nv12_pipeline.h"
#include "rpp_onnx_build_config.h"
#include "logger.h"
#include "parser_api.h"
#include "sampleCommon.h"
#include "../preprocess/plugins/nv12_rgb_plugin.h"
#include "../preprocess/plugins/nv12_letterbox_plugin.h"
#include <yolov8_rpp_nms.h>
#include <Infer.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace yolov8_nv12 {
namespace {
/// Throw if an RPP runtime operation did not complete successfully.
void rt(rtError_t e) { if(e!=rtSuccess)throw std::runtime_error("RPP error "+std::to_string(int(e))); }
/// Reject an invalid precondition with the supplied diagnostic.
void require(bool b,const char* message) { if(!b)throw std::runtime_error(message); }
/// Compute the tensor element count from its stored dimensions.
size_t volume(infer1::Dims d) {
    size_t n=1;
    for(int i=0;i<d.nbDims;++i) {
        require(d.d[i]>0 && n<=std::numeric_limits<size_t>::max()/size_t(d.d[i]),"invalid static tensor");n*=d.d[i];
    }
    return n;
}
/// Set matching layer precision and output tensor storage type.
void dtype(infer1::ILayer* l,infer1::DataType t) {
    require(l,"cannot create layer");l->setPrecision(t);l->setOutputType(0,t);l->getOutput(0)->setType(t);
}
}
struct Pipeline::Impl {
    Options options;
    std::unique_ptr<infer1::IEngine> engine;
    std::unique_ptr<infer1::IExecutionContext> context;
    std::unique_ptr<yolov8_rpp_nms::Nms> nms;
    rtStream_t stream=nullptr;
    rtEvent_t events[5]{};
    std::vector<void*> bindings,device;
    void* host_input=nullptr;
    void* host_rgb=nullptr;
    int width=0,height=0,mw=0,mh=0,classes=0,anchors=0,raw_index=-1,rgb_index=-1;
    LetterboxGeometry geometry;
    /// Wait for outstanding stream work, then release NMS, contexts, buffers and events.
    void reset() noexcept {
        if(stream)rtStreamSynchronize(stream);
        nms.reset();context.reset();engine.reset();
        for(auto p:device)rtFree(p);
        device.clear();bindings.clear();
        if(host_input)rtFreeHost(host_input);
        if(host_rgb)rtFreeHost(host_rgb);
        host_input=host_rgb=nullptr;
        for(auto& event:events) { if(event)rtEventDestroy(event);event=nullptr; }
        if(stream)rtStreamDestroy(stream);
        stream=nullptr;width=height=0;raw_index=rgb_index=-1;
    }
    /// Release the resources owned by this Impl object.
    ~Impl(){reset();}
    /// Validate runtime thresholds and retain the model/options for the first frame.
    explicit Impl(const Options& o):options(o) {
        require(std::isfinite(o.score)&&o.score>0&&o.score<1&&std::isfinite(o.iou)&&o.iou>0&&o.iou<1,
                "score/iou must be finite and in (0,1)");
        require(o.max_detections>0 && o.max_detections<=4096,"max-detections must be 1..4096");
        require(o.nms_policy=="performance"||o.nms_policy=="balanced"||o.nms_policy=="accuracy","invalid NMS policy");
    }
    /// Build the shape-specific NV12/letterbox/YOLO engine and same-stream NMS resources.
    void build(int w,int h) {
        reset();
        std::unique_ptr<infer1::IBuilder> b{infer1::createInferBuilder(sample::gLogger.getLogger())};require(bool(b),"create builder");
        std::unique_ptr<infer1::INetworkDefinition> net{b->createNetwork()};require(bool(net),"create network");
        std::unique_ptr<infer1::IBuilderConfig> cfg{b->createBuilderConfig()};require(bool(cfg),"create config");
        std::unique_ptr<onnxparser::IParser> parser{onnxparser::createParser(*net,sample::gLogger.getLogger())};
        require(parser && parser->parseFromFile(options.model.c_str(),int(infer1::ILogger::Severity::kERROR)),"parse ONNX");
        require(net->getNbInputs()==1 && net->getNbOutputs()==1,"requires one input and one detection output");
        auto* original=net->getInput(0);auto model=original->getDimensions();
        // Legacy RPPRT strips the batch-one dimension while parsing ONNX.
        require((model.nbDims==3 || (model.nbDims==4 && model.d[0]==1)) &&
                model.d[model.nbDims-3]==3 && original->getType()==infer1::DataType::kFLOAT,"requires static FP32 CHW/NCHW batch-one model");
        volume(model);mh=model.d[model.nbDims-2];mw=model.d[model.nbDims-1];
        auto* raw=net->getOutput(0);auto head=raw->getDimensions();
        require((head.nbDims==2 || (head.nbDims==3 && head.d[0]==1)) &&
                head.d[head.nbDims-2]>4 && head.d[head.nbDims-1]>head.d[head.nbDims-2],"requires YOLOv8 [1,4+classes,N] output without NMS");
        volume(head);classes=head.d[head.nbDims-2]-4;anchors=head.d[head.nbDims-1];
        // Add visible NV12 planes; padded camera rows are packed on the Host before upload.
        auto* y=net->addInput("nv12_y",infer1::DataType::kUINT8,infer1::Dims{3,{1,h,w}});
        auto* uv=net->addInput("nv12_uv",infer1::DataType::kUINT8,infer1::Dims{3,{1,h/2,w}});
        require(y&&uv,"create NV12 planes");
        infer1::ITensor* planes[]={y,uv};YoloV8Nv12RgbPlugin color(options.full_range);
        auto* cvt=net->addPluginV2(planes,2,color);dtype(cvt,infer1::DataType::kUINT8);
        auto* rgb=cvt->getOutput(0);auto* feature=rgb;
        if(options.return_rgb) { rgb->setName("original_rgb");net->markOutput(*rgb); }
        // Preserve aspect ratio and center the resized image inside the static model dimensions.
        geometry=makeLetterboxGeometry(w,h,mw,mh);
        if(w!=mw || h!=mh) {
            require((size_t(w)*h+size_t(mw)*mh)*3 <= (size_t(20)<<20),
                    "letterbox input/output exceeds 20 MiB; this shape needs a tiled implementation");
            YoloV8Nv12LetterboxPlugin letterbox(mw,mh,geometry.resized_width,geometry.resized_height,geometry.left,geometry.top);
            auto* layer=net->addPluginV2(&feature,1,letterbox);dtype(layer,infer1::DataType::kUINT8);feature=layer->getOutput(0);
        }
        auto* cast=net->addIdentity(*feature);dtype(cast,infer1::DataType::kBF);
        static const float divisor=1.f/255;
        const infer1::Weights empty{infer1::DataType::kFLOAT,nullptr,0},scale{infer1::DataType::kFLOAT,&divisor,1};
        auto* norm=net->addScale(*cast->getOutput(0),infer1::ScaleMode::kUNIFORM,empty,scale,empty);dtype(norm,infer1::DataType::kBF);
        auto* reshape=net->addShuffle(*norm->getOutput(0));require(reshape,"reshape feature");reshape->setReshapeDimensions(model);feature=reshape->getOutput(0);
        // Feed normalized RGB into all original model consumers, then export an anchor-major BF16 head.
        int rewired=0;
        for(int i=0;i<net->getNbLayers();++i)for(int j=0;j<net->getLayer(i)->getNbInputs();++j)
            if(net->getLayer(i)->getInput(j)==original){net->getLayer(i)->setInput(j,*feature);++rewired;}
        require(rewired>0,"model input has no consumers");net->removeTensor(*original);net->unmarkOutput(*raw);
        auto* flat=net->addShuffle(*raw);require(flat,"reshape head");flat->setReshapeDimensions(infer1::Dims{2,{classes+4,anchors}});
        auto* transpose=net->addShuffle(*flat->getOutput(0));require(transpose,"transpose head");
        infer1::Permutation perm{};perm.order[0]=1;perm.order[1]=0;transpose->setFirstTranspose(perm);
        auto* bf=net->addIdentity(*transpose->getOutput(0));dtype(bf,infer1::DataType::kBF);
        bf->getOutput(0)->setName("row_detections");net->markOutput(*bf->getOutput(0));
        RppOnnxBuildConfig build_config(true,false);net->setConfigFile(build_config.path().c_str());
        b->setMaxBatchSize(1);cfg->setMaxWorkspaceSize(size_t(1)<<30);cfg->setFlag(infer1::BuilderFlag::kBF16);
        engine.reset(b->buildEngineWithConfig(*net,*cfg));require(bool(engine),"build NV12 + YOLO engine");
        context.reset(engine->createExecutionContext());require(bool(context),"create execution context");rt(rtStreamCreate(&stream));
        for(auto& event:events)rt(rtEventCreateWithFlags(&event,rtEventEnableTiming));
        bindings.resize(engine->getNbBindings());
        for(int i=0;i<engine->getNbBindings();++i) {
            const std::string name=engine->getBindingName(i);auto type=engine->getBindingDataType(i);
            size_t bytes=volume(engine->getBindingDimensions(i))*(type==infer1::DataType::kUINT8?1:2);
            require((name=="nv12_y"||name=="nv12_uv"||name=="original_rgb") ? type==infer1::DataType::kUINT8 :
                    name=="row_detections" && type==infer1::DataType::kBF,"unexpected engine binding/type");
            void* p=nullptr;rt(rtMalloc(&p,bytes));device.push_back(p);bindings[i]=p;
            if(name=="row_detections")raw_index=i;
            if(name=="original_rgb")rgb_index=i;
        }
        rt(rtHostAlloc(&host_input,size_t(w)*h*3/2,0));
        if(options.return_rgb)rt(rtHostAlloc(&host_rgb,size_t(w)*h*3,0));
        // Keep NMS outside this engine and submit it on the same stream as inference.
        nms=std::make_unique<yolov8_rpp_nms::Nms>(anchors,classes);
        nms->reset(); // Discard constructor defaults (YOLOv5 layout) before configuring YOLOv8.
        auto& a=nms->args();a.model.has_box_confidence=false;a.hints.family=yolov8_rpp_nms::NmsModelFamily::YoloV8;
        a.data_type=yolov8_rpp_nms::NmsDataType::BFloat16;a.output_format=yolov8_rpp_nms::NmsOutputFormat::BoxScores;
        a.class_agnostic=options.class_agnostic;a.score_threshold=options.score;a.iou_threshold=options.iou;
        a.geometry.policy=options.nms_policy=="performance"?yolov8_rpp_nms::NmsGeometryPolicy::Performance:
            options.nms_policy=="accuracy"?yolov8_rpp_nms::NmsGeometryPolicy::Accuracy:yolov8_rpp_nms::NmsGeometryPolicy::Balanced;
        nms->init();
        require(nms->plan().output_capacity>=uint32_t(options.max_detections),"max-detections exceeds resolved NMS capacity; choose another policy");
        std::cout<<"[NV12] source="<<w<<'x'<<h<<" model="<<mw<<'x'<<mh<<" anchors="<<anchors
                 <<" NMS candidates="<<nms->plan().candidate_capacity<<" SRAM="<<nms->plan().sram_workspace_bytes
                 <<" resize="<<(w==mw&&h==mh?"bypass":"letterbox")
                 <<" resized="<<geometry.resized_width<<'x'<<geometry.resized_height
                 <<" pad="<<geometry.left<<','<<geometry.top<<'\n';
        width=w;height=h;
    }
    /// Pack one Host NV12 frame, enqueue fused inference/NMS, and return owning source-space results.
    Result run(const Nv12Frame& f) {
        // Validate without any device work, including before shape-triggered rebuilds.
        const size_t packed_bytes=nv12PackedBytes(f);
        if(!engine || width!=f.width || height!=f.height)build(f.width,f.height);
        auto start=std::chrono::steady_clock::now();
        // Remove storage padding into pinned memory; device events exclude this Host packing step.
        packNv12(f,static_cast<uint8_t*>(host_input),packed_bytes);
        const size_t pixels=size_t(width)*height;
        rt(rtEventRecord(events[0],stream));
        rt(rtMemcpyAsync(bindings[engine->getBindingIndex("nv12_y")],host_input,pixels,rtMemcpyHostToDevice,stream));
        rt(rtMemcpyAsync(bindings[engine->getBindingIndex("nv12_uv")],static_cast<uint8_t*>(host_input)+pixels,pixels/2,rtMemcpyHostToDevice,stream));
        rt(rtEventRecord(events[1],stream));
        // This engine interval includes NV12 conversion, optional letterbox, normalization and YOLO.
        require(context->enqueue(1,bindings.data(),stream,nullptr),"enqueue fused model");
        rt(rtEventRecord(events[2],stream));
        // Stream ordering supplies the model dependency without a Host synchronization here.
        nms->record(bindings[raw_index],stream);
        rt(rtEventRecord(events[3],stream));
        if(options.return_rgb)rt(rtMemcpyAsync(host_rgb,bindings[rgb_index],pixels*3,rtMemcpyDeviceToHost,stream));
        // Download compact results and wait for completion before accessing Host output buffers.
        const auto& out=nms->outputs(stream,events[4]);
        require(out.count<=out.capacity,"invalid NMS count");Result result;result.width=width;result.height=height;result.geometry=geometry;
        auto elapsed=[&](int first,int last) {
            float ms=0;rt(rtEventElapsedTime(&ms,events[first],events[last]));
            require(std::isfinite(ms)&&ms>=0,"invalid device event interval");return double(ms);
        };
        result.timing={elapsed(0,1),elapsed(1,2),elapsed(2,3),elapsed(3,4),elapsed(0,4)};
        require(out.selected_detections || out.count==0,"missing NMS detections");
        // Undo padding and scale, clamp to the visible image, and discard invalid boxes.
        for(uint32_t i=0;i<out.count;++i) {
            const float* row=out.selected_detections+size_t(i)*6;
            for(int k=0;k<6;++k)require(std::isfinite(row[k]),"nonfinite NMS output");
            require(row[5]>=0 && row[5]<classes && row[5]==std::floor(row[5]),"invalid class ID");
            Detection d{int(row[5]),row[4],std::clamp((row[0]-geometry.left)/geometry.gain,0.f,float(width)),
                std::clamp((row[1]-geometry.top)/geometry.gain,0.f,float(height)),std::clamp((row[2]-geometry.left)/geometry.gain,0.f,float(width)),
                std::clamp((row[3]-geometry.top)/geometry.gain,0.f,float(height))};
            if(d.score>=options.score && d.x2>d.x1 && d.y2>d.y1)result.detections.push_back(d);
        }
        // Apply the public detection cap after deterministic descending-score ordering.
        std::stable_sort(result.detections.begin(),result.detections.end(),
            [](const Detection& a,const Detection& b){return a.score>b.score;});
        if(result.detections.size()>size_t(options.max_detections))result.detections.resize(options.max_detections);
        if(options.return_rgb)result.rgb.assign(static_cast<uint8_t*>(host_rgb),static_cast<uint8_t*>(host_rgb)+pixels*3);
        result.total_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();return result;
    }
};
/// Retain pipeline options without building a shape-specific engine.
Pipeline::Pipeline(const Options& o):impl_(new Impl(o)){}
/// Release the resources owned by this Pipeline object.
Pipeline::~Pipeline()=default;
/// Pack one Host NV12 frame, enqueue fused inference/NMS, and return owning source-space results.
Result Pipeline::run(const Nv12Frame& f) { try{return impl_->run(f);}catch(...){impl_->reset();throw;} }
}
