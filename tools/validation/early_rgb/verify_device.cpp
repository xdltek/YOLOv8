#include "yolo_pipeline.h"
#include "labels.h"
#include "logger.h"
#include "../../../demos/common/sdk_benchmark_config.h"
#include <rpp_runtime.h>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <tuple>

namespace {
/// Reject an invalid precondition with the supplied diagnostic.
void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
using Records=std::vector<std::tuple<int,int,int,int,int,float>>;
/// Build a sorted class/box/score representation for deterministic comparison.
Records records(const std::vector<Detection>& detections) {
    Records out;for(const auto& d:detections)out.emplace_back(d.class_id,d.box.x,d.box.y,d.box.width,d.box.height,d.confidence);
    std::sort(out.begin(),out.end());return out;
}
struct DeviceBuffer {
    void* data=nullptr;
    /// Initialize the owned buffer and allocate the requested memory domain when needed.
    explicit DeviceBuffer(size_t bytes){require(rtMalloc(&data,bytes)==rtSuccess,"Allocate reference feature buffer");}
    /// Release the resources owned by this DeviceBuffer object.
    ~DeviceBuffer(){if(data)rtFree(data);}
};
}
/// Compare early/after RGB and detections, including changed inputs and pipeline reinitialization.
int main(int argc,char** argv) {
    if(argc!=8){std::cerr<<"Usage: verify MODEL I420 WIDTH HEIGHT STORAGE_WIDTH STORAGE_HEIGHT FULL_RANGE\n";return 2;}
    try {
        const int w=std::stoi(argv[3]),h=std::stoi(argv[4]),sw=std::stoi(argv[5]),sh=std::stoi(argv[6]);
        require(w>0&&h>0&&w<=1920&&h<=1080&&sw>=w&&sh>=h&&sw<=1920&&sh<=1088&&sw%2==0&&sh%2==0,"Invalid test geometry");
        const size_t bytes=size_t(sw)*sh*3/2,rgbBytes=size_t(w)*h*3;
        std::vector<unsigned char> original(bytes);
        std::ifstream file(argv[2],std::ios::binary);require(bool(file.read(reinterpret_cast<char*>(original.data()),bytes)),"Read I420");
        yolo_demo::SdkBenchmarkConfig sdk;
        sample::gLogger.setReportableSeverity(infer1::ILogger::Severity::kERROR);
        YoloV8PipelineOptions opts;
        opts.model_path=argv[1];opts.execution_mode=ExecutionMode::FusedNetwork;opts.preprocess_backend=PreprocessBackend::RppNetwork;
        opts.network_preprocess.full_range=std::stoi(argv[7])!=0;
        YoloV8Pipeline early,after,baseline;
        auto earlyOpts=opts;earlyOpts.rgb_host_output=RgbHostOutput::Early;
        auto afterOpts=opts;afterOpts.rgb_host_output=RgbHostOutput::AfterGraph;
        const auto& labels=coco80_class_labels();
        require(early.init(earlyOpts,labels)&&after.init(afterOpts,labels)&&baseline.init(opts,labels),"Initialize pipelines");
        // Independent standalone conversion provides the same RPP RGB pixel reference.
        RppNetworkPreprocessor reference;
        auto pre=opts.network_preprocess;pre.export_rgb=true;
        const auto& config=early.runtimeConfig();
        require(reference.init(config.input_width,config.input_height,pre),"Initialize RGB reference");
        DeviceBuffer feature(size_t(config.input_width)*config.input_height*3*sizeof(uint16_t));
        std::vector<unsigned char> firstRgb;
        for(int frame=0;frame<4;++frame) {
            auto input=original;
            if(frame==1){std::fill(input.begin(),input.begin()+size_t(sw)*sh,pre.full_range?0:16);std::fill(input.begin()+size_t(sw)*sh,input.end(),128);}
            if(frame==3){require(early.init(earlyOpts,labels),"Reinitialize early pipeline");require(!early.rgbHostBuffer()&&early.rgbHostBytes()==0,"Invalidate old RGB after init");}
            std::vector<Detection> de,da,db;
            YoloV8StageTimes te,ta,tb;
            require(early.runI420(input.data(),input.size(),w,h,de,&te,sw,sh),"Run early");
            require(early.rgbHostBuffer()&&early.rgbHostBytes()==rgbBytes,"Early output size");
            std::vector<unsigned char> earlyRgb(early.rgbHostBuffer(),early.rgbHostBuffer()+rgbBytes);
            if(frame==0)firstRgb=earlyRgb;
            if(frame==1)require(firstRgb!=earlyRgb,"RGB must change with input");
            if(frame>=2)require(firstRgb==earlyRgb,"Restored frame RGB must match");
            require(after.runI420(input.data(),input.size(),w,h,da,&ta,sw,sh),"Run after");
            require(after.rgbHostBytes()==rgbBytes&&std::memcmp(earlyRgb.data(),after.rgbHostBuffer(),rgbBytes)==0,"Early/after RGB mismatch");
            require(baseline.runI420(input.data(),input.size(),w,h,db,&tb,sw,sh),"Run baseline");
            require(records(de)==records(da)&&records(de)==records(db),"Detection results changed");
            require(!baseline.rgbHostBuffer()&&baseline.rgbHostBytes()==0,"Baseline RGB must stay disabled");
            require(te.rgb_d2h_bytes==rgbBytes&&ta.rgb_d2h_bytes==rgbBytes&&tb.rgb_d2h_bytes==0&&
                    te.output_d2h_bytes==tb.output_d2h_bytes+rgbBytes&&ta.output_d2h_bytes==te.output_d2h_bytes,"Transfer byte accounting");
            PreprocessInput in;in.data=input.data();in.bytes=input.size();in.width=w;in.height=h;in.storage_width=sw;in.storage_height=sh;
            in.format=PreprocessInputFormat::YUV_I420;in.memory_type=PreprocessMemoryType::Host;
            LetterboxInfo geometry;
            require(reference.run(in,feature.data,geometry),"Run independent RGB reference");
            std::vector<unsigned char> expected(rgbBytes);
            require(reference.rgbBytes()==rgbBytes&&rtMemcpy(expected.data(),reference.rgbDeviceBuffer(),rgbBytes,rtMemcpyDeviceToHost)==rtSuccess,"Read reference RGB");
            require(earlyRgb==expected,"Independent RGB mismatch");
            std::cout<<"[PASS] frame="<<frame<<" pixels="<<rgbBytes<<" detections="<<de.size()<<" reinit="<<(frame==3)<<'\n';
        }
        std::cout<<"PASS: early/after/baseline detections; independent RGB; changed/restored inputs; reinit; byte counts\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
}
