#include "yolo_pipeline.h"
#include "labels.h"
#include "logger.h"
#include "../../../demos/common/sdk_benchmark_config.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace {
/// Reject an invalid precondition with the supplied diagnostic.
void require(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
/// Build a stable key from the fields that determine equivalence.
auto key(const Detection& d) {
    return std::make_tuple(d.class_id,d.box.x,d.box.y,d.box.width,d.box.height,d.confidence);
}
/// Order detections by the exact comparison key.
void sort(std::vector<Detection>& records) {
    std::sort(records.begin(),records.end(),[](const Detection& a,const Detection& b){return key(a)<key(b);});
}
}
/// Check model execution and fixed-input repeatability for the selected optimization mode.
int main(int argc,char** argv) {
    try {
        require(argc==8 || (argc==10 && std::string(argv[8])=="--export-ir-dir"),
                "usage: model image width height rgb|i420 fused-network|separate on|off [--export-ir-dir DIR]");
        const int w=std::stoi(argv[3]),h=std::stoi(argv[4]);
        const std::string format=argv[5],execution=argv[6],opt=argv[7];
        require(w>0 && h>0,"invalid image size");
        require(format=="rgb" || (format=="i420" && w%2==0 && h%2==0),"invalid format or I420 size");
        require(execution=="fused-network" || execution=="separate","invalid execution");
        require(opt=="on" || opt=="off","invalid opt");
        yolo_demo::SdkBenchmarkConfig sdk_config;
        sample::gLogger.setReportableSeverity(infer1::ILogger::Severity::kERROR);
        cv::setNumThreads(1);
        YoloV8PipelineOptions options;
        options.model_path=argv[1];options.onnx_opt=opt=="on";
        options.preprocess_backend=PreprocessBackend::RppNetwork;
        options.execution_mode=execution=="fused-network"?ExecutionMode::FusedNetwork:ExecutionMode::Separate;
        if (argc==10) options.export_ir_dir=argv[9];
        YoloV8Pipeline pipeline;
        require(pipeline.init(options,coco80_class_labels()),"pipeline init");
        auto source=cv::imread(argv[2]);require(!source.empty(),"image read");
        cv::Mat resized;cv::resize(source,resized,cv::Size(w,h));
        for (int frame=0;frame<3;++frame) {
            cv::Mat image=resized.clone();
            if (frame==1) image.setTo(cv::Scalar(0,0,0));
            if (frame==2) cv::flip(resized,image,1);
            cv::Mat yuv;
            if (format=="i420") cv::cvtColor(image,yuv,cv::COLOR_BGR2YUV_I420);
            auto run=[&](std::vector<Detection>& detections) {
                return format=="rgb"?pipeline.runRgb(image,detections):
                    pipeline.runI420(yuv.data,yuv.total(),w,h,detections);
            };
            std::vector<Detection> first,second;
            require(run(first) && run(second),"inference");sort(first);sort(second);
            require(first.size()==second.size(),"unstable detection count");
            for (size_t i=0;i<first.size();++i) require(key(first[i])==key(second[i]),"unstable detection records");
            std::cout<<"DETECTIONS {\"frame\":"<<frame<<",\"records\":[";
            for (size_t i=0;i<first.size();++i) {
                const auto& d=first[i];
                require(d.class_id>=0 && d.class_id<80 && std::isfinite(d.confidence) &&
                        d.confidence>=0 && d.confidence<=1 && d.box.width>=0 && d.box.height>=0,
                        "invalid detection record");
                if (i) std::cout<<',';
                std::cout<<"{\"class_id\":"<<d.class_id<<",\"box\":["<<d.box.x<<','<<d.box.y<<','
                         <<d.box.width<<','<<d.box.height<<"],\"score\":"
                         <<std::setprecision(std::numeric_limits<float>::max_digits10)<<d.confidence<<'}';
            }
            std::cout<<"]}"<<std::endl;
        }
        require(pipeline.init(options,coco80_class_labels()),"cold reinit");
        std::cout<<"ALL ONNX OPT DEVICE CHECKS PASSED"<<std::endl;
        return 0;
    } catch (const std::exception& e) {std::cerr<<"FAIL: "<<e.what()<<std::endl;return 1;}
}
