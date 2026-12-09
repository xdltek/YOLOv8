// Pipeline benchmark: preloaded inputs, explicit warmup, per-frame host timings.
#include "yolo_pipeline.h"
#include "labels.h"
#include "logger.h"
#include "perf_trace_session.h"
#include <cstdlib>
#include <opencv2/imgcodecs.hpp>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

/// Check independent pixel references, packed layouts and preprocessing geometry.
int main(int argc,char** argv) {
    try {
        if(argc<12 || argc>14) throw std::runtime_error("usage: benchmark model kind input width height backend resize loops warmup output.csv label [execution-mode [resize-impl]]");
        std::string kind=argv[2], backend=argv[6], resize=argv[7];
        int w=std::stoi(argv[4]),h=std::stoi(argv[5]),loops=std::stoi(argv[8]),warm=std::stoi(argv[9]);
        // argv[11] is a run label retained in stdout for auditability.
        if(w<=0 || h<=0 || loops<=0 || warm<1 || (kind!="rgb" && kind!="yuv")) throw std::runtime_error("invalid benchmark arguments");
        sample::gLogger.setReportableSeverity(infer1::ILogger::Severity::kERROR);
        cv::Mat image;
        std::vector<unsigned char> yuv;
        if(kind=="rgb") {
            image=cv::imread(argv[3]);
            if(image.empty() || image.cols!=w || image.rows!=h) throw std::runtime_error("RGB shape mismatch");
        } else {
            yuv.resize(size_t(w)*h*3/2);
            std::ifstream file(argv[3],std::ios::binary);
            if(!file.read(reinterpret_cast<char*>(yuv.data()),yuv.size())) throw std::runtime_error("cannot read I420");
        }
        YoloV8PipelineOptions options;options.model_path=argv[1];
        options.preprocess_backend=backend=="fused"?PreprocessBackend::FusedKernel:PreprocessBackend::RppNetwork;
        options.network_preprocess.resize_mode=resize=="linear"?infer1::ResizeMode::kLINEAR:infer1::ResizeMode::kNEAREST;
        if(argc>=13) {
            std::string execution=argv[12];if(execution!="separate"&&execution!="fused-network")throw std::runtime_error("invalid execution mode");
            options.execution_mode=execution=="fused-network"?ExecutionMode::FusedNetwork:ExecutionMode::Separate;
        }
        if(argc==14) {
            std::string impl=argv[13];
            if(impl!="auto" && impl!="sdk" && impl!="plugin")throw std::runtime_error("invalid resize implementation");
            options.network_preprocess.resize_impl=impl=="auto"?ResizeImplementation::Auto:
                (impl=="sdk"?ResizeImplementation::Sdk:ResizeImplementation::Plugin);
        }
        YoloV8Pipeline pipeline; // Outlives the driver trace session.
        // Start before graph construction so device profiling can instrument it.
        // Only yolov8_measured_frame scopes belong to the measured window.
        const char* trace_dir=std::getenv("YOLO_TRACE_DIR");
        PerfTraceSession trace("yolov8_benchmark",trace_dir && *trace_dir,trace_dir);
        if(trace_dir && *trace_dir && (!trace.active() || !trace.enableDriverTrace(0)))
            throw std::runtime_error("requested host/device trace unavailable");
        if(!pipeline.init(options,coco80_class_labels())) throw std::runtime_error("pipeline init failed");
        std::vector<Detection> detections;
        auto run=[&](YoloV8StageTimes* times) {
            return kind=="rgb"?pipeline.runRgb(image,detections,times):
                pipeline.runI420(yuv.data(),yuv.size(),w,h,detections,times);
        };
        for(int i=0;i<warm;++i) if(!run(nullptr)) throw std::runtime_error("warmup failed");
        std::ofstream csv(argv[10]);
        if(!csv) throw std::runtime_error("cannot write samples");
        csv<<"frame,h2d_ms,preprocess_ms,inference_ms,postprocess_ms,compute_ms,wall_ms,detections\n"<<std::fixed<<std::setprecision(6);
        for(int i=0;i<loops;++i) {
            PERF_SCOPE_CATE("yolov8_measured_frame", "benchmark");
            YoloV8StageTimes t;
            auto start=std::chrono::steady_clock::now();
            if(!run(&t)) throw std::runtime_error("measured run failed");
            double wall=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            csv<<i<<','<<t.input_h2d_ms<<','<<t.preprocess_ms<<','<<t.inference_ms<<','<<t.postprocess_ms<<','
               <<t.end_to_end_ms<<','<<wall<<','<<detections.size()<<'\n';
        }
        if(!csv) throw std::runtime_error("sample write failed");
        std::cout<<"BENCHMARK PASS "<<argv[11]<<" measured="<<loops<<" warmup="<<warm<<'\n';
        return 0;
    } catch(const std::exception& error) { std::cerr<<"BENCHMARK FAIL "<<error.what()<<'\n';return 1; }
}
