#include "argparse/argparse.hpp"
#include "infer_main.h"
#include "demo_preprocess_options.h"
#include "labels.h"
#include "logger.h"
#include "yolo_pipeline.h"
#include "../common/sdk_benchmark_config.h"
#include "../common/explicit_driver_trace.h"
#include "visualization.h"
#include <opencv2/imgproc.hpp>
#include <filesystem>
#include <cctype>
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <tuple>

namespace {
using Clock = std::chrono::steady_clock;
using Records = std::vector<std::tuple<int,int,int,int,int,float>>;
/// Build a sorted class/box/score representation for deterministic comparison.
Records records(const std::vector<Detection>& detections) {
    Records result;
    for (const auto& d : detections)
        result.emplace_back(d.class_id,d.box.x,d.box.y,d.box.width,d.box.height,d.confidence);
    std::sort(result.begin(),result.end());
    return result;
}
struct Gate {
    std::mutex mutex;
    std::condition_variable cv;
    int ready=0, finished=0;
    bool start=false, cleanup=false;
    std::atomic<bool> stop{false};
};
struct Result {
    int frames=0;
    size_t detections=0;
    unsigned long long input_bytes=0, output_bytes=0;
    std::string error;
    Records reference;
    std::vector<Detection> final_detections;
    std::vector<unsigned char> rgb;
    std::vector<double> latency;
    Clock::time_point begin, end;
};
/// Convert an interval or elapsed timestamp to milliseconds.
double milliseconds(Clock::duration duration) {
    return std::chrono::duration<double,std::milli>(duration).count();
}
/// Select the requested percentile from sorted frame durations.
double percentile(std::vector<double> samples, double fraction) {
    std::sort(samples.begin(),samples.end());
    return samples.at(static_cast<size_t>(std::ceil(fraction*samples.size()))-1);
}
}

// Rendering is performed after all measured work has completed.
cv::Mat background(const cv::Mat& image,const std::vector<unsigned char>& yuv,
                   const Result& result,int w,int h,int sw,int sh,bool full) {
    if(!image.empty())return image.clone();
    if(!result.rgb.empty()) {
        const size_t plane=size_t(w)*h;
        std::vector<cv::Mat> planes;
        for(int c=2;c>=0;--c)
            planes.emplace_back(h,w,CV_8UC1,const_cast<unsigned char*>(result.rgb.data()+c*plane));
        cv::Mat bgr;cv::merge(planes,bgr);return bgr;
    }
    if(!full) {
        cv::Mat stored;
        cv::Mat raw(sh*3/2,sw,CV_8UC1,const_cast<unsigned char*>(yuv.data()));
        cv::cvtColor(raw,stored,cv::COLOR_YUV2BGR_I420);
        return stored(cv::Rect(0,0,w,h)).clone();
    }
    cv::Mat bgr(h,w,CV_8UC3);
    const size_t plane=size_t(sw)*sh;
    for(int y=0;y<h;++y)for(int x=0;x<w;++x) {
        const size_t uv=size_t(y/2)*(sw/2)+x/2;
        int Y=yuv[size_t(y)*sw+x],U=int(yuv[plane+uv])-128,V=int(yuv[plane+plane/4+uv])-128;
        bgr.at<cv::Vec3b>(y,x)=cv::Vec3b(cv::saturate_cast<unsigned char>(Y+((454*U+128)>>8)),
            cv::saturate_cast<unsigned char>(Y-((88*U+183*V+128)>>8)),
            cv::saturate_cast<unsigned char>(Y+((359*V+128)>>8)));
    }
    return bgr;
}
/// Add a channel suffix when multiple workers write separate output files.
std::string channelPath(const std::string& name,int channel,int channels) {
    if(channels==1)return name;
    std::filesystem::path path(name);
    return (path.parent_path()/(path.stem().string()+".channel_"+std::to_string(channel)+path.extension().string())).string();
}

/// Parse the shared CLI and run isolated channel pipelines with timed frame loops.
int runInferenceDemo(int argc, char** argv, const char* program, const char* input_format) {
    argparse::ArgumentParser args(program, "2.0", argparse::default_arguments::help);
    args.add_argument("-m","--model").required().help("One ONNX file used by every channel.");
    args.add_argument("-i","--input").required().help("One image or I420 frame shared read-only by every channel.");
    args.add_argument("--channels").default_value(1).scan<'i',int>();
    args.add_argument("-l","--loops","--loop").default_value(100).scan<'i',int>().help("Measured frames per channel.");
    args.add_argument("--warmup").default_value(20).scan<'i',int>();
    args.add_argument("--device").default_value(0).scan<'i',int>();
    args.add_argument("--input-format").default_value(std::string(input_format)).help("auto, image or i420; auto recognizes .yuv/.i420 extensions.");
    args.add_argument("--yuv-width").default_value(0).scan<'i',int>();
    args.add_argument("--yuv-height").default_value(0).scan<'i',int>();
    args.add_argument("--yuv-storage-width").default_value(0).scan<'i',int>();
    args.add_argument("--yuv-storage-height").default_value(0).scan<'i',int>();
    args.add_argument("--verify-results").default_value(false).implicit_value(true)
        .help("Compare sorted boxes/classes/scores on every frame and across channels.");
    args.add_argument("--csv").default_value(std::string("")).help("Per-frame timing CSV with channel IDs.");
    args.add_argument("--summary-csv").default_value(std::string("")).help("Per-channel statistics CSV.");
    args.add_argument("--output-dir").default_value(std::string("")).help("Save the last detection image of every channel.");
    args.add_argument("-o","--output").default_value(std::string("")).help("Single-channel result image path.");
    args.add_argument("--detections-output").default_value(std::string("")).help("Last-frame detection CSV with channel IDs.");
    args.add_argument("--rgb-output").default_value(std::string("")).help("Raw RPP RGB CHW; requires I420 and early/after D2H.");
    args.add_argument("--rgb-d2h").default_value(std::string("none")).help("none, early or after; default none.");
    args.add_argument("--nms").default_value(std::string("classic")).help("classic, performance, balanced or accuracy.");
    args.add_argument("--class-agnostic").default_value(std::string("on"));
    args.add_argument("--score").default_value(0.25f).scan<'g',float>();
    args.add_argument("--iou").default_value(0.45f).scan<'g',float>();
    args.add_argument("--trace").default_value(std::string("on")).help("on/off; default on. Disable for performance measurements.");
    args.add_argument("--trace-dir").default_value(std::string("/tmp/rpp"));
    add_preprocess_arguments(args,"fused-network","rpp-network");
    try {
        args.parse_args(argc,argv);
        const int channels=args.get<int>("--channels"), loops=args.get<int>("--loops");
        const int warmup=args.get<int>("--warmup"), device=args.get<int>("--device");
        const bool verify=args.get<bool>("--verify-results");
        auto format=args.get<std::string>("--input-format");
        if(format=="auto") {
            auto ext=std::filesystem::path(args.get<std::string>("--input")).extension().string();
            std::transform(ext.begin(),ext.end(),ext.begin(),[](unsigned char c){return char(std::tolower(c));});
            format=(ext==".yuv"||ext==".i420") ? "i420" : "image";
        }
        if(format=="rgb")format="image";
        if (channels<1 || channels>64 || loops<1 || warmup<0 || device<0)
            throw std::runtime_error("channels must be 1..64; loops positive, warmup nonnegative; device nonnegative");
        if (format!="image" && format!="i420") throw std::runtime_error("input-format must be auto, image or i420");
        YoloV8PipelineOptions options;
        options.model_path=args.get<std::string>("--model");
        if(!std::filesystem::is_regular_file(options.model_path))throw std::runtime_error("Cannot read model: "+options.model_path);
        if (!configure_preprocess(args,options)) return 1;
        if (!options.export_ir_dir.empty() && channels!=1) throw std::runtime_error("Graph IR export requires --channels 1");
        const auto nms=args.get<std::string>("--nms");
        if(nms=="classic")options.yolo_nms=YoloNmsImplementation::Classic;
        else if(nms=="performance")options.yolo_nms=YoloNmsImplementation::Performance;
        else if(nms=="balanced")options.yolo_nms=YoloNmsImplementation::Balanced;
        else if(nms=="accuracy")options.yolo_nms=YoloNmsImplementation::Accuracy;
        else throw std::runtime_error("Unknown NMS policy");
        if(nms!="classic") {
#ifndef YOLO_ENABLE_YOLO_NMS
            throw std::runtime_error("New NMS requires a matching SDK and -DYOLO_ENABLE_YOLO_NMS=ON");
#endif
            if(options.execution_mode!=ExecutionMode::FusedNetwork)throw std::runtime_error("New NMS requires fused-network");
            if(options.config.nms_topk_limit!=512)throw std::runtime_error("nms-topk configures classic only");
        }
        const auto agnostic=args.get<std::string>("--class-agnostic");
        if(agnostic!="on"&&agnostic!="off")throw std::runtime_error("class-agnostic must be on/off");
        options.config.agnostic=agnostic=="on";
        options.config.score_threshold=args.get<float>("--score");options.config.nms_threshold=args.get<float>("--iou");
        if(!std::isfinite(options.config.score_threshold)||options.config.score_threshold<=0||options.config.score_threshold>=1||
           !std::isfinite(options.config.nms_threshold)||options.config.nms_threshold<=0||options.config.nms_threshold>=1)
            throw std::runtime_error("score/iou must be strictly between zero and one");
        const auto transfer=args.get<std::string>("--rgb-d2h");
        if(transfer!="none"&&transfer!="early"&&transfer!="after")throw std::runtime_error("rgb-d2h must be none, early or after");
        if(transfer!="none") {
            if(format!="i420"||options.execution_mode!=ExecutionMode::FusedNetwork)throw std::runtime_error("RGB D2H requires I420 and fused-network");
            options.rgb_host_output=transfer=="early"?RgbHostOutput::Early:RgbHostOutput::AfterGraph;
        }
        if(!args.get<std::string>("--rgb-output").empty()&&transfer=="none")throw std::runtime_error("rgb-output requires early/after RGB D2H");
        const auto traceMode=args.get<std::string>("--trace");
        if(traceMode!="on"&&traceMode!="off")throw std::runtime_error("trace must be on/off");
        if(args.get<std::string>("--trace-dir").empty())throw std::runtime_error("trace-dir must not be empty");
        const auto output=args.get<std::string>("--output"),outputDir=args.get<std::string>("--output-dir");
        if(!output.empty()&&(channels!=1||!outputDir.empty()))throw std::runtime_error("output requires one channel and cannot be combined with output-dir");
        if(!outputDir.empty())std::filesystem::create_directories(outputDir);
        if (options.execution_mode==ExecutionMode::FusedNetwork && options.preprocess_backend!=PreprocessBackend::RppNetwork)
            throw std::runtime_error("fused-network requires --preprocess-backend rpp-network");
        cv::Mat image;
        std::vector<unsigned char> yuv;
        const int w=args.get<int>("--yuv-width"),h=args.get<int>("--yuv-height");
        const int sw=args.get<int>("--yuv-storage-width") ? args.get<int>("--yuv-storage-width") : w;
        const int sh=args.get<int>("--yuv-storage-height") ? args.get<int>("--yuv-storage-height") : h;
        if (format=="image") {
            image=cv::imread(args.get<std::string>("--input"),cv::IMREAD_COLOR);
            if (image.empty()) throw std::runtime_error("cannot read image");
        } else {
            if (w<=0 || h<=0 || sw<w || sh<h || sw>8191 || sh>65535 || (sw%2) || (sh%2))
                throw std::runtime_error("invalid I420 visible/storage dimensions");
            if(transfer!="none" && (w>1920||h>1080||sw>1920||sh>1088))
                throw std::runtime_error("Complete RPP RGB D2H supports visible <=1920x1080 and storage <=1920x1088");
            const size_t bytes=size_t(sw)*sh*3/2;
            std::ifstream input(args.get<std::string>("--input"),std::ios::binary|std::ios::ate);
            if (!input || input.tellg()<static_cast<std::streamoff>(bytes))
                throw std::runtime_error("I420 input must contain one complete storage-sized frame");
            yuv.resize(bytes);input.seekg(0);
            if (!input.read(reinterpret_cast<char*>(yuv.data()),bytes)) throw std::runtime_error("cannot read I420 frame");
        }
        std::ofstream csv;
        const auto csv_path=args.get<std::string>("--summary-csv");
        if (!csv_path.empty()) {
            csv.open(csv_path);
            if (!csv) throw std::runtime_error("cannot open summary CSV");
        }
        // Set the process-wide SDK environment before any RPP worker starts.
        yolo_demo::SdkBenchmarkConfig sdk_config;
        yolo_demo::TraceRuntimeCleanup runtimeCleanup;
        yolo_demo::ExplicitDriverTrace trace;
        if(traceMode=="on") {
            runtimeCleanup.arm();
            trace.start(args.get<std::string>("--trace-dir"),"yolov8",device);
        } else std::cout<<"[TRACE] disabled; automatic trace disabled in private SDK config\n";
        sample::gLogger.setReportableSeverity(infer1::ILogger::Severity::kERROR);
        // Avoid nested OpenCV CPU pools; each lane runs on its own std::thread.
        cv::setNumThreads(1);
        std::cout<<"[MULTI] channels="<<channels<<" loops_per_channel="<<loops
                 <<" warmup_per_channel="<<warmup<<" device="<<device
                 <<" full_pipeline_including_h2d_d2h=true"<<std::endl;
        const auto labels=coco80_class_labels();
        Gate gate;
        std::mutex startup;
        std::vector<Result> results(channels);
        std::vector<std::thread> threads;
        auto worker=[&](int channel) {
            auto& result=results[channel];
            // All RPP objects, including destruction, stay on this worker.
            std::unique_ptr<YoloV8Pipeline> pipeline;
            std::vector<Detection> detections;
            auto run=[&](YoloV8StageTimes* times=nullptr) {
                return format=="image" ? pipeline->runRgb(image,detections,times) :
                    pipeline->runI420(yuv.data(),yuv.size(),w,h,detections,times,sw,sh);
            };
            try {
                // SDK parser/build and lazy first-frame construction are serialized.
                std::lock_guard<std::mutex> lock(startup);
                if (gate.stop.load()) throw std::runtime_error("startup cancelled by another channel");
                if (rtSetDevice(device)!=rtSuccess) throw std::runtime_error("rtSetDevice failed");
                pipeline=std::make_unique<YoloV8Pipeline>();
                if (!pipeline->init(options,labels)) throw std::runtime_error("pipeline init failed");
                // Always perform lazy build/capture outside measurement, even with zero warmup.
                if(!run())throw std::runtime_error("initial inference failed");
                result.reference=records(detections);
                for (int i=0;i<warmup;++i) {
                    if (!run()) throw std::runtime_error("warmup inference failed");
                    if (verify && result.reference!=records(detections))
                        throw std::runtime_error("warmup results changed");
                }
                result.detections=detections.size();
                result.latency.reserve(loops);
            } catch (const std::exception& e) { result.error=e.what();gate.stop=true; }
            {
                std::unique_lock<std::mutex> lock(gate.mutex);
                ++gate.ready;gate.cv.notify_all();
                gate.cv.wait(lock,[&]{return gate.start;});
            }
            result.begin=Clock::now();
            try {
                for (int frame=0;frame<loops && !gate.stop.load();++frame) {
                    const auto begin=Clock::now();
                    YoloV8StageTimes timing;
                    if (!run(&timing)) throw std::runtime_error("measured inference failed");
                    result.latency.push_back(milliseconds(Clock::now()-begin));
                    if (verify && records(detections)!=result.reference)
                        throw std::runtime_error("measured results differ from warmup");
                    result.input_bytes+=timing.input_h2d_bytes;
                    result.output_bytes+=timing.output_d2h_bytes;
                    result.detections=detections.size();++result.frames;
                }
            } catch (const std::exception& e) { result.error=e.what();gate.stop=true; }
            result.end=Clock::now();
            // Last-frame metadata and output copies are excluded from timing.
            try { result.final_detections=std::move(detections); }
            catch(const std::exception& e){result.error=e.what();gate.stop=true;}
            {
                std::unique_lock<std::mutex> lock(gate.mutex);
                ++gate.finished;gate.cv.notify_all();
                // A completed lane keeps its engine until all measured work ends.
                gate.cv.wait(lock,[&]{return gate.cleanup;});
            }
            // Avoid concurrent SDK teardown; measurement has already ended.
            std::lock_guard<std::mutex> lock(startup);
            try {
                if(result.error.empty() && pipeline && transfer!="none" &&
                   (!output.empty()||!outputDir.empty()||!args.get<std::string>("--rgb-output").empty())) {
                    const auto* data=pipeline->rgbHostBuffer();const auto bytes=pipeline->rgbHostBytes();
                    if(!data||bytes!=size_t(w)*h*3)throw std::runtime_error("Missing completed RPP RGB output");
                    result.rgb.assign(data,data+bytes);
                }
            } catch(const std::exception& e){result.error=e.what();}
            pipeline.reset();
        };
        try {
            for (int i=0;i<channels;++i) threads.emplace_back(worker,i);
        } catch (...) {
            {std::lock_guard<std::mutex> lock(gate.mutex);gate.stop=true;gate.start=gate.cleanup=true;}
            gate.cv.notify_all();
            for (auto& thread:threads) thread.join();
            throw;
        }
        Clock::time_point begin;
        {
            std::unique_lock<std::mutex> lock(gate.mutex);
            gate.cv.wait(lock,[&]{return gate.ready==channels;});
            begin=Clock::now();gate.start=true;gate.cv.notify_all();
            gate.cv.wait(lock,[&]{return gate.finished==channels;});
            gate.cleanup=true;gate.cv.notify_all();
        }
        for (auto& thread:threads) thread.join();
        for (int i=0;i<channels;++i) {
            if (!results[i].error.empty()) throw std::runtime_error("channel "+std::to_string(i)+": "+results[i].error);
        }
        for (int i=0;i<channels;++i) {
            if (results[i].frames!=loops) throw std::runtime_error("incomplete measured channel");
            if (verify && results[i].reference!=results[0].reference)
                throw std::runtime_error("results differ across channels");
        }
        auto end=results[0].end;
        for (const auto& result:results) end=std::max(end,result.end);
        const double elapsed=milliseconds(end-begin);
        std::cout<<std::fixed<<std::setprecision(3);
        if (csv.is_open()) csv<<"channel,frames,detections,mean_ms,p50_ms,p95_ms,wall_ms,fps,h2d_bytes,d2h_bytes\n"<<std::fixed<<std::setprecision(6);
        for (int i=0;i<channels;++i) {
            const auto& result=results[i];double total=0;
            for (double value:result.latency) total+=value;
            const double wall=milliseconds(result.end-result.begin),mean=total/result.frames;
            const double p50=percentile(result.latency,.50),p95=percentile(result.latency,.95);
            std::cout<<"channel="<<i<<" frames="<<result.frames<<" detections="<<result.detections
                     <<" h2d_bytes="<<result.input_bytes<<" d2h_bytes="<<result.output_bytes
                     <<" mean_ms="<<mean<<" p50_ms="<<p50<<" p95_ms="<<p95<<" fps="<<1000*result.frames/wall<<'\n';
            if (csv.is_open()) csv<<i<<','<<result.frames<<','<<result.detections<<','<<mean<<','<<p50<<','<<p95<<','<<wall<<','<<1000*result.frames/wall<<','<<result.input_bytes<<','<<result.output_bytes<<'\n';
        }
        if (csv.is_open()) { csv.flush();if (!csv) throw std::runtime_error("summary CSV write failed"); }
        const auto frames=static_cast<unsigned long long>(channels)*loops;
        std::cout<<"TOTAL channels="<<channels<<" frames="<<frames<<" wall_ms="<<elapsed
                 <<" aggregate_fps="<<1000.0*frames/elapsed<<" verify="<<(verify?"PASS":"off")<<'\n';
        const auto timingPath=args.get<std::string>("--csv");
        if(!timingPath.empty()) {
            std::ofstream file(timingPath);file<<"channel,frame,full_pipeline_ms\n"<<std::setprecision(12);
            for(int c=0;c<channels;++c)for(size_t f=0;f<results[c].latency.size();++f)file<<c<<','<<f<<','<<results[c].latency[f]<<'\n';
            file.flush();if(!file)throw std::runtime_error("Cannot save timing CSV");
        }
        const auto detectionPath=args.get<std::string>("--detections-output");
        if(!detectionPath.empty()) {
            std::ofstream file(detectionPath);file<<"channel,class_id,score,x,y,width,height\n"<<std::setprecision(9);
            for(int c=0;c<channels;++c)for(const auto& d:results[c].final_detections)
                file<<c<<','<<d.class_id<<','<<d.confidence<<','<<d.box.x<<','<<d.box.y<<','<<d.box.width<<','<<d.box.height<<'\n';
            file.flush();if(!file)throw std::runtime_error("Cannot save detection CSV");
        }
        for(int c=0;c<channels;++c) {
            const auto raw=args.get<std::string>("--rgb-output");
            if(!raw.empty()) {
                const auto path=channelPath(raw,c,channels);
                std::ofstream file(path,std::ios::binary);
                file.write(reinterpret_cast<const char*>(results[c].rgb.data()),results[c].rgb.size());
                file.flush();if(!file)throw std::runtime_error("Cannot save RGB output: "+path);
            }
            const auto path=outputDir.empty()?output:(std::filesystem::path(outputDir)/("channel_"+std::to_string(c)+".jpg")).string();
            if(!path.empty()) {
                auto rendered=background(image,yuv,results[c],w,h,sw,sh,options.network_preprocess.full_range);
                draw_detections(rendered,results[c].final_detections,labels);
                if(!save_detection_image(path,rendered))throw std::runtime_error("Cannot save result image: "+path);
                std::cout<<"[RESULT] channel="<<c<<" image="<<path<<" background="<<(format=="image"?"input image":transfer=="none"?"CPU I420 conversion":"RPP RGB")<<'\n';
            }
        }
        return 0;
    } catch (const std::exception& e) {std::cerr<<"YOLOV8 FAIL: "<<e.what()<<'\n';return 1;}
}
