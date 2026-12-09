#include "nv12_pipeline.h"
#include "../common/sdk_benchmark_config.h"
#include "../common/explicit_driver_trace.h"
#include "argparse/argparse.hpp"
#include <rpp_runtime.h>
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <memory>
#include <stdexcept>

/// Validate file/storage arguments, run warmup/measured NV12 frames, and save requested results.
int main(int argc,char** argv) {
    argparse::ArgumentParser args("yolov8_nv12_demo");
    args.add_argument("-m","--model").required();args.add_argument("-i","--input").required();
    args.add_argument("--width").required().scan<'i',int>();args.add_argument("--height").required().scan<'i',int>();
    args.add_argument("--y-stride").default_value(0).scan<'i',int>();
    args.add_argument("--uv-stride").default_value(0).scan<'i',int>();
    args.add_argument("--storage-height").default_value(0).scan<'i',int>();
    args.add_argument("--uv-offset").default_value(size_t(0)).scan<'u',size_t>();
    args.add_argument("--score").default_value(0.25f).scan<'g',float>();
    args.add_argument("--iou").default_value(0.45f).scan<'g',float>();
    args.add_argument("--max-detections").default_value(300).scan<'i',int>();
    args.add_argument("--nms-policy").default_value(std::string("balanced"));
    args.add_argument("--class-agnostic").default_value(std::string("off"));
    args.add_argument("--yuv-range").default_value(std::string("limited"));
    args.add_argument("--rgb-output").default_value(std::string("on"));
    args.add_argument("--sdk-perf").default_value(std::string("off"))
        .help("on: honor SDK rpp_syscfg.ini automatic perf; off: use private trace-disabled config");
    args.add_argument("--loops").default_value(10).scan<'i',int>();
    args.add_argument("--warmup").default_value(1).scan<'i',int>();
    args.add_argument("--device").default_value(0).scan<'i',int>();
    args.add_argument("--output-dir").default_value(std::string(""));
    args.add_argument("--csv").default_value(std::string(""));
    try {
        args.parse_args(argc,argv);
        const int w=args.get<int>("--width"),h=args.get<int>("--height");
        if(w<64||w>8190||h<2||h>8192||(w&1)||(h&1))throw std::runtime_error("invalid even NV12 dimensions");
        const int ys=args.get<int>("--y-stride")?args.get<int>("--y-stride"):w;
        const int us=args.get<int>("--uv-stride")?args.get<int>("--uv-stride"):w;
        const int sh=args.get<int>("--storage-height")?args.get<int>("--storage-height"):h;
        if(ys<w||us<w||sh<h||sh>8192||(sh&1)||ys>65536||us>65536)throw std::runtime_error("invalid NV12 storage layout");
        const size_t yextent=size_t(ys)*sh;
        const size_t uv_offset=args.get<size_t>("--uv-offset")?args.get<size_t>("--uv-offset"):yextent;
        if(uv_offset<yextent || uv_offset>size_t(1)<<30)throw std::runtime_error("invalid UV offset");
        const size_t bytes=uv_offset+size_t(us)*sh/2;
        std::ifstream input(args.get<std::string>("--input"),std::ios::binary|std::ios::ate);
        if(!input || input.tellg()<std::streamoff(bytes))throw std::runtime_error("input does not contain a complete storage-sized NV12 frame");
        std::vector<uint8_t> data(bytes);input.seekg(0);input.read(reinterpret_cast<char*>(data.data()),bytes);
        if(!input)throw std::runtime_error("read NV12 failed");
        yolov8_nv12::Nv12Frame frame{data.data(),data.data()+uv_offset,yextent,bytes-uv_offset,w,h,ys,us};
        yolov8_nv12::Options options;options.model=args.get<std::string>("--model");
        options.score=args.get<float>("--score");options.iou=args.get<float>("--iou");
        options.max_detections=args.get<int>("--max-detections");options.nms_policy=args.get<std::string>("--nms-policy");
        auto toggle=[](const std::string& s){if(s!="on"&&s!="off")throw std::runtime_error("expected on/off");return s=="on";};
        options.class_agnostic=toggle(args.get<std::string>("--class-agnostic"));options.return_rgb=toggle(args.get<std::string>("--rgb-output"));
        const auto range=args.get<std::string>("--yuv-range");
        if(range!="limited"&&range!="full")throw std::runtime_error("expected limited/full");options.full_range=range=="full";
        int loops=args.get<int>("--loops"),warmup=args.get<int>("--warmup");
        if(loops<1||warmup<0)throw std::runtime_error("invalid loops/warmup");
        const auto output_dir=args.get<std::string>("--output-dir");
        if(!output_dir.empty() && std::filesystem::exists(output_dir))throw std::runtime_error("output-dir must not exist");
        const bool sdk_perf=toggle(args.get<std::string>("--sdk-perf"));
        std::unique_ptr<yolo_demo::SdkBenchmarkConfig> private_config;
        if(!sdk_perf)private_config=std::make_unique<yolo_demo::SdkBenchmarkConfig>();
        else std::cout<<"[SDK PERF] honoring "<<(std::getenv("RPP_CFG_FILE")?std::getenv("RPP_CFG_FILE"):"/usr/local/rpp/etc/rpp_syscfg.ini")<<'\n';
        // Automatic perf installs a driver atexit hook. Release Runtime modules first.
        yolo_demo::TraceRuntimeCleanup runtime_cleanup;
        if(sdk_perf)runtime_cleanup.arm();
        const int device=args.get<int>("--device");
        if(device<0 || rtSetDevice(device)!=rtSuccess)throw std::runtime_error("cannot select RPP device");
        yolov8_nv12::Pipeline pipeline(options);
        // First execution builds/captures the model and counts as the first warmup.
        // With --warmup 0 this unavoidable setup frame is reported separately.
        yolov8_nv12::Result result=pipeline.run(frame);
        for(int i=1;i<warmup;++i)result=pipeline.run(frame);
        std::vector<double> timings;
        std::vector<yolov8_nv12::StageTimes> stages;
        // Measure steady-state frames; setup and warmup are excluded from these samples.
        for(int i=0;i<loops;++i) {
            auto start=std::chrono::steady_clock::now();result=pipeline.run(frame);
            timings.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
            stages.push_back(result.timing);
        }
        double sum=0;for(auto t:timings)sum+=t;
        std::cout<<"[RESULT] warmup_frames="<<warmup<<" measured_frames="<<timings.size()<<" setup_frames="<<(warmup==0?1:0)
                 <<" detections="<<result.detections.size()<<" rgb_bytes="<<result.rgb.size()
                 <<" mean_ms="<<sum/loops<<" fps="<<1000*loops/sum<<'\n';
        yolov8_nv12::StageTimes mean;
        for(const auto& t:stages) {
            mean.h2d_ms+=t.h2d_ms/loops;mean.fused_engine_ms+=t.fused_engine_ms/loops;
            mean.nms_ms+=t.nms_ms/loops;mean.d2h_ms+=t.d2h_ms/loops;mean.device_span_ms+=t.device_span_ms/loops;
        }
        std::cout<<std::fixed<<std::setprecision(6)
                 <<"[TIMING] end_to_end_ms="<<sum/loops<<" h2d_ms="<<mean.h2d_ms
                 <<" fused_engine_ms="<<mean.fused_engine_ms<<" nms_ms="<<mean.nms_ms
                 <<" d2h_ms="<<mean.d2h_ms<<'\n'
                 <<"[TIMING SCOPE] pure inference = fused engine (preprocess + YOLO + output layout); "
                   "excludes boundary H2D/D2H and NMS. Event instrumentation adds overhead.\n";
        const auto csv=args.get<std::string>("--csv");
        if(!csv.empty()) {
            std::ofstream f(csv);f<<std::setprecision(10);
            f<<"frame,full_pipeline_ms,h2d_ms,fused_engine_ms,nms_ms,d2h_ms,device_span_ms,host_runtime_ms,boundary_hidden_ms\n";
            for(size_t i=0;i<timings.size();++i) {
                const auto& t=stages[i];
                f<<i<<','<<timings[i]<<','<<t.h2d_ms<<','<<t.fused_engine_ms<<','<<t.nms_ms<<','
                 <<t.d2h_ms<<','<<t.device_span_ms<<','<<timings[i]-t.device_span_ms<<",0\n";
            }
            if(!f)throw std::runtime_error("write timing CSV failed");
        }
        if(!output_dir.empty()) {
            std::filesystem::create_directories(output_dir);
            std::ofstream f(output_dir+"/detections.csv");f<<"class_id,score,x1,y1,x2,y2\n";
            for(const auto& d:result.detections)f<<d.class_id<<','<<d.score<<','<<d.x1<<','<<d.y1<<','<<d.x2<<','<<d.y2<<'\n';
            if(!f)throw std::runtime_error("write detections failed");
            if(!result.rgb.empty()) {
                std::ofstream raw(output_dir+"/rgb.chw",std::ios::binary);raw.write(reinterpret_cast<const char*>(result.rgb.data()),result.rgb.size());
                if(!raw)throw std::runtime_error("write RGB failed");
                std::vector<cv::Mat> planes;for(int c=2;c>=0;--c)planes.emplace_back(h,w,CV_8UC1,result.rgb.data()+size_t(c)*w*h);
                cv::Mat bgr;cv::merge(planes,bgr);
                if(!cv::imwrite(output_dir+"/rgb.png",bgr))throw std::runtime_error("save RGB failed");
                for(const auto& d:result.detections)cv::rectangle(bgr,cv::Point(int(d.x1),int(d.y1)),cv::Point(int(d.x2),int(d.y2)),cv::Scalar(0,255,0),2);
                if(!cv::imwrite(output_dir+"/detections.jpg",bgr))throw std::runtime_error("save detections failed");
            }
        }
    } catch(const std::exception& e) {std::cerr<<"[ERROR] "<<e.what()<<'\n';return 1;}
}
