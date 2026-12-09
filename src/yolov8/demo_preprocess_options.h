#pragma once
#include "argparse/argparse.hpp"
#include "yolo_pipeline.h"
#include <iostream>

/// Register shared preprocessing, graph and candidate-selection CLI options.
inline void add_preprocess_arguments(argparse::ArgumentParser& program,
                                     const std::string& execution="separate",
                                     const std::string& backend="fused") {
    program.add_argument("--execution-mode").default_value(execution).help("separate or fused-network.");
    program.add_argument("--export-ir-dir").default_value(std::string("")).help("Export fused runtime Graph IR after first inference.");
    program.add_argument("--fusion-config").default_value(std::string("")).help("Optional RPPRT fusion configuration file.");
    program.add_argument("--nms-topk").default_value(512).scan<'i',int>()
        .help("NMS candidate budget before suppression (1..4096); final output is capped at 128 records.");
    program.add_argument("--onnx-opt").default_value(std::string("off"))
        .help("on/off: OpenStream conv/Swish opt (changes detections); default off; on cannot be combined with --fusion-config.");
    program.add_argument("--preprocess-backend").default_value(backend)
        .help("preprocessing backend: fused (letterbox) or rpp-network (stretch).");
    program.add_argument("--resize-mode").default_value(std::string("nearest"))
        .help("rpp-network resize: nearest or linear.");
    program.add_argument("--resize-impl").default_value(std::string("auto"))
        .help("rpp-network resize implementation: auto, sdk (nearest only), or plugin.");
    program.add_argument("--yuv-range").default_value(std::string("limited"))
        .help("I420 color range: limited or full (rpp-network only).");
}
/// Validate CLI combinations and populate the pipeline preprocessing options.
inline bool configure_preprocess(const argparse::ArgumentParser& program, YoloV8PipelineOptions& options) {
    options.config.nms_topk_limit=program.get<int>("--nms-topk");
#ifdef YOLO_RPPRT_LEGACY_MASTER
    if(options.config.nms_topk_limit!=512) {
        std::cerr<<"RPPRT MASTER compatibility supports only --nms-topk 512.\n";return false;
    }
#endif
    if(options.config.nms_topk_limit<1 || options.config.nms_topk_limit>4096) {std::cerr<<"Invalid NMS TopK; expected 1..4096.\n";return false;}
    std::cout<<"[NMS     ] candidates="<<options.config.nms_topk_limit<<" max_detections="<<kYoloMaxDetections<<'\n';
    const auto onnx_opt=program.get<std::string>("--onnx-opt");
    if (onnx_opt!="on" && onnx_opt!="off") {std::cerr<<"Invalid ONNX opt; expected on or off.\n";return false;}
    options.onnx_opt=onnx_opt=="on";
    const auto execution=program.get<std::string>("--execution-mode");
    options.export_ir_dir=program.get<std::string>("--export-ir-dir");
    options.fusion_config=program.get<std::string>("--fusion-config");
    if (options.onnx_opt && !options.fusion_config.empty()) {
        std::cerr<<"--onnx-opt on cannot be combined with --fusion-config; put infer_flag in the JSON and use --onnx-opt off.\n";return false;
    }
    if(execution!="separate" && execution!="fused-network"){std::cerr<<"Invalid execution mode.\n";return false;}
    options.execution_mode=execution=="separate"?ExecutionMode::Separate:ExecutionMode::FusedNetwork;
    const auto backend = program.get<std::string>("--preprocess-backend");
    const auto mode = program.get<std::string>("--resize-mode");
    const auto range = program.get<std::string>("--yuv-range");
    const auto impl = program.get<std::string>("--resize-impl");
    if ((impl!="auto" && impl!="sdk" && impl!="plugin") || (impl=="sdk" && mode!="nearest") ||
        (backend=="fused" && impl!="auto")) {
        std::cerr<<"Invalid resize implementation; sdk requires nearest; explicit implementation requires rpp-network.\n";return false;
    }
    options.network_preprocess.resize_impl=impl=="auto"?ResizeImplementation::Auto:
        (impl=="sdk"?ResizeImplementation::Sdk:ResizeImplementation::Plugin);
    if ((backend != "fused" && backend != "rpp-network") ||
        (mode != "nearest" && mode != "linear") || (range != "limited" && range != "full") ||
        (backend == "fused" && (mode != "nearest" || range != "limited"))) {
        std::cerr << "Invalid preprocessing options; linear/full require rpp-network.\n"; return false;
    }
    options.preprocess_backend = backend == "fused" ? PreprocessBackend::FusedKernel : PreprocessBackend::RppNetwork;
    options.network_preprocess.resize_mode = mode == "nearest" ? infer1::ResizeMode::kNEAREST : infer1::ResizeMode::kLINEAR;
    options.network_preprocess.full_range = range == "full";
    std::cout << "[PREPROC ] " << backend << ", " << (backend == "fused" ? "letterbox" : "stretch")
              << ", " << mode << ", resize-impl=" << impl << ", " << range << " range, "
              << (backend=="rpp-network" ? "SDK Identity + Scale, BF16 model input" : "FP32 output") << '\n';
    return true;
}
