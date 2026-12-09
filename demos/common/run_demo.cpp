#include "run_demo.h"

#include "argparse/argparse.hpp"
#include "demo_reporter.h"
#include "labels.h"
#include "logger.h"
#include "perf_trace_session.h"
#include "utils.hpp"
#include "visualization.h"
#include "yolo_pipeline.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace
{
#ifdef YOLO_ENABLE_RPP_PERF
constexpr bool kPerfTraceEnabled = true;
#else
constexpr bool kPerfTraceEnabled = false;
#endif

/**
 * @brief Average accumulated stage timings across measured loops.
 * @param total Sum of all measured loop timings.
 * @param count Number of measured loops.
 */
YoloV8StageTimes average_times(const YoloV8StageTimes& total, int count)
{
    YoloV8StageTimes average;
    // Keep count validation local so callers can safely pass the requested loop count.
    double scale = count > 0 ? 1.0 / static_cast<double>(count) : 1.0;
    // Timing fields are accumulated as doubles and scaled into per-frame averages.
    average.input_h2d_ms = total.input_h2d_ms * scale;
    // Transfer sizes are byte counters, so integer division keeps the printed size exact per loop.
    average.input_h2d_bytes = count > 0 ? total.input_h2d_bytes / static_cast<size_t>(count) : total.input_h2d_bytes;
    average.output_d2h_ms = total.output_d2h_ms * scale;
    average.output_d2h_bytes = count > 0 ? total.output_d2h_bytes / static_cast<size_t>(count) : total.output_d2h_bytes;
    average.preprocess_ms = total.preprocess_ms * scale;
    average.inference_ms = total.inference_ms * scale;
    average.postprocess_ms = total.postprocess_ms * scale;
    average.postprocess_filter_ms = total.postprocess_filter_ms * scale;
    average.postprocess_decode_ms = total.postprocess_decode_ms * scale;
    average.postprocess_pack_ms = total.postprocess_pack_ms * scale;
    average.postprocess_candidate_ms = total.postprocess_candidate_ms * scale;
    average.postprocess_nms_ms = total.postprocess_nms_ms * scale;
    average.postprocess_compact_ms = total.postprocess_compact_ms * scale;
    average.postprocess_residual_ms = total.postprocess_residual_ms * scale;
    average.host_parse_ms = total.host_parse_ms * scale;
    average.host_overhead_ms = total.host_overhead_ms * scale;
    average.accelerator_compute_ms = total.accelerator_compute_ms * scale;
    average.logical_output_bytes = count > 0 ? total.logical_output_bytes / static_cast<size_t>(count) : total.logical_output_bytes;
    average.end_to_end_ms = total.end_to_end_ms * scale;
    return average;
}

struct Workload
{
    bool i420;
    std::string input;
    std::string output;
    cv::Mat frame;
    std::vector<unsigned char> i420_data;
};

bool load_workload(Workload& workload, int width, int height)
{
    if (!std::filesystem::is_regular_file(workload.input)) {
        std::cerr << "Input file not found: " << workload.input << std::endl;
        return false;
    }
    demo_reporter::print_stage("LOAD", workload.i420
        ? "Reading I420 YUV input frame" : "Decoding RGB/BGR input image");
    if (!workload.i420) {
        workload.frame = cv::imread(workload.input);
        if (!workload.frame.empty()) return true;
        std::cerr << "Failed to load image: " << workload.input << std::endl;
        return false;
    }

    const size_t yuv_bytes = static_cast<size_t>(width) * height * 3U / 2U;
    std::ifstream input(workload.input, std::ios::binary | std::ios::ate);
    if (!input || yuv_bytes > static_cast<size_t>(std::numeric_limits<std::streamsize>::max()) ||
        input.tellg() < static_cast<std::streamsize>(yuv_bytes)) {
        std::cerr << "Failed to read one I420 frame from: " << workload.input << std::endl;
        return false;
    }
    workload.i420_data.resize(yuv_bytes);
    if (!input.seekg(0).read(reinterpret_cast<char*>(workload.i420_data.data()),
                             static_cast<std::streamsize>(yuv_bytes))) {
        std::cerr << "Failed to read one I420 frame from: " << workload.input << std::endl;
        return false;
    }
    // This conversion only supplies the host visualization. Inference consumes I420.
    const cv::Mat yuv_mat(height + height / 2, width, CV_8UC1, workload.i420_data.data());
    cv::cvtColor(yuv_mat, workload.frame, cv::COLOR_YUV2BGR_I420);
    return true;
}

bool measure_workload(Workload& workload, int yuv_width, int yuv_height,
                      int repeat_count, YoloV8Pipeline& pipeline,
                      const std::vector<std::string>& class_list)
{
    const std::string& output_path = workload.output;
    demo_reporter::print_stage("INPUT", workload.input);
    const auto run_frame = [&](std::vector<Detection>& detections, YoloV8StageTimes* times) {
        if (workload.i420) {
            return pipeline.runI420(workload.i420_data.data(), workload.i420_data.size(),
                                    yuv_width, yuv_height, detections, times);
        }
        return pipeline.runRgb(workload.frame, detections, times);
    };

    // Run one complete pass before measurement so printed latency reflects warmed execution.
    std::vector<Detection> warmup_output;
    demo_reporter::print_stage("WARMUP", "Running 1 unmeasured frame for stable performance");
    const auto warmup_start = demo_reporter::Clock::now();
    {
        PERF_SCOPE_CATE("demo_warmup_run", "yolov8");
        if (!run_frame(warmup_output, nullptr)) {
            return false;
        }
    }
    const auto warmup_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        demo_reporter::Clock::now() - warmup_start);
    demo_reporter::print_stage("WARMUP", "First frame completed in " +
        std::to_string(warmup_time.count()) + " ms");

    // Accumulate measured frames separately from warmup.
    std::vector<Detection> output;
    YoloV8StageTimes total_times;
    demo_reporter::print_stage("BENCH", "Measuring " + std::to_string(repeat_count) + " full-pipeline frames");
    auto progress_start = demo_reporter::Clock::now();
    for (int i = 0; i < repeat_count; ++i) {
        PERF_SCOPE_CATE("demo_measured_loop", "yolov8");
        YoloV8StageTimes loop_times;
        if (!run_frame(output, &loop_times)) {
            return false;
        }
        total_times.input_h2d_ms += loop_times.input_h2d_ms;
        total_times.input_h2d_bytes += loop_times.input_h2d_bytes;
        total_times.output_d2h_ms += loop_times.output_d2h_ms;
        total_times.output_d2h_bytes += loop_times.output_d2h_bytes;
        total_times.preprocess_ms += loop_times.preprocess_ms;
        total_times.inference_ms += loop_times.inference_ms;
        total_times.postprocess_ms += loop_times.postprocess_ms;
        total_times.postprocess_filter_ms += loop_times.postprocess_filter_ms;
        total_times.postprocess_decode_ms += loop_times.postprocess_decode_ms;
        total_times.postprocess_pack_ms += loop_times.postprocess_pack_ms;
        total_times.postprocess_candidate_ms += loop_times.postprocess_candidate_ms;
        total_times.postprocess_nms_ms += loop_times.postprocess_nms_ms;
        total_times.postprocess_compact_ms += loop_times.postprocess_compact_ms;
        total_times.postprocess_residual_ms += loop_times.postprocess_residual_ms;
        total_times.host_parse_ms += loop_times.host_parse_ms;
        total_times.host_overhead_ms += loop_times.host_overhead_ms;
        total_times.accelerator_compute_ms += loop_times.accelerator_compute_ms;
        total_times.logical_output_bytes += loop_times.logical_output_bytes;
        total_times.end_to_end_ms += loop_times.end_to_end_ms;
        demo_reporter::print_progress(i + 1, repeat_count, progress_start);
    }

    // Render the last measured detections on a view of the original input.
    draw_detections(workload.frame, output, class_list);
    if (!save_detection_image(output_path, workload.frame)) {
        std::cerr << "Failed to save image: " << output_path << std::endl;
        return false;
    }
    demo_reporter::print_summary(average_times(total_times, repeat_count), repeat_count, output.size(), output_path);
    return true;
}
}

int run_demo(int argc, char** argv, DemoMode mode)
{
    const bool i420_only = mode == DemoMode::I420;
    const char* title = i420_only ? "YOLOv8 I420 YUV application"
        : mode == DemoMode::Rgb ? "YOLOv8 RGB image application"
                                : "YOLOv8 RGB and I420 application";
    argparse::ArgumentParser program(title, "2.0", argparse::default_arguments::help);

    program.add_argument("-m", "--model")
            .required()
            .help("path to the YOLOv8 ONNX model file (required).");
    program.add_argument("-i", "--input")
            .default_value(std::string(i420_only ? "../assets/test_0.yuv" : "../assets/test.jpg"))
            .help(i420_only ? "path of one I420 frame." : "path of the RGB/BGR image.");
    program.add_argument("-o", "--output")
            .default_value(std::string(i420_only ? "../output/output_yuv.jpg" : "../output/output_rgb.jpg"))
            .help("path of visualization output image.");
    if (mode != DemoMode::Rgb) {
        program.add_argument("--yuv-width")
                .default_value(1280).scan<'i', int>().help("I420 frame width.");
        program.add_argument("--yuv-height")
                .default_value(720).scan<'i', int>().help("I420 frame height.");
    }
    if (mode == DemoMode::Both) {
        program.add_argument("--yuv-input")
                .default_value(std::string("../assets/test_0.yuv"))
                .help("path of one I420 frame.");
        program.add_argument("--yuv-output")
                .default_value(std::string("../output/output_yuv.jpg"))
                .help("path of the rendered I420 result.");
    }
    auto& input_precision = program.add_mutually_exclusive_group();
    input_precision.add_argument("--bf16-input")
        .help("prefer a BF16 model input binding (default)")
        .default_value(false)
        .implicit_value(true);
    input_precision.add_argument("--fp32-input")
        .help("keep the original FP32 model input binding")
        .default_value(false)
        .implicit_value(true);
    program.add_argument("-l", "--loop")
            .default_value(1)
            .help("measured full-pipeline loop count after one warmup pass.")
            .scan<'i', int>();
    program.add_argument("-v", "--verbose")
            .help("show verbose runtime log.")
            .default_value(false)
            .implicit_value(true);

    auto preprocessed_arguments = preprocess_args(argc, argv);
    std::vector<const char*> fixed_arguments;
    to_char_argument_vector(preprocessed_arguments, argv, fixed_arguments);
    try {
        program.parse_args(static_cast<int>(fixed_arguments.size()), fixed_arguments.data());
    }
    catch (const std::exception& err) {
        std::cerr << err.what() << std::endl;
        std::cerr << program << std::endl;
        return EXIT_FAILURE;
    }

    const int repeat_count = program.get<int>("--loop");
    if (repeat_count <= 0) {
        std::cerr << "--loop must be greater than 0." << std::endl;
        return EXIT_FAILURE;
    }
    int yuv_width = 0;
    int yuv_height = 0;
    if (mode != DemoMode::Rgb) {
        yuv_width = program.get<int>("--yuv-width");
        yuv_height = program.get<int>("--yuv-height");
        if (yuv_width <= 0 || yuv_height <= 0 || yuv_width % 2 != 0 ||
            yuv_height % 2 != 0 || yuv_height > std::numeric_limits<int>::max() / 3 * 2) {
            std::cerr << "--yuv-width and --yuv-height must be valid positive even values for I420."
                      << std::endl;
            return EXIT_FAILURE;
        }
    }

    const std::string model_path = expand_user_path(program.get<std::string>("--model"));
    if (!std::filesystem::is_regular_file(model_path)) {
        std::cerr << "ONNX model file not found: " << model_path << std::endl;
        return EXIT_FAILURE;
    }
    std::vector<Workload> workloads;
    workloads.push_back({i420_only, expand_user_path(program.get<std::string>("--input")),
                         expand_user_path(program.get<std::string>("--output")), {}, {}});
    if (mode == DemoMode::Both) {
        workloads.push_back({true, expand_user_path(program.get<std::string>("--yuv-input")),
                             expand_user_path(program.get<std::string>("--yuv-output")), {}, {}});
    }
    for (auto& workload : workloads) {
        if (!load_workload(workload, yuv_width, yuv_height)) return EXIT_FAILURE;
    }

    sample::gLogger.setReportableSeverity(program.get<bool>("--verbose")
        ? infer1::ILogger::Severity::kVERBOSE : infer1::ILogger::Severity::kERROR);
    const char* trace_name = i420_only ? "yolov8_yuv_frame_demo"
        : mode == DemoMode::Rgb ? "yolov8_rgb_image_demo" : "yolov8_demo";
    // Locate build/trace consistently for wrapper and direct launches.
    const auto trace_dir = std::filesystem::canonical("/proc/self/exe")
        .parent_path().parent_path() / "trace";
    PerfTraceSession trace_session(trace_name, kPerfTraceEnabled, trace_dir.string());
    trace_session.enableDriverTrace(0);

    YoloV8PipelineOptions pipeline_options;
    pipeline_options.use_bf16_input = !program.get<bool>("--fp32-input");
    pipeline_options.model_path = model_path;
    pipeline_options.inference_count = 1;

    const auto& class_list = coco80_class_labels();
    YoloV8Pipeline pipeline;
    demo_reporter::print_stage("INIT", "Building the in-memory OpenRT execution plan");
    const auto init_start = demo_reporter::Clock::now();
    if (!pipeline.init(pipeline_options, class_list)) return EXIT_FAILURE;
    const auto init_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        demo_reporter::Clock::now() - init_start);
    demo_reporter::print_stage("READY", "Execution plan ready in " +
        std::to_string(init_time.count()) + " ms");

    for (auto& workload : workloads) {
        if (!measure_workload(workload, yuv_width, yuv_height, repeat_count,
                              pipeline, class_list)) {
            return EXIT_FAILURE;
        }
    }
    return EXIT_SUCCESS;
}
