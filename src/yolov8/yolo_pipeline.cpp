/**
 * @file yolo_pipeline.cpp
 * @brief Reusable YOLOv8 pipeline implementation.
 */
#include "yolo_pipeline.h"

#include "perf_trace_session.h"
#include "rpp_infer_engine.h"
#include "rpp_yolov8_postprocessor.h"
#include "rpp_yolo_preprocessor.h"

#include <Infer.h>
#include <opencv2/core.hpp>

#include <chrono>
#include <algorithm>
#include <iostream>
#include <limits>

namespace
{
/**
 * @brief Fill runtime YOLOv8 tensor shape fields from the initialized inference engine.
 */
bool update_config_from_model(const RppInferEngine& infer_engine, YoloV8Config& config)
{
    const bool valid_output_type = infer_engine.hasPlanarDflOutput()
        ? infer_engine.getOutputDataType() == infer1::DataType::kBF
        : infer_engine.getOutputDataType() == infer1::DataType::kFLOAT;
    const auto input_type = infer_engine.getInputDataType();
    if ((input_type != infer1::DataType::kFLOAT && input_type != infer1::DataType::kBF) ||
        !valid_output_type) {
        std::cerr << "YOLOv8 requires FP32 or BF16 input, with FP32 integrated rows or "
                     "BF16 planar DFL bindings."
                  << std::endl;
        return false;
    }

    config.input_width = infer_engine.getInputWidth();
    config.input_height = infer_engine.getInputHeight();
    config.output_dimensions = infer_engine.getOutputDimensions();
    config.output_elements = infer_engine.getOutputSize();

    if (config.input_width <= 0 || config.input_height <= 0 || config.output_elements == 0) {
        std::cerr << "Invalid YOLOv8 model tensor dimensions." << std::endl;
        return false;
    }

    // Standard normalized exports use [rows, 4 + classes]. The adaptive
    // high-resolution path reports [rows, 4 * DFL bins + classes] because its
    // per-scale planes are decoded after inference. Both paths derive their
    // class count from tensor semantics instead of model names or resolutions.
    int first_axis = -1;
    int second_axis = -1;
    for (int i = 0; i < config.output_dimensions.nbDims; ++i) {
        const int dimension = config.output_dimensions.d[i];
        if (dimension <= 1) {
            continue;
        }
        if (first_axis < 0) {
            first_axis = dimension;
        }
        else if (second_axis < 0) {
            second_axis = dimension;
        }
        else {
            std::cerr << "Unsupported YOLOv8 detection output rank." << std::endl;
            return false;
        }
    }
    if (first_axis <= 4 || second_axis <= 4) {
        std::cerr << "Unable to infer YOLOv8 class count from model output." << std::endl;
        return false;
    }
    const int feature_channels = std::min(first_axis, second_axis);
    config.class_count = infer_engine.hasPlanarDflOutput()
        ? feature_channels - 64
        : feature_channels - 4;
    if (config.class_count <= 0) {
        std::cerr << "Unable to infer a valid YOLOv8 class count." << std::endl;
        return false;
    }
    return true;
}

/**
 * @brief Measure elapsed milliseconds between two host timestamps.
 */
double elapsed_ms(const std::chrono::high_resolution_clock::time_point& start,
                  const std::chrono::high_resolution_clock::time_point& stop)
{
    return std::chrono::duration<double, std::milli>(stop - start).count();
}
}

/**
 * @brief Construct an empty pipeline; call init() before running frames.
 */
YoloV8Pipeline::YoloV8Pipeline() = default;
/**
 * @brief Destroy module owners and release runtime resources.
 */
YoloV8Pipeline::~YoloV8Pipeline()
{
    if (pipeline_stream_ != nullptr) rtStreamSynchronize(pipeline_stream_);
    postprocessor_.reset();
    preprocessor_.reset();
    infer_engine_.reset();
    if (inference_start_event_ != nullptr) rtEventDestroy(inference_start_event_);
    if (inference_end_event_ != nullptr) rtEventDestroy(inference_end_event_);
    if (pipeline_stream_ != nullptr) rtStreamDestroy(pipeline_stream_);
}

/**
 * @brief Initialize model runtime, derive tensor shapes, and build postprocessing.
 */
bool YoloV8Pipeline::init(const YoloV8PipelineOptions& options, const std::vector<std::string>& class_names)
{
    PERF_SCOPE_CATE("yolov8_pipeline_init", "yolov8");
    // Preserve caller options, but enforce at least one inference pass per pipeline run.
    options_ = options;
    if (options_.inference_count <= 0) {
        options_.inference_count = 1;
    }
    config_ = options.config;
    if (!class_names.empty()) {
        config_.class_count = static_cast<int>(class_names.size());
    }
    if (rtStreamCreate(&pipeline_stream_) != rtSuccess ||
        rtEventCreateWithFlags(&inference_start_event_, rtEventEnableTiming) != rtSuccess ||
        rtEventCreateWithFlags(&inference_end_event_, rtEventEnableTiming) != rtSuccess) {
        std::cerr << "Unable to create the YOLOv8 pipeline stream or timing events."
                  << std::endl;
        return false;
    }

    // Build the model engine first so input/output dimensions can drive downstream modules.
    infer_engine_ = std::make_unique<RppInferEngine>(options.model_path, options.use_bf16_input);
    if (!infer_engine_->init()) {
        std::cerr << "Failed to initialize RPP inference engine." << std::endl;
        return false;
    }

    if (!update_config_from_model(*infer_engine_, config_)) {
        return false;
    }
    // YOLOv8 postprocessing depends on the final output tensor shape and class count.
    if (!initPostprocessor(class_names)) {
        return false;
    }

    initialized_ = true;
    return true;
}

/**
 * @brief Build the YOLOv8 postprocessor after model output dimensions are known.
 */
bool YoloV8Pipeline::initPostprocessor(const std::vector<std::string>& class_names)
{
    PERF_SCOPE_CATE("yolov8_pipeline_init_postprocess", "postprocess");
    (void)class_names;

    YoloV8PostprocessConfig postprocess_config;
    postprocess_config.output_rows = config_.output_dimensions.d[0];
    postprocess_config.output_dimensions = config_.output_dimensions.d[1];
    postprocess_config.class_count = config_.class_count;
    postprocess_config.confidence_threshold = config_.score_threshold;
    postprocess_config.nms_threshold = config_.nms_threshold;
    postprocess_config.max_output_boxes = 300;
    postprocess_config.agnostic = config_.agnostic;
    postprocess_config.has_box_confidence = false;
    postprocess_config.has_dfl_logits = infer_engine_->hasPlanarDflOutput();
    postprocess_config.dfl_planar_output = infer_engine_->hasPlanarDflOutput();
    postprocess_config.dfl_bins = 16;
    postprocess_config.output_is_fp32 =
        infer_engine_->getOutputDataType() == infer1::DataType::kFLOAT;
    postprocess_config.input_width = config_.input_width;
    postprocess_config.input_height = config_.input_height;

    postprocessor_ = std::make_unique<YoloV8Postprocessor>();
    return postprocessor_->init(postprocess_config);
}

/**
 * @brief Create or reuse a preprocessor sized for the requested source image.
 */
bool YoloV8Pipeline::ensurePreprocessor(int width, int height)
{
    if (preprocessor_ != nullptr &&
        preprocessor_width_ >= width &&
        preprocessor_height_ >= height) {
        return true;
    }

    PERF_SCOPE_CATE("yolov8_pipeline_init_preprocess", "preprocess");
    preprocessor_ = std::make_unique<RppYoloPreprocessor>();
    if (!preprocessor_->init(width, height, config_.input_width, config_.input_height,
                             infer_engine_->getInputDataType() == infer1::DataType::kBF)) {
        preprocessor_.reset();
        return false;
    }
    preprocessor_width_ = width;
    preprocessor_height_ = height;
    return true;
}

/**
 * @brief Run a host BGR OpenCV image through the complete YOLOv8 pipeline.
 */
bool YoloV8Pipeline::runRgb(const cv::Mat& image,
                            std::vector<Detection>& detections,
                            YoloV8StageTimes* times)
{
    if (image.empty()) {
        std::cerr << "Input image is empty." << std::endl;
        return false;
    }

    // RPP preprocessing expects a contiguous host buffer.
    cv::Mat continuous_image = image.isContinuous() ? image : image.clone();
    return runInput(continuous_image.data,
                    continuous_image.total() * continuous_image.elemSize(),
                    continuous_image.cols,
                    continuous_image.rows,
                    static_cast<int>(continuous_image.step[0]),
                    continuous_image.channels(),
                    continuous_image.isContinuous(),
                    static_cast<int>(PreprocessInputFormat::BGR_HWC),
                    detections,
                    times);
}

/**
 * @brief Run a host I420 frame through the complete YOLOv8 pipeline.
 */
bool YoloV8Pipeline::runI420(const void* yuv_data,
                             size_t yuv_bytes,
                             int width,
                             int height,
                             std::vector<Detection>& detections,
                             YoloV8StageTimes* times)
{
    return runInput(yuv_data,
                    yuv_bytes,
                    width,
                    height,
                    width,
                    1,
                    true,
                    static_cast<int>(PreprocessInputFormat::YUV_I420),
                    detections,
                    times);
}

bool YoloV8Pipeline::dumpInferenceOutputs(const std::string& output_prefix) const
{
    return initialized_ && infer_engine_ != nullptr && pipeline_stream_ != nullptr &&
        infer_engine_->dumpOutputBindings(output_prefix, pipeline_stream_);
}

/**
 * @brief Shared input path used by RGB and YUV demos to execute one full pipeline pass.
 */
bool YoloV8Pipeline::runInput(const void* data,
                              size_t bytes,
                              int width,
                              int height,
                              int row_stride_bytes,
                              int channels,
                              bool continuous,
                              int format,
                              std::vector<Detection>& detections,
                              YoloV8StageTimes* times)
{
    PERF_SCOPE_CATE("yolov8_pipeline_run", "yolov8");
    if (!initialized_ || infer_engine_ == nullptr || postprocessor_ == nullptr) {
        std::cerr << "YOLOv8 pipeline has not been initialized." << std::endl;
        return false;
    }
    if (data == nullptr || width <= 0 || height <= 0 || bytes == 0) {
        std::cerr << "Invalid YOLOv8 input." << std::endl;
        return false;
    }
    if (!continuous) {
        std::cerr << "Only continuous host input is supported by the current pipeline." << std::endl;
        return false;
    }
    // row_stride_bytes and channels are accepted to keep the call signature ready for future formats.
    (void)row_stride_bytes;
    (void)channels;

    // Each call owns its output vector and records wall-clock end-to-end latency.
    detections.clear();
    YoloV8StageTimes local_times;
    const auto total_begin = std::chrono::steady_clock::now();

    LetterboxInfo letterbox;
    RppPreprocessProfile preprocess_profile;
    {
        PERF_SCOPE_CATE("yolov8_pipeline_preprocess_stage", "preprocess");
        // Preprocessing workspaces are sized lazily to match the largest source seen so far.
        if (!ensurePreprocessor(width, height)) {
            return false;
        }

        PreprocessInput input;
        input.data = data;
        input.width = width;
        input.height = height;
        input.format = static_cast<PreprocessInputFormat>(format);
        input.memory_type = PreprocessMemoryType::Host;
        input.bytes = bytes;

        // RPP writes the normalized model tensor directly into the inference input binding.
        if (!preprocessor_->run(input,
                                infer_engine_->getInputDeviceBuffer(),
                                letterbox,
                                pipeline_stream_,
                                &preprocess_profile)) {
            return false;
        }
        // High-resolution planar DFL inference needs the SRAM returned by the
        // synchronized channel-partitioned preprocessor. Lower resolutions keep
        // their workspace resident to avoid per-frame allocation overhead.
        if (postprocessor_->usesTemporarySram() ||
            infer_engine_->hasPlanarDflOutput()) {
            preprocessor_->releaseSramBuffers();
        }
    }
    local_times.preprocess_ms = preprocess_profile.total_ms;
    local_times.input_h2d_ms = preprocess_profile.host_to_device_ms;
    local_times.input_h2d_bytes = preprocess_profile.host_to_device_bytes;

    // Capture preprocessing evidence before OpenRT can reuse the input binding.
    // The dump runs once (normally during warmup) and remains disabled unless
    // an explicit debug prefix was provided by the demo.
    if (!options_.debug_dump_prefix.empty() && !debug_input_dumped_) {
        if (!infer_engine_->dumpInputBinding(options_.debug_dump_prefix,
                                             pipeline_stream_)) {
            return false;
        }
        debug_input_dumped_ = true;
    }

    if (rtEventRecord(inference_start_event_, pipeline_stream_) != rtSuccess) return false;
    {
        PERF_SCOPE_CATE("yolov8_pipeline_inference_stage", "inference");
        // Demos control warmup separately; this loop is the explicit per-run inference count.
        for (int i = 0; i < options_.inference_count; ++i) {
            if (!infer_engine_->enqueue(pipeline_stream_)) {
                return false;
            }
        }
    }
    if (rtEventRecord(inference_end_event_, pipeline_stream_) != rtSuccess) return false;
    YoloV8PostprocessProfile postprocess_profile;
    {
        PERF_SCOPE_CATE("yolov8_pipeline_postprocess_stage", "postprocess");
        // Postprocessing consumes the device output buffer and restores boxes to source coordinates.
        if (!postprocessor_->run(infer_engine_->getOutputDeviceBuffer(),
                                 letterbox,
                                 detections,
                                 pipeline_stream_,
                                 &postprocess_profile,
                                 infer_engine_->getPlanarDflOutputDeviceBuffers())) {
            return false;
        }
    }
    float inference_ms = 0.0F;
    if (rtEventElapsedTime(&inference_ms, inference_start_event_,
                           inference_end_event_) != rtSuccess) {
        return false;
    }
    local_times.inference_ms = inference_ms;
    local_times.postprocess_ms = postprocess_profile.nms_device_ms;
    local_times.postprocess_filter_ms = postprocess_profile.class_filter_device_ms;
    local_times.postprocess_decode_ms = postprocess_profile.dfl_decode_device_ms;
    local_times.postprocess_pack_ms = postprocess_profile.head_pack_device_ms;
    local_times.postprocess_candidate_ms = postprocess_profile.candidate_compact_device_ms;
    local_times.postprocess_nms_ms = postprocess_profile.nms_core_device_ms;
    local_times.postprocess_gather_ms = postprocess_profile.selected_gather_device_ms;
    local_times.postprocess_compact_ms = postprocess_profile.compact_device_ms;
    local_times.postprocess_residual_ms = postprocess_profile.timing_residual_ms;
    local_times.output_d2h_ms = postprocess_profile.device_to_host_device_ms;
    local_times.output_d2h_bytes = postprocess_profile.device_to_host_bytes;
    local_times.logical_output_bytes = postprocess_profile.logical_output_bytes;
    local_times.host_parse_ms = postprocess_profile.host_parse_ms;

    local_times.accelerator_compute_ms = local_times.preprocess_ms +
                                         local_times.inference_ms +
                                         local_times.postprocess_ms;
    local_times.end_to_end_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - total_begin).count();
    const double measured_device_ms = local_times.input_h2d_ms +
        local_times.accelerator_compute_ms + local_times.output_d2h_ms;
    local_times.host_overhead_ms = std::max(
        0.0, local_times.end_to_end_ms - measured_device_ms -
                 local_times.host_parse_ms);

    if (times != nullptr) {
        *times = local_times;
    }
    return true;
}
