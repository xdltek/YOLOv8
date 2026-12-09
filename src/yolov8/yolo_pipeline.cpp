/**
 * @file yolo_pipeline.cpp
 * @brief Reusable YOLOv8 pipeline implementation.
 */
#include "yolo_pipeline.h"

#include "perf_trace_session.h"
#include "rpp_infer_engine.h"
#include "rpp_fused_engine.h"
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
    if ((infer_engine.getInputDataType() != infer1::DataType::kFLOAT &&
         infer_engine.getInputDataType() != infer1::DataType::kBF) ||
        infer_engine.getOutputDataType() != infer1::DataType::kFLOAT) {
        std::cerr << "YOLOv8 requires FLOAT/BF16 input and FLOAT output tensors." << std::endl;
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

    // Standard YOLOv8 detection exports use [1, 4 + classes, anchors] or
    // [1, anchors, 4 + classes]. Infer the class count from the smaller of
    // the two non-batch axes so COCO and OIV7 heads share the same pipeline.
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
    config.class_count = feature_channels - 4;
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
YoloV8Pipeline::~YoloV8Pipeline() = default;

/**
 * @brief Initialize model runtime, derive tensor shapes, and build postprocessing.
 */
bool YoloV8Pipeline::init(const YoloV8PipelineOptions& options, const std::vector<std::string>& class_names)
{
    PERF_SCOPE_CATE("yolov8_pipeline_init", "yolov8");
    initialized_ = false;
    fused_engine_.reset();
    postprocessor_.reset();
    infer_engine_.reset();
    network_preprocessor_.reset();
    preprocessor_.reset();
    preprocessor_width_ = preprocessor_height_ = 0;
    // Preserve caller options, but enforce at least one inference pass per pipeline run.
    options_ = options;
    if (options_.inference_count <= 0) {
        options_.inference_count = 1;
    }
    if(options.yolo_nms!=YoloNmsImplementation::Classic && options.yolo_nms!=YoloNmsImplementation::Performance &&
       options.yolo_nms!=YoloNmsImplementation::Balanced && options.yolo_nms!=YoloNmsImplementation::Accuracy) {
        std::cerr<<"Invalid YOLO NMS implementation.\n";return false;
    }
    if(options.yolo_nms!=YoloNmsImplementation::Classic) {
#ifndef YOLO_ENABLE_YOLO_NMS
        std::cerr<<"This build does not include addYoloNms support.\n";return false;
#endif
        if(options.execution_mode!=ExecutionMode::FusedNetwork) {
            std::cerr<<"addYoloNms requires fused-network execution.\n";return false;
        }
    }
    config_ = options.config;
    if (!class_names.empty()) {
        config_.class_count = static_cast<int>(class_names.size());
    }

    const auto resize_impl=options_.network_preprocess.resize_impl;
    if ((resize_impl!=ResizeImplementation::Auto && resize_impl!=ResizeImplementation::Sdk &&
         resize_impl!=ResizeImplementation::Plugin) ||
        (resize_impl==ResizeImplementation::Sdk && options_.network_preprocess.resize_mode!=infer1::ResizeMode::kNEAREST) ||
        (options_.preprocess_backend==PreprocessBackend::FusedKernel && resize_impl!=ResizeImplementation::Auto)) {
        std::cerr<<"Invalid resize implementation/backend combination."<<std::endl;return false;
    }
    if (options_.preprocess_backend != PreprocessBackend::FusedKernel &&
        options_.preprocess_backend != PreprocessBackend::RppNetwork) {
        std::cerr << "Unknown preprocessing backend." << std::endl;
        return false;
    }
    if (options_.preprocess_backend == PreprocessBackend::FusedKernel &&
        (options_.network_preprocess.full_range || options_.network_preprocess.resize_mode != infer1::ResizeMode::kNEAREST)) {
        std::cerr << "Full range and selectable resize require --preprocess-backend rpp-network." << std::endl;
        return false;
    }
    if (options_.onnx_opt && !options_.fusion_config.empty()) {
        std::cerr<<"--onnx-opt on cannot be combined with --fusion-config; configure infer_flag in the JSON and use --onnx-opt off.\n";return false;
    }
    if ((options_.rgb_host_output!=RgbHostOutput::Disabled && options_.rgb_host_output!=RgbHostOutput::Early &&
         options_.rgb_host_output!=RgbHostOutput::AfterGraph) ||
        (options_.rgb_host_output!=RgbHostOutput::Disabled && options_.execution_mode!=ExecutionMode::FusedNetwork)) {
        std::cerr<<"RGB host output requires fused-network execution and a valid transfer mode.\n";return false;
    }
    if(options_.execution_mode==ExecutionMode::FusedNetwork) {
        if(options_.preprocess_backend!=PreprocessBackend::RppNetwork || options_.inference_count!=1 || options_.network_preprocess.export_rgb) {
            std::cerr<<"Fused network requires rpp-network, inference_count=1 and RGB debug output disabled.\n";return false;
        }
        fused_engine_=std::make_unique<RppFusedEngine>();
        if(!fused_engine_->init(options_))return false;
        config_=fused_engine_->config();initialized_=true;return true;
    }
    if(options_.execution_mode!=ExecutionMode::Separate || !options_.export_ir_dir.empty() || !options_.fusion_config.empty()) {
        std::cerr<<"Graph export/config require fused-network execution.\n";return false;
    }
    // Build the model engine first so input/output dimensions can drive downstream modules.
    infer_engine_ = std::make_unique<RppInferEngine>(options.model_path);
    if (!infer_engine_->init(options_.onnx_opt, options_.preprocess_backend == PreprocessBackend::RppNetwork
                             ? infer1::DataType::kBF : infer1::DataType::kFLOAT)) {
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

    if (options_.preprocess_backend == PreprocessBackend::RppNetwork) {
        network_preprocessor_ = std::make_unique<RppNetworkPreprocessor>();
        if (!network_preprocessor_->init(config_.input_width, config_.input_height, options_.network_preprocess)) return false;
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

    postprocessor_ = std::make_unique<YoloV8Postprocessor>();
    return postprocessor_->init(config_);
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
    if (!preprocessor_->init(width, height, config_.input_width, config_.input_height)) {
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
                             YoloV8StageTimes* times,
                             int storage_width, int storage_height)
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
                    times, storage_width, storage_height);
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
                              YoloV8StageTimes* times,
                              int storage_width, int storage_height)
{
    PERF_SCOPE_CATE("yolov8_pipeline_run", "yolov8");
    if (!initialized_ || (!fused_engine_ && (infer_engine_ == nullptr || postprocessor_ == nullptr))) {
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

    if(fused_engine_) {
        if(format==static_cast<int>(PreprocessInputFormat::BGR_HWC) && (channels!=3 || row_stride_bytes!=width*3)) {
            std::cerr<<"Fused RGB input requires tightly packed three-channel UINT8 data.\n";return false;
        }
        PreprocessInput input;input.data=data;input.bytes=bytes;input.width=width;input.height=height;
        input.storage_width=storage_width;input.storage_height=storage_height;
        input.format=static_cast<PreprocessInputFormat>(format);input.memory_type=PreprocessMemoryType::Host;
        return fused_engine_->run(input,detections,times);
    }
    // Each call owns its output vector and reports compute latency separately from transfer fields.
    detections.clear();
    YoloV8StageTimes local_times;

    LetterboxInfo letterbox;
    RppPreprocessProfile preprocess_profile;
    auto preprocess_start = std::chrono::high_resolution_clock::now();
    {
        PERF_SCOPE_CATE("yolov8_pipeline_preprocess_stage", "preprocess");
        // Preprocessing workspaces are sized lazily to match the largest source seen so far.
        if (options_.preprocess_backend == PreprocessBackend::FusedKernel && !ensurePreprocessor(width, height)) {
            return false;
        }

        PreprocessInput input;
        input.data = data;
        input.width = width;
        input.height = height;
        input.format = static_cast<PreprocessInputFormat>(format);
        input.memory_type = PreprocessMemoryType::Host;
        input.bytes = bytes;
        input.storage_width = storage_width;
        input.storage_height = storage_height;

        // Both backends write directly into the inference input binding and complete before inference.
        if (network_preprocessor_) {
            if (!network_preprocessor_->run(input, infer_engine_->getInputDeviceBuffer(),
                                           letterbox, nullptr, &preprocess_profile)) return false;
        } else {
            if (!preprocessor_->run(input, infer_engine_->getInputDeviceBuffer(),
                                    letterbox, nullptr, &preprocess_profile)) return false;
            preprocessor_->releaseSramBuffers();
        }
    }
    auto preprocess_stop = std::chrono::high_resolution_clock::now();
    local_times.preprocess_ms = preprocess_profile.total_ms > 0.0 ?
                                preprocess_profile.total_ms :
                                elapsed_ms(preprocess_start, preprocess_stop);
    local_times.input_h2d_ms = preprocess_profile.host_to_device_ms;
    local_times.input_h2d_bytes = preprocess_profile.host_to_device_bytes;

    auto inference_start = std::chrono::high_resolution_clock::now();
    {
        PERF_SCOPE_CATE("yolov8_pipeline_inference_stage", "inference");
        // Demos control warmup separately; this loop is the explicit per-run inference count.
        for (int i = 0; i < options_.inference_count; ++i) {
            if (!infer_engine_->execute()) {
                return false;
            }
        }
    }
    auto inference_stop = std::chrono::high_resolution_clock::now();
    local_times.inference_ms = elapsed_ms(inference_start, inference_stop);

    YoloV8PostprocessProfile postprocess_profile;
    auto postprocess_start = std::chrono::high_resolution_clock::now();
    {
        PERF_SCOPE_CATE("yolov8_pipeline_postprocess_stage", "postprocess");
        // Postprocessing consumes the device output buffer and restores boxes to source coordinates.
        if (!postprocessor_->run(infer_engine_->getOutputDeviceBuffer(),
                                 letterbox,
                                 detections,
                                 nullptr,
                                 &postprocess_profile)) {
            return false;
        }
    }
    auto postprocess_stop = std::chrono::high_resolution_clock::now();
    local_times.postprocess_ms = postprocess_profile.total_ms > 0.0 ?
                                 postprocess_profile.total_ms :
                                 elapsed_ms(postprocess_start, postprocess_stop);
    local_times.output_d2h_ms = postprocess_profile.device_to_host_ms;
    local_times.output_d2h_bytes = postprocess_profile.device_to_host_bytes;

    // End-to-end compute time follows the printed stage summary.
    double compute_ms = local_times.preprocess_ms +
                        local_times.inference_ms +
                        local_times.postprocess_ms;
    local_times.end_to_end_ms = compute_ms > 0.0 ? compute_ms : 0.0;

    if (times != nullptr) {
        *times = local_times;
    }
    return true;
}

/// Borrow the completed original-size RGB buffer until the next run or reset.
const unsigned char* YoloV8Pipeline::rgbHostBuffer() const {
    return initialized_ && fused_engine_ ? fused_engine_->rgbHostBuffer() : nullptr;
}
/// Return the byte count of the valid borrowed RGB Host buffer.
size_t YoloV8Pipeline::rgbHostBytes() const {
    return initialized_ && fused_engine_ ? fused_engine_->rgbHostBytes() : 0;
}
