/**
 * @file rpp_yolov8_postprocessor.cpp
 * @brief YOLOv5-style fused RPP postprocessing with a YOLOv8 transpose.
 */
#include "rpp_yolov8_postprocessor.h"
#include "rpp_selected_detections.cuh"
#include "../graph/yolo_network_builder.h"

#include "perf_trace_session.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <limits>

namespace
{
using Clock = std::chrono::high_resolution_clock;
constexpr int kMaxOutputBoxesPerClass = kYoloMaxDetections;

class PostprocessLogger : public infer1::ILogger
{
public:
    /// Return the logger used by this test or runtime wrapper.
    void log(Severity severity, const char* message) override
    {
        if (severity <= Severity::kERROR) {
            std::cerr << "[YOLOv8 RPP postprocess] " << message << std::endl;
        }
    }
};

/// Return the shared OpenRT diagnostic logger.
PostprocessLogger& logger()
{
    static PostprocessLogger instance;
    return instance;
}

/// Return elapsed host time in milliseconds for stage reporting.
double elapsed_ms(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

/// Validate an RPP runtime status and report the failed operation.
bool check_rt(rtError_t status, const char* operation)
{
    if (status == rtError_t::rtSuccess) {
        return true;
    }
    std::cerr << operation << " failed, rtError=" << static_cast<int>(status) << std::endl;
    return false;
}

/// Compute the tensor element count from its stored dimensions.
int volume(const infer1::Dims& dims)
{
    int result = 1;
    for (int i = 0; i < dims.nbDims; ++i) {
        if (dims.d[i] <= 0 || result > std::numeric_limits<int>::max() / dims.d[i]) {
            return 0;
        }
        result *= dims.d[i];
    }
    return result;
}

/// Encode an FP32 value in the BF16 representation used by device thresholds.
uint16_t float_to_bf16(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

/// Allocate a checked device buffer for postprocessing bindings.
bool allocate_device(void** pointer, size_t bytes, const char* name)
{
    return bytes > 0 && check_rt(rtMalloc(pointer, bytes), name);
}

/// Allocate checked pinned Host storage for result downloads.
bool allocate_host(void** pointer, size_t bytes, const char* name)
{
    return bytes > 0 && check_rt(rtHostAlloc(pointer, bytes, 0), name);
}


}

/// Release the resources owned by this YoloV8Postprocessor object.
YoloV8Postprocessor::~YoloV8Postprocessor()
{
    resetEngine();
    releaseBuffers();
}

/// Resolve model output axes, construct device NMS and allocate compact result buffers.
bool YoloV8Postprocessor::init(const YoloV8Config& config)
{
    PERF_SCOPE_CATE("rpp_yolov8_postprocess_init", "postprocess");
    if (config.class_count <= 0 || config.output_elements == 0 ||
        config.score_threshold < 0.0f || config.score_threshold > 1.0f ||
        config.nms_threshold < 0.0f || config.nms_threshold > 1.0f) {
        std::cerr << "Invalid YOLOv8 postprocess configuration." << std::endl;
        return false;
    }

    resetEngine();
    releaseBuffers();
    config_ = config;
    initialized_ = false;

    if (!resolveOutputLayout() || !buildFusedPostprocessEngine() ||
        !allocateBuffers() || !copyConstantsToDevice()) {
        resetEngine();
        releaseBuffers();
        return false;
    }

    initialized_ = true;
    return true;
}

/// Infer class/anchor axes from the static model output dimensions.
bool YoloV8Postprocessor::resolveOutputLayout()
{
    std::vector<int> dimensions;
    for (int i = 0; i < config_.output_dimensions.nbDims; ++i) {
        const int dimension = config_.output_dimensions.d[i];
        if (dimension > 0 && !(dimension == 1 && dimensions.empty())) {
            dimensions.push_back(dimension);
        }
    }
    if (dimensions.size() != 2) {
        std::cerr << "YOLOv8 requires a static [1,C,N], [C,N], or [N,C] output." << std::endl;
        return false;
    }

    output_channels_ = config_.class_count + 4;
    if (dimensions[0] == output_channels_) {
        input_is_channel_major_ = true;
        output_anchors_ = dimensions[1];
    }
    else if (dimensions[1] == output_channels_) {
        input_is_channel_major_ = false;
        output_anchors_ = dimensions[0];
    }
    else {
        std::cerr << "Unexpected YOLOv8 output shape: expected one axis to equal class_count + 4 ("
                  << output_channels_ << ")." << std::endl;
        return false;
    }

    const size_t expected = static_cast<size_t>(output_channels_) *
                            static_cast<size_t>(output_anchors_);
    if (output_anchors_ <= 0 || expected != config_.output_elements) {
        std::cerr << "YOLOv8 output element count does not match its resolved layout." << std::endl;
        return false;
    }
    return true;
}

/// Build the device transpose/filter/NMS graph for the resolved output layout.
bool YoloV8Postprocessor::buildFusedPostprocessEngine()
{
    PERF_SCOPE_CATE("rpp_yolov8_build_fused_postprocess", "postprocess");
    std::unique_ptr<infer1::IBuilder> builder {infer1::createInferBuilder(logger())};
    std::unique_ptr<infer1::INetworkDefinition> network {
        builder == nullptr ? nullptr : builder->createNetwork()};
    std::unique_ptr<infer1::IBuilderConfig> builder_config {
        builder == nullptr ? nullptr : builder->createBuilderConfig()};
    if (builder == nullptr || network == nullptr || builder_config == nullptr) {
        std::cerr << "Failed to create YOLOv8 fused postprocess builder objects." << std::endl;
        return false;
    }

    infer1::Dims raw_dims{};
    raw_dims.nbDims = 2;
    raw_dims.d[0] = input_is_channel_major_ ? output_channels_ : output_anchors_;
    raw_dims.d[1] = input_is_channel_major_ ? output_anchors_ : output_channels_;
    infer1::ITensor* raw = network->addInput("yolov8_output", infer1::DataType::kFLOAT, raw_dims);
    if (raw == nullptr) {
        return false;
    }

    auto tensors=yolograph::appendPostprocess(network.get(),raw,config_);
    if(!tensors.boxes)return false;
    network->markOutput(*tensors.boxes);
    network->markOutput(*tensors.scores);
    network->markOutput(*tensors.indices);
    network->markOutput(*tensors.count);

    builder->setMaxBatchSize(1);
    builder_config->setMaxWorkspaceSize(static_cast<size_t>(16) << 20);
    builder_config->setFlag(infer1::BuilderFlag::kBF16);
    fused_engine_.reset(builder->buildEngineWithConfig(*network, *builder_config));
    fused_context_.reset(fused_engine_ == nullptr ? nullptr : fused_engine_->createExecutionContext());
    if (fused_engine_ == nullptr || fused_context_ == nullptr) {
        std::cerr << "Failed to build YOLOv8 fused RPP postprocess engine." << std::endl;
        return false;
    }

    input_index_ = fused_engine_->getBindingIndex("yolov8_output");
    boxes_index_ = fused_engine_->getBindingIndex("output_boxes");
    scores_index_ = fused_engine_->getBindingIndex("output_scores");
    max_output_index_ = fused_engine_->getBindingIndex("max_output");
    iou_threshold_index_ = fused_engine_->getBindingIndex("iou_threshold");
    score_threshold_index_ = fused_engine_->getBindingIndex("score_threshold");
    indices_index_ = fused_engine_->getBindingIndex("output_indices");
    count_index_ = fused_engine_->getBindingIndex("output_count");
    if (input_index_ < 0 || boxes_index_ < 0 || scores_index_ < 0 ||
        max_output_index_ < 0 || iou_threshold_index_ < 0 || score_threshold_index_ < 0 ||
        indices_index_ < 0 || count_index_ < 0) {
        return false;
    }

    const infer1::Dims indices_dims = fused_engine_->getBindingDimensions(indices_index_);
    indices_elements_ = volume(indices_dims);
    count_elements_ = volume(fused_engine_->getBindingDimensions(count_index_));
    if (indices_dims.nbDims > 0) {
        const int tuple = indices_dims.d[indices_dims.nbDims - 1];
        if (tuple == 2 || tuple == 3) {
            index_tuple_size_ = tuple;
        }
    }
    return indices_elements_ > 0 && count_elements_ > 0;
}

/// Allocate device outputs, NMS constants and pinned compact-result buffers.
bool YoloV8Postprocessor::allocateBuffers()
{
    boxes_bytes_ = static_cast<size_t>(output_anchors_) * 4U * sizeof(uint16_t);
    scores_bytes_ = static_cast<size_t>(output_anchors_) *
                    static_cast<size_t>(config_.class_count) * sizeof(uint16_t);
    const size_t indices_bytes = static_cast<size_t>(indices_elements_) * sizeof(int32_t);
    const size_t selected_bytes = static_cast<size_t>(indices_elements_ / index_tuple_size_) *
                                  sizeof(YoloV8SelectedDetection);
    nms_outputs_bytes_ = indices_bytes + static_cast<size_t>(count_elements_) * sizeof(int32_t);

    if (!allocate_device(&boxes_device_, boxes_bytes_, "rtMalloc YOLOv8 boxes") ||
        !allocate_device(&scores_device_, scores_bytes_ + sizeof(uint16_t), "rtMalloc YOLOv8 scores") ||
        !allocate_device(&max_output_device_, sizeof(int32_t), "rtMalloc YOLOv8 max output") ||
        !allocate_device(&iou_threshold_device_, sizeof(uint16_t), "rtMalloc YOLOv8 IoU") ||
        !allocate_device(&score_threshold_device_, sizeof(uint16_t), "rtMalloc YOLOv8 score threshold") ||
        !allocate_device(&nms_outputs_device_, nms_outputs_bytes_, "rtMalloc YOLOv8 NMS outputs") ||
        !allocate_host(&selected_host_, selected_bytes, "rtHostAlloc YOLOv8 selected detections") ||
        !allocate_host(&count_host_, sizeof(int32_t), "rtHostAlloc YOLOv8 selected count")) {
        return false;
    }
    indices_device_ = nms_outputs_device_;
    count_device_ = static_cast<unsigned char*>(nms_outputs_device_) + indices_bytes;
    return true;
}

/// Upload the fixed maximum count and BF16 score/IoU thresholds.
bool YoloV8Postprocessor::copyConstantsToDevice()
{
    const int32_t max_output = kMaxOutputBoxesPerClass;
    const uint16_t iou = float_to_bf16(config_.nms_threshold);
    const uint16_t score = float_to_bf16(config_.score_threshold);
    return check_rt(rtMemcpy(max_output_device_, &max_output, sizeof(max_output), rtMemcpyHostToDevice),
                    "rtMemcpy YOLOv8 max output") &&
           check_rt(rtMemcpy(iou_threshold_device_, &iou, sizeof(iou), rtMemcpyHostToDevice),
                    "rtMemcpy YOLOv8 IoU") &&
           check_rt(rtMemcpy(score_threshold_device_, &score, sizeof(score), rtMemcpyHostToDevice),
                    "rtMemcpy YOLOv8 score threshold");
}

/// Execute device postprocessing and download/restore only the selected detections.
bool YoloV8Postprocessor::run(const void* yolo_output_device,
                              const LetterboxInfo& letterbox,
                              std::vector<Detection>& detections,
                              rtStream_t stream,
                              YoloV8PostprocessProfile* profile)
{
    PERF_SCOPE_CATE("rpp_yolov8_postprocess_run", "postprocess");
    if (profile != nullptr) {
        *profile = {};
    }
    detections.clear();
    if (!initialized_ || yolo_output_device == nullptr || letterbox.scale <= 0.0f ||
        letterbox.source_width <= 0 || letterbox.source_height <= 0) {
        std::cerr << "YOLOv8 RPP postprocessor is not ready or letterbox metadata is invalid." << std::endl;
        return false;
    }

    const auto total_start = Clock::now();
    rtStream_t run_stream = stream;
    if (run_stream == nullptr) {
        if (owned_stream_ == nullptr &&
            !check_rt(rtStreamCreate(&owned_stream_), "rtStreamCreate YOLOv8 postprocess")) {
            return false;
        }
        run_stream = owned_stream_;
    }

    std::vector<void*> bindings(static_cast<size_t>(fused_engine_->getNbBindings()), nullptr);
    bindings[static_cast<size_t>(input_index_)] = const_cast<void*>(yolo_output_device);
    bindings[static_cast<size_t>(boxes_index_)] = boxes_device_;
    bindings[static_cast<size_t>(scores_index_)] = scores_device_;
    bindings[static_cast<size_t>(max_output_index_)] = max_output_device_;
    bindings[static_cast<size_t>(iou_threshold_index_)] = iou_threshold_device_;
    bindings[static_cast<size_t>(score_threshold_index_)] = score_threshold_device_;
    bindings[static_cast<size_t>(indices_index_)] = indices_device_;
    bindings[static_cast<size_t>(count_index_)] = count_device_;

    auto stage_start = Clock::now();
    // Read only the count before collecting exactly the selected rows. Keeping
    // this copy on the enqueue stream also removes the former pre-D2H barrier.
    if (!fused_context_->enqueue(1, bindings.data(), run_stream, nullptr) ||
        !check_rt(rtMemcpyAsync(count_host_, count_device_, sizeof(int32_t),
                               rtMemcpyDeviceToHost, run_stream), "rtMemcpyAsync YOLOv8 count") ||
        !check_rt(rtStreamSynchronize(run_stream), "rtStreamSynchronize YOLOv8 count")) {
        return false;
    }
    if (profile != nullptr) {
        // Includes the four-byte count read required to size the compact copy.
        profile->transpose_nms_ms = elapsed_ms(stage_start);
    }
    const int max_selected = indices_elements_ / index_tuple_size_;
    const int raw_selected = *static_cast<const int32_t*>(count_host_);
    if(raw_selected<0 || raw_selected>max_selected) {
        std::cerr<<"Invalid NMS count: "<<raw_selected<<" capacity="<<max_selected<<std::endl;
        return false;
    }
    const int selected = std::min(raw_selected,kYoloMaxDetections);
    const size_t selected_bytes = static_cast<size_t>(selected) * sizeof(YoloV8SelectedDetection);
    stage_start = Clock::now();
    // Collect selected rows on the device instead of transferring the complete detection head.
    if (selected > 0 && !collectSelectedToHost(run_stream, selected)) {
        return false;
    }
    if (profile != nullptr) {
        // Collection and compact D2H share one stream completion wait.
        profile->device_to_host_ms = elapsed_ms(stage_start);
        profile->device_to_host_bytes = sizeof(int32_t) + selected_bytes;
    }
    stage_start = Clock::now();
    const bool parsed = parseCompactDetections(selected, letterbox, detections);
    if (profile != nullptr) {
        profile->decode_nms_ms = elapsed_ms(stage_start);
        profile->total_ms = elapsed_ms(total_start);
    }

    return parsed;
}

/// Stage selected device data in SRAM and download only compact valid records.
bool YoloV8Postprocessor::collectSelectedToHost(rtStream_t stream, int selected_count)
{
    // Custom kernels access SRAM. Stage device bindings in bounded chunks;
    // never transfer candidate boxes/scores/indices to the Host.
    struct Scratch {
        rtStream_t stream;
        void* boxes = nullptr;
        void* scores = nullptr;
        void* indices = nullptr;
        void* selected = nullptr;
        bool completed = false;
        // Failed submissions may still be in flight; finish them before freeing SRAM.
        ~Scratch() {
            if (!completed) rtStreamSynchronize(stream);
            for (void* p : {boxes, scores, indices, selected}) if (p) rtFreeSram(p);
        }
    } scratch{stream};
    constexpr size_t kScoreChunkBytes = size_t(8) << 20;
    const size_t row_bytes = static_cast<size_t>(config_.class_count) * sizeof(uint16_t);
    // Even row offsets keep packed BF16 score loads aligned for odd class counts.
    const size_t chunk_rows = std::max(size_t(2), (kScoreChunkBytes / row_bytes) & ~size_t(1));
    const int rows_per_chunk = static_cast<int>(std::min(chunk_rows, static_cast<size_t>(output_anchors_)));
    const size_t selected_bytes = static_cast<size_t>(selected_count) * sizeof(YoloV8SelectedDetection);
    const size_t indices_bytes = static_cast<size_t>(selected_count) * index_tuple_size_ * sizeof(int32_t);
    if (!check_rt(rtMallocSram(&scratch.boxes, boxes_bytes_), "rtMallocSram YOLOv8 boxes") ||
        !check_rt(rtMallocSram(&scratch.scores, static_cast<size_t>(rows_per_chunk) * row_bytes + 2),
                  "rtMallocSram YOLOv8 score chunk") ||
        !check_rt(rtMallocSram(&scratch.indices, indices_bytes), "rtMallocSram YOLOv8 selected indices") ||
        !check_rt(rtMallocSram(&scratch.selected, selected_bytes), "rtMallocSram YOLOv8 selected records") ||
        !check_rt(rtMemcpyAsync(scratch.boxes, boxes_device_, boxes_bytes_, rtMemcpyDeviceToSram, stream),
                  "rtMemcpyAsync YOLOv8 boxes to SRAM") ||
        !check_rt(rtMemcpyAsync(scratch.indices, indices_device_, indices_bytes, rtMemcpyDeviceToSram, stream),
                  "rtMemcpyAsync YOLOv8 selected indices to SRAM")) {
        return false;
    }
    for (int start = 0; start < output_anchors_; start += rows_per_chunk) {
        const int rows = std::min(rows_per_chunk, output_anchors_ - start);
        const auto* source = static_cast<const unsigned char*>(scores_device_) + static_cast<size_t>(start) * row_bytes;
        if (!check_rt(rtMemcpyAsync(scratch.scores, source, static_cast<size_t>(rows) * row_bytes,
                                   rtMemcpyDeviceToSram, stream), "rtMemcpyAsync YOLOv8 score chunk to SRAM") ||
            !check_rt(launch_yolov8_collect_selected(stream, scratch.boxes, scratch.scores, scratch.indices,
                                                    scratch.selected, selected_count, output_anchors_,
                                                    config_.class_count, index_tuple_size_, config_.agnostic,
                                                    start, rows), "launch YOLOv8 selected detections")) {
            return false;
        }
    }
    if (!check_rt(rtMemcpyAsync(selected_host_, scratch.selected, selected_bytes, rtMemcpySramToHost, stream),
                  "rtMemcpyAsync YOLOv8 selected records to Host") ||
        !check_rt(rtStreamSynchronize(stream), "rtStreamSynchronize YOLOv8 selected records")) {
        return false;
    }
    scratch.completed = true;
    return true;
}

/// Decode selected records and restore clipped source-image coordinates.
bool YoloV8Postprocessor::parseCompactDetections(int count,const LetterboxInfo& geometry,std::vector<Detection>& detections) const {
    return yolograph::decodeSelected(static_cast<const YoloV8SelectedDetection*>(selected_host_),count,config_,geometry,detections);
}

/// Release the device and pinned buffers owned by the postprocessor.
void YoloV8Postprocessor::releaseBuffers()
{
    void** device_buffers[] = {&boxes_device_, &scores_device_, &max_output_device_,
                               &iou_threshold_device_, &score_threshold_device_,
                               &nms_outputs_device_};
    for (void** buffer : device_buffers) {
        if (*buffer != nullptr) {
            rtFree(*buffer);
            *buffer = nullptr;
        }
    }
    void** host_buffers[] = {&selected_host_, &count_host_};
    for (void** buffer : host_buffers) {
        if (*buffer != nullptr) {
            rtFreeHost(*buffer);
            *buffer = nullptr;
        }
    }
    indices_device_ = nullptr;
    count_device_ = nullptr;
    boxes_bytes_ = 0;
    scores_bytes_ = 0;
    nms_outputs_bytes_ = 0;
}

/// Destroy the postprocessing context and engine while its stream is still alive.
void YoloV8Postprocessor::resetEngine()
{
    initialized_ = false;
    // RPPRT retains the last enqueue stream and synchronizes it on teardown.
    // Keep both the stream and its bindings alive until the context is gone.
    fused_context_.reset();
    fused_engine_.reset();
    if (owned_stream_ != nullptr) {
        check_rt(rtStreamDestroy(owned_stream_), "rtStreamDestroy YOLOv8 postprocess");
        owned_stream_ = nullptr;
    }
    input_index_ = boxes_index_ = scores_index_ = -1;
    max_output_index_ = iou_threshold_index_ = score_threshold_index_ = -1;
    indices_index_ = count_index_ = -1;
    index_tuple_size_ = 2;
    indices_elements_ = count_elements_ = 0;
}
