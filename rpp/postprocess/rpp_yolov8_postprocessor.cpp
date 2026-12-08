#include "rpp_yolov8_postprocessor.h"
#include "rpp_postprocess_kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>

namespace
{
constexpr int kExactCandidateCapacity = 2816;
constexpr int kNmsInputRows = 5632;
constexpr int kNmsBucketWidth = 2;
constexpr std::size_t kAlignment = 64U;
constexpr std::size_t kSramBudget = 22U * 1024U * 1024U;

std::size_t align_up(std::size_t value, std::size_t alignment)
{
    return (value + alignment - 1U) / alignment * alignment;
}

struct CandidateHandoff
{
    void* rows = nullptr;
    void* records = nullptr;
    std::uint32_t* total = nullptr;
    std::uint16_t* selected_indices = nullptr;
    std::uint32_t* selected_count = nullptr;
    void* compact = nullptr;
};

CandidateHandoff make_candidate_handoff(void* base,
                                        std::size_t rows_bytes,
                                        std::size_t records_bytes,
                                        std::size_t selected_indices_bytes)
{
    auto* cursor = static_cast<unsigned char*>(base);
    CandidateHandoff view{};
    view.rows = cursor;
    cursor += align_up(rows_bytes, kAlignment);
    view.records = cursor;
    cursor += align_up(records_bytes, kAlignment);
    view.total = reinterpret_cast<std::uint32_t*>(cursor);
    cursor += align_up(sizeof(std::uint32_t), kAlignment);
    view.selected_indices = reinterpret_cast<std::uint16_t*>(cursor);
    cursor += align_up(selected_indices_bytes, kAlignment);
    view.selected_count = reinterpret_cast<std::uint32_t*>(cursor);
    cursor += align_up(sizeof(std::uint32_t), kAlignment);
    view.compact = cursor;
    return view;
}

rpp_nms_opt::NmsArgs make_custom_nms_args(
    const YoloV8PostprocessConfig& config)
{
    rpp_nms_opt::NmsArgs args{};
    // Stable score compaction writes each real candidate into the first row of
    // a two-row bucket and leaves the neighbouring row zero. Bucket Top-1 can
    // therefore no longer replace it with an unrelated spatial candidate.
    args.model.N = kNmsInputRows;
    args.model.num_classes = static_cast<std::uint16_t>(config.class_count);
    args.model.box_offset = 0U;
    args.model.confidence_offset = 4U;
    args.model.class_offset = 4U;
    args.model.has_box_confidence = false;
    args.model.output_layout = rpp_nms_opt::NmsOutputLayout::RowMajor;
    args.hints.family = rpp_nms_opt::NmsModelFamily::YoloV8;
    args.hints.candidate_order =
        rpp_nms_opt::NmsCandidateOrder::ScaleMajorSpatial;
    args.hints.input_width = static_cast<std::uint16_t>(config.input_width);
    args.hints.input_height = static_cast<std::uint16_t>(config.input_height);
    args.geometry.policy = rpp_nms_opt::NmsGeometryPolicy::Manual;
    args.geometry.bucket_input_row = kNmsInputRows;
    args.geometry.bucket_block_dim_x = kNmsBucketWidth;
    args.geometry.bucket_block_dim_y = 1U;
    args.data_type = rpp_nms_opt::NmsDataType::BFloat16;
    args.index_type = rpp_nms_opt::NmsIndexType::Auto;
    // Dense-U16 is the qualified exact-IoU path. The preparation workspace is
    // released before NMS, so it can coexist with the small SRAM handoff under
    // the 22 MiB planning limit without using the unqualified packed backend.
    args.iou_matrix_format = rpp_nms_opt::NmsIouMatrixFormat::DenseU16;
    args.score_threshold = config.confidence_threshold;
    args.iou_threshold = config.nms_threshold;
    args.output_capacity = static_cast<std::uint32_t>(config.max_output_boxes);
    args.class_agnostic = config.agnostic;
    args.output_format = rpp_nms_opt::NmsOutputFormat::Finalize;
    return args;
}

}

YoloV8Postprocessor::~YoloV8Postprocessor()
{
    releaseResources();
}

bool YoloV8Postprocessor::allocateDeviceResources()
{
    compact_packet_bytes_ = align_up(
        2U * sizeof(std::uint32_t) +
            static_cast<std::size_t>(config_.max_output_boxes) * 6U * sizeof(float),
        kAlignment);
    candidate_rows_bytes_ = static_cast<std::size_t>(kNmsInputRows) *
        static_cast<std::size_t>(normalized_output_dimensions_) * sizeof(std::uint16_t);
    candidate_records_bytes_ = config_.has_dfl_logits
        ? static_cast<std::size_t>(kExactCandidateCapacity) * 4U * sizeof(float)
        : static_cast<std::size_t>(kNmsInputRows) * 6U * sizeof(float);
    const std::size_t flags_bytes = static_cast<std::size_t>(config_.output_rows) *
        sizeof(std::int32_t);
    selected_rows_bytes_ = static_cast<std::size_t>(kExactCandidateCapacity) *
                           sizeof(std::int32_t);
    const std::size_t selected_indices_bytes =
        static_cast<std::size_t>(config_.max_output_boxes) * 2U * sizeof(std::uint16_t);
    candidate_handoff_sram_bytes_ =
        align_up(candidate_rows_bytes_, kAlignment) +
        align_up(candidate_records_bytes_, kAlignment) +
        align_up(sizeof(std::uint32_t), kAlignment) +
        align_up(selected_indices_bytes, kAlignment) +
        align_up(sizeof(std::uint32_t), kAlignment) +
        compact_packet_bytes_;
    if (custom_nms_sram_bytes_ + candidate_handoff_sram_bytes_ > kSramBudget) {
        return false;
    }
    if (config_.has_dfl_logits) {
        const std::size_t largest_scale_rows =
            static_cast<std::size_t>(config_.input_width / 8) *
            static_cast<std::size_t>(config_.input_height / 8);
        raw_rows_bytes_ = largest_scale_rows * kYoloV8DflChannels * sizeof(std::uint16_t);
        split_scratch_bytes_ = std::max(raw_rows_bytes_, kBf16SigmoidTableBytes);
        split_classes_bytes_ = static_cast<std::size_t>(config_.output_rows) *
                               static_cast<std::size_t>(config_.class_count) *
                               sizeof(std::uint16_t);
        const std::size_t selected_logits_bytes =
            static_cast<std::size_t>(kExactCandidateCapacity) *
            kYoloV8DflChannels * sizeof(std::uint16_t);
        // Candidate indices survive the scan. The scan's two scratch planes
        // are free for the compact regression plane once indices are written.
        split_prepare_sram_bytes_ =
            align_up(split_scratch_bytes_, kAlignment) +
            align_up(split_classes_bytes_, kAlignment) +
            std::max(2U * align_up(flags_bytes, kAlignment),
                     align_up(selected_logits_bytes, kAlignment)) +
            align_up(selected_rows_bytes_, kAlignment);
        if (split_prepare_sram_bytes_ + candidate_handoff_sram_bytes_ > kSramBudget ||
            rtMalloc(&compact_device_, compact_packet_bytes_) != rtSuccess ||
            rtHostAlloc(&host_packet_, compact_packet_bytes_, 0U) != rtSuccess) {
            return false;
        }
        owns_persistent_sram_ = false;
        return true;
    }

    // Integrated YOLOv8 outputs are already normalized row-major FP32 and use
    // the same score-compaction path as split DFL outputs. SRAM workspaces are
    // allocated only while postprocessing is running, so they never overlap
    // preprocessing or model inference.
    raw_rows_bytes_ = static_cast<std::size_t>(config_.output_rows) *
        static_cast<std::size_t>(normalized_output_dimensions_) * sizeof(float);
    candidate_compact_sram_bytes_ = align_up(raw_rows_bytes_, kAlignment) +
        2U * align_up(flags_bytes, kAlignment) + align_up(selected_rows_bytes_, kAlignment);
    if (candidate_compact_sram_bytes_ + candidate_handoff_sram_bytes_ > kSramBudget ||
        rtMalloc(&compact_device_, compact_packet_bytes_) != rtSuccess ||
        rtHostAlloc(&host_packet_, compact_packet_bytes_, 0U) != rtSuccess) {
        return false;
    }
    owns_persistent_sram_ = false;
    return true;
}

bool YoloV8Postprocessor::initBf16SigmoidTable()
{
    void* table_sram = nullptr;
    if (rtMalloc(&sigmoid_table_device_, kBf16SigmoidTableBytes) != rtSuccess ||
        rtMallocSram(&table_sram, kBf16SigmoidTableBytes) != rtSuccess) {
        return false;
    }
    // Use the same device sigmoid and BF16 rounding as candidate packing.
    launch_yolov8_bf16_sigmoid_table(run_stream_, table_sram);
    const bool copied = rtGetLastError() == rtSuccess &&
        rtMemcpyAsync(sigmoid_table_device_, table_sram, kBf16SigmoidTableBytes,
                      rtMemcpySramToDevice, run_stream_) == rtSuccess;
    const bool synchronized = rtStreamSynchronize(run_stream_) == rtSuccess;
    rtFreeSram(table_sram);
    return copied && synchronized;
}

bool YoloV8Postprocessor::init(const YoloV8PostprocessConfig& config)
{
    releaseResources();
    const int expected_dimensions = config.has_dfl_logits
        ? config.class_count + 4 * config.dfl_bins
        : config.class_count + (config.has_box_confidence ? 5 : 4);
    if (config.output_rows <= 0 || config.output_dimensions != expected_dimensions ||
        config.class_count <= 0 || config.dfl_bins <= 0 ||
        config.max_output_boxes <= 0 || config.input_width <= 0 ||
        config.input_height <= 0 ||
        config.class_count > std::numeric_limits<std::uint16_t>::max() ||
        config.input_width > std::numeric_limits<std::uint16_t>::max() ||
        config.input_height > std::numeric_limits<std::uint16_t>::max()) {
        std::cerr << "Invalid YOLO postprocess configuration.\n";
        return false;
    }
    const bool valid_boundary = config.has_dfl_logits
        ? !config.output_is_fp32 : config.output_is_fp32;
    if (config.dfl_bins != 16 || !valid_boundary) {
        std::cerr << "The RPP YOLOv8 postprocessor requires BF16 planar DFL "
                     "bindings, FP32 integrated rows, and 16 DFL bins.\n";
        return false;
    }
    config_ = config;
    normalized_output_dimensions_ = config_.class_count +
        (config_.has_box_confidence ? 5 : 4);
    try {
        rpp_nms_opt::NmsWorkspace workspace{};
        workspace.sram_bytes = kSramBudget;
        const auto plan = rpp_nms_opt::compileNmsPlan(
            make_custom_nms_args(config_), workspace);
        custom_nms_sram_bytes_ = plan.sram_workspace_bytes;
        custom_nms_uses_u16_ =
            plan.resolved_index_type == rpp_nms_opt::NmsIndexType::U16;
        if (!custom_nms_uses_u16_) {
            throw std::runtime_error(
                "YOLOv8 optimized NMS requires the U16 plan");
        }
    } catch (const std::exception& error) {
        std::cerr << "Unable to initialize the project-local RPP NMS: "
                  << error.what() << '\n';
        releaseResources();
        return false;
    }
    if (!allocateDeviceResources()) {
        releaseResources();
        return false;
    }
    try {
        custom_nms_ = std::make_unique<rpp_nms_opt::NmsSramRecorder>(
            kNmsInputRows,
            static_cast<std::uint16_t>(config_.class_count));
        custom_nms_->setArgs(make_custom_nms_args(config_));
        custom_nms_->init();
    } catch (const std::exception& error) {
        std::cerr << "Project-local RPP NMS module initialization failed: "
                  << error.what() << '\n';
        releaseResources();
        return false;
    }
    if (rtStreamCreate(&run_stream_) != rtSuccess ||
        rtEventCreateWithFlags(&post_start_event_, rtEventEnableTiming) != rtSuccess ||
        rtEventCreateWithFlags(&filter_end_event_, rtEventEnableTiming) != rtSuccess ||
        rtEventCreateWithFlags(&decode_end_event_, rtEventEnableTiming) != rtSuccess ||
        rtEventCreateWithFlags(&pack_end_event_, rtEventEnableTiming) != rtSuccess ||
        rtEventCreateWithFlags(&candidate_end_event_, rtEventEnableTiming) != rtSuccess ||
        rtEventCreateWithFlags(&nms_end_event_, rtEventEnableTiming) != rtSuccess ||
        rtEventCreateWithFlags(&gather_end_event_, rtEventEnableTiming) != rtSuccess ||
        rtEventCreateWithFlags(&post_end_event_, rtEventEnableTiming) != rtSuccess ||
        rtEventCreateWithFlags(&d2h_start_event_, rtEventEnableTiming) != rtSuccess ||
        rtEventCreateWithFlags(&d2h_end_event_, rtEventEnableTiming) != rtSuccess ||
        (config_.has_dfl_logits && !initBf16SigmoidTable())) {
        releaseResources();
        return false;
    }
    initialized_ = true;
    std::cout << "[POST    ] RPP postprocess ready: rows="
              << config_.output_rows
              << ", model output="
              << (config_.output_is_fp32 ? "FP32" : "BF16")
              << ", NMS="
              << "project-local opt_nms"
              << ", D2H="
              << compact_packet_bytes_
              << " bytes\n";
    std::cout << "[POST    ] opt_nms workspace="
              << custom_nms_sram_bytes_
              << " bytes, handoff=" << candidate_handoff_sram_bytes_
              << " bytes, limit=" << kSramBudget
              << " bytes, index=U16, IoU=Dense-U16\n";
    if (config_.has_dfl_logits) {
        std::cout << "[POST    ] fused DFL/pack/compact workspace="
                  << split_prepare_sram_bytes_
                  << " bytes, limit=" << kSramBudget << " bytes\n";
    }
    return true;
}

bool YoloV8Postprocessor::run(const void* yolo_output_device,
                                    const LetterboxInfo& letterbox,
                                    std::vector<Detection>& detections,
                                    rtStream_t stream,
                                    YoloV8PostprocessProfile* profile,
                                    const std::vector<const void*>& split_dfl_outputs)
{
    detections.clear();
    if (profile) *profile = YoloV8PostprocessProfile{};
    if (!initialized_ || letterbox.scale <= 0.0F ||
        (!config_.has_dfl_logits && yolo_output_device == nullptr) ||
        (config_.has_dfl_logits && split_dfl_outputs.size() != 6U)) {
        return false;
    }
    return runDevice(yolo_output_device, letterbox, detections, stream, profile,
                     split_dfl_outputs);
}

bool YoloV8Postprocessor::prepareSplitDflCandidates(
    const std::vector<const void*>& split_dfl_outputs,
    void* handoff_sram,
    rtStream_t stream)
{
    if (!config_.has_dfl_logits || split_dfl_outputs.size() != 6U ||
        stream == nullptr || handoff_sram == nullptr) {
        return false;
    }
    const std::size_t flags_bytes = static_cast<std::size_t>(config_.output_rows) *
        sizeof(std::int32_t);
    void* workspace = nullptr;
    if (rtMallocSram(&workspace, split_prepare_sram_bytes_) != rtSuccess) {
        return false;
    }
    // Keep the complete split-head preparation chain in one bounded SRAM
    // allocation. Class filtering runs directly on the channel-major planes;
    // only score-qualified rows are materialized for opt_nms.
    auto* base = static_cast<unsigned char*>(workspace);
    auto* regression_scratch_sram = base;
    auto* classes_sram = regression_scratch_sram +
        align_up(split_scratch_bytes_, kAlignment);
    auto* selected_rows_sram = classes_sram + align_up(split_classes_bytes_, kAlignment);
    auto* flags_ping = selected_rows_sram + align_up(selected_rows_bytes_, kAlignment);
    auto* flags_pong = flags_ping + align_up(flags_bytes, kAlignment);
    auto* selected_logits_sram = flags_ping;
    const std::size_t selected_indices_bytes = custom_nms_->plan().selected_indices_bytes;
    const CandidateHandoff handoff = make_candidate_handoff(
        handoff_sram, candidate_rows_bytes_, candidate_records_bytes_,
        selected_indices_bytes);

    bool completed = true;
    const int strides[] = {8, 16, 32};
    std::size_t global_row_offset = 0U;
    std::size_t classes_offset = 0U;
    for (int scale = 0; scale < 3 && completed; ++scale) {
        const std::size_t scale_rows =
            static_cast<std::size_t>(config_.input_width / strides[scale]) *
            static_cast<std::size_t>(config_.input_height / strides[scale]);
        const std::size_t classes_bytes =
            scale_rows * static_cast<std::size_t>(config_.class_count) *
            sizeof(std::uint16_t);
        const void* classes_device = split_dfl_outputs[
            static_cast<std::size_t>(scale) * 2U + 1U];
        auto* scale_classes_sram = classes_sram + classes_offset;
        completed = classes_device != nullptr &&
            rtMemcpyAsync(scale_classes_sram, classes_device,
                          classes_bytes, rtMemcpyDeviceToSram, stream) == rtSuccess;
        if (completed) {
            launch_yolov8_class_flags_channel_major(
                stream, scale_classes_sram,
                flags_ping + global_row_offset * sizeof(std::int32_t),
                static_cast<int>(scale_rows), config_.class_count,
                config_.confidence_threshold);
            completed = rtGetLastError() == rtSuccess;
        }
        global_row_offset += scale_rows;
        classes_offset += classes_bytes;
    }
    void* prefix_sram = nullptr;
    if (completed && global_row_offset == static_cast<std::size_t>(config_.output_rows) &&
        classes_offset == split_classes_bytes_) {
        prefix_sram = launch_yolov8_candidate_prefix_scan(
            stream, flags_ping, flags_pong, config_.output_rows);
        launch_yolov8_candidate_index(
            stream, prefix_sram, selected_rows_sram, handoff.total,
            config_.output_rows, kExactCandidateCapacity);
        completed = rtGetLastError() == rtSuccess &&
            rtEventRecord(filter_end_event_, stream) == rtSuccess;
    } else {
        completed = false;
    }

    if (completed) {
        global_row_offset = 0U;
        for (int scale = 0; scale < 3 && completed; ++scale) {
            const std::size_t scale_rows =
                static_cast<std::size_t>(config_.input_width / strides[scale]) *
                static_cast<std::size_t>(config_.input_height / strides[scale]);
            const std::size_t regression_bytes =
                scale_rows * kYoloV8DflChannels * sizeof(std::uint16_t);
            const void* regression_device = split_dfl_outputs[
                static_cast<std::size_t>(scale) * 2U];
            completed = regression_device != nullptr &&
                rtMemcpyAsync(regression_scratch_sram, regression_device,
                              regression_bytes, rtMemcpyDeviceToSram, stream) == rtSuccess;
            if (completed) {
                launch_gather_yolov8_selected_dfl_scale(
                    stream, regression_scratch_sram, selected_rows_sram, handoff.total,
                    selected_logits_sram, static_cast<int>(global_row_offset),
                    static_cast<int>(scale_rows),
                    kExactCandidateCapacity);
                completed = rtGetLastError() == rtSuccess;
            }
            global_row_offset += scale_rows;
        }
        completed = completed && global_row_offset ==
            static_cast<std::size_t>(config_.output_rows);
        if (completed) {
            launch_decode_yolov8_selected_dfl(
                stream, selected_logits_sram, selected_rows_sram, handoff.total,
                handoff.records, config_.input_width, config_.input_height,
                kExactCandidateCapacity);
            completed = rtGetLastError() == rtSuccess &&
                rtEventRecord(decode_end_event_, stream) == rtSuccess;
        }
    }

    if (completed) {
        // Decode has finished reading the regression plane on this stream.
        // Reuse its scratch space for the table during candidate packing.
        completed = rtMemcpyAsync(regression_scratch_sram, sigmoid_table_device_,
                                  kBf16SigmoidTableBytes, rtMemcpyDeviceToSram,
                                  stream) == rtSuccess;
    }
    if (completed) {
        const int scale0_rows = (config_.input_width / strides[0]) *
                                (config_.input_height / strides[0]);
        const int scale1_rows = (config_.input_width / strides[1]) *
                                (config_.input_height / strides[1]);
        const int scale2_rows = (config_.input_width / strides[2]) *
                                (config_.input_height / strides[2]);
        launch_pack_yolov8_selected_scales(
            stream, handoff.records, classes_sram, regression_scratch_sram, selected_rows_sram,
            handoff.total, handoff.rows,
            scale0_rows, scale1_rows, scale2_rows,
            normalized_output_dimensions_, config_.class_count,
            kExactCandidateCapacity, kNmsBucketWidth);
        completed = rtGetLastError() == rtSuccess &&
            scale0_rows + scale1_rows + scale2_rows == config_.output_rows &&
            rtEventRecord(pack_end_event_, stream) == rtSuccess &&
            rtEventRecord(candidate_end_event_, stream) == rtSuccess &&
            rtStreamSynchronize(stream) == rtSuccess;
    }
    // Synchronization is required before releasing the temporary SRAM. The
    // following opt_nms phase consumes the persistent candidate handoff SRAM,
    // so its independently planned temporary workspace never overlaps this one.
    if (!completed) rtStreamSynchronize(stream);
    rtFreeSram(workspace);
    return completed;
}

bool YoloV8Postprocessor::compactNmsCandidates(
    const void* normalized_rows_device,
    void* handoff_sram,
    rtStream_t stream)
{
    if (normalized_rows_device == nullptr || stream == nullptr ||
        handoff_sram == nullptr) {
        return false;
    }
    const std::size_t flags_bytes = static_cast<std::size_t>(config_.output_rows) *
        sizeof(std::int32_t);

    void* workspace = nullptr;
    if (rtMallocSram(&workspace, candidate_compact_sram_bytes_) != rtSuccess) {
        return false;
    }
    auto* base = static_cast<unsigned char*>(workspace);
    auto* source_sram = base;
    auto* flags_ping = source_sram + align_up(raw_rows_bytes_, kAlignment);
    auto* flags_pong = flags_ping + align_up(flags_bytes, kAlignment);
    auto* selected_rows_sram = flags_pong + align_up(flags_bytes, kAlignment);
    const std::size_t selected_indices_bytes = custom_nms_->plan().selected_indices_bytes;
    const CandidateHandoff handoff = make_candidate_handoff(
        handoff_sram, candidate_rows_bytes_, candidate_records_bytes_,
        selected_indices_bytes);

    bool completed =
        rtMemcpyAsync(source_sram, normalized_rows_device, raw_rows_bytes_,
                      rtMemcpyDeviceToSram, stream) == rtSuccess;
    if (completed) {
        launch_compact_yolov8_integrated_candidates(
            stream, source_sram, flags_ping, flags_pong, selected_rows_sram,
            handoff.rows, handoff.records, handoff.total,
            config_.output_rows, normalized_output_dimensions_, config_.class_count,
            config_.confidence_threshold,
            kNmsInputRows, kExactCandidateCapacity, kNmsBucketWidth);
        completed = rtGetLastError() == rtSuccess &&
            rtEventRecord(candidate_end_event_, stream) == rtSuccess &&
            rtStreamSynchronize(stream) == rtSuccess;
    }
    if (!completed) rtStreamSynchronize(stream);
    rtFreeSram(workspace);
    return completed;
}

bool YoloV8Postprocessor::runCustomNms(
    const LetterboxInfo& letterbox,
    void* handoff_sram,
    rtStream_t stream)
{
    if (stream == nullptr || handoff_sram == nullptr ||
        !custom_nms_uses_u16_ || custom_nms_ == nullptr) {
        return false;
    }
    const std::size_t indices_bytes = custom_nms_->plan().selected_indices_bytes;
    if (indices_bytes == 0U) return false;
    const CandidateHandoff handoff = make_candidate_handoff(
        handoff_sram, candidate_rows_bytes_, candidate_records_bytes_, indices_bytes);
    void* nms_workspace = nullptr;
    if (rtMallocSram(&nms_workspace, custom_nms_sram_bytes_) != rtSuccess) {
        return false;
    }
    bool completed = false;
    try {
        rpp_nms_opt::NmsSramBindings bindings{};
        bindings.input = handoff.rows;
        bindings.workspace = nms_workspace;
        bindings.workspace_bytes = custom_nms_sram_bytes_;
        custom_nms_->record(bindings, reinterpret_cast<void*>(stream));
        const auto& nms_plan = custom_nms_->plan();
        auto* nms_base = static_cast<unsigned char*>(nms_workspace);
        auto* selected_indices = reinterpret_cast<std::uint16_t*>(
            nms_base + nms_plan.sram_selected_indices_offset);
        auto* selected_count = reinterpret_cast<std::uint32_t*>(
            nms_base + nms_plan.sram_num_selected_offset);
        completed =
            rtEventRecord(nms_end_event_, stream) == rtSuccess &&
            rtEventRecord(gather_end_event_, stream) == rtSuccess;
        if (completed) {
            launch_restore_yolov8_compacted_selected(
                stream, selected_indices, selected_count,
                handoff.records, config_.has_dfl_logits ? handoff.rows : nullptr,
                handoff.total, handoff.compact, kNmsInputRows, kExactCandidateCapacity,
                config_.max_output_boxes, normalized_output_dimensions_,
                config_.class_count, kNmsBucketWidth,
                letterbox.scale, letterbox.pad_x, letterbox.pad_y,
                letterbox.source_width, letterbox.source_height);
            completed = rtGetLastError() == rtSuccess &&
                rtMemcpyAsync(compact_device_, handoff.compact, compact_packet_bytes_,
                              rtMemcpySramToDevice, stream) == rtSuccess &&
                rtEventRecord(post_end_event_, stream) == rtSuccess &&
                rtEventSynchronize(post_end_event_) == rtSuccess;
        }
    } catch (const std::exception& error) {
        std::cerr << "Project-local RPP NMS execution failed: "
                  << error.what() << '\n';
    }
    if (!completed) rtStreamSynchronize(stream);
    rtFreeSram(nms_workspace);
    return completed;
}

bool YoloV8Postprocessor::runDevice(
    const void* yolo_output_device,
    const LetterboxInfo& letterbox,
    std::vector<Detection>& detections,
    rtStream_t stream,
    YoloV8PostprocessProfile* profile,
    const std::vector<const void*>& split_dfl_outputs)
{
    rtStream_t run_stream = stream != nullptr ? stream : run_stream_;
    if (run_stream == nullptr) return false;

    if (rtEventRecord(post_start_event_, run_stream) != rtSuccess) return false;
    void* handoff_sram = nullptr;
    if (rtMallocSram(&handoff_sram, candidate_handoff_sram_bytes_) != rtSuccess) {
        return false;
    }
    bool completed = false;
    if (config_.has_dfl_logits) {
        completed = prepareSplitDflCandidates(
                        split_dfl_outputs, handoff_sram, run_stream) &&
                    runCustomNms(letterbox, handoff_sram, run_stream);
    } else {
        completed =
            rtEventRecord(filter_end_event_, run_stream) == rtSuccess &&
            rtEventRecord(decode_end_event_, run_stream) == rtSuccess &&
            rtEventRecord(pack_end_event_, run_stream) == rtSuccess &&
            compactNmsCandidates(
                yolo_output_device, handoff_sram, run_stream) &&
            runCustomNms(letterbox, handoff_sram, run_stream);
    }
    if (!completed) rtStreamSynchronize(run_stream);
    rtFreeSram(handoff_sram);
    if (!completed) return false;
    float device_ms = 0.0F;
    if (rtEventElapsedTime(&device_ms, post_start_event_, post_end_event_) !=
        rtSuccess) {
        return false;
    }
    float filter_ms = 0.0F;
    float decode_ms = 0.0F;
    float pack_ms = 0.0F;
    float candidate_ms = 0.0F;
    float nms_core_ms = 0.0F;
    float gather_ms = 0.0F;
    float compact_ms = 0.0F;
    if (rtEventElapsedTime(&filter_ms, post_start_event_, filter_end_event_) !=
            rtSuccess ||
        rtEventElapsedTime(&decode_ms, filter_end_event_, decode_end_event_) !=
            rtSuccess ||
        rtEventElapsedTime(&pack_ms, decode_end_event_, pack_end_event_) !=
            rtSuccess ||
        rtEventElapsedTime(&candidate_ms, pack_end_event_, candidate_end_event_) !=
            rtSuccess ||
        rtEventElapsedTime(&nms_core_ms, candidate_end_event_, nms_end_event_) !=
            rtSuccess ||
        rtEventElapsedTime(&gather_ms, nms_end_event_, gather_end_event_) !=
            rtSuccess ||
        rtEventElapsedTime(&compact_ms, gather_end_event_, post_end_event_) !=
            rtSuccess) {
        return false;
    }

    // The complete postprocess result packet is returned with one and only one
    // device-to-host transfer. NMS, class selection, confidence evaluation,
    // source-coordinate restoration, and compaction have already completed on
    // RPP before this boundary.
    if (rtEventRecord(d2h_start_event_, run_stream) != rtSuccess ||
        rtMemcpyAsync(host_packet_, compact_device_, compact_packet_bytes_,
                      rtMemcpyDeviceToHost, run_stream) != rtSuccess ||
        rtEventRecord(d2h_end_event_, run_stream) != rtSuccess ||
        rtEventSynchronize(d2h_end_event_) != rtSuccess) {
        return false;
    }
    float d2h_ms = 0.0F;
    if (rtEventElapsedTime(&d2h_ms, d2h_start_event_, d2h_end_event_) !=
        rtSuccess) {
        return false;
    }
    const auto parse_start = std::chrono::steady_clock::now();
    const auto* header = static_cast<const std::uint32_t*>(host_packet_);
    if (header[1] > static_cast<std::uint32_t>(kExactCandidateCapacity)) {
        std::cerr << "YOLOv8 postprocess candidate capacity exceeded: "
                  << header[1] << " > " << kExactCandidateCapacity << '\n';
        return false;
    }
    const auto* records = reinterpret_cast<const float*>(header + 2);
    const std::uint32_t selected_count = std::min<std::uint32_t>(
        header[0], static_cast<std::uint32_t>(config_.max_output_boxes));
    const int selected = static_cast<int>(selected_count);
    detections.reserve(static_cast<std::size_t>(selected));
    for (int index = 0; index < selected; ++index) {
        const float* record = records + static_cast<std::size_t>(index) * 6U;
        const int class_id = static_cast<int>(record[5]);
        if (class_id < 0 || class_id >= config_.class_count) continue;
        const float score = record[4];
        if (!std::isfinite(score) || score < config_.confidence_threshold) continue;
        const cv::Rect box(static_cast<int>(record[0]),
                           static_cast<int>(record[1]),
                           static_cast<int>(record[2]),
                           static_cast<int>(record[3]));
        if (!box.empty()) detections.push_back({class_id, score, box});
    }
    const double parse_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - parse_start).count();
    if (profile != nullptr) {
        const double attributed_ms = static_cast<double>(
            filter_ms + decode_ms + pack_ms + candidate_ms + nms_core_ms +
            gather_ms + compact_ms);
        profile->nms_device_ms = static_cast<double>(device_ms);
        profile->class_filter_device_ms = static_cast<double>(filter_ms);
        profile->dfl_decode_device_ms = static_cast<double>(decode_ms);
        profile->head_pack_device_ms = static_cast<double>(pack_ms);
        profile->candidate_compact_device_ms = static_cast<double>(candidate_ms);
        profile->nms_core_device_ms = static_cast<double>(nms_core_ms);
        profile->selected_gather_device_ms = static_cast<double>(gather_ms);
        profile->compact_device_ms = static_cast<double>(compact_ms);
        profile->timing_residual_ms = std::max(
            0.0, static_cast<double>(device_ms) - attributed_ms);
        profile->device_to_host_device_ms = static_cast<double>(d2h_ms);
        profile->host_parse_ms = parse_ms;
        profile->device_total_ms = static_cast<double>(device_ms + d2h_ms);
        profile->device_to_host_bytes = compact_packet_bytes_;
        profile->logical_output_bytes = 2U * sizeof(std::uint32_t) +
            detections.size() * 6U * sizeof(float);
    }
    return true;
}

void YoloV8Postprocessor::releaseResources()
{
    if (run_stream_) rtStreamSynchronize(run_stream_);
    custom_nms_.reset();
    if (post_start_event_) rtEventDestroy(post_start_event_);
    if (filter_end_event_) rtEventDestroy(filter_end_event_);
    if (decode_end_event_) rtEventDestroy(decode_end_event_);
    if (pack_end_event_) rtEventDestroy(pack_end_event_);
    if (candidate_end_event_) rtEventDestroy(candidate_end_event_);
    if (nms_end_event_) rtEventDestroy(nms_end_event_);
    if (gather_end_event_) rtEventDestroy(gather_end_event_);
    if (post_end_event_) rtEventDestroy(post_end_event_);
    if (d2h_start_event_) rtEventDestroy(d2h_start_event_);
    if (d2h_end_event_) rtEventDestroy(d2h_end_event_);
    post_start_event_ = filter_end_event_ = decode_end_event_ = nullptr;
    pack_end_event_ = nullptr;
    candidate_end_event_ = nms_end_event_ = gather_end_event_ = nullptr;
    post_end_event_ = nullptr;
    d2h_start_event_ = d2h_end_event_ = nullptr;
    if (compact_device_) rtFree(compact_device_);
    if (sigmoid_table_device_) rtFree(sigmoid_table_device_);
    if (host_packet_) rtFreeHost(host_packet_);
    compact_device_ = host_packet_ = nullptr;
    sigmoid_table_device_ = nullptr;
    compact_packet_bytes_ = 0U;
    raw_rows_bytes_ = 0U;
    selected_rows_bytes_ = 0U;
    split_scratch_bytes_ = 0U;
    split_classes_bytes_ = 0U;
    split_prepare_sram_bytes_ = 0U;
    candidate_rows_bytes_ = 0U;
    candidate_records_bytes_ = 0U;
    candidate_handoff_sram_bytes_ = 0U;
    candidate_compact_sram_bytes_ = 0U;
    custom_nms_sram_bytes_ = 0U;
    custom_nms_uses_u16_ = false;
    normalized_output_dimensions_ = 0;
    owns_persistent_sram_ = false;
    if (run_stream_) rtStreamDestroy(run_stream_);
    run_stream_ = nullptr;
    initialized_ = false;
}
