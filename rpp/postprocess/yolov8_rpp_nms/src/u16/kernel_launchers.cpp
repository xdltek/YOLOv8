#include "u16_internal.h"
#include "kernel_utils.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace yolov8_rpp_nms::u16_internal
{
namespace
{
/// Submit a validated NMS kernel with explicit tail launch parameters.
void launch_kernel_with_tail(RPPmodule module,
                             RPPstream stream,
                             const char *kernel_name,
                             dim3 grid,
                             dim3 block,
                             dim3 tail_block,
                             std::vector<uint32_t> params)
{
    RPPfunction function{};
    if (rppModuleGetFunction(&function, module, kernel_name) != RPP_SUCCESS) {
        throw std::runtime_error("failed to resolve U16 kernel function");
    }
    void *kernel_params[64]{};
    if (params.size() > 64U) throw std::invalid_argument("U16 kernel parameter count exceeds limit");
    for (std::size_t index = 0U; index < params.size(); ++index) {
        kernel_params[index] = &params[index];
    }
    void *extra_params[3] = {&tail_block.x, &tail_block.y, &tail_block.z};
    logKernelLaunchVerbose(kernel_name, grid, block, tail_block, params);
    if (rppLaunchKernel(function, grid.x, grid.y, grid.z,
                        block.x, block.y, block.z, 0U, stream,
                        kernel_params, extra_params) != RPP_SUCCESS) {
        throw std::runtime_error("failed to enqueue U16 kernel");
    }
}

/// Submit a validated NMS kernel with the supplied parameters and launch shape.
void launch_kernel(RPPmodule module,
                   RPPstream stream,
                   const char *kernel_name,
                   dim3 grid,
                   dim3 block,
                   std::vector<uint32_t> params)
{
    launch_kernel_with_tail(module, stream, kernel_name, grid, block, block,
                            std::move(params));
}

/// Reject an absent kernel argument before submitting device work.
void require_pointer(RPPdeviceptr pointer, const char *message)
{
    if (pointer == 0U) throw std::invalid_argument(message);
}
}  // namespace

/// Choose an aligned padding tile within the kernel thread and SRAM limits.
uint32_t input_padding_tile_elements(uint32_t total_elements)
{
    const uint32_t maximum = std::min(total_elements / 32U * 32U, 8128U);
    for (uint32_t tile = maximum; tile > 32U; tile -= 32U) {
        if (total_elements % tile == 0U) return tile;
    }
    return 0U;
}

/// Initialize the padded input region before candidate selection.
void launch_input_padding(RPPmodule module,
                          RPPstream stream,
                          RPPdeviceptr destination,
                          uint32_t total_elements)
{
    if (total_elements == 0U) return;
    if (total_elements <= 32U || total_elements % 32U != 0U) {
        throw std::invalid_argument("U16 aligned padding requires >32 aligned elements");
    }
    const uint32_t tile = input_padding_tile_elements(total_elements);
    if (tile != 0U) {
        const uint32_t unroll = total_elements / tile;
        if (unroll > std::numeric_limits<uint16_t>::max()) {
            throw std::invalid_argument("U16 padding unroll exceeds kernel ABI");
        }
        launch_kernel(module, stream, "yolov8_rpp_nms_input_padding", {1U, 1U, 1U}, {tile, 1U, 1U},
                      {static_cast<uint32_t>(destination), tile * 2U, unroll});
        return;
    }
    while (total_elements != 0U) {
        uint32_t chunk = std::min(total_elements, 8128U) / 32U * 32U;
        if (total_elements - chunk == 32U) chunk -= 32U;
        if (chunk <= 32U) throw std::invalid_argument("cannot form U16 padding launch");
        launch_kernel(module, stream, "yolov8_rpp_nms_input_padding", {1U, 1U, 1U}, {chunk, 1U, 1U},
                      {static_cast<uint32_t>(destination), chunk * 2U, 1U});
        destination += static_cast<RPPdeviceptr>(chunk) * sizeof(uint16_t);
        total_elements -= chunk;
    }
}

/// Initialize the remaining padded tail with a boundary-safe kernel launch.
void launch_input_padding_tail(RPPmodule module,
                               RPPstream stream,
                               RPPdeviceptr destination,
                               uint32_t elements)
{
    if (elements == 0U) return;
    if (elements <= 32U || elements >= 8160U) {
        throw std::invalid_argument("U16 tail padding requires 32 < elements < 8160");
    }
    launch_kernel(module, stream, "yolov8_rpp_nms_input_padding_tail", {1U, 1U, 1U},
                  {elements, 1U, 1U}, {static_cast<uint32_t>(destination), elements});
}

/// Convert staged FP32 input records to the BF16 NMS working representation.
void launch_f32_to_bf16(RPPmodule module,
                         RPPstream stream,
                         RPPdeviceptr input,
                         RPPdeviceptr output,
                         uint32_t elements)
{
    if (elements == 0U) return;
    const uint32_t block = std::min(elements, 8160U) / 32U * 32U;
    if (block <= 32U) {
        throw std::invalid_argument("U16 cannot form aligned FP32 conversion launch");
    }
    const uint32_t grid = elements / block + static_cast<uint32_t>(elements % block != 0U);
    const uint32_t tail = elements - (grid - 1U) * block;
    launch_kernel_with_tail(
        module, stream, "yolov8_rpp_opt_vector_cvt_32_16", {grid, 1U, 1U}, {block, 1U, 1U},
        {tail, 1U, 1U},
        {static_cast<uint32_t>(input), static_cast<uint32_t>(output),
         0U, 2U, 1U, block * 4U, block * 2U});
}

/// Sort the candidate score/index tuples with the bitonic kernel.
void launch_bitonic_sort(RPPmodule module,
                         RPPstream stream,
                         RPPdeviceptr scores,
                         RPPdeviceptr slots,
                         uint16_t physical_N)
{
    if (physical_N < 128U || physical_N >= 8192U ||
        (physical_N & static_cast<uint16_t>(physical_N - 1U)) != 0U) {
        throw std::invalid_argument("U16 bitonic sort requires power-of-two 128 <= N < 8192");
    }
    require_pointer(scores, "U16 bitonic sort requires scores");
    require_pointer(slots, "U16 bitonic sort requires slots");
    uint16_t stages = 0U;
    for (uint16_t value = physical_N; value > 1U; value >>= 1U) ++stages;
    const uint32_t pairs = physical_N / 2U;
    launch_kernel(module, stream, "yolov8_rpp_nms_bitonic_sort", {1U, 1U, 1U}, {pairs, 1U, 1U},
                  {static_cast<uint32_t>(scores), static_cast<uint32_t>(slots),
                   physical_N, pairs, stages});
}

/// Assign input rows to candidate buckets using the validated launch geometry.
void launch_bucket_identify(RPPmodule module,
                            RPPstream stream,
                            RPPdeviceptr input,
                            RPPdeviceptr source_score,
                            RPPdeviceptr source_class,
                            RPPdeviceptr source_box,
                            uint16_t score_threshold,
                            uint16_t N,
                            uint16_t row_stride,
                            uint16_t num_classes,
                            uint16_t class_offset,
                            bool has_box_confidence,
                            uint16_t box_index_base,
                            uint16_t block_x,
                            uint16_t grid_y)
{
    launch_kernel(module, stream, "yolov8_rpp_nms_bucket_identify", {1U, grid_y, 1U}, {block_x, 1U, 1U},
                  {static_cast<uint32_t>(input), static_cast<uint32_t>(source_score),
                   static_cast<uint32_t>(source_class), static_cast<uint32_t>(source_box),
                   score_threshold, N, block_x, row_stride, num_classes, class_offset,
                   static_cast<uint32_t>(has_box_confidence), box_index_base,
                   static_cast<uint32_t>(block_x) * row_stride * 2U,
                   static_cast<uint32_t>(block_x) * 2U});
}

/// Select the highest-scoring row in each candidate bucket.
void launch_bucket_top1(RPPmodule module,
                        RPPstream stream,
                        RPPdeviceptr source_score,
                        RPPdeviceptr source_class,
                        RPPdeviceptr top_score,
                        RPPdeviceptr top_class,
                        RPPdeviceptr top_box,
                        RPPdeviceptr top_slot,
                        uint16_t N,
                        uint16_t input_row,
                        uint16_t block_x,
                        uint16_t block_y,
                        uint16_t grid_x,
                        uint16_t grid_y,
                        uint16_t box_index_base)
{
    const uint16_t count = static_cast<uint16_t>(grid_x * grid_y);
    launch_kernel(module, stream, "yolov8_rpp_nms_u16_bucket_top1_score_index", {1U, 1U, 1U},
                  {grid_x, grid_y, 1U},
                  {static_cast<uint32_t>(source_score), static_cast<uint32_t>(source_class),
                   static_cast<uint32_t>(top_score), static_cast<uint32_t>(top_class),
                   static_cast<uint32_t>(top_box), static_cast<uint32_t>(top_slot),
                   N, input_row, block_x, block_y, grid_x, grid_y, count, box_index_base});
}

/// Gather sorted candidate boxes into the IoU comparison layout.
void launch_pre_iou_gather(RPPmodule module,
                           RPPstream stream,
                           RPPdeviceptr input, RPPdeviceptr scores, RPPdeviceptr slots,
                           RPPdeviceptr class_source, RPPdeviceptr box_source,
                           RPPdeviceptr x1, RPPdeviceptr y1, RPPdeviceptr x2,
                           RPPdeviceptr y2, RPPdeviceptr area, RPPdeviceptr class_id,
                           uint16_t input_N, uint16_t logical_N, uint16_t physical_N,
                           uint16_t row_stride, uint16_t cx_offset, uint16_t cy_offset,
                           uint16_t width_offset, uint16_t height_offset,
                           uint16_t box_index_base)
{
    if (logical_N < 64U || logical_N > physical_N) {
        throw std::invalid_argument("U16 pre-IoU gather has invalid N");
    }
    launch_kernel(module, stream, "yolov8_rpp_nms_u16_bitonic_pre_iou_box_gather", {1U, 1U, 1U},
                  {logical_N, 1U, 1U},
                  {static_cast<uint32_t>(input), static_cast<uint32_t>(scores),
                   static_cast<uint32_t>(slots), static_cast<uint32_t>(class_source),
                   static_cast<uint32_t>(box_source), static_cast<uint32_t>(x1),
                   static_cast<uint32_t>(y1), static_cast<uint32_t>(x2),
                   static_cast<uint32_t>(y2), static_cast<uint32_t>(area),
                   static_cast<uint32_t>(class_id), input_N, logical_N, physical_N,
                   row_stride, cx_offset, cy_offset, width_offset, height_offset,
                   box_index_base});
}

/// Gather the selected original boxes into the configured output buffer.
void launch_selected_box_gather(RPPmodule module,
                                RPPstream stream,
                                 RPPdeviceptr input, RPPdeviceptr scores,
                                 RPPdeviceptr slots, RPPdeviceptr box_source,
                                 RPPdeviceptr cx, RPPdeviceptr cy, RPPdeviceptr width,
                                 RPPdeviceptr height, uint16_t logical_N,
                                 uint16_t physical_N,
                                 uint16_t row_stride, uint16_t cx_offset,
                                uint16_t cy_offset, uint16_t width_offset,
                                uint16_t height_offset, uint16_t box_index_base)
{
    if (logical_N < 64U || logical_N > physical_N) {
        throw std::invalid_argument("U16 selected-box gather has invalid N");
    }
    launch_kernel(module, stream, "yolov8_rpp_nms_u16_bitonic_selected_box_gather", {1U, 1U, 1U},
                  {logical_N, 1U, 1U},
                  {static_cast<uint32_t>(input), static_cast<uint32_t>(scores),
                    static_cast<uint32_t>(slots), static_cast<uint32_t>(box_source),
                    static_cast<uint32_t>(cx), static_cast<uint32_t>(cy),
                    static_cast<uint32_t>(width), static_cast<uint32_t>(height),
                    row_stride, cx_offset, cy_offset,
                    width_offset, height_offset, box_index_base});
}

/// Gather selected xyxy, score and class records for Host output.
void launch_box_scores_gather(RPPmodule module,
                              RPPstream stream,
                              RPPdeviceptr input,
                              RPPdeviceptr scores,
                              RPPdeviceptr slots,
                              RPPdeviceptr class_source,
                              RPPdeviceptr box_source,
                              RPPdeviceptr selected_detections,
                              uint16_t logical_N,
                              uint16_t row_stride,
                              uint16_t cx_offset,
                              uint16_t cy_offset,
                              uint16_t width_offset,
                              uint16_t height_offset,
                              uint16_t box_index_base)
{
    if (logical_N < 64U || logical_N >= 8192U) {
        throw std::invalid_argument("U16 box-score gather has invalid N");
    }
    launch_kernel(module, stream, "yolov8_rpp_nms_u16_bitonic_box_scores_gather",
                  {1U, 1U, 1U}, {logical_N, 1U, 1U},
                  {static_cast<uint32_t>(input), static_cast<uint32_t>(scores),
                   static_cast<uint32_t>(slots), static_cast<uint32_t>(class_source),
                   static_cast<uint32_t>(box_source),
                   static_cast<uint32_t>(selected_detections), row_stride,
                   cx_offset, cy_offset, width_offset, height_offset, box_index_base});
}

/// Compute overlap suppression information in the U16 IoU representation.
void launch_iou_u16(RPPmodule module,
                    RPPstream stream,
                    const PreparedPlan &plan,
                    const WorkspaceView &workspace,
                    uint16_t threshold)
{
    const bool packed = plan.resolved_iou_matrix_format == NmsIouMatrixFormat::PackedU16;
    const char *kernel = plan.config.class_agnostic
        ? "yolov8_rpp_nms_u16_iou_class_agnostic" : "yolov8_rpp_nms_u16_iou_class_aware";
    const auto launch_one = [&](uint16_t row, uint16_t height, uint16_t width,
                                uint32_t matrix_elements) {
        const RPPdeviceptr geometry_offset = static_cast<RPPdeviceptr>(row) * sizeof(uint16_t);
        std::vector<uint32_t> params = {
            threshold, static_cast<uint32_t>(workspace.left_up_x + geometry_offset),
            static_cast<uint32_t>(workspace.left_up_y + geometry_offset),
            static_cast<uint32_t>(workspace.right_down_x + geometry_offset),
            static_cast<uint32_t>(workspace.right_down_y + geometry_offset),
            static_cast<uint32_t>(workspace.area + geometry_offset)};
        if (!plan.config.class_agnostic) {
            params.push_back(static_cast<uint32_t>(workspace.class_id + geometry_offset));
        }
        params.push_back(static_cast<uint32_t>(workspace.iou_matrix +
            static_cast<RPPdeviceptr>(matrix_elements) * sizeof(uint16_t)));
        params.push_back(static_cast<uint32_t>(width) * sizeof(uint16_t));
        params.push_back(0U);
        launch_kernel(module, stream, kernel, {1U, height, 1U}, {width, 1U, 1U}, std::move(params));
    };
    if (packed) {
        for (const auto &strip : packed_iou_strips(plan.candidate_count)) {
            launch_one(strip.row_begin, strip.height, strip.width, strip.matrix_offset);
        }
    } else {
        launch_one(0U, plan.candidate_count, plan.candidate_count, 0U);
    }
}

/// Compute overlap suppression information in packed U8 strips.
void launch_iou_u8(RPPmodule module,
                   RPPstream stream,
                   const PreparedPlan &plan,
                   const WorkspaceView &workspace,
                   uint16_t threshold)
{
    const char *kernel = plan.config.class_agnostic
        ? "yolov8_rpp_nms_u16_iou_class_agnostic_u8" : "yolov8_rpp_nms_u16_iou_class_aware_u8";
    for (const auto &strip : packed_iou_strips(plan.candidate_count)) {
        const RPPdeviceptr offset = static_cast<RPPdeviceptr>(strip.row_begin) * sizeof(uint16_t);
        std::vector<uint32_t> params = {
            threshold, static_cast<uint32_t>(workspace.left_up_x + offset),
            static_cast<uint32_t>(workspace.left_up_y + offset),
            static_cast<uint32_t>(workspace.right_down_x + offset),
            static_cast<uint32_t>(workspace.right_down_y + offset),
            static_cast<uint32_t>(workspace.area + offset)};
        if (!plan.config.class_agnostic) {
            params.push_back(static_cast<uint32_t>(workspace.class_id + offset));
        }
        params.push_back(static_cast<uint32_t>(workspace.iou_matrix + strip.matrix_offset));
        params.push_back(strip.width);
        params.push_back(0U);
        launch_kernel(module, stream, kernel, {1U, strip.height, 1U},
                      {strip.width, 1U, 1U}, std::move(params));
    }
}

/// Apply U16 overlap masks to the sorted candidate scores.
void launch_post_iou_u16(RPPmodule module,
                         RPPstream stream,
                         const PreparedPlan &plan,
                         const WorkspaceView &workspace)
{
    const bool packed = plan.resolved_iou_matrix_format == NmsIouMatrixFormat::PackedU16;
    if (packed) {
        for (const auto &strip : packed_iou_strips(plan.candidate_count)) {
            launch_kernel(module, stream, "yolov8_rpp_nms_u16_bitonic_post_iou_score_suppress", {1U, 1U, 1U},
                          {strip.width, 1U, 1U},
                          {strip.height, static_cast<uint32_t>(strip.width) * 2U,
                           static_cast<uint32_t>(workspace.iou_matrix +
                               static_cast<RPPdeviceptr>(strip.matrix_offset) * sizeof(uint16_t)),
                           static_cast<uint32_t>(workspace.scores +
                               static_cast<RPPdeviceptr>(strip.row_begin) * sizeof(uint16_t))});
        }
        return;
    }
    launch_kernel(module, stream, "yolov8_rpp_nms_u16_bitonic_post_iou_score_suppress", {1U, 1U, 1U},
                  {plan.candidate_count, 1U, 1U},
                  {plan.candidate_count,
                   static_cast<uint32_t>(plan.candidate_count) * 2U,
                   static_cast<uint32_t>(workspace.iou_matrix),
                   static_cast<uint32_t>(workspace.scores)});
}

/// Apply packed U8 overlap masks to the sorted candidate scores.
void launch_post_iou_u8(RPPmodule module,
                        RPPstream stream,
                        const PreparedPlan &plan,
                        const WorkspaceView &workspace)
{
    for (const auto &strip : packed_iou_strips(plan.candidate_count)) {
        launch_kernel(module, stream, "yolov8_rpp_nms_bitonic_post_iou_score_suppress_u8", {1U, 1U, 1U},
                      {strip.width, 1U, 1U},
                      {strip.height, strip.width,
                       static_cast<uint32_t>(workspace.iou_matrix + strip.matrix_offset),
                       static_cast<uint32_t>(workspace.scores +
                           static_cast<RPPdeviceptr>(strip.row_begin) * sizeof(uint16_t))});
    }
}

/// Prepare per-candidate keep flags for the final count reduction.
void launch_pre_count(RPPmodule module,
                      RPPstream stream,
                      RPPdeviceptr scores,
                      RPPdeviceptr status,
                      uint16_t physical_N)
{
    launch_kernel(module, stream, "yolov8_rpp_nms_bitonic_pre_count", {1U, 1U, 1U},
                  {physical_N, 1U, 1U},
                  {static_cast<uint32_t>(scores), static_cast<uint32_t>(status), physical_N});
}

/// Reduce keep flags into the selected output count.
void launch_count(RPPmodule module,
                  RPPstream stream,
                  RPPdeviceptr status,
                  RPPdeviceptr count,
                  uint16_t physical_N)
{
    launch_kernel(module, stream, "yolov8_rpp_nms_count_scores", {1U, 1U, 1U},
                  {physical_N / 2U, 1U, 1U},
                  {static_cast<uint32_t>(status), static_cast<uint32_t>(count), physical_N});
}

/// Finalize the selected-index output using the computed keep flags.
void launch_finalize(RPPmodule module,
                     RPPstream stream,
                     RPPdeviceptr slots,
                     RPPdeviceptr class_source,
                     RPPdeviceptr box_source,
                     RPPdeviceptr selected_indices,
                     uint16_t logical_N,
                     uint16_t physical_N)
{
    launch_kernel(module, stream, "yolov8_rpp_nms_u16_bitonic_finalize", {1U, 1U, 1U},
                  {logical_N, 1U, 1U},
                  {static_cast<uint32_t>(slots), static_cast<uint32_t>(class_source),
                   static_cast<uint32_t>(box_source), static_cast<uint32_t>(selected_indices),
                   logical_N, physical_N});
}
}  // namespace yolov8_rpp_nms::u16_internal
