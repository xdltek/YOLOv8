#include "u32_internal.h"
#include "kernel_utils.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace yolov8_rpp_nms::u32_internal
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
        throw std::runtime_error("failed to resolve U32 kernel function");
    }
    void *kernel_params[64]{};
    if (params.size() > 64U) throw std::invalid_argument("U32 kernel parameter count exceeds limit");
    for (std::size_t index = 0U; index < params.size(); ++index) {
        kernel_params[index] = &params[index];
    }
    void *extra_params[3] = {&tail_block.x, &tail_block.y, &tail_block.z};
    logKernelLaunchVerbose(kernel_name, grid, block, tail_block, params);
    if (rppLaunchKernel(function, grid.x, grid.y, grid.z,
                        block.x, block.y, block.z, 0U, stream,
                        kernel_params, extra_params) != RPP_SUCCESS) {
        throw std::runtime_error("failed to enqueue U32 kernel");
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
void launch_input_padding(RPPmodule module, RPPstream stream,
                          RPPdeviceptr destination, uint32_t total_elements)
{
    if (total_elements == 0U) return;
    if (total_elements <= 32U || total_elements % 32U != 0U) {
        throw std::invalid_argument("U32 aligned padding requires >32 aligned elements");
    }
    const uint32_t tile = input_padding_tile_elements(total_elements);
    if (tile != 0U) {
        const uint32_t unroll = total_elements / tile;
        if (unroll > std::numeric_limits<uint16_t>::max()) {
            throw std::invalid_argument("U32 padding unroll exceeds kernel ABI");
        }
        launch_kernel(module, stream, "yolov8_rpp_nms_input_padding", {1U, 1U, 1U},
                      {tile, 1U, 1U},
                      {static_cast<uint32_t>(destination), tile * 2U, unroll});
        return;
    }
    while (total_elements != 0U) {
        uint32_t chunk = std::min(total_elements, 8128U) / 32U * 32U;
        if (total_elements - chunk == 32U) chunk -= 32U;
        if (chunk <= 32U) throw std::invalid_argument("cannot form U32 padding launch");
        launch_kernel(module, stream, "yolov8_rpp_nms_input_padding", {1U, 1U, 1U},
                      {chunk, 1U, 1U},
                      {static_cast<uint32_t>(destination), chunk * 2U, 1U});
        destination += static_cast<RPPdeviceptr>(chunk) * sizeof(uint16_t);
        total_elements -= chunk;
    }
}

/// Initialize the remaining padded tail with a boundary-safe kernel launch.
void launch_input_padding_tail(RPPmodule module, RPPstream stream,
                               RPPdeviceptr destination, uint32_t elements)
{
    if (elements <= 32U || elements >= 8192U) {
        throw std::invalid_argument("U32 tail padding requires 32 < elements < 8192");
    }
    launch_kernel(module, stream, "yolov8_rpp_nms_input_padding_tail", {1U, 1U, 1U},
                  {elements, 1U, 1U},
                  {static_cast<uint32_t>(destination), elements});
}

/// Convert staged FP32 input records to the BF16 NMS working representation.
void launch_f32_to_bf16(RPPmodule module, RPPstream stream,
                         RPPdeviceptr input, RPPdeviceptr output,
                         uint32_t elements)
{
    if (elements == 0U) return;
    const uint32_t block = std::min(elements, 8160U) / 32U * 32U;
    if (block <= 32U) {
        throw std::invalid_argument("U32 cannot form aligned FP32 conversion launch");
    }
    const uint32_t grid = elements / block + static_cast<uint32_t>(elements % block != 0U);
    const uint32_t tail = elements - (grid - 1U) * block;
    launch_kernel_with_tail(
        module, stream, "yolov8_rpp_opt_vector_cvt_32_16", {grid, 1U, 1U}, {block, 1U, 1U},
        {tail, 1U, 1U},
        {static_cast<uint32_t>(input), static_cast<uint32_t>(output),
         0U, 2U, 1U, block * 4U, block * 2U});
}

/// Assign input rows to candidate buckets using the validated launch geometry.
void launch_bucket_identify(
    RPPmodule module, RPPstream stream, RPPdeviceptr input,
    RPPdeviceptr source_score, RPPdeviceptr source_class,
    RPPdeviceptr source_box, uint16_t score_threshold, uint16_t N,
    uint16_t row_stride, uint16_t num_classes, uint16_t class_offset,
    bool has_box_confidence, uint16_t box_index_base, uint16_t block_x,
    uint16_t grid_y)
{
    launch_kernel(module, stream, "yolov8_rpp_nms_bucket_identify", {1U, grid_y, 1U},
                  {block_x, 1U, 1U},
                  {static_cast<uint32_t>(input), static_cast<uint32_t>(source_score),
                   static_cast<uint32_t>(source_class), static_cast<uint32_t>(source_box),
                   score_threshold, N, block_x, row_stride, num_classes, class_offset,
                   static_cast<uint32_t>(has_box_confidence), box_index_base,
                   static_cast<uint32_t>(block_x) * row_stride * 2U,
                   static_cast<uint32_t>(block_x) * 2U});
}

/// Select the highest-scoring row in each candidate bucket.
void launch_bucket_top1(
    RPPmodule module, RPPstream stream, RPPdeviceptr source_score,
    RPPdeviceptr source_class, RPPdeviceptr scores, RPPdeviceptr class_source,
    RPPdeviceptr box_source_low, RPPdeviceptr box_source_high,
    RPPdeviceptr slots, RPPdeviceptr winner_local, uint16_t N,
    uint16_t source_row_stride, uint16_t tile_x, uint16_t tile_y,
    uint16_t bins_x, uint16_t bins_y, uint32_t box_index_base,
    uint16_t slot_index_base)
{
    const uint32_t count = static_cast<uint32_t>(bins_x) * bins_y;
    if (count <= 32U || count >= 8192U ||
        source_row_stride != static_cast<uint32_t>(bins_x) * tile_x ||
        N != static_cast<uint32_t>(source_row_stride) * bins_y * tile_y) {
        throw std::invalid_argument("U32 bucket Top1 has invalid launch geometry");
    }
    launch_kernel(module, stream, "yolov8_rpp_nms_u32_bucket_top1_score_index",
                  {1U, 1U, 1U}, {bins_x, bins_y, 1U},
                  {static_cast<uint32_t>(source_score),
                   static_cast<uint32_t>(source_class),
                   static_cast<uint32_t>(scores),
                   static_cast<uint32_t>(class_source),
                   static_cast<uint32_t>(box_source_low),
                   static_cast<uint32_t>(box_source_high),
                   static_cast<uint32_t>(slots),
                   static_cast<uint32_t>(winner_local), N, source_row_stride,
                   tile_x, tile_y, bins_x, bins_y, count, box_index_base,
                   slot_index_base});
}

/// Select per-bucket winners and gather their box/score records.
void launch_bucket_top1_box_gather(
    RPPmodule module, RPPstream stream, RPPdeviceptr input,
    RPPdeviceptr scores, RPPdeviceptr winner_local, RPPdeviceptr center_x,
    RPPdeviceptr center_y, RPPdeviceptr width, RPPdeviceptr height,
    uint16_t logical_N, uint16_t row_stride,
    uint16_t cx_offset, uint16_t cy_offset, uint16_t width_offset,
    uint16_t height_offset)
{
    if (logical_N <= 32U || logical_N >= 8192U) {
        throw std::invalid_argument("U32 winner gather has invalid logical N");
    }
    launch_kernel(module, stream, "yolov8_rpp_nms_u32_bucket_top1_box_gather",
                  {1U, 1U, 1U}, {logical_N, 1U, 1U},
                  {static_cast<uint32_t>(input), static_cast<uint32_t>(scores),
                   static_cast<uint32_t>(winner_local), static_cast<uint32_t>(center_x),
                   static_cast<uint32_t>(center_y), static_cast<uint32_t>(width),
                   static_cast<uint32_t>(height), row_stride,
                   cx_offset, cy_offset, width_offset, height_offset});
}

/// Sort the candidate score/index tuples with the bitonic kernel.
void launch_bitonic_sort(RPPmodule module, RPPstream stream,
                         RPPdeviceptr scores, RPPdeviceptr slots,
                         uint16_t physical_N)
{
    if (physical_N < 128U || physical_N >= 8192U ||
        (physical_N & static_cast<uint16_t>(physical_N - 1U)) != 0U) {
        throw std::invalid_argument("U32 bitonic sort requires power-of-two 128 <= N < 8192");
    }
    require_pointer(scores, "U32 bitonic sort requires scores");
    require_pointer(slots, "U32 bitonic sort requires slots");
    uint16_t stages = 0U;
    for (uint16_t value = physical_N; value > 1U; value >>= 1U) ++stages;
    const uint32_t pairs = physical_N / 2U;
    launch_kernel(module, stream, "yolov8_rpp_nms_bitonic_sort", {1U, 1U, 1U},
                  {pairs, 1U, 1U},
                  {static_cast<uint32_t>(scores), static_cast<uint32_t>(slots),
                   physical_N, pairs, stages});
}

/// Gather sorted candidate boxes into the IoU comparison layout.
void launch_pre_iou_gather(
    RPPmodule module, RPPstream stream, RPPdeviceptr scores,
    RPPdeviceptr slots, RPPdeviceptr class_source, RPPdeviceptr cx,
    RPPdeviceptr cy, RPPdeviceptr width, RPPdeviceptr height,
    RPPdeviceptr left_up_x, RPPdeviceptr left_up_y,
    RPPdeviceptr right_down_x, RPPdeviceptr right_down_y,
    RPPdeviceptr area, RPPdeviceptr class_id,
    uint16_t logical_N, uint16_t physical_N)
{
    if (logical_N <= 32U || logical_N >= 8192U || logical_N > physical_N) {
        throw std::invalid_argument("U32 pre-IoU gather has invalid N");
    }
    launch_kernel(module, stream, "yolov8_rpp_nms_u32_bitonic_pre_iou_box_gather",
                  {1U, 1U, 1U}, {logical_N, 1U, 1U},
                  {static_cast<uint32_t>(scores),
                   static_cast<uint32_t>(slots),
                   static_cast<uint32_t>(class_source), static_cast<uint32_t>(cx),
                   static_cast<uint32_t>(cy), static_cast<uint32_t>(width),
                   static_cast<uint32_t>(height), static_cast<uint32_t>(left_up_x),
                   static_cast<uint32_t>(left_up_y), static_cast<uint32_t>(right_down_x),
                   static_cast<uint32_t>(right_down_y), static_cast<uint32_t>(area),
                   static_cast<uint32_t>(class_id), logical_N, physical_N});
}

/// Gather the selected original boxes into the configured output buffer.
void launch_selected_box_gather(
    RPPmodule module, RPPstream stream, RPPdeviceptr scores,
    RPPdeviceptr slots, RPPdeviceptr candidate_cx, RPPdeviceptr candidate_cy,
    RPPdeviceptr candidate_width, RPPdeviceptr candidate_height,
    RPPdeviceptr center_x, RPPdeviceptr center_y, RPPdeviceptr width,
    RPPdeviceptr height, uint16_t logical_N, uint16_t physical_N)
{
    if (logical_N <= 32U || logical_N >= 8192U || logical_N > physical_N) {
        throw std::invalid_argument("U32 selected-box gather has invalid N");
    }
    launch_kernel(module, stream, "yolov8_rpp_nms_u32_bitonic_selected_box_gather",
                  {1U, 1U, 1U}, {logical_N, 1U, 1U},
                  {static_cast<uint32_t>(scores), static_cast<uint32_t>(slots),
                   static_cast<uint32_t>(candidate_cx),
                   static_cast<uint32_t>(candidate_cy),
                   static_cast<uint32_t>(candidate_width),
                   static_cast<uint32_t>(candidate_height),
                   static_cast<uint32_t>(center_x), static_cast<uint32_t>(center_y),
                   static_cast<uint32_t>(width), static_cast<uint32_t>(height),
                   logical_N, physical_N});
}

/// Gather selected xyxy, score and class records for Host output.
void launch_box_scores_gather(
    RPPmodule module, RPPstream stream, RPPdeviceptr scores,
    RPPdeviceptr slots, RPPdeviceptr class_source, RPPdeviceptr candidate_cx,
    RPPdeviceptr candidate_cy, RPPdeviceptr candidate_width,
    RPPdeviceptr candidate_height, RPPdeviceptr selected_detections,
    uint16_t logical_N, uint16_t physical_N)
{
    if (logical_N <= 32U || logical_N >= 8192U || logical_N > physical_N) {
        throw std::invalid_argument("U32 box-score gather has invalid N");
    }
    launch_kernel(module, stream, "yolov8_rpp_nms_u32_bitonic_box_scores_gather",
                  {1U, 1U, 1U}, {logical_N, 1U, 1U},
                  {static_cast<uint32_t>(scores), static_cast<uint32_t>(slots),
                   static_cast<uint32_t>(class_source),
                   static_cast<uint32_t>(candidate_cx),
                   static_cast<uint32_t>(candidate_cy),
                   static_cast<uint32_t>(candidate_width),
                   static_cast<uint32_t>(candidate_height),
                   static_cast<uint32_t>(selected_detections), logical_N, physical_N});
}

/// Compute overlap suppression information in packed U8 strips.
void launch_iou_u8(RPPmodule module, RPPstream stream,
                   const PreparedPlan &plan, const ReduceSramView &workspace)
{
    const char *kernel = plan.config.class_agnostic
        ? "yolov8_rpp_nms_u32_iou_class_agnostic_u8" : "yolov8_rpp_nms_u32_iou_class_aware_u8";
    for (const auto &strip : plan.iou_strips) {
        const RPPdeviceptr offset = static_cast<RPPdeviceptr>(strip.row_begin) * sizeof(uint16_t);
        std::vector<uint32_t> params = {
            static_cast<uint32_t>(workspace.iou_threshold),
            static_cast<uint32_t>(workspace.left_up_x + offset),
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

/// Apply packed U8 overlap masks to the sorted candidate scores.
void launch_post_iou_u8(RPPmodule module, RPPstream stream,
                        const PreparedPlan &plan,
                        const ReduceSramView &workspace)
{
    for (const auto &strip : plan.iou_strips) {
        launch_kernel(module, stream, "yolov8_rpp_nms_bitonic_post_iou_score_suppress_u8",
                      {1U, 1U, 1U}, {strip.width, 1U, 1U},
                      {strip.height, strip.width,
                       static_cast<uint32_t>(workspace.iou_matrix + strip.matrix_offset),
                       static_cast<uint32_t>(workspace.scores +
                           static_cast<RPPdeviceptr>(strip.row_begin) * sizeof(uint16_t))});
    }
}

/// Prepare per-candidate keep flags for the final count reduction.
void launch_pre_count(RPPmodule module, RPPstream stream,
                      RPPdeviceptr scores, RPPdeviceptr status,
                      uint16_t physical_N)
{
    launch_kernel(module, stream, "yolov8_rpp_nms_bitonic_pre_count", {1U, 1U, 1U},
                  {physical_N, 1U, 1U},
                  {static_cast<uint32_t>(scores), static_cast<uint32_t>(status), physical_N});
}

/// Reduce keep flags into the selected output count.
void launch_count(RPPmodule module, RPPstream stream,
                  RPPdeviceptr status, RPPdeviceptr count,
                  uint16_t physical_N)
{
    launch_kernel(module, stream, "yolov8_rpp_nms_count_scores", {1U, 1U, 1U},
                  {physical_N / 2U, 1U, 1U},
                  {static_cast<uint32_t>(status), static_cast<uint32_t>(count), physical_N});
}

/// Finalize the selected-index output using the computed keep flags.
void launch_finalize(RPPmodule module, RPPstream stream,
                     RPPdeviceptr slots, RPPdeviceptr class_source,
                     RPPdeviceptr box_source_low, RPPdeviceptr box_source_high,
                     RPPdeviceptr selected_indices, uint16_t logical_N,
                     uint16_t physical_N)
{
    if (logical_N <= 32U || logical_N >= 8192U || logical_N > physical_N) {
        throw std::invalid_argument("U32 finalize has invalid N");
    }
    launch_kernel(module, stream, "yolov8_rpp_nms_u32_bitonic_finalize",
                  {1U, 1U, 1U}, {logical_N, 1U, 1U},
                  {static_cast<uint32_t>(slots), static_cast<uint32_t>(class_source),
                   static_cast<uint32_t>(box_source_low),
                   static_cast<uint32_t>(box_source_high),
                   static_cast<uint32_t>(selected_indices), logical_N, physical_N});
}
}  // namespace yolov8_rpp_nms::u32_internal
