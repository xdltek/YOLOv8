#include "u32_internal.h"

#include <limits>
#include <stdexcept>

namespace yolov8_rpp_nms::u32_internal
{
namespace
{
/// Add sizes after checking that the result fits the workspace address type.
std::size_t checked_add(std::size_t left, std::size_t right, const char *message)
{
    if (right > std::numeric_limits<std::size_t>::max() - left) {
        throw std::overflow_error(message);
    }
    return left + right;
}

/// Bind a planned workspace span to the provided base address.
RPPdeviceptr bind(RPPdeviceptr base, std::size_t offset)
{
    if (offset > std::numeric_limits<uint32_t>::max()) {
        throw std::overflow_error("yolov8_rpp_nms U32 workspace offset exceeds address ABI");
    }
    return base + static_cast<RPPdeviceptr>(offset);
}

/// Reject an absent workspace base before creating typed subviews.
RPPdeviceptr require_base(void *base, std::size_t bytes,
                          std::size_t required, const char *message)
{
    if (base == nullptr || bytes < required) throw std::invalid_argument(message);
    return static_cast<RPPdeviceptr>(reinterpret_cast<uintptr_t>(base));
}
}  // namespace

/// Divide an element count into complete blocks, rounding the quotient upward.
uint32_t ceil_div(uint32_t value, uint32_t divisor)
{
    if (divisor == 0U) throw std::invalid_argument("yolov8_rpp_nms U32 ceil_div divisor is zero");
    return value / divisor + static_cast<uint32_t>(value % divisor != 0U);
}

/// Round a byte offset or count up to the required alignment.
std::size_t align_up(std::size_t value, std::size_t alignment)
{
    if (alignment == 0U) throw std::invalid_argument("yolov8_rpp_nms U32 alignment is zero");
    const std::size_t remainder = value % alignment;
    return remainder == 0U ? value
                           : checked_add(value, alignment - remainder,
                                         "yolov8_rpp_nms U32 alignment overflow");
}

/// Compute the number of packed IoU strips for the selected candidate count.
std::vector<PackedIouStrip> packed_iou_strips(uint16_t logical_N)
{
    if (logical_N < 64U || logical_N % 32U != 0U) {
        throw std::invalid_argument(
            "yolov8_rpp_nms U32 packed U8 IoU requires 32-aligned N >= 64");
    }
    std::vector<PackedIouStrip> strips;
    uint32_t row_begin = 0U;
    uint32_t matrix_offset = 0U;
    while (row_begin < logical_N) {
        const uint32_t remaining = static_cast<uint32_t>(logical_N) - row_begin;
        const uint32_t height = remaining <= 96U ? remaining : 64U;
        strips.push_back({static_cast<uint16_t>(row_begin),
                          static_cast<uint16_t>(height),
                          static_cast<uint16_t>(remaining), matrix_offset});
        matrix_offset += height * remaining;
        row_begin += height;
    }
    return strips;
}

/// Compute the checked storage required by the packed IoU mask matrix.
uint32_t packed_iou_matrix_bytes(uint16_t logical_N, uint32_t element_bytes)
{
    if (element_bytes == 0U) throw std::invalid_argument("IoU element size must be nonzero");
    const auto strips = packed_iou_strips(logical_N);
    const auto &last = strips.back();
    const uint64_t elements = static_cast<uint64_t>(last.matrix_offset) +
        static_cast<uint64_t>(last.height) * last.width;
    const uint64_t bytes = elements * element_bytes;
    if (bytes > std::numeric_limits<uint32_t>::max()) {
        throw std::overflow_error("packed U32 IoU matrix exceeds U32 byte ABI");
    }
    return static_cast<uint32_t>(bytes);
}

/// Bind device-DDR workspace offsets to the supplied allocation.
DeviceWorkspaceView make_device_workspace_view(const PreparedPlan &plan,
                                               void *base_pointer,
                                               std::size_t bytes)
{
    const auto base = require_base(base_pointer, bytes, plan.device_workspace.total_bytes,
                                   "yolov8_rpp_nms U32 device workspace is too small");
    const auto &layout = plan.device_workspace;
    return {bind(base, layout.scores),
            bind(base, layout.class_source), bind(base, layout.box_source_low),
            bind(base, layout.box_source_high), bind(base, layout.slots),
            bind(base, layout.cx), bind(base, layout.cy),
            bind(base, layout.width), bind(base, layout.height),
            bind(base, layout.iou_threshold)};
}

/// Bind the SRAM tile used to stage input records.
InputSramView make_input_sram_view(const MacroTile &macro,
                                   void *base_pointer,
                                   std::size_t bytes)
{
    const auto base = require_base(base_pointer, bytes, macro.sram.total_bytes,
                                   "yolov8_rpp_nms U32 macro SRAM is too small");
    const auto &layout = macro.sram;
    return {layout.has_detections_f32 ? bind(base, layout.detections_f32) : 0U,
            bind(base, layout.detections)};
}

/// Bind the SRAM views used by candidate bucket identification.
IdentifySramView make_identify_sram_view(const MacroTile &macro,
                                         void *base_pointer,
                                         std::size_t bytes)
{
    const auto base = require_base(base_pointer, bytes, macro.sram.total_bytes,
                                   "yolov8_rpp_nms U32 macro SRAM is too small");
    const auto &layout = macro.sram;
    return {bind(base, layout.detections), bind(base, layout.bucket_source_score),
            bind(base, layout.bucket_source_class_id),
            bind(base, layout.bucket_source_box_index)};
}

/// Bind the SRAM views used by bucket Top-1 selection.
Top1SramView make_top1_sram_view(const MacroTile &macro,
                                 void *base_pointer,
                                 std::size_t bytes)
{
    const auto base = require_base(base_pointer, bytes, macro.sram.total_bytes,
                                   "yolov8_rpp_nms U32 Top1 SRAM is too small");
    const auto &layout = macro.sram;
    return {bind(base, layout.bucket_source_score), bind(base, layout.bucket_source_class_id),
            bind(base, layout.scores), bind(base, layout.class_source),
            bind(base, layout.box_source_low), bind(base, layout.box_source_high),
            bind(base, layout.slots), bind(base, layout.winner_local)};
}

/// Bind SRAM buffers used to gather candidate boxes and scores.
BoxGatherSramView make_box_gather_sram_view(const MacroTile &macro,
                                            void *base_pointer,
                                            std::size_t bytes)
{
    const auto base = require_base(base_pointer, bytes, macro.sram.total_bytes,
                                   "yolov8_rpp_nms U32 box gather SRAM is too small");
    const auto &layout = macro.sram;
    return {bind(base, layout.detections), bind(base, layout.scores),
            bind(base, layout.winner_local), bind(base, layout.cx), bind(base, layout.cy),
            bind(base, layout.width), bind(base, layout.height)};
}

/// Bind the SRAM reduction and selected-count work buffers.
ReduceSramView make_reduce_sram_view(const PreparedPlan &plan,
                                     void *base_pointer,
                                     std::size_t bytes)
{
    const auto base = require_base(base_pointer, bytes, plan.reduce_sram.total_bytes,
                                   "yolov8_rpp_nms U32 reduce SRAM is too small");
    const auto &layout = plan.reduce_sram;
    return {bind(base, layout.scores), bind(base, layout.slots),
            bind(base, layout.class_source), bind(base, layout.box_source_low),
            bind(base, layout.box_source_high), bind(base, layout.cx), bind(base, layout.cy),
            bind(base, layout.width), bind(base, layout.height),
            bind(base, layout.left_up_x), bind(base, layout.left_up_y),
            bind(base, layout.right_down_x), bind(base, layout.right_down_y),
            bind(base, layout.area), bind(base, layout.class_id),
            bind(base, layout.iou_matrix), bind(base, layout.score_status),
            bind(base, layout.finalized), bind(base, layout.num_selected),
            bind(base, layout.iou_threshold),
            plan.config.output_format == NmsOutputFormat::BoxScores
                ? bind(base, layout.selected_detections) : 0U};
}
}  // namespace yolov8_rpp_nms::u32_internal
