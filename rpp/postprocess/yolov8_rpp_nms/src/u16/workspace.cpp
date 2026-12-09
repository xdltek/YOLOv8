#include "u16_internal.h"

#include <limits>
#include <stdexcept>

namespace yolov8_rpp_nms::u16_internal
{
namespace
{
/// Add sizes after checking that the result fits the workspace address type.
std::size_t checked_add(std::size_t left, std::size_t right)
{
    if (right > std::numeric_limits<std::size_t>::max() - left) {
        throw std::overflow_error("yolov8_rpp_nms U16 workspace size overflow");
    }
    return left + right;
}

/// Round a byte offset or count up to the required alignment.
std::size_t align_up(std::size_t value, std::size_t alignment)
{
    if (alignment == 0U) throw std::invalid_argument("workspace alignment must be nonzero");
    const std::size_t remainder = value % alignment;
    return remainder == 0U ? value : checked_add(value, alignment - remainder);
}

/// Append an aligned workspace span and record its offset.
std::size_t append(std::size_t &cursor, std::size_t bytes)
{
    const std::size_t offset = align_up(cursor, 64U);
    cursor = checked_add(offset, bytes);
    return offset;
}

/// Resolve a typed workspace/fixture address at the requested offset.
RPPdeviceptr at(RPPdeviceptr base, std::size_t offset)
{
    return base + static_cast<RPPdeviceptr>(offset);
}
}  // namespace

/// Divide an element count into complete blocks, rounding the quotient upward.
uint32_t ceil_div(uint32_t value, uint32_t divisor)
{
    if (divisor == 0U) throw std::invalid_argument("ceil_div divisor must be nonzero");
    return value / divisor + static_cast<uint32_t>(value % divisor != 0U);
}

/// Compute the number of packed IoU strips for the selected candidate count.
std::vector<PackedIouStrip> packed_iou_strips(uint16_t logical_N)
{
    if (logical_N < 64U || (logical_N % 32U) != 0U) {
        throw std::invalid_argument("packed U16 IoU requires 32-aligned N >= 64");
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
        throw std::overflow_error("packed U16 IoU matrix exceeds U32 byte ABI");
    }
    return static_cast<uint32_t>(bytes);
}

/// Lay out aligned NMS temporary buffers for the validated plan.
void prepare_workspace(PreparedPlan &plan)
{
    const RequestedConfig &config = plan.config;
    const std::size_t input_elements =
        static_cast<std::size_t>(plan.padded_N) * config.row_stride;
    const std::size_t logical_bytes =
        static_cast<std::size_t>(plan.candidate_count) * sizeof(uint16_t);
    const std::size_t physical_bytes =
        static_cast<std::size_t>(plan.physical_N) * sizeof(uint16_t);
    PreparedPlan::Workspace workspace{};
    std::size_t cursor = 0U;
    if (config.input_is_fp32) {
        workspace.has_detections_f32 = true;
        workspace.detections_f32 = append(cursor, input_elements * sizeof(float));
    }
    workspace.detections = append(cursor, (input_elements + 64U) * sizeof(uint16_t));
    workspace.bucket_source_score = append(cursor, plan.padded_N * sizeof(uint16_t));
    workspace.bucket_source_class_id = append(cursor, plan.padded_N * sizeof(uint16_t));
    workspace.bucket_source_box_index = append(cursor, plan.padded_N * sizeof(uint16_t));
    workspace.scores = append(cursor, physical_bytes + 64U * sizeof(uint16_t));
    workspace.slots = append(cursor, physical_bytes + 64U * sizeof(uint16_t));
    workspace.class_source = append(cursor, logical_bytes);
    workspace.box_source = append(cursor, logical_bytes);
    workspace.left_up_x = append(cursor, logical_bytes);
    workspace.left_up_y = append(cursor, logical_bytes);
    workspace.right_down_x = append(cursor, logical_bytes);
    workspace.right_down_y = append(cursor, logical_bytes);
    workspace.area = append(cursor, logical_bytes);
    workspace.class_id = append(cursor, logical_bytes);
    workspace.iou_matrix = append(cursor, plan.iou_matrix_bytes);
    workspace.score_status = append(cursor, physical_bytes);
    workspace.finalized = append(cursor, logical_bytes * 2U);
    workspace.num_selected = append(cursor, sizeof(uint32_t));
    if (config.output_format == NmsOutputFormat::BoxScores) {
        workspace.selected_detections = append(
            cursor, static_cast<std::size_t>(plan.candidate_count) * 6U * sizeof(float));
    }
    workspace.total_bytes = cursor;
    plan.workspace = workspace;
}

/// Bind the planned NMS workspace offsets to the allocated SRAM base.
WorkspaceView make_workspace_view(const PreparedPlan &plan,
                                  void *base_pointer,
                                  std::size_t bytes)
{
    const PreparedPlan::Workspace &workspace = plan.workspace;
    if (base_pointer == nullptr || bytes < workspace.total_bytes) {
        throw std::invalid_argument("U16 workspace is null or smaller than the prepared layout");
    }
    const auto base = static_cast<RPPdeviceptr>(reinterpret_cast<uintptr_t>(base_pointer));
    WorkspaceView view{};
    view.detections_f32 = workspace.has_detections_f32
        ? at(base, workspace.detections_f32) : 0U;
    view.detections = at(base, workspace.detections);
    view.bucket_source_score = at(base, workspace.bucket_source_score);
    view.bucket_source_class_id = at(base, workspace.bucket_source_class_id);
    view.bucket_source_box_index = at(base, workspace.bucket_source_box_index);
    view.scores = at(base, workspace.scores);
    view.slots = at(base, workspace.slots);
    view.class_source = at(base, workspace.class_source);
    view.box_source = at(base, workspace.box_source);
    view.left_up_x = at(base, workspace.left_up_x);
    view.left_up_y = at(base, workspace.left_up_y);
    view.right_down_x = at(base, workspace.right_down_x);
    view.right_down_y = at(base, workspace.right_down_y);
    view.area = at(base, workspace.area);
    view.class_id = at(base, workspace.class_id);
    view.iou_matrix = at(base, workspace.iou_matrix);
    view.score_status = at(base, workspace.score_status);
    view.finalized = at(base, workspace.finalized);
    view.num_selected = at(base, workspace.num_selected);
    view.selected_detections = plan.config.output_format == NmsOutputFormat::BoxScores
        ? at(base, workspace.selected_detections) : 0U;
    return view;
}
}  // namespace yolov8_rpp_nms::u16_internal
