#include "u32_internal.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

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

/// Multiply shape extents after checking for size overflow.
std::size_t checked_mul(std::size_t left, std::size_t right, const char *message)
{
    if (left != 0U && right > std::numeric_limits<std::size_t>::max() / left) {
        throw std::overflow_error(message);
    }
    return left * right;
}

/// Convert a size to U32 only after validating its range.
uint32_t checked_u32(uint64_t value, const char *message)
{
    if (value > std::numeric_limits<uint32_t>::max()) throw std::overflow_error(message);
    return static_cast<uint32_t>(value);
}

class LayoutBuilder
{
public:
    /// Append an aligned workspace span and record its offset.
    std::size_t append(std::size_t bytes)
    {
        cursor_ = align_up(cursor_);
        const std::size_t result = cursor_;
        cursor_ = checked_add(cursor_, bytes, "yolov8_rpp_nms U32 workspace size overflow");
        return result;
    }

    /// Finalize the aligned size of the planned workspace.
    std::size_t finish(std::size_t guard_bytes = 0U)
    {
        cursor_ = checked_add(cursor_, guard_bytes,
                              "yolov8_rpp_nms U32 workspace guard overflow");
        const std::size_t total = align_up(cursor_);
        if (total > std::numeric_limits<uint32_t>::max()) {
            throw std::overflow_error("yolov8_rpp_nms U32 workspace exceeds address ABI");
        }
        return total;
    }

private:
    std::size_t cursor_ = 0U;
};

/// Choose the power-of-two reduction extent covering the logical count.
uint16_t next_power_of_two(uint16_t value)
{
    uint32_t result = 1U;
    while (result < value) result <<= 1U;
    if (result >= 8192U) {
        throw std::invalid_argument("yolov8_rpp_nms U32 physical candidate count must be below 8192");
    }
    return static_cast<uint16_t>(result);
}

/// Choose a legal candidate-identification launch shape for the padded input.
bool choose_identify_geometry(uint32_t rows, uint16_t &block_x, uint16_t &grid_y)
{
    for (uint32_t block = 8160U; block >= 4096U; block -= 32U) {
        if (rows % block == 0U && rows / block <= std::numeric_limits<uint16_t>::max()) {
            block_x = static_cast<uint16_t>(block);
            grid_y = static_cast<uint16_t>(rows / block);
            return true;
        }
    }
    return false;
}

/// Plan device-DDR workspaces for the U32 candidate pipeline.
DeviceWorkspaceLayout make_device_layout(uint16_t candidate_count, bool split)
{
    const std::size_t candidate_bytes = checked_mul(
        static_cast<std::size_t>(candidate_count), sizeof(uint16_t),
        "yolov8_rpp_nms U32 persistent candidate plane overflow");

    LayoutBuilder builder;
    DeviceWorkspaceLayout layout{};
    if (split) {
        layout.scores = builder.append(candidate_bytes);
        layout.class_source = builder.append(candidate_bytes);
        layout.box_source_low = builder.append(candidate_bytes);
        layout.box_source_high = builder.append(candidate_bytes);
        layout.slots = builder.append(candidate_bytes);
        layout.cx = builder.append(candidate_bytes);
        layout.cy = builder.append(candidate_bytes);
        layout.width = builder.append(candidate_bytes);
        layout.height = builder.append(candidate_bytes);
    }
    layout.iou_threshold = builder.append(sizeof(uint16_t));
    layout.total_bytes = builder.finish();
    return layout;
}

struct SharedCandidateLayout
{
    std::size_t scores = 0U;
    std::size_t class_source = 0U;
    std::size_t box_source_low = 0U;
    std::size_t box_source_high = 0U;
    std::size_t slots = 0U;
    std::size_t cx = 0U;
    std::size_t cy = 0U;
    std::size_t width = 0U;
    std::size_t height = 0U;
};

/// Plan the staged SRAM workspace for one U32 macro execution tile.
std::optional<MacroSramLayout> make_macro_layout(
    const RequestedConfig &config,
    uint32_t physical_rows,
    uint32_t bucket_count,
    uint32_t bucket_begin,
    std::size_t base_offset,
    std::size_t available_sram_bytes,
    const SharedCandidateLayout *shared)
{
    const std::size_t input_elements = checked_mul(
        static_cast<std::size_t>(physical_rows), config.row_stride,
        "yolov8_rpp_nms U32 macro input element count overflow");
    const std::size_t row_bytes = checked_mul(
        static_cast<std::size_t>(physical_rows), sizeof(uint16_t),
        "yolov8_rpp_nms U32 macro source plane overflow");
    const std::size_t bucket_bytes = checked_mul(
        static_cast<std::size_t>(bucket_count), sizeof(uint16_t),
        "yolov8_rpp_nms U32 macro candidate plane overflow");

    const std::size_t bf16_bytes = checked_mul(
        input_elements, sizeof(uint16_t),
        "yolov8_rpp_nms U32 macro BF16 input overflow");
    const std::size_t fp32_row_bytes = checked_mul(
        config.row_stride, sizeof(float),
        "yolov8_rpp_nms U32 macro FP32 row overflow");

    auto build = [&](uint32_t stage_rows) {
        LayoutBuilder builder;
        (void)builder.append(base_offset);
        MacroSramLayout layout{};
        layout.has_detections_f32 = config.input_is_fp32;
        layout.f32_stage_rows = stage_rows;
        layout.detections = builder.append(checked_add(
            bf16_bytes, 128U, "yolov8_rpp_nms U32 macro BF16 guard overflow"));
        layout.bucket_source_score = builder.append(row_bytes);
        layout.bucket_source_class_id = builder.append(row_bytes);
        const std::size_t stage_bytes = config.input_is_fp32
            ? checked_mul(stage_rows, fp32_row_bytes,
                          "yolov8_rpp_nms U32 FP32 macro staging overflow")
            : 0U;
        const std::size_t reusable_bytes = std::max(row_bytes, stage_bytes);
        const std::size_t reusable_offset = builder.append(reusable_bytes);
        layout.bucket_source_box_index = reusable_offset;
        layout.detections_f32 = config.input_is_fp32 ? reusable_offset : 0U;

        if (shared != nullptr) {
            const std::size_t slice = checked_mul(
                static_cast<std::size_t>(bucket_begin), sizeof(uint16_t),
                "yolov8_rpp_nms U32 shared candidate slice overflow");
            layout.scores = checked_add(shared->scores, slice,
                                        "yolov8_rpp_nms U32 shared score offset overflow");
            layout.class_source = checked_add(
                shared->class_source, slice,
                "yolov8_rpp_nms U32 shared class offset overflow");
            layout.box_source_low = checked_add(
                shared->box_source_low, slice,
                "yolov8_rpp_nms U32 shared box-low offset overflow");
            layout.box_source_high = checked_add(
                shared->box_source_high, slice,
                "yolov8_rpp_nms U32 shared box-high offset overflow");
            layout.slots = checked_add(shared->slots, slice,
                                       "yolov8_rpp_nms U32 shared slot offset overflow");
            layout.cx = checked_add(shared->cx, slice,
                                    "yolov8_rpp_nms U32 shared cx offset overflow");
            layout.cy = checked_add(shared->cy, slice,
                                    "yolov8_rpp_nms U32 shared cy offset overflow");
            layout.width = checked_add(shared->width, slice,
                                       "yolov8_rpp_nms U32 shared width offset overflow");
            layout.height = checked_add(shared->height, slice,
                                        "yolov8_rpp_nms U32 shared height offset overflow");
            layout.winner_local = builder.append(bucket_bytes);
        } else {
            layout.scores = builder.append(bucket_bytes);
            layout.class_source = builder.append(bucket_bytes);
            layout.box_source_low = builder.append(bucket_bytes);
            layout.box_source_high = builder.append(bucket_bytes);
            layout.slots = builder.append(bucket_bytes);
            layout.winner_local = builder.append(bucket_bytes);
            layout.cx = builder.append(bucket_bytes);
            layout.cy = builder.append(bucket_bytes);
            layout.width = builder.append(bucket_bytes);
            layout.height = builder.append(bucket_bytes);
        }
        layout.total_bytes = builder.finish(512U);
        return layout;
    };

    if (!config.input_is_fp32) {
        auto layout = build(0U);
        return layout.total_bytes <= available_sram_bytes
            ? std::optional<MacroSramLayout>(layout) : std::nullopt;
    }

    if (build(1U).total_bytes > available_sram_bytes) return std::nullopt;
    uint32_t low = 1U;
    uint32_t high = physical_rows;
    while (low < high) {
        const uint32_t middle = low + (high - low + 1U) / 2U;
        if (build(middle).total_bytes <= available_sram_bytes) low = middle;
        else high = middle - 1U;
    }
    return build(low);
}

/// Plan the workspace used to reduce candidate keep flags.
ReduceSramLayout make_reduce_layout(uint16_t candidate_count,
                                    uint16_t physical_N,
                                    uint32_t iou_matrix_bytes,
                                    NmsOutputFormat output_format)
{
    const std::size_t logical_bytes = checked_mul(
        static_cast<std::size_t>(candidate_count), sizeof(uint16_t),
        "yolov8_rpp_nms U32 reduce logical plane overflow");
    const std::size_t physical_bytes = checked_mul(
        static_cast<std::size_t>(physical_N), sizeof(uint16_t),
        "yolov8_rpp_nms U32 reduce physical plane overflow");

    LayoutBuilder builder;
    ReduceSramLayout layout{};
    layout.scores = builder.append(checked_add(
        physical_bytes, 128U, "yolov8_rpp_nms U32 score guard overflow"));
    layout.slots = builder.append(checked_add(
        physical_bytes, 128U, "yolov8_rpp_nms U32 slot guard overflow"));
    layout.class_source = builder.append(logical_bytes);
    layout.box_source_low = builder.append(logical_bytes);
    layout.box_source_high = builder.append(logical_bytes);
    layout.cx = builder.append(logical_bytes);
    layout.cy = builder.append(logical_bytes);
    layout.width = builder.append(logical_bytes);
    layout.height = builder.append(logical_bytes);
    layout.left_up_x = builder.append(logical_bytes);
    layout.left_up_y = builder.append(logical_bytes);
    layout.right_down_x = builder.append(logical_bytes);
    layout.right_down_y = builder.append(logical_bytes);
    layout.area = builder.append(logical_bytes);
    layout.class_id = builder.append(logical_bytes);
    layout.iou_matrix = builder.append(iou_matrix_bytes);
    layout.score_status = builder.append(physical_bytes);
    layout.finalized = builder.append(checked_mul(
        static_cast<std::size_t>(candidate_count), 2U * sizeof(uint32_t),
        "yolov8_rpp_nms U32 selected index scratch overflow"));
    layout.num_selected = builder.append(sizeof(uint32_t));
    layout.iou_threshold = builder.append(sizeof(uint16_t));
    if (output_format == NmsOutputFormat::BoxScores) {
        layout.selected_detections = builder.append(checked_mul(
            static_cast<std::size_t>(candidate_count), 6U * sizeof(float),
            "yolov8_rpp_nms U32 selected detection scratch overflow"));
    }
    layout.total_bytes = builder.finish();
    return layout;
}

/// Validate model layout and bucket geometry before allocating a U32 plan.
void validate_config(const RequestedConfig &config)
{
    if (config.N == 0U || config.row_stride == 0U || config.num_classes == 0U) {
        throw std::invalid_argument("yolov8_rpp_nms U32 requires a nonempty model layout");
    }
    const uint32_t class_end = static_cast<uint32_t>(config.class_offset) +
        config.num_classes;
    if (config.class_offset < 4U || class_end > config.row_stride ||
        (config.has_box_confidence && config.row_stride <= 4U)) {
        throw std::invalid_argument(
            "yolov8_rpp_nms U32 requires a valid YOLO row layout");
    }
    if (config.bucket_input_row == 0U || config.bucket_block_dim_x == 0U ||
        config.bucket_block_dim_y == 0U ||
        config.bucket_input_row % config.bucket_block_dim_x != 0U) {
        throw std::invalid_argument("yolov8_rpp_nms U32 has invalid bucket geometry");
    }
}
}  // namespace

/// Validate the requested geometry and estimate its workspace and execution costs.
PreparedPlan evaluate_plan(const RequestedConfig &config, std::size_t available_sram_bytes)
{
    validate_config(config);
    if (available_sram_bytes == 0U || available_sram_bytes > kVirtualSramBytes) {
        available_sram_bytes = kVirtualSramBytes;
    }

    const uint32_t grid_x_u32 = config.bucket_input_row / config.bucket_block_dim_x;
    if (grid_x_u32 == 0U || grid_x_u32 > std::numeric_limits<uint16_t>::max() ||
        grid_x_u32 % 32U != 0U) {
        throw std::invalid_argument(
            "yolov8_rpp_nms U32 bucket grid X must be nonzero, 32-aligned, and U16-safe");
    }
    const uint32_t input_cols = ceil_div(config.N, config.bucket_input_row);
    const uint32_t grid_y = ceil_div(input_cols, config.bucket_block_dim_y);
    const uint64_t candidate_u64 = static_cast<uint64_t>(grid_x_u32) * grid_y;
    if (candidate_u64 < kMinCandidateCount || candidate_u64 > kMaxCandidateCount ||
        candidate_u64 % 32U != 0U) {
        throw std::invalid_argument(
            "yolov8_rpp_nms U32 candidate count must be 32-aligned in [128,4096]");
    }
    const uint64_t padded_u64 = static_cast<uint64_t>(config.bucket_input_row) *
        grid_y * config.bucket_block_dim_y;
    if (padded_u64 < config.N) {
        throw std::overflow_error("yolov8_rpp_nms U32 padded input underflow");
    }

    PreparedPlan plan{};
    plan.config = config;
    plan.bucket_input_col = input_cols;
    plan.bucket_grid_dim_x = static_cast<uint16_t>(grid_x_u32);
    plan.bucket_grid_dim_y = grid_y;
    plan.padded_N = checked_u32(padded_u64, "yolov8_rpp_nms U32 padded input exceeds U32 ABI");
    plan.input_padding = plan.padded_N - config.N;
    plan.candidate_count = static_cast<uint16_t>(candidate_u64);
    plan.physical_N = next_power_of_two(plan.candidate_count);
    plan.sort_padding = static_cast<uint16_t>(plan.physical_N - plan.candidate_count);
    plan.resolved_iou_matrix_format = NmsIouMatrixFormat::PackedU8;
    if (config.iou_matrix_format == NmsIouMatrixFormat::DenseU16 ||
        config.iou_matrix_format == NmsIouMatrixFormat::PackedU16) {
        plan.iou_fallback_reason = NmsIouFallbackReason::U32BackendOnlySupportsPackedU8;
    }
    plan.iou_strips = packed_iou_strips(plan.candidate_count);
    plan.iou_matrix_bytes = packed_iou_matrix_bytes(plan.candidate_count, 1U);
    plan.reduce_sram = make_reduce_layout(
        plan.candidate_count, plan.physical_N, plan.iou_matrix_bytes,
        config.output_format);
    if (plan.reduce_sram.total_bytes > available_sram_bytes) {
        throw std::invalid_argument("yolov8_rpp_nms U32 reduce phase exceeds SRAM capacity");
    }

    const std::size_t input_element_bytes = config.input_is_fp32
        ? sizeof(float) : sizeof(uint16_t);
    plan.input_bytes = checked_mul(
        checked_mul(static_cast<std::size_t>(config.N), config.row_stride,
                     "yolov8_rpp_nms U32 input element count overflow"),
        input_element_bytes, "yolov8_rpp_nms U32 input byte count overflow");

    const std::size_t logical_bytes = checked_mul(
        static_cast<std::size_t>(plan.candidate_count), sizeof(uint16_t),
        "yolov8_rpp_nms U32 candidate SRAM overflow");
    plan.candidate_sram_bytes = align_up(checked_add(
        plan.reduce_sram.height, logical_bytes,
        "yolov8_rpp_nms U32 candidate SRAM extent overflow"));
    const SharedCandidateLayout shared{
        plan.reduce_sram.scores, plan.reduce_sram.class_source,
        plan.reduce_sram.box_source_low, plan.reduce_sram.box_source_high,
        plan.reduce_sram.slots, plan.reduce_sram.cx, plan.reduce_sram.cy,
        plan.reduce_sram.width, plan.reduce_sram.height};

    auto make_partition = [&](std::size_t base_offset,
                              const SharedCandidateLayout *shared_layout)
        -> std::optional<std::pair<std::vector<MacroTile>, std::size_t>> {
        for (uint32_t macro_count = 1U;
             macro_count <= plan.bucket_grid_dim_y; ++macro_count) {
            const uint32_t base_rows = plan.bucket_grid_dim_y / macro_count;
            const uint32_t extra_rows = plan.bucket_grid_dim_y % macro_count;
            std::vector<MacroTile> macros;
            macros.reserve(macro_count);
            uint32_t bucket_y_begin = 0U;
            std::size_t peak_bytes = 0U;
            bool valid = true;
            for (uint32_t index = 0U; index < macro_count; ++index) {
                const uint32_t bucket_y_count =
                    base_rows + (index < extra_rows ? 1U : 0U);
                const uint64_t physical_rows_u64 =
                    static_cast<uint64_t>(bucket_y_count) *
                    config.bucket_block_dim_y * config.bucket_input_row;
                if (physical_rows_u64 == 0U ||
                    physical_rows_u64 > std::numeric_limits<uint16_t>::max()) {
                    valid = false;
                    break;
                }
                const uint32_t physical_rows = static_cast<uint32_t>(physical_rows_u64);
                if (static_cast<uint64_t>(physical_rows) * config.row_stride >
                    std::numeric_limits<uint32_t>::max()) {
                    valid = false;
                    break;
                }
                uint16_t identify_block_x = 0U;
                uint16_t identify_grid_y = 0U;
                if (!choose_identify_geometry(
                        physical_rows, identify_block_x, identify_grid_y)) {
                    valid = false;
                    break;
                }
                const uint64_t input_begin_u64 =
                    static_cast<uint64_t>(bucket_y_begin) *
                    config.bucket_block_dim_y * config.bucket_input_row;
                const uint32_t input_begin = checked_u32(
                    input_begin_u64,
                    "yolov8_rpp_nms U32 macro input offset exceeds U32 ABI");
                const uint32_t valid_rows = input_begin >= config.N
                    ? 0U : std::min(config.N - input_begin, physical_rows);
                const uint32_t bucket_begin = bucket_y_begin * plan.bucket_grid_dim_x;
                const uint32_t bucket_count = bucket_y_count * plan.bucket_grid_dim_x;
                if (bucket_count <= 32U || bucket_count >= 8192U) {
                    valid = false;
                    break;
                }
                const auto layout = make_macro_layout(
                    config, physical_rows, bucket_count, bucket_begin,
                    base_offset, available_sram_bytes, shared_layout);
                if (!layout) {
                    valid = false;
                    break;
                }
                peak_bytes = std::max(peak_bytes, layout->total_bytes);
                macros.push_back({bucket_y_begin, bucket_y_count, input_begin,
                                  physical_rows, valid_rows, bucket_begin, bucket_count,
                                  identify_block_x, identify_grid_y, *layout});
                bucket_y_begin += bucket_y_count;
            }
            if (valid && bucket_y_begin == plan.bucket_grid_dim_y) {
                return std::make_pair(std::move(macros), peak_bytes);
            }
        }
        return std::nullopt;
    };

    const bool input_exceeds_sram = plan.input_bytes > kVirtualSramBytes;
    std::optional<std::pair<std::vector<MacroTile>, std::size_t>> partition;
    if (!input_exceeds_sram) {
        partition = make_partition(plan.reduce_sram.total_bytes, &shared);
    }
    plan.split = input_exceeds_sram || !partition;
    if (plan.split) partition = make_partition(0U, nullptr);
    if (!partition) {
        throw std::invalid_argument(
            "yolov8_rpp_nms U32 cannot form a complete bucket-row macro partition");
    }
    plan.macros = std::move(partition->first);
    plan.macro_sram_peak_bytes = partition->second;
    plan.sram_workspace_bytes = std::max(
        plan.macro_sram_peak_bytes, plan.reduce_sram.total_bytes);
    plan.full_sram_peak_bytes = plan.sram_workspace_bytes;
    plan.device_workspace = make_device_layout(plan.candidate_count, plan.split);
    plan.selected_indices_bytes = checked_mul(
        static_cast<std::size_t>(plan.candidate_count), 2U * sizeof(uint32_t),
        "yolov8_rpp_nms U32 selected index byte count overflow");
    plan.selected_count_bytes = sizeof(uint32_t);
    plan.selected_boxes_bytes = config.output_format == NmsOutputFormat::Box
        ? checked_mul(static_cast<std::size_t>(plan.candidate_count),
                      4U * sizeof(uint16_t),
                      "yolov8_rpp_nms U32 selected box byte count overflow")
        : 0U;
    plan.selected_detections_bytes = config.output_format == NmsOutputFormat::BoxScores
        ? checked_mul(static_cast<std::size_t>(plan.candidate_count),
                      6U * sizeof(float),
                      "yolov8_rpp_nms U32 selected detection byte count overflow")
        : 0U;
    return plan;
}
}  // namespace yolov8_rpp_nms::u32_internal
