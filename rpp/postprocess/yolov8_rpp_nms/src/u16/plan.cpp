#include "u16_internal.h"

#include <limits>
#include <stdexcept>

namespace yolov8_rpp_nms::u16_internal
{
namespace
{
/// Plan zero padding and safe launch widths for candidate-count reduction.
CountPaddingPlan make_count_padding(uint16_t logical_N)
{
    if (logical_N == 0U || (logical_N & 1U) != 0U) {
        throw std::invalid_argument("U16 count reduction requires a positive even candidate count");
    }
    CountPaddingPlan result{};
    result.logical_N = logical_N;
    uint32_t reduction_N = 1U;
    while (reduction_N < logical_N) reduction_N <<= 1U;
    if (reduction_N >= 8192U) {
        throw std::invalid_argument("U16 count reduction size must be below 8192");
    }
    result.reduction_N = static_cast<uint16_t>(reduction_N);
    const uint32_t padding = reduction_N - logical_N;
    result.normal_padding_elems = padding / 32U * 32U;
    result.tail_padding_elems = padding - result.normal_padding_elems;
    if (result.tail_padding_elems != 0U && result.tail_padding_elems <= 32U) {
        if (result.normal_padding_elems >= 32U) {
            result.normal_padding_elems -= 32U;
            result.tail_padding_elems += 32U;
        } else {
            result.normal_padding_elems = 0U;
            result.tail_padding_elems = 64U;
        }
    }
    result.reserved_status_elems = logical_N + result.normal_padding_elems +
        result.tail_padding_elems;
    return result;
}

/// Reject shapes that violate backend kernel and candidate-count constraints.
void validate_shape(const RequestedConfig &config)
{
    const bool bucket_x_valid = config.bucket_input_row != 0U &&
        config.bucket_block_dim_x != 0U &&
        config.bucket_input_row % config.bucket_block_dim_x == 0U;
    const uint32_t input_cols = config.bucket_input_row == 0U
        ? 0U : ceil_div(config.N, config.bucket_input_row);
    const uint32_t grid_x = bucket_x_valid
        ? config.bucket_input_row / config.bucket_block_dim_x : 0U;
    const uint32_t grid_y = config.bucket_block_dim_y == 0U
        ? 0U : ceil_div(input_cols, config.bucket_block_dim_y);
    const uint32_t padded_N = static_cast<uint32_t>(config.bucket_input_row) *
        grid_y * config.bucket_block_dim_y;
    const uint32_t candidates = grid_x * grid_y;
    bool identify_supported = false;
    if (padded_N >= 4096U && padded_N % 32U == 0U) {
        for (uint32_t block = 8160U; block >= 4096U; block -= 32U) {
            if (padded_N % block == 0U) {
                identify_supported = true;
                break;
            }
        }
    }
    const uint32_t class_end = static_cast<uint32_t>(config.class_offset) +
        config.num_classes;
    if (config.N == 0U || config.N > std::numeric_limits<uint16_t>::max() ||
        !bucket_x_valid || config.bucket_block_dim_y == 0U || grid_x == 0U ||
        grid_y == 0U || grid_x % 32U != 0U || candidates % 32U != 0U ||
        padded_N < config.N || padded_N > std::numeric_limits<uint16_t>::max() ||
        !identify_supported || candidates < kMinCandidateCount ||
        candidates > kMaxCandidateCount || config.row_stride < 4U ||
        config.num_classes == 0U || class_end > config.row_stride ||
        config.class_offset < 4U ||
        (config.has_box_confidence && config.row_stride <= 4U)) {
        throw std::invalid_argument("U16 plan requires a valid kernel-safe padded bucket layout");
    }
}

/// Build a backend execution/workspace plan for the requested IoU mask format.
PreparedPlan make_plan_for_format(const RequestedConfig &config, NmsIouMatrixFormat format)
{
    PreparedPlan plan{};
    plan.config = config;
    plan.resolved_iou_matrix_format = format;
    plan.bucket_input_col = static_cast<uint16_t>(ceil_div(config.N, config.bucket_input_row));
    plan.bucket_grid_dim_x = static_cast<uint16_t>(
        config.bucket_input_row / config.bucket_block_dim_x);
    plan.bucket_grid_dim_y = static_cast<uint16_t>(
        ceil_div(plan.bucket_input_col, config.bucket_block_dim_y));
    plan.padded_N = static_cast<uint32_t>(config.bucket_input_row) *
        plan.bucket_grid_dim_y * config.bucket_block_dim_y;
    plan.input_padding = plan.padded_N - config.N;
    plan.candidate_count = static_cast<uint16_t>(
        plan.bucket_grid_dim_x * plan.bucket_grid_dim_y);
    plan.count_padding = make_count_padding(plan.candidate_count);
    plan.physical_N = plan.count_padding.reduction_N;
    plan.sort_padding = static_cast<uint16_t>(plan.physical_N - plan.candidate_count);
    for (uint32_t block = 8160U; block >= 4096U; block -= 32U) {
        if (plan.padded_N % block == 0U) {
            plan.identify_block_x = static_cast<uint16_t>(block);
            plan.identify_grid_y = static_cast<uint16_t>(plan.padded_N / block);
            break;
        }
    }
    switch (format) {
    case NmsIouMatrixFormat::DenseU16:
        plan.iou_matrix_bytes = static_cast<uint32_t>(plan.candidate_count) *
            plan.candidate_count * sizeof(uint16_t);
        break;
    case NmsIouMatrixFormat::PackedU16:
        plan.iou_matrix_bytes = packed_iou_matrix_bytes(plan.candidate_count, sizeof(uint16_t));
        break;
    case NmsIouMatrixFormat::PackedU8:
        plan.iou_matrix_bytes = packed_iou_matrix_bytes(plan.candidate_count, 1U);
        break;
    case NmsIouMatrixFormat::Auto:
        throw std::invalid_argument("U16 plan requires a resolved IoU matrix format");
    }
    prepare_workspace(plan);
    const std::size_t input_element_bytes = config.input_is_fp32
        ? sizeof(float) : sizeof(uint16_t);
    plan.input_bytes = static_cast<std::size_t>(config.N) * config.row_stride *
        input_element_bytes;
    plan.selected_indices_bytes = static_cast<std::size_t>(plan.candidate_count) *
        2U * sizeof(uint16_t);
    plan.selected_boxes_bytes = config.output_format == NmsOutputFormat::Box
        ? static_cast<std::size_t>(plan.candidate_count) * 4U * sizeof(uint16_t)
        : 0U;
    plan.selected_detections_bytes = config.output_format == NmsOutputFormat::BoxScores
        ? static_cast<std::size_t>(plan.candidate_count) * 6U * sizeof(float)
        : 0U;
    return plan;
}
}  // namespace

/// Validate the requested geometry and estimate its workspace and execution costs.
PreparedPlan evaluate_plan(const RequestedConfig &config, std::size_t available_sram_bytes)
{
    validate_shape(config);
    if (available_sram_bytes == 0U) available_sram_bytes = kVirtualSramBytes;
    if (config.iou_matrix_format != NmsIouMatrixFormat::Auto) {
        PreparedPlan plan = make_plan_for_format(config, config.iou_matrix_format);
        if (plan.workspace.total_bytes > available_sram_bytes) {
            throw std::invalid_argument("requested U16 IoU format exceeds available SRAM");
        }
        return plan;
    }
    for (const auto format : {NmsIouMatrixFormat::DenseU16,
                              NmsIouMatrixFormat::PackedU16,
                              NmsIouMatrixFormat::PackedU8}) {
        PreparedPlan plan = make_plan_for_format(config, format);
        if (plan.workspace.total_bytes <= available_sram_bytes) return plan;
    }
    throw std::invalid_argument("no U16 IoU format fits available SRAM");
}
}  // namespace yolov8_rpp_nms::u16_internal
