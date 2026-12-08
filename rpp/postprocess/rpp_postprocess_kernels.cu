#include "rpp_postprocess_kernels.cuh"

#include <__clang_cuda_builtin_vars.h>
#include <drvapi_error_string.h>
#include <rpp_com.h>
#include <rpp_drv_api.h>
#include <rpp_math.h>
#include <rpp_runtime.h>

#include <cstdint>

namespace
{
constexpr unsigned int kCandidateRowsPerBlock = 8U;

union FloatBits
{
    std::uint32_t bits;
    float value;
};

__device__ float bf16_to_float(std::uint16_t value)
{
    FloatBits converted;
    converted.bits = static_cast<std::uint32_t>(value) << 16U;
    return converted.value;
}
__device__ std::uint16_t float_to_bf16(float value)
{
    FloatBits converted;
    converted.value = value;
    const std::uint32_t rounding_bias =
        0x7FFFU + ((converted.bits >> 16U) & 1U);
    return static_cast<std::uint16_t>((converted.bits + rounding_bias) >> 16U);
}

__global__ void bf16_sigmoid_table_kernel(std::uint16_t* table)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const float logit = bf16_to_float(static_cast<std::uint16_t>(index));
    table[index] = float_to_bf16(rpp_div(1.0F, 1.0F + rpp_expf(-logit)));
}

__device__ __attribute__((always_inline)) inline float dfl_expectation(
    const std::uint16_t* logits,
    int direction,
    int anchors,
    int index)
{
    float maximum = bf16_to_float(logits[direction * 16 * anchors + index]);
    for (int bin = 1; bin < 16; ++bin) {
        maximum = rpp_max(
            maximum,
            bf16_to_float(logits[(direction * 16 + bin) * anchors + index]));
    }
    float total = 0.0F;
    float weighted = 0.0F;
    float weight = 0.0F;
    for (int bin = 0; bin < 16; ++bin) {
        const float value = rpp_expf(rpp_max(
            bf16_to_float(logits[(direction * 16 + bin) * anchors + index]) - maximum,
            -80.0F));
        total += value;
        weighted += value * weight;
        weight += 1.0F;
    }
    return rpp_div(weighted, total);
}

__global__ void gather_selected_dfl_scale_kernel(
    const std::uint16_t* logits,
    const int* selected_rows,
    const std::uint32_t* candidate_total,
    std::uint16_t* selected_logits,
    int global_row_offset,
    int scale_anchors,
    int capacity)
{
    const int rank = blockIdx.x * blockDim.x + threadIdx.x;
    const int channel = blockIdx.y * blockDim.y + threadIdx.y;
    const int total = rpp_min(static_cast<int>(candidate_total[0]), capacity);
    const int safe_rank = rpp_min(rank, rpp_max(total - 1, 0));
    const int local_index = selected_rows[safe_rank] - global_row_offset;
    const int safe_local = rpp_min(rpp_max(local_index, 0), scale_anchors - 1);
    const short active = static_cast<short>(
        rank < total && local_index >= 0 && local_index < scale_anchors);
    // The decoder reads rank zero as its safe address for an empty frame.
    const short empty_first = static_cast<short>(
        total == 0 && rank == 0 && global_row_offset == 0);
    const auto logit = static_cast<std::uint16_t>(rpp_select(
        0, static_cast<int>(logits[channel * scale_anchors + safe_local]), active));
    rpp_storemask(selected_logits + channel * capacity + safe_rank,
                  logit, static_cast<short>(active | empty_first));
}

__global__ void decode_selected_dfl_boxes_kernel(
    const std::uint16_t* logits,
    const int* selected_rows,
    const std::uint32_t* candidate_total,
    float* boxes,
    int stride8_columns,
    int stride8_rows,
    int stride16_rows,
    int capacity)
{
    const int rank = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rpp_min(static_cast<int>(candidate_total[0]), capacity);
    const int safe_rank = rpp_min(rank, rpp_max(total - 1, 0));
    const int global_row = selected_rows[safe_rank];
    const short stride16 = static_cast<short>(global_row >= stride8_rows);
    const short stride32 = static_cast<short>(global_row >= stride8_rows + stride16_rows);
    const int scale_row = global_row - rpp_select(
        rpp_select(0, stride8_rows, stride16), stride8_rows + stride16_rows, stride32);
    const int columns = rpp_select(
        rpp_select(stride8_columns, stride8_columns / 2, stride16),
        stride8_columns / 4, stride32);
    const float scale = rpp_select(rpp_select(8.0F, 16.0F, stride16), 32.0F, stride32);
    // Empty frames use rank zero as a safe read address during packing.
    const short active = static_cast<short>(rank < total || (total == 0 && rank == 0));
    const int y = scale_row / columns;
    const int x = scale_row - y * columns;
    const float left = dfl_expectation(logits, 0, capacity, safe_rank);
    const float top = dfl_expectation(logits, 1, capacity, safe_rank);
    const float right = dfl_expectation(logits, 2, capacity, safe_rank);
    const float bottom = dfl_expectation(logits, 3, capacity, safe_rank);
    rpp_storemask(
        boxes + safe_rank * 4,
        (static_cast<float>(x) + 0.5F + (right - left) * 0.5F) * scale,
        active);
    rpp_storemask(
        boxes + safe_rank * 4 + 1,
        (static_cast<float>(y) + 0.5F + (bottom - top) * 0.5F) * scale,
        active);
    rpp_storemask(boxes + safe_rank * 4 + 2, (left + right) * scale, active);
    rpp_storemask(boxes + safe_rank * 4 + 3, (top + bottom) * scale, active);
}


__global__ void pack_yolov8_channel_major_kernel(
    const float* boxes,
    const std::uint16_t* classes,
    std::uint16_t* row_major,
    int rows,
    int class_count)
{
    const int row = blockIdx.x;
    const int channel = threadIdx.x;
    const int box_channel = rpp_min(channel, 3);
    const int class_channel = rpp_max(channel - 4, 0);
    const float box_value = boxes[row * 4 + box_channel];
    const float class_logit = bf16_to_float(classes[class_channel * rows + row]);
    const float probability = rpp_div(1.0F, 1.0F + rpp_expf(-class_logit));
    float value = rpp_select(
        box_value, probability, static_cast<short>(channel >= 4));
    row_major[row * (class_count + 4) + channel] = float_to_bf16(value);
}

__global__ void compact_candidate_flags_fp32_kernel(
    const float* rows, int* flags, int row_count, int dimensions,
    int class_count, float threshold)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int safe = rpp_min(index, row_count - 1);
    const float* row = rows + safe * dimensions;
    float best = row[4];
    for (int class_id = 1; class_id < class_count; ++class_id) {
        best = rpp_max(best, row[4 + class_id]);
    }
    rpp_storemask(flags + safe, static_cast<int>(best >= threshold),
                  static_cast<short>(index < row_count));
}

__global__ void class_flags_channel_major_bf16_kernel(
    const std::uint16_t* classes, int* flags, int row_count,
    int class_count, float threshold)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int safe = rpp_min(index, row_count - 1);
    float best_logit = bf16_to_float(classes[safe]);
    for (int class_id = 1; class_id < class_count; ++class_id) {
        best_logit = rpp_max(
            best_logit,
            bf16_to_float(classes[class_id * row_count + safe]));
    }
    const float probability = rpp_div(
        1.0F, 1.0F + rpp_expf(-best_logit));
    const float rounded = bf16_to_float(float_to_bf16(probability));
    rpp_storemask(flags + safe, static_cast<int>(rounded >= threshold),
                  static_cast<short>(index < row_count));
}

__global__ void compact_candidate_scan_kernel(
    const int* input, int* output, int row_count, int offset)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int safe = rpp_min(index, row_count - 1);
    const int previous = input[rpp_max(safe - offset, 0)];
    const int value = input[safe] +
        rpp_select(0, previous, static_cast<short>(safe >= offset));
    rpp_storemask(output + safe, value,
                  static_cast<short>(index < row_count));
}

__global__ void compact_candidate_zero_records_kernel(float* records, int elements)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int safe = rpp_min(index, elements - 1);
    rpp_storemask(records + safe, 0.0F, static_cast<short>(index < elements));
}

__global__ void compact_candidate_zero_indices_kernel(int* indices, int elements)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int safe = rpp_min(index, elements - 1);
    rpp_storemask(indices + safe, 0, static_cast<short>(index < elements));
}

__global__ void pack_compact_integrated_rows_kernel(
    const float* rows, const int* selected_rows, const std::uint32_t* candidate_total,
    std::uint16_t* candidate_rows, int row_count, int dimensions,
    int capacity, int candidate_stride)
{
    const int rank = blockIdx.x * blockDim.y + threadIdx.y;
    const int channel = threadIdx.x;
    const int total = rpp_min(static_cast<int>(candidate_total[0]), capacity);
    const int safe_rank = rpp_min(rank, rpp_max(total - 1, 0));
    const int row = selected_rows[safe_rank];
    const int safe_row = rpp_min(rpp_max(row, 0), row_count - 1);
    const auto value = float_to_bf16(rows[safe_row * dimensions + channel]);
    auto* target = candidate_rows + rpp_min(rank, capacity - 1) * candidate_stride * dimensions + channel;
    const auto packed = static_cast<std::uint16_t>(rpp_select(
        0, static_cast<int>(value), static_cast<short>(rank < total)));
    const short in_bounds = static_cast<short>(rank < capacity);
    rpp_storemask(target, packed, in_bounds);
    rpp_storemask(target + dimensions, static_cast<std::uint16_t>(0), in_bounds);
}

__global__ void pack_compact_integrated_records_kernel(
    const float* rows, const int* selected_rows, const std::uint32_t* candidate_total,
    float* records, int row_count, int dimensions, int class_count,
    int capacity, int candidate_stride)
{
    const int rank = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rpp_min(static_cast<int>(candidate_total[0]), capacity);
    const int safe_rank = rpp_min(rank, rpp_max(total - 1, 0));
    const int row_index = rpp_min(rpp_max(selected_rows[safe_rank], 0), row_count - 1);
    const short valid = static_cast<short>(rank < total);
    const float* row = rows + row_index * dimensions;
    float best_score = row[4];
    int best_class = 0;
    for (int class_id = 1; class_id < class_count; ++class_id) {
        const float score = row[4 + class_id];
        const short better = static_cast<short>(score > best_score);
        best_score = rpp_select(best_score, score, better);
        best_class = rpp_select(best_class, class_id, better);
    }
    float* target = records + rank * candidate_stride * 6;
    for (int axis = 0; axis < 4; ++axis) {
        rpp_storemask(target + axis, row[axis], valid);
    }
    rpp_storemask(target + 4, best_score, valid);
    rpp_storemask(target + 5, static_cast<float>(best_class), valid);
}

__global__ void compact_candidate_total_kernel(
    const int* prefix, std::uint32_t* total, int row_count)
{
    total[0] = static_cast<std::uint32_t>(prefix[row_count - 1]);
}

__global__ void compact_candidate_source_rows_kernel(
    const int* prefix, int* selected_rows, int row_count, int capacity)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int safe = rpp_min(index, row_count - 1);
    const int count = prefix[safe];
    const int previous = rpp_select(
        0, prefix[rpp_max(safe - 1, 0)], static_cast<short>(safe > 0));
    const int rank = rpp_max(count - 1, 0);
    const short valid = static_cast<short>(
        index < row_count && count > previous && rank < capacity);
    rpp_storemask(selected_rows + rank, safe, valid);
}

__global__ void pack_selected_channel_major_scales_kernel(
    const float* boxes, const std::uint16_t* classes,
    const std::uint16_t* sigmoid_table,
    const int* selected_rows, const std::uint32_t* candidate_total,
    std::uint16_t* candidate_rows, int scale0_rows, int scale1_rows,
    int scale2_rows,
    int dimensions, int class_count, int capacity, int candidate_stride)
{
    const int rank = blockIdx.x * blockDim.y + threadIdx.y;
    const int channel = threadIdx.x;
    const int bounded_total = rpp_min(static_cast<int>(candidate_total[0]), capacity);
    const int safe_rank = rpp_min(rank, rpp_max(bounded_total - 1, 0));
    const int selected_global_row = selected_rows[safe_rank];
    const int total_rows = scale0_rows + scale1_rows + scale2_rows;
    const int global_row = rpp_min(rpp_max(selected_global_row, 0), total_rows - 1);
    const short use_scale1 = static_cast<short>(global_row >= scale0_rows);
    const short use_scale2 = static_cast<short>(
        global_row >= scale0_rows + scale1_rows);
    int global_row_offset = rpp_select(0, scale0_rows, use_scale1);
    global_row_offset = rpp_select(
        global_row_offset, scale0_rows + scale1_rows, use_scale2);
    int scale_rows = rpp_select(scale0_rows, scale1_rows, use_scale1);
    scale_rows = rpp_select(scale_rows, scale2_rows, use_scale2);
    int classes_offset = rpp_select(
        0, scale0_rows * class_count, use_scale1);
    classes_offset = rpp_select(
        classes_offset, (scale0_rows + scale1_rows) * class_count, use_scale2);
    const int local_row = global_row - global_row_offset;
    const int safe_local = rpp_min(rpp_max(local_row, 0), scale_rows - 1);
    const short active = static_cast<short>(
        rank < bounded_total && selected_global_row >= 0 &&
        selected_global_row < total_rows &&
        channel < dimensions);
    const int box_channel = rpp_min(channel, 3);
    const int class_channel = rpp_min(rpp_max(channel - 4, 0), class_count - 1);
    const std::uint16_t box_value = float_to_bf16(boxes[safe_rank * 4 + box_channel]);
    const std::uint16_t logit =
        classes[classes_offset + class_channel * scale_rows + safe_local];
    const std::uint16_t probability = sigmoid_table[logit];
    const std::uint16_t value = static_cast<std::uint16_t>(rpp_select(
        static_cast<int>(probability), static_cast<int>(box_value),
        static_cast<short>(channel < 4)));
    // Each bucket receives its real row (or zero) and one empty neighbour.
    auto* target = candidate_rows + rpp_min(rank, capacity - 1) * candidate_stride * dimensions + channel;
    const auto packed = static_cast<std::uint16_t>(rpp_select(0, static_cast<int>(value), active));
    const short in_bounds = static_cast<short>(rank < capacity);
    rpp_storemask(target, packed, in_bounds);
    rpp_storemask(target + dimensions, static_cast<std::uint16_t>(0), in_bounds);
}

template <bool SplitDfl>
__global__ void restore_yolov8_compacted_selected_kernel(
    const std::uint16_t* selected_indices,
    const std::uint32_t* selected_count,
    const float* candidate_records,
    const std::uint16_t* candidate_rows,
    const std::uint32_t* candidate_total,
    std::uint32_t* compact_header,
    float* compact_records,
    int candidate_row_capacity,
    int candidate_capacity,
    int output_capacity,
    int dimensions,
    int class_count,
    int candidate_stride,
    float letterbox_scale,
    float letterbox_pad_x,
    float letterbox_pad_y,
    int source_width,
    int source_height)
{
    const int index = threadIdx.x;
    const short within_capacity = static_cast<short>(candidate_total[0] <=
        static_cast<std::uint32_t>(candidate_capacity));
    const int bounded_count = rpp_min(
        static_cast<int>(selected_count[0]), output_capacity);
    const int count = rpp_select(0, bounded_count, within_capacity);
    compact_header[0] = static_cast<std::uint32_t>(count);
    compact_header[1] = candidate_total[0];
    const short active = static_cast<short>(index < count);
    const int safe_index = rpp_select(0, index, active);
    const int row_index = static_cast<int>(selected_indices[safe_index * 2 + 1]);
    const short valid_row = static_cast<short>(
        (row_index >= 0) & (row_index < candidate_row_capacity));
    const int safe_row = rpp_min(rpp_max(row_index, 0), candidate_row_capacity - 1);
    const float* source;
    float score;
    float class_value;
    short valid_candidate = valid_row;
    if (SplitDfl) {
        const int total = rpp_min(static_cast<int>(candidate_total[0]), candidate_capacity);
        const int rank = safe_row / candidate_stride;
        const int safe_rank = rpp_min(rank, rpp_max(total - 1, 0));
        valid_candidate = static_cast<short>(
            valid_row & (rank < total) & (safe_row == rank * candidate_stride));
        source = candidate_records + safe_rank * 4;
        const auto* packed = candidate_rows + safe_rank * candidate_stride * dimensions;
        score = bf16_to_float(packed[4]);
        int best_class = 0;
        for (int class_id = 1; class_id < class_count; ++class_id) {
            const float value = bf16_to_float(packed[4 + class_id]);
            const short better = static_cast<short>(value > score);
            score = rpp_select(score, value, better);
            best_class = rpp_select(best_class, class_id, better);
        }
        class_value = static_cast<float>(best_class);
    } else {
        source = candidate_records + safe_row * 6;
        score = source[4];
        class_value = source[5];
    }
    float* target = compact_records + index * 6;
    const float safe_scale = rpp_max(letterbox_scale, 1.0e-12F);
    const float center_x = source[0];
    const float center_y = source[1];
    const float width = source[2];
    const float height = source[3];
    const float max_x = static_cast<float>(rpp_max(source_width - 1, 0));
    const float max_y = static_cast<float>(rpp_max(source_height - 1, 0));
    float left = (center_x - width * 0.5F - letterbox_pad_x) / safe_scale;
    float top = (center_y - height * 0.5F - letterbox_pad_y) / safe_scale;
    float right = (center_x + width * 0.5F - letterbox_pad_x) / safe_scale;
    float bottom = (center_y + height * 0.5F - letterbox_pad_y) / safe_scale;
    left = rpp_min(rpp_max(left, 0.0F), max_x);
    top = rpp_min(rpp_max(top, 0.0F), max_y);
    right = rpp_min(rpp_max(right, 0.0F), max_x);
    bottom = rpp_min(rpp_max(bottom, 0.0F), max_y);
    constexpr float kPositiveTruncationGuard = 1.0e-4F;
    const int x0 = static_cast<int>(left + kPositiveTruncationGuard);
    const int y0 = static_cast<int>(top + kPositiveTruncationGuard);
    const int x1 = static_cast<int>(right + kPositiveTruncationGuard);
    const int y1 = static_cast<int>(bottom + kPositiveTruncationGuard);
    const short valid = static_cast<short>(
        active & valid_candidate & (x1 > x0) & (y1 > y0) &
        (width > 0.0F) & (height > 0.0F) & (score >= 0.0F));
    target[0] = rpp_select(0.0F, static_cast<float>(x0), valid);
    target[1] = rpp_select(0.0F, static_cast<float>(y0), valid);
    target[2] = rpp_select(0.0F, static_cast<float>(x1 - x0), valid);
    target[3] = rpp_select(0.0F, static_cast<float>(y1 - y0), valid);
    target[4] = rpp_select(-1.0F, score, valid);
    target[5] = rpp_select(-1.0F, class_value, valid);
}

__global__ void restore_yolov8_selected_fp32_boxes_kernel(
    const float* selected_detections,
    const std::uint16_t* selected_indices,
    const std::uint32_t* selected_count,
    const float* boxes,
    std::uint32_t* compact_count,
    float* compact_records,
    int output_rows,
    int output_capacity,
    float letterbox_scale,
    float letterbox_pad_x,
    float letterbox_pad_y,
    int source_width,
    int source_height)
{
    const int index = threadIdx.x;
    const int count = rpp_min(
        static_cast<int>(selected_count[0]), output_capacity);
    compact_count[0] = static_cast<std::uint32_t>(count);
    const short active = static_cast<short>(index < count);
    const int safe_index = rpp_select(0, index, active);
    const int row_index = static_cast<int>(selected_indices[safe_index * 2 + 1]);
    const short valid_row = static_cast<short>(
        (row_index >= 0) & (row_index < output_rows));
    const int safe_row = rpp_min(rpp_max(row_index, 0), output_rows - 1);
    const float* source = selected_detections + safe_index * 6;
    const float* box = boxes + safe_row * 4;
    float* target = compact_records + index * 6;
    const float safe_scale = rpp_max(letterbox_scale, 1.0e-12F);
    const float center_x = box[0];
    const float center_y = box[1];
    const float width = box[2];
    const float height = box[3];
    const float max_x = static_cast<float>(rpp_max(source_width - 1, 0));
    const float max_y = static_cast<float>(rpp_max(source_height - 1, 0));
    float left = (center_x - width * 0.5F - letterbox_pad_x) / safe_scale;
    float top = (center_y - height * 0.5F - letterbox_pad_y) / safe_scale;
    float right = (center_x + width * 0.5F - letterbox_pad_x) / safe_scale;
    float bottom = (center_y + height * 0.5F - letterbox_pad_y) / safe_scale;
    left = rpp_min(rpp_max(left, 0.0F), max_x);
    top = rpp_min(rpp_max(top, 0.0F), max_y);
    right = rpp_min(rpp_max(right, 0.0F), max_x);
    bottom = rpp_min(rpp_max(bottom, 0.0F), max_y);
    constexpr float kPositiveTruncationGuard = 1.0e-4F;
    const int x0 = static_cast<int>(left + kPositiveTruncationGuard);
    const int y0 = static_cast<int>(top + kPositiveTruncationGuard);
    const int x1 = static_cast<int>(right + kPositiveTruncationGuard);
    const int y1 = static_cast<int>(bottom + kPositiveTruncationGuard);
    const short valid = static_cast<short>(
        active & valid_row & (x1 > x0) & (y1 > y0) &
        (width > 0.0F) & (height > 0.0F) & (source[4] >= 0.0F));
    target[0] = rpp_select(0.0F, static_cast<float>(x0), valid);
    target[1] = rpp_select(0.0F, static_cast<float>(y0), valid);
    target[2] = rpp_select(0.0F, static_cast<float>(x1 - x0), valid);
    target[3] = rpp_select(0.0F, static_cast<float>(y1 - y0), valid);
    target[4] = rpp_select(-1.0F, source[4], valid);
    target[5] = rpp_select(-1.0F, source[5], valid);
}

__global__ void restore_yolov8_selected_kernel(
    const float* selected_detections,
    const std::uint32_t* selected_count,
    std::uint32_t* compact_count,
    float* compact_records,
    int output_capacity,
    float letterbox_scale,
    float letterbox_pad_x,
    float letterbox_pad_y,
    int source_width,
    int source_height)
{
    const int index = threadIdx.x;
    const int count = rpp_min(
        static_cast<int>(selected_count[0]), output_capacity);
    compact_count[0] = static_cast<std::uint32_t>(count);
    const short active = static_cast<short>(index < count);
    const int safe_index = rpp_select(0, index, active);
    const float* source = selected_detections + safe_index * 6;
    float* target = compact_records + index * 6;
    const float safe_scale = rpp_max(letterbox_scale, 1.0e-12F);
    const float max_x = static_cast<float>(rpp_max(source_width - 1, 0));
    const float max_y = static_cast<float>(rpp_max(source_height - 1, 0));
    float left = (source[0] - letterbox_pad_x) / safe_scale;
    float top = (source[1] - letterbox_pad_y) / safe_scale;
    float right = (source[2] - letterbox_pad_x) / safe_scale;
    float bottom = (source[3] - letterbox_pad_y) / safe_scale;
    left = rpp_min(rpp_max(left, 0.0F), max_x);
    top = rpp_min(rpp_max(top, 0.0F), max_y);
    right = rpp_min(rpp_max(right, 0.0F), max_x);
    bottom = rpp_min(rpp_max(bottom, 0.0F), max_y);
    constexpr float kPositiveTruncationGuard = 1.0e-4F;
    const int x0 = static_cast<int>(left + kPositiveTruncationGuard);
    const int y0 = static_cast<int>(top + kPositiveTruncationGuard);
    const int x1 = static_cast<int>(right + kPositiveTruncationGuard);
    const int y1 = static_cast<int>(bottom + kPositiveTruncationGuard);
    const short valid = static_cast<short>(
        active & (x1 > x0) & (y1 > y0) & (source[4] >= 0.0F));
    target[0] = rpp_select(0.0F, static_cast<float>(x0), valid);
    target[1] = rpp_select(0.0F, static_cast<float>(y0), valid);
    target[2] = rpp_select(0.0F, static_cast<float>(x1 - x0), valid);
    target[3] = rpp_select(0.0F, static_cast<float>(y1 - y0), valid);
    target[4] = rpp_select(-1.0F, source[4], valid);
    target[5] = rpp_select(-1.0F, source[5], valid);
}

__global__ void compact_yolo_nms_results_kernel(
    const std::uint16_t* rows,
    const std::int32_t* indices,
    const std::int32_t* selected_count,
    std::uint32_t* compact_count,
    float* compact_records,
    int output_rows,
    int output_dimensions,
    int class_count,
    int has_box_confidence,
    int select_best_class,
    int rows_are_gathered,
    int index_tuple_size,
    int output_capacity,
    float letterbox_scale,
    float letterbox_pad_x,
    float letterbox_pad_y,
    int source_width,
    int source_height)
{
    const int output_index = blockIdx.x * blockDim.x + threadIdx.x;
    int count = selected_count[0];
    count = rpp_min(rpp_max(count, 0), output_capacity);
    compact_count[0] = static_cast<std::uint32_t>(count);

    const short active = static_cast<short>(output_index < count);
    const int safe_output_index = rpp_select(0, output_index, active);
    const int tuple_offset = safe_output_index * index_tuple_size;
    const int indexed_class_id = indices[tuple_offset + index_tuple_size - 2];
    const int row_index = indices[tuple_offset + index_tuple_size - 1];
    float* record = compact_records + output_index * 6;
    const short valid_class = static_cast<short>((indexed_class_id >= 0) &
                                                  (indexed_class_id < class_count));
    const short valid_row = static_cast<short>((row_index >= 0) &
                                                (row_index < output_rows));
    const short valid = static_cast<short>(active & valid_class & valid_row);
    int safe_class_id = rpp_min(rpp_max(indexed_class_id, 0), class_count - 1);
    const int safe_row_index = rpp_min(rpp_max(row_index, 0), output_rows - 1);
    const int row_slot = rpp_select(
        safe_row_index, safe_output_index,
        static_cast<short>(rows_are_gathered != 0));
    const std::uint16_t* row = rows + row_slot * output_dimensions;
    FloatBits converted;
    converted.bits = static_cast<std::uint32_t>(row[0]) << 16U;
    const float center_x = converted.value;
    converted.bits = static_cast<std::uint32_t>(row[1]) << 16U;
    const float center_y = converted.value;
    converted.bits = static_cast<std::uint32_t>(row[2]) << 16U;
    const float width = converted.value;
    converted.bits = static_cast<std::uint32_t>(row[3]) << 16U;
    const float height = converted.value;
    const int class_offset = has_box_confidence != 0 ? 5 : 4;
    converted.bits = static_cast<std::uint32_t>(row[class_offset]) << 16U;
    float best_score = converted.value;
    int best_class = 0;
#pragma clang loop unroll(disable)
    for (int candidate_class = 1; candidate_class < class_count; ++candidate_class) {
        converted.bits = static_cast<std::uint32_t>(
            row[class_offset + candidate_class]) << 16U;
        const short better = static_cast<short>(converted.value > best_score);
        best_score = rpp_select(best_score, converted.value, better);
        best_class = rpp_select(best_class, candidate_class, better);
    }
    safe_class_id = rpp_select(
        safe_class_id, best_class, static_cast<short>(select_best_class != 0));
    converted.bits = static_cast<std::uint32_t>(row[class_offset + safe_class_id]) << 16U;
    float confidence = converted.value;
    converted.bits = static_cast<std::uint32_t>(row[4]) << 16U;
    const float objectness = rpp_select(
        1.0F, converted.value, static_cast<short>(has_box_confidence != 0));
    confidence *= objectness;
    const float safe_scale = rpp_max(letterbox_scale, 1.0e-12F);
    float left = (center_x - width * 0.5F - letterbox_pad_x) / safe_scale;
    float top = (center_y - height * 0.5F - letterbox_pad_y) / safe_scale;
    float right = (center_x + width * 0.5F - letterbox_pad_x) / safe_scale;
    float bottom = (center_y + height * 0.5F - letterbox_pad_y) / safe_scale;
    const float max_x = static_cast<float>(rpp_max(source_width - 1, 0));
    const float max_y = static_cast<float>(rpp_max(source_height - 1, 0));
    left = rpp_min(rpp_max(left, 0.0F), max_x);
    top = rpp_min(rpp_max(top, 0.0F), max_y);
    right = rpp_min(rpp_max(right, 0.0F), max_x);
    bottom = rpp_min(rpp_max(bottom, 0.0F), max_y);
    constexpr float kPositiveTruncationGuard = 1.0e-4F;
    const int x0 = static_cast<int>(left + kPositiveTruncationGuard);
    const int y0 = static_cast<int>(top + kPositiveTruncationGuard);
    const int x1 = static_cast<int>(right + kPositiveTruncationGuard);
    const int y1 = static_cast<int>(bottom + kPositiveTruncationGuard);
    const int restored_width = rpp_max(x1 - x0, 0);
    const int restored_height = rpp_max(y1 - y0, 0);
    const short valid_box = static_cast<short>(
        valid & (width > 0.0F) & (height > 0.0F) &
        (restored_width > 0) & (restored_height > 0));
    record[0] = rpp_select(0.0F, static_cast<float>(x0), valid_box);
    record[1] = rpp_select(0.0F, static_cast<float>(y0), valid_box);
    record[2] = rpp_select(0.0F, static_cast<float>(restored_width), valid_box);
    record[3] = rpp_select(0.0F, static_cast<float>(restored_height), valid_box);
    record[4] = rpp_select(-1.0F, confidence, valid_box);
    record[5] = rpp_select(-1.0F, static_cast<float>(safe_class_id), valid);
}
}

void launch_gather_yolov8_selected_dfl_scale(
    rtStream_t stream,
    const void* regression_sram,
    const void* selected_rows_sram,
    const void* candidate_total_sram,
    void* selected_logits_sram,
    int global_row_offset,
    int scale_rows,
    int candidate_capacity)
{
    const dim3 block = {256, 4, 1};
    const dim3 grid = {
        (static_cast<unsigned int>(candidate_capacity) + block.x - 1) / block.x,
        kYoloV8DflChannels / block.y, 1};
    gather_selected_dfl_scale_kernel<<<grid, block, 0, stream>>>(
        static_cast<const std::uint16_t*>(regression_sram),
        static_cast<const int*>(selected_rows_sram),
        static_cast<const std::uint32_t*>(candidate_total_sram),
        static_cast<std::uint16_t*>(selected_logits_sram), global_row_offset,
        scale_rows, candidate_capacity);
}

void launch_decode_yolov8_selected_dfl(
    rtStream_t stream,
    const void* selected_logits_sram,
    const void* selected_rows_sram,
    const void* candidate_total_sram,
    void* selected_boxes_sram,
    int input_width,
    int input_height,
    int candidate_capacity)
{
    dim3 block = {256, 1, 1};
    dim3 grid = {
        static_cast<unsigned int>(
            (candidate_capacity + static_cast<int>(block.x) - 1) /
            static_cast<int>(block.x)),
        1, 1};
    decode_selected_dfl_boxes_kernel<<<grid, block, 0, stream>>>(
        static_cast<const std::uint16_t*>(selected_logits_sram),
        static_cast<const int*>(selected_rows_sram),
        static_cast<const std::uint32_t*>(candidate_total_sram),
        static_cast<float*>(selected_boxes_sram),
        input_width / 8, (input_width / 8) * (input_height / 8),
        (input_width / 16) * (input_height / 16),
        candidate_capacity);
}

void launch_restore_yolov8_selected_fp32_boxes(
    rtStream_t stream,
    const void* selected_detections_sram,
    const void* selected_indices_sram,
    const void* selected_count_sram,
    const void* boxes_fp32_sram,
    void* compact_sram,
    int output_rows,
    int output_capacity,
    float letterbox_scale,
    float letterbox_pad_x,
    float letterbox_pad_y,
    int source_width,
    int source_height)
{
    auto* compact_count = static_cast<std::uint32_t*>(compact_sram);
    auto* compact_records = reinterpret_cast<float*>(compact_count + 1);
    restore_yolov8_selected_fp32_boxes_kernel<<<1, output_capacity, 0, stream>>>(
        static_cast<const float*>(selected_detections_sram),
        static_cast<const std::uint16_t*>(selected_indices_sram),
        static_cast<const std::uint32_t*>(selected_count_sram),
        static_cast<const float*>(boxes_fp32_sram),
        compact_count, compact_records, output_rows, output_capacity,
        letterbox_scale, letterbox_pad_x, letterbox_pad_y,
        source_width, source_height);
}


void launch_pack_yolov8_channel_major(rtStream_t stream,
                                      const void* boxes_fp32_sram,
                                      const void* classes_bf16_sram,
                                      void* row_major_sram,
                                      int rows,
                                      int class_count)
{
    pack_yolov8_channel_major_kernel<<<rows, class_count + 4, 0, stream>>>(
        static_cast<const float*>(boxes_fp32_sram),
        static_cast<const std::uint16_t*>(classes_bf16_sram),
        static_cast<std::uint16_t*>(row_major_sram), rows, class_count);
}

void launch_yolov8_class_flags_channel_major(
    rtStream_t stream,
    const void* classes_bf16_sram,
    void* flags_sram,
    int rows,
    int class_count,
    float score_threshold)
{
    dim3 block = {256, 1, 1};
    dim3 grid = {
        static_cast<unsigned int>((rows + static_cast<int>(block.x) - 1) /
                                  static_cast<int>(block.x)),
        1, 1};
    class_flags_channel_major_bf16_kernel<<<grid, block, 0, stream>>>(
        static_cast<const std::uint16_t*>(classes_bf16_sram),
        static_cast<int*>(flags_sram), rows, class_count, score_threshold);
}

void* launch_yolov8_candidate_prefix_scan(
    rtStream_t stream,
    void* flags_ping_sram,
    void* flags_pong_sram,
    int rows)
{
    dim3 block = {256, 1, 1};
    dim3 grid = {
        static_cast<unsigned int>((rows + static_cast<int>(block.x) - 1) /
                                  static_cast<int>(block.x)),
        1, 1};
    auto* ping = static_cast<int*>(flags_ping_sram);
    auto* pong = static_cast<int*>(flags_pong_sram);
    for (int offset = 1; offset < rows; offset *= 2) {
        compact_candidate_scan_kernel<<<grid, block, 0, stream>>>(
            ping, pong, rows, offset);
        int* temporary = ping;
        ping = pong;
        pong = temporary;
    }
    return ping;
}

void launch_yolov8_candidate_index(
    rtStream_t stream,
    const void* prefix_sram,
    void* selected_rows_sram,
    void* candidate_total_sram,
    int rows,
    int candidate_capacity)
{
    dim3 block = {256, 1, 1};
    dim3 grid = {
        static_cast<unsigned int>((rows + static_cast<int>(block.x) - 1) /
                                  static_cast<int>(block.x)),
        1, 1};
    dim3 index_grid = {
        static_cast<unsigned int>(
            (candidate_capacity + static_cast<int>(block.x) - 1) /
            static_cast<int>(block.x)),
        1, 1};
    compact_candidate_zero_indices_kernel<<<index_grid, block, 0, stream>>>(
        static_cast<int*>(selected_rows_sram), candidate_capacity);
    compact_candidate_source_rows_kernel<<<grid, block, 0, stream>>>(
        static_cast<const int*>(prefix_sram),
        static_cast<int*>(selected_rows_sram), rows, candidate_capacity);
    compact_candidate_total_kernel<<<1, 1, 0, stream>>>(
        static_cast<const int*>(prefix_sram),
        static_cast<std::uint32_t*>(candidate_total_sram), rows);
}

void launch_yolov8_bf16_sigmoid_table(rtStream_t stream, void* table_sram)
{
    constexpr unsigned int kThreads = 256U;
    constexpr unsigned int kBlocks = kBf16SigmoidTableEntries / kThreads;
    bf16_sigmoid_table_kernel<<<kBlocks, kThreads, 0, stream>>>(
        static_cast<std::uint16_t*>(table_sram));
}

void launch_pack_yolov8_selected_scales(
    rtStream_t stream,
    const void* boxes_fp32_sram,
    const void* classes_bf16_sram,
    const void* sigmoid_table_sram,
    const void* selected_rows_sram,
    const void* candidate_total_sram,
    void* candidate_rows_sram,
    int scale0_rows,
    int scale1_rows,
    int scale2_rows,
    int dimensions,
    int class_count,
    int candidate_capacity,
    int candidate_stride)
{
    dim3 row_block = {static_cast<unsigned int>(dimensions), kCandidateRowsPerBlock, 1};
    dim3 row_grid = {
        (static_cast<unsigned int>(candidate_capacity) + row_block.y - 1U) / row_block.y,
        1, 1};
    pack_selected_channel_major_scales_kernel<<<row_grid, row_block, 0, stream>>>(
        static_cast<const float*>(boxes_fp32_sram),
        static_cast<const std::uint16_t*>(classes_bf16_sram),
        static_cast<const std::uint16_t*>(sigmoid_table_sram),
        static_cast<const int*>(selected_rows_sram),
        static_cast<const std::uint32_t*>(candidate_total_sram),
        static_cast<std::uint16_t*>(candidate_rows_sram),
        scale0_rows, scale1_rows, scale2_rows, dimensions, class_count,
        candidate_capacity, candidate_stride);
}

void launch_compact_yolov8_integrated_candidates(
    rtStream_t stream,
    const void* rows_sram,
    void* flags_ping_sram,
    void* flags_pong_sram,
    void* selected_rows_sram,
    void* candidate_rows_sram,
    void* candidate_records_sram,
    void* candidate_total_sram,
    int rows,
    int dimensions,
    int class_count,
    float score_threshold,
    int candidate_row_capacity,
    int candidate_capacity,
    int candidate_stride)
{
    constexpr unsigned int kThreads = 256U;
    const auto row_blocks = (static_cast<unsigned int>(rows) + kThreads - 1U) / kThreads;
    compact_candidate_flags_fp32_kernel<<<row_blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(rows_sram), static_cast<int*>(flags_ping_sram),
        rows, dimensions, class_count, score_threshold);
    const void* prefix = launch_yolov8_candidate_prefix_scan(
        stream, flags_ping_sram, flags_pong_sram, rows);
    launch_yolov8_candidate_index(
        stream, prefix, selected_rows_sram, candidate_total_sram, rows, candidate_capacity);
    const int record_elements = candidate_row_capacity * 6;
    const auto clear_blocks = (static_cast<unsigned int>(record_elements) + kThreads - 1U) /
        kThreads;
    compact_candidate_zero_records_kernel<<<clear_blocks, kThreads, 0, stream>>>(
        static_cast<float*>(candidate_records_sram), record_elements);

    // Resolve each compact index once per row instead of scanning the whole
    // source for every output column. Preserve the full-precision records.
    const dim3 row_block = {static_cast<unsigned int>(dimensions), kCandidateRowsPerBlock, 1U};
    const auto pack_blocks =
        (static_cast<unsigned int>(candidate_capacity) + row_block.y - 1U) / row_block.y;
    pack_compact_integrated_rows_kernel<<<pack_blocks, row_block, 0, stream>>>(
        static_cast<const float*>(rows_sram), static_cast<const int*>(selected_rows_sram),
        static_cast<const std::uint32_t*>(candidate_total_sram),
        static_cast<std::uint16_t*>(candidate_rows_sram), rows, dimensions,
        candidate_capacity, candidate_stride);
    const auto record_blocks =
        (static_cast<unsigned int>(candidate_capacity) + kThreads - 1U) / kThreads;
    pack_compact_integrated_records_kernel<<<record_blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(rows_sram), static_cast<const int*>(selected_rows_sram),
        static_cast<const std::uint32_t*>(candidate_total_sram),
        static_cast<float*>(candidate_records_sram), rows, dimensions, class_count,
        candidate_capacity, candidate_stride);
}

void launch_restore_yolov8_selected(rtStream_t stream,
                                    const void* selected_detections_sram,
                                    const void* selected_count_sram,
                                    void* compact_sram,
                                    int output_capacity,
                                    float letterbox_scale,
                                    float letterbox_pad_x,
                                    float letterbox_pad_y,
                                    int source_width,
                                    int source_height)
{
    auto* compact_count = static_cast<std::uint32_t*>(compact_sram);
    auto* compact_records = reinterpret_cast<float*>(compact_count + 1);
    restore_yolov8_selected_kernel<<<1, output_capacity, 0, stream>>>(
        static_cast<const float*>(selected_detections_sram),
        static_cast<const std::uint32_t*>(selected_count_sram),
        compact_count, compact_records, output_capacity,
        letterbox_scale, letterbox_pad_x, letterbox_pad_y,
        source_width, source_height);
}

void launch_restore_yolov8_compacted_selected(
    rtStream_t stream,
    const void* selected_indices_sram,
    const void* selected_count_sram,
    const void* candidate_records_sram,
    const void* split_candidate_rows_sram,
    const void* candidate_total_sram,
    void* compact_sram,
    int candidate_row_capacity,
    int candidate_capacity,
    int output_capacity,
    int dimensions,
    int class_count,
    int candidate_stride,
    float letterbox_scale,
    float letterbox_pad_x,
    float letterbox_pad_y,
    int source_width,
    int source_height)
{
    auto* compact_header = static_cast<std::uint32_t*>(compact_sram);
    auto* compact_records = reinterpret_cast<float*>(compact_header + 2);
    // The split head keeps decoded FP32 boxes and the BF16 NMS input.
    // Resolve the winning rounded score only for the rows returned by NMS.
    if (split_candidate_rows_sram != nullptr) {
        restore_yolov8_compacted_selected_kernel<true><<<1, output_capacity, 0, stream>>>(
            static_cast<const std::uint16_t*>(selected_indices_sram),
            static_cast<const std::uint32_t*>(selected_count_sram),
            static_cast<const float*>(candidate_records_sram),
            static_cast<const std::uint16_t*>(split_candidate_rows_sram),
            static_cast<const std::uint32_t*>(candidate_total_sram),
            compact_header, compact_records, candidate_row_capacity,
            candidate_capacity, output_capacity, dimensions, class_count, candidate_stride,
            letterbox_scale, letterbox_pad_x, letterbox_pad_y,
            source_width, source_height);
    } else {
        restore_yolov8_compacted_selected_kernel<false><<<1, output_capacity, 0, stream>>>(
            static_cast<const std::uint16_t*>(selected_indices_sram),
            static_cast<const std::uint32_t*>(selected_count_sram),
            static_cast<const float*>(candidate_records_sram), nullptr,
            static_cast<const std::uint32_t*>(candidate_total_sram),
            compact_header, compact_records, candidate_row_capacity,
            candidate_capacity, output_capacity, dimensions, class_count, candidate_stride,
            letterbox_scale, letterbox_pad_x, letterbox_pad_y,
            source_width, source_height);
    }
}

void launch_compact_yolo_nms_results(rtStream_t stream,
                                     const void* rows_sram,
                                     const void* indices_sram,
                                     const void* count_sram,
                                     void* compact_sram,
                                     int output_rows,
                                     int output_dimensions,
                                     int class_count,
                                     bool has_box_confidence,
                                     bool select_best_class,
                                     bool rows_are_gathered,
                                     int index_tuple_size,
                                     int output_capacity,
                                     float letterbox_scale,
                                     float letterbox_pad_x,
                                     float letterbox_pad_y,
                                     int source_width,
                                     int source_height)
{
    const int threads = output_capacity;
    auto* compact_count = static_cast<std::uint32_t*>(compact_sram);
    auto* compact_records = reinterpret_cast<float*>(compact_count + 1);
    compact_yolo_nms_results_kernel<<<1, threads, 0, stream>>>(
        static_cast<const std::uint16_t*>(rows_sram),
        static_cast<const std::int32_t*>(indices_sram),
        static_cast<const std::int32_t*>(count_sram),
        compact_count,
        compact_records,
        output_rows,
        output_dimensions,
        class_count,
        has_box_confidence ? 1 : 0,
        select_best_class ? 1 : 0,
        rows_are_gathered ? 1 : 0,
        index_tuple_size,
        output_capacity,
        letterbox_scale,
        letterbox_pad_x,
        letterbox_pad_y,
        source_width,
        source_height);
}
