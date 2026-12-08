#ifndef XDLTEK_YOLOV8_RPP_POSTPROCESS_KERNELS_CUH
#define XDLTEK_YOLOV8_RPP_POSTPROCESS_KERNELS_CUH

#include <rpp_runtime.h>

#include <cstddef>
#include <cstdint>

constexpr std::size_t kBf16SigmoidTableEntries = 1U << 16U;
constexpr std::size_t kBf16SigmoidTableBytes =
    kBf16SigmoidTableEntries * sizeof(std::uint16_t);

void launch_yolov8_bf16_sigmoid_table(rtStream_t stream, void* table_sram);

constexpr int kYoloV8DflChannels = 64;

void launch_gather_yolov8_selected_dfl_scale(
    rtStream_t stream,
    const void* regression_sram,
    const void* selected_rows_sram,
    const void* candidate_total_sram,
    void* selected_logits_sram,
    int global_row_offset,
    int scale_rows,
    int candidate_capacity);

void launch_decode_yolov8_selected_dfl(
    rtStream_t stream,
    const void* selected_logits_sram,
    const void* selected_rows_sram,
    const void* candidate_total_sram,
    void* selected_boxes_sram,
    int input_width,
    int input_height,
    int candidate_capacity);

void launch_pack_yolov8_channel_major(rtStream_t stream,
                                      const void* boxes_fp32_sram,
                                      const void* classes_bf16_sram,
                                      void* row_major_sram,
                                      int rows,
                                      int class_count);

void launch_yolov8_class_flags_channel_major(
    rtStream_t stream,
    const void* classes_bf16_sram,
    void* flags_sram,
    int rows,
    int class_count,
    float score_threshold);

void* launch_yolov8_candidate_prefix_scan(
    rtStream_t stream,
    void* flags_ping_sram,
    void* flags_pong_sram,
    int rows);

void launch_yolov8_candidate_index(
    rtStream_t stream,
    const void* prefix_sram,
    void* selected_rows_sram,
    void* candidate_total_sram,
    int rows,
    int candidate_capacity);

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
    int candidate_stride);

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
    int candidate_stride);

void launch_restore_yolov8_selected(rtStream_t stream,
                                    const void* selected_detections_sram,
                                    const void* selected_count_sram,
                                    void* compact_sram,
                                    int output_capacity,
                                    float letterbox_scale,
                                    float letterbox_pad_x,
                                    float letterbox_pad_y,
                                    int source_width,
                                    int source_height);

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
    int source_height);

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
    int source_height);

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
                                     int source_height);

#endif
