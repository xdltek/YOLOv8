#ifndef XDLTEK_YOLOV8_RPP_POSTPROCESS_TYPES_H
#define XDLTEK_YOLOV8_RPP_POSTPROCESS_TYPES_H

#include <cstddef>

struct YoloV8PostprocessConfig
{
    int output_rows = 0;
    int output_dimensions = 0;
    int class_count = 0;
    float confidence_threshold = 0.0F;
    float nms_threshold = 0.0F;
    int max_output_boxes = 300;
    bool agnostic = false;
    bool has_box_confidence = true;
    bool has_dfl_logits = false;
    bool dfl_planar_output = false;
    int dfl_bins = 16;
    bool output_is_fp32 = true;
    int input_width = 0;
    int input_height = 0;
};

struct YoloV8PostprocessProfile
{
    double nms_device_ms = 0.0;
    double class_filter_device_ms = 0.0;
    double dfl_decode_device_ms = 0.0;
    double head_pack_device_ms = 0.0;
    double candidate_compact_device_ms = 0.0;
    double nms_core_device_ms = 0.0;
    double selected_gather_device_ms = 0.0; // Gather is included in the fused output span.
    double compact_device_ms = 0.0;
    double timing_residual_ms = 0.0;
    double device_to_host_device_ms = 0.0;
    double host_parse_ms = 0.0;
    double device_total_ms = 0.0;
    std::size_t device_to_host_bytes = 0U;
    std::size_t logical_output_bytes = 0U;
};

#endif
