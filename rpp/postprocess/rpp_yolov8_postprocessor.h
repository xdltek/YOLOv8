/**
 * @file rpp_yolov8_postprocessor.h
 * @brief Fused RPP transpose, slice, and NMS postprocessor for YOLOv8.
 */
#ifndef XDLTEK_SAMPLES_RPP_YOLOV8_POSTPROCESSOR_H
#define XDLTEK_SAMPLES_RPP_YOLOV8_POSTPROCESSOR_H

#include "detection_types.h"

#include <Infer.h>
#include <rpp_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

struct YoloV8PostprocessProfile
{
    // Enqueue completion, including the four-byte count read.
    double transpose_nms_ms = 0.0;
    // SRAM staging, selected-record collection, compact D2H, and SRAM release.
    double device_to_host_ms = 0.0;
    size_t device_to_host_bytes = 0;
    double decode_nms_ms = 0.0;
    double total_ms = 0.0;
};

/**
 * @brief YOLOv8 postprocessor implemented as one RPP runtime graph.
 *
 * A standard YOLOv8 detection head is [1, 4 + classes, anchors]. The graph
 * transposes it to [anchors, 4 + classes], then follows the same box/score
 * slicing and NMS flow used by the YOLOv5 application. YOLOv8 class scores
 * do not have a separate objectness column.
 */
class YoloV8Postprocessor
{
public:
    /// Release the resources owned by this YoloV8Postprocessor object.
    ~YoloV8Postprocessor();

    /// Create empty owned runtime state for later configuration and execution.
    YoloV8Postprocessor() = default;
    /// Disallow copying this object because it owns runtime state or resource handles.
    YoloV8Postprocessor(const YoloV8Postprocessor&) = delete;
    /// Disallow copying this object because it owns runtime state or resource handles.
    YoloV8Postprocessor& operator=(const YoloV8Postprocessor&) = delete;

    /// Validate static model output layout and prepare device NMS resources.
    bool init(const YoloV8Config& config);
    // A caller-supplied stream must remain valid until this context is reset
    // or destroyed. With nullptr, the postprocessor owns a persistent stream.
    bool run(const void* yolo_output_device,
             const LetterboxInfo& letterbox,
             std::vector<Detection>& detections,
             rtStream_t stream = nullptr,
             YoloV8PostprocessProfile* profile = nullptr);

private:
    /// Infer class/anchor axes from the static model output dimensions.
    bool resolveOutputLayout();
    /// Build the device transpose/filter/NMS graph for the resolved output layout.
    bool buildFusedPostprocessEngine();
    /// Allocate device outputs, NMS constants and pinned compact-result buffers.
    bool allocateBuffers();
    /// Upload the fixed maximum count and BF16 score/IoU thresholds.
    bool copyConstantsToDevice();
    /// Stage selected device data in SRAM and download only compact valid records.
    bool collectSelectedToHost(rtStream_t stream, int selected_count);
    /// Decode selected records and restore clipped source-image coordinates.
    bool parseCompactDetections(int selected_count,
                                const LetterboxInfo& letterbox,
                                std::vector<Detection>& detections) const;
    /// Release the device and pinned buffers owned by the postprocessor.
    void releaseBuffers();
    /// Destroy the postprocessing context and engine while its stream is still alive.
    void resetEngine();

    YoloV8Config config_;
    int output_channels_ = 0;
    int output_anchors_ = 0;
    bool input_is_channel_major_ = true;
    bool initialized_ = false;

    std::unique_ptr<infer1::IEngine> fused_engine_;
    std::unique_ptr<infer1::IExecutionContext> fused_context_;
    rtStream_t owned_stream_ = nullptr;
    int input_index_ = -1;
    int boxes_index_ = -1;
    int scores_index_ = -1;
    int max_output_index_ = -1;
    int iou_threshold_index_ = -1;
    int score_threshold_index_ = -1;
    int indices_index_ = -1;
    int count_index_ = -1;
    int index_tuple_size_ = 2;
    int indices_elements_ = 0;
    int count_elements_ = 0;

    void* boxes_device_ = nullptr;
    void* scores_device_ = nullptr;
    void* max_output_device_ = nullptr;
    void* iou_threshold_device_ = nullptr;
    void* score_threshold_device_ = nullptr;
    void* nms_outputs_device_ = nullptr;
    void* indices_device_ = nullptr;
    void* count_device_ = nullptr;
    void* selected_host_ = nullptr;
    void* count_host_ = nullptr;
    size_t boxes_bytes_ = 0;
    size_t scores_bytes_ = 0;
    size_t nms_outputs_bytes_ = 0;
};

#endif
