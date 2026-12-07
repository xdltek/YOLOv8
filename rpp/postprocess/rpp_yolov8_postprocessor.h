#ifndef XDLTEK_SAMPLES_RPP_YOLOV8_POSTPROCESSOR_H
#define XDLTEK_SAMPLES_RPP_YOLOV8_POSTPROCESSOR_H

#include "detection_types.h"
#include "rpp_postprocess_types.h"

#include <Infer.h>
#include <rpp_nms_opt.h>
#include <rpp_runtime.h>

#include <memory>
#include <vector>

class YoloV8Postprocessor
{
public:
    YoloV8Postprocessor() = default;
    ~YoloV8Postprocessor();

    YoloV8Postprocessor(const YoloV8Postprocessor&) = delete;
    YoloV8Postprocessor& operator=(const YoloV8Postprocessor&) = delete;

    bool init(const YoloV8PostprocessConfig& config);
    bool run(const void* yolo_output_device,
             const LetterboxInfo& letterbox,
             std::vector<Detection>& detections,
             rtStream_t stream = nullptr,
             YoloV8PostprocessProfile* profile = nullptr,
             const std::vector<const void*>& split_dfl_outputs = {});

    /** @brief Return true when postprocessing allocates SRAM only during run(). */
    bool usesTemporarySram() const { return !owns_persistent_sram_; }

private:
    bool allocateDeviceResources();
    bool decodeDflOnRpp(const std::vector<const void*>& split_dfl_outputs,
                        rtStream_t stream,
                        const void** boxes_output_device);
    bool packDflRowsOnRpp(const std::vector<const void*>& split_dfl_outputs,
                          const void* boxes_device,
                          rtStream_t stream);
    bool compactNmsCandidates(const void* normalized_rows_device,
                              const void* fp32_boxes_device,
                              rtStream_t stream);
    bool runCustomNms(const void* normalized_rows_device,
                      const void* fp32_boxes_device,
                      const LetterboxInfo& letterbox,
                      rtStream_t stream);
    bool runDevice(const void* yolo_output_device,
                   const LetterboxInfo& letterbox,
                   std::vector<Detection>& detections,
                   rtStream_t stream,
                   YoloV8PostprocessProfile* profile,
                   const std::vector<const void*>& split_dfl_outputs);
    void releaseResources();

    YoloV8PostprocessConfig config_{};

    std::unique_ptr<rpp_nms_opt::Nms> custom_nms_;

    void* host_packet_ = nullptr;
    void* compact_device_ = nullptr;
    void* dfl_boxes_device_ = nullptr;
    void* normalized_rows_device_ = nullptr;
    void* candidate_rows_device_ = nullptr;
    void* candidate_records_device_ = nullptr;
    void* candidate_total_device_ = nullptr;
    std::size_t compact_packet_bytes_ = 0U;
    std::size_t raw_rows_bytes_ = 0U;
    std::size_t dfl_decode_sram_bytes_ = 0U;
    std::size_t dfl_boxes_bytes_ = 0U;
    std::size_t normalized_rows_bytes_ = 0U;
    std::size_t dfl_pack_sram_bytes_ = 0U;
    std::size_t candidate_rows_bytes_ = 0U;
    std::size_t candidate_records_bytes_ = 0U;
    std::size_t candidate_compact_sram_bytes_ = 0U;
    std::size_t custom_nms_sram_bytes_ = 0U;
    bool custom_nms_uses_u16_ = false;
    int normalized_output_dimensions_ = 0;
    bool owns_persistent_sram_ = false;

    rtEvent_t post_start_event_ = nullptr;
    rtEvent_t decode_end_event_ = nullptr;
    rtEvent_t pack_end_event_ = nullptr;
    rtEvent_t nms_end_event_ = nullptr;
    rtEvent_t post_end_event_ = nullptr;
    rtEvent_t d2h_start_event_ = nullptr;
    rtEvent_t d2h_end_event_ = nullptr;
    rtStream_t run_stream_ = nullptr;
    bool initialized_ = false;
};

#endif
