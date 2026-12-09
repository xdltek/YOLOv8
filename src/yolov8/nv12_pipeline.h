#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace yolov8_nv12 {
// Host planes may be independent and padded. No camera ownership is transferred.
struct Nv12Frame {
    const uint8_t* y=nullptr;
    const uint8_t* uv=nullptr;
    size_t y_bytes=0,uv_bytes=0;
    int width=0,height=0,y_stride=0,uv_stride=0;
};
// Validates accessible rows and packs only the visible image, without color conversion.
size_t nv12PackedBytes(const Nv12Frame& frame);
/// Copy only visible Y/UV rows into a caller-owned tight buffer without color conversion.
void packNv12(const Nv12Frame& frame,uint8_t* destination,size_t capacity);
struct LetterboxGeometry {
    int source_width=0,source_height=0,model_width=0,model_height=0;
    int resized_width=0,resized_height=0,left=0,top=0;
    float gain=1.f;
};
/// Compute aspect-preserving resize dimensions, centered padding and inverse-mapping gain.
LetterboxGeometry makeLetterboxGeometry(int width,int height,int model_width,int model_height);
struct Options {
    std::string model;
    float score=0.25f,iou=0.45f;
    int max_detections=300;
    bool class_agnostic=false,full_range=false,return_rgb=true;
    std::string nms_policy="balanced";
};
struct Detection { int class_id;float score,x1,y1,x2,y2; };
struct StageTimes {
    // Stream event intervals, including scheduling gaps within each interval.
    double h2d_ms=0,fused_engine_ms=0,nms_ms=0,d2h_ms=0,device_span_ms=0;
};
struct Result {
    std::vector<Detection> detections;
    // Original visible size, RGB CHW UINT8; empty when return_rgb=false.
    std::vector<uint8_t> rgb;
    int width=0,height=0;
    LetterboxGeometry geometry;
    double total_ms=0;
    StageTimes timing;
};
class Pipeline {
public:
    /// Retain NV12 pipeline options; the first run builds resources for the visible image size.
    explicit Pipeline(const Options& options);
    /// Release the resources owned by this Pipeline object.
    ~Pipeline();
    /// Disallow copying this object because it owns runtime state or resource handles.
    Pipeline(const Pipeline&)=delete;
    /// Disallow copying this object because it owns runtime state or resource handles.
    Pipeline& operator=(const Pipeline&)=delete;
    /// Synchronously process Host planes and return detections/RGB owned by the returned Result.
    /// Input planes must remain readable until return; no camera-buffer ownership is transferred.
    /// Boxes use visible-source coordinates; RGB is CHW at the original visible size when enabled.
    /// A visible-size change rebuilds the engine; invalid inputs/runtime failures throw exceptions.
    Result run(const Nv12Frame& frame);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
