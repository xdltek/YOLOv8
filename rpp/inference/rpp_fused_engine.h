#pragma once
#include "detection_types.h"
#include "rpp_network_preprocessor.h"
#include <memory>
struct YoloV8PipelineOptions;
struct YoloV8StageTimes;
class RppFusedEngine {
public:
 /// Create empty owned runtime state for later configuration and execution. Release the resources owned by this RppFusedEngine object.
 RppFusedEngine();~RppFusedEngine();
 /// Validate options and static model metadata; the first frame builds the shape-specific graph.
 bool init(const YoloV8PipelineOptions& options);
 /// Return the validated configuration associated with this engine.
 const YoloV8Config& config()const;
 /// Borrow the completed original-size RGB buffer until the next run or reset.
 const unsigned char* rgbHostBuffer()const;
 /// Return the byte count of the valid borrowed RGB Host buffer.
 size_t rgbHostBytes()const;
 /// Run one Host image/I420 frame through the fused graph; outputs use source-image coordinates.
 bool run(const PreprocessInput& input,std::vector<Detection>& output,YoloV8StageTimes* times);
private:struct Impl;std::unique_ptr<Impl> impl_;
};
