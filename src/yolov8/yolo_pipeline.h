/**
 * @file yolo_pipeline.h
 * @brief Reusable YOLOv8 pipeline built from preprocessing, inference, and postprocessing modules.
 */
#ifndef XDLTEK_SAMPLES_YOLOV8_PIPELINE_H
#define XDLTEK_SAMPLES_YOLOV8_PIPELINE_H

#include "detection_types.h"
#include "rpp_network_preprocessor.h"

#include <opencv2/core.hpp>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

class RppInferEngine;
class RppFusedEngine;
class RppYoloPreprocessor;
class YoloV8Postprocessor;

/**
 * @brief User-visible options used to initialize a YOLOv8 pipeline instance.
 */
enum class YoloNmsImplementation { Classic, Performance, Balanced, Accuracy };

enum class ExecutionMode { Separate, FusedNetwork };

enum class PreprocessBackend { FusedKernel, RppNetwork };
// Early captures the RGB D2H branch in the graph; AfterGraph is a comparison path.
enum class RgbHostOutput { Disabled, Early, AfterGraph };

struct YoloV8PipelineOptions
{
    std::string model_path;
    ExecutionMode execution_mode = ExecutionMode::Separate;
    std::string export_ir_dir;
    std::string fusion_config;
    RgbHostOutput rgb_host_output = RgbHostOutput::Disabled;
    YoloNmsImplementation yolo_nms = YoloNmsImplementation::Classic;
    bool onnx_opt = false; // OpenStream YOLOV8M_CONV_SWISH_FUSE; independent of graph fusion.
    int inference_count = 1;
    YoloV8Config config;
    PreprocessBackend preprocess_backend = PreprocessBackend::FusedKernel;
    NetworkPreprocessOptions network_preprocess;
};

/**
 * @brief Stage-level timing summary reported by demos after one measured pipeline run.
 */
struct YoloV8StageTimes
{
    bool fused_execution = false;
    double fused_graph_ms = 0.0; // Includes input H2D and result D2H; no stage attribution.
    double input_h2d_ms = 0.0;
    size_t input_h2d_bytes = 0;
    double output_d2h_ms = 0.0;
    size_t output_d2h_bytes = 0;
    size_t rgb_d2h_bytes = 0; // Included in output_d2h_bytes when RGB output is enabled.
    double preprocess_ms = 0.0;
    double inference_ms = 0.0;
    double postprocess_ms = 0.0;
    double end_to_end_ms = 0.0;
};

/**
 * @brief Reusable YOLOv8 pipeline that wires preprocessing, inference, and postprocessing.
 */
class YoloV8Pipeline
{
public:
    /**
     * @brief Construct an empty pipeline; call init() before runRgb() or runI420().
     */
    YoloV8Pipeline();
    /**
     * @brief Destroy owned preprocessing, inference, and postprocessing modules.
     */
    ~YoloV8Pipeline();

    /**
     * @brief Disable copying because the pipeline owns runtime resources.
     */
    YoloV8Pipeline(const YoloV8Pipeline&) = delete;
    /**
     * @brief Disable copy assignment because the pipeline owns runtime resources.
     */
    YoloV8Pipeline& operator=(const YoloV8Pipeline&) = delete;

    /**
     * @brief Initialize the model runtime and YOLOv8 postprocess path.
     * @param options Model path, inference loop count, and configurable thresholds.
     * @param class_names Class name table used to derive class count and visualization text.
     */
    bool init(const YoloV8PipelineOptions& options, const std::vector<std::string>& class_names);

    /**
     * @brief Run one OpenCV BGR host image through preprocessing, inference, and postprocessing.
     * @param image Host OpenCV image. Non-contiguous images are cloned before preprocessing.
     * @param detections Output detections restored to source-image coordinates.
     * @param times Optional per-stage timing output.
     */
    bool runRgb(const cv::Mat& image,
                std::vector<Detection>& detections,
                YoloV8StageTimes* times = nullptr);

    /**
     * @brief Run one I420 host frame through preprocessing, inference, and postprocessing.
     * @param yuv_data Host buffer packed as Y plane, U plane, then V plane.
     * @param yuv_bytes Number of bytes available in yuv_data.
     * @param width Effective frame width; fused mode requires even dimensions.
     * @param height Effective frame height; odd network inputs require even storage dimensions.
     * @param detections Output detections restored to source-frame coordinates.
     * @param times Optional per-stage timing output.
     */
    // Optional storage dimensions describe full padded I420 planes; 0 means effective size.
    bool runI420(const void* yuv_data,
                 size_t yuv_bytes,
                 int width,
                 int height,
                 std::vector<Detection>& detections,
                 YoloV8StageTimes* times = nullptr,
                 int storage_width = 0, int storage_height = 0);

    /**
     * @brief Return the validated runtime configuration used by this pipeline.
     */
    const YoloV8Config& runtimeConfig() const { return config_; }

    // Borrowed original-size RGB CHW bytes, ready after a successful runI420().
    // Read only after success; the next run, init or destruction may overwrite/release it.
    const unsigned char* rgbHostBuffer() const;
    /// Return the byte count of the valid borrowed RGB Host buffer.
    size_t rgbHostBytes() const;

private:
    /**
     * @brief Run one generic input descriptor through preprocessing, inference, and postprocessing.
     */
    bool runInput(const void* data,
                  size_t bytes,
                  int width,
                  int height,
                  int row_stride_bytes,
                  int channels,
                  bool continuous,
                  int format,
                  std::vector<Detection>& detections,
                  YoloV8StageTimes* times,
                  int storage_width = 0, int storage_height = 0);

    /**
     * @brief Create or reuse preprocessing workspace for a source shape.
     */
    bool ensurePreprocessor(int width, int height);
    /**
     * @brief Initialize YOLOv8 postprocessing after model output dimensions are known.
     */
    bool initPostprocessor(const std::vector<std::string>& class_names);

    std::unique_ptr<RppInferEngine> infer_engine_;
    std::unique_ptr<RppFusedEngine> fused_engine_;
    std::unique_ptr<RppYoloPreprocessor> preprocessor_;
    std::unique_ptr<RppNetworkPreprocessor> network_preprocessor_;
    std::unique_ptr<YoloV8Postprocessor> postprocessor_;

    YoloV8PipelineOptions options_;
    YoloV8Config config_;
    int preprocessor_width_ = 0;
    int preprocessor_height_ = 0;
    bool initialized_ = false;
};

#endif // XDLTEK_SAMPLES_YOLOV8_PIPELINE_H
