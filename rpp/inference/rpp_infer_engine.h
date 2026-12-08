/**
 * @file rpp_infer_engine.h
 * @brief Reusable OpenRT inference engine wrapper.
 */
#ifndef XDLTEK_SAMPLES_RPP_INFER_ENGINE_H
#define XDLTEK_SAMPLES_RPP_INFER_ENGINE_H

#include "rpp_buffer_manager.h"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

/**
 * @brief Reusable OpenRT inference wrapper that owns the model engine, bindings, and context.
 */
class RppInferEngine
{
public:
    /**
     * @brief Store the ONNX path used during runtime engine initialization.
     * @param onnx_path Path to a YOLO-compatible ONNX model file.
     */
    explicit RppInferEngine(const std::string& onnx_path, bool use_bf16_input = false)
        : onnx_model_path_(onnx_path), use_bf16_input_(use_bf16_input) {}
    ~RppInferEngine();

    /**
     * @brief Parse ONNX, build the OpenRT engine, allocate bindings, and create execution context.
     */
    bool init();

    /**
     * @brief Return the model input tensor width derived from the ONNX binding.
     */
    int getInputWidth() const { return input_width_; }
    /**
     * @brief Return the model input tensor height derived from the ONNX binding.
     */
    int getInputHeight() const { return input_height_; }
    /**
     * @brief Return the total element count of the model output tensor.
     */
    size_t getOutputSize() const { return output_tensor_size_; }

    /**
     * @brief Return the model output tensor dimensions.
     */
    infer1::Dims getOutputDimensions() const { return output_dimensions_; }
    /**
     * @brief Return the model input tensor data type.
     */
    infer1::DataType getInputDataType() const { return input_data_type_; }
    /**
     * @brief Return the model output tensor data type.
     */
    infer1::DataType getOutputDataType() const { return output_data_type_; }
    /** @brief Return true when high-resolution DFL/class planes are separate bindings. */
    bool hasPlanarDflOutput() const { return output_is_planar_dfl_; }
    /** @brief Return ordered reg/class bindings for strides 8, 16, and 32. */
    std::vector<const void*> getPlanarDflOutputDeviceBuffers() const;

    /**
     * @brief Return the device buffer bound to the model input tensor.
     */
    void* getInputDeviceBuffer() const;
    /**
     * @brief Return the device buffer bound to the model output tensor.
     */
    void* getOutputDeviceBuffer() const;

    /**
     * @brief Queue one inference pass on the caller-owned pipeline stream.
     */
    bool enqueue(rtStream_t stream);

    /**
     * @brief Copy inference output bindings to binary files for offline validation.
     *
     * This debug-only path is never called by the default inference pipeline and
     * its additional D2H copies must not be included in product performance data.
     */
    bool dumpOutputBindings(const std::string& output_prefix,
                            rtStream_t stream) const;
    /** @brief Copy the model input binding for preprocessing diagnostics. */
    bool dumpInputBinding(const std::string& output_prefix,
                          rtStream_t stream) const;

private:
    /** @brief Create execution state once and retain it for all submitted frames. */
    bool ensureExecutionContext();
    /** @brief Queue the runtime context without an implicit host synchronization. */
    bool enqueueContext(rtStream_t stream);

    std::shared_ptr<infer1::IEngine> engine_ptr_ {nullptr};
    std::shared_ptr<samplesCommon::RppBufferManager> buffer_ptr_ {nullptr};
    std::unique_ptr<infer1::IExecutionContext> context_ptr_ {nullptr};
    std::shared_ptr<infer1::IEngine> backbone_engine_ptr_ {nullptr};
    std::shared_ptr<samplesCommon::RppBufferManager> backbone_buffer_ptr_ {nullptr};
    std::unique_ptr<infer1::IExecutionContext> backbone_context_ptr_ {nullptr};
    std::shared_ptr<infer1::IEngine> middle_engine_ptr_ {nullptr};
    std::shared_ptr<samplesCommon::RppBufferManager> middle_buffer_ptr_ {nullptr};
    std::unique_ptr<infer1::IExecutionContext> middle_context_ptr_ {nullptr};
    std::vector<std::string> stage_boundary_names_;
    std::vector<void*> stage_boundary_buffers_;
    std::vector<std::size_t> stage_boundary_offsets_;
    std::vector<std::size_t> stage_boundary_bytes_;
    std::vector<bool> stage_boundary_from_middle_;
    std::vector<std::string> stage_input_names_;
    std::vector<std::size_t> stage_input_offsets_;
    void* stage_combined_buffer_ = nullptr;
    std::size_t stage_combined_bytes_ = 0U;
    bool stage_direct_boundary_binding_ = false;
    bool staged_backbone_ = false;

    int input_width_ = 0;
    int input_height_ = 0;
    size_t output_tensor_size_ = 0;
    std::string onnx_model_path_;
    bool use_bf16_input_;

    std::string input_name_;
    std::string output_name_;
    std::vector<std::string> output_names_;
    bool output_is_planar_dfl_ = false;
    infer1::Dims output_dimensions_;
    infer1::DataType input_data_type_ {infer1::DataType::kFLOAT};
    infer1::DataType output_data_type_ {infer1::DataType::kFLOAT};
};

#endif // XDLTEK_SAMPLES_RPP_INFER_ENGINE_H
