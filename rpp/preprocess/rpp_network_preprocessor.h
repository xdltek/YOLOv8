/** OpenStream-style, cold-built RPP preprocessing network. */
#pragma once
#include "rpp_yolo_preprocessor.h"
#include <Infer.h>
#include <memory>

enum class ResizeImplementation { Auto, Sdk, Plugin };

struct NetworkPreprocessOptions
{
    infer1::ResizeMode resize_mode = infer1::ResizeMode::kNEAREST;
    ResizeImplementation resize_impl = ResizeImplementation::Auto;
    bool full_range = false;
    bool export_rgb = false; // Optional original-size RGB CHW UINT8 device output.
};

class RppNetworkPreprocessor
{
public:
    /// Create empty owned runtime state for later configuration and execution.
    RppNetworkPreprocessor();
    /// Release the resources owned by this RppNetworkPreprocessor object.
    ~RppNetworkPreprocessor();
    /// Disallow copying this object because it owns runtime state or resource handles.
    RppNetworkPreprocessor(const RppNetworkPreprocessor&) = delete;
    /// Disallow copying this object because it owns runtime state or resource handles.
    RppNetworkPreprocessor& operator=(const RppNetworkPreprocessor&) = delete;
    /// Validate configuration and initialize the resources needed by subsequent execution.
    bool init(int model_width, int model_height, const NetworkPreprocessOptions& options = {});
    // Writes CHW BF16 (3 * model_width * model_height * sizeof(uint16_t) bytes).
    // No FP32 staging output. A supplied stream must outlive this instance's context.
    // Synchronous completion.
    bool run(const PreprocessInput& input, void* model_input_device, LetterboxInfo& geometry,
             rtStream_t stream = nullptr, RppPreprocessProfile* profile = nullptr);
    // Borrowed debug output, valid until the next run/init/destruction; null unless enabled.
    const void* rgbDeviceBuffer() const;
    /// Return the byte count of the currently valid device RGB output.
    size_t rgbBytes() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
