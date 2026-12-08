#include "rpp_yolo_preprocessor.h"

#include "rpp_preprocess_kernels.cuh"
#include "perf_trace_session.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

namespace
{
constexpr size_t kSafeSramBudgetBytes = 22U * 1024U * 1024U;
constexpr size_t kSramAlignmentBytes = 256U;

size_t align_up(size_t value, size_t alignment)
{
    return ((value + alignment - 1U) / alignment) * alignment;
}

/**
 * @brief Check whether the RPP YOLO preprocessing path has an implementation for the format.
 * @param format Source input layout.
 */
bool is_supported_format(PreprocessInputFormat format)
{
    return format == PreprocessInputFormat::YUV_I420 ||
           format == PreprocessInputFormat::RGB_HWC ||
           format == PreprocessInputFormat::BGR_HWC ||
           format == PreprocessInputFormat::RGB_CHW;
}
/**
 * @brief Print a runtime API error and convert the status into a boolean.
 * @param status Return value from an RPP runtime call.
 * @param what Human-readable operation name for diagnostics.
 */
bool check_rt(rtError_t status, const char* what)
{
    if (status == rtError_t::rtSuccess) {
        return true;
    }
    std::cerr << what << " failed, rtError=" << static_cast<int>(status) << std::endl;
    return false;
}

/**
 * @brief Clear an optional preprocessing profile before filling current-run timings.
 * @param profile Optional profile object owned by the caller.
 */
void reset_profile(RppPreprocessProfile* profile)
{
    if (profile != nullptr) {
        *profile = RppPreprocessProfile{};
    }
}

}

/**
 * @brief Release persistent host, DDR, and SRAM preprocessing allocations.
 */
RppYoloPreprocessor::~RppYoloPreprocessor()
{
    if (run_stream_ != nullptr) rtStreamSynchronize(run_stream_);
    if (h2d_start_event_ != nullptr) rtEventDestroy(h2d_start_event_);
    if (h2d_end_event_ != nullptr) rtEventDestroy(h2d_end_event_);
    if (preprocess_start_event_ != nullptr) rtEventDestroy(preprocess_start_event_);
    if (preprocess_end_event_ != nullptr) rtEventDestroy(preprocess_end_event_);
    if (run_stream_ != nullptr) {
        rtStreamDestroy(run_stream_);
        run_stream_ = nullptr;
    }
    // Release the pinned host staging buffer owned by this preprocessor.
    if (host_input_pinned_ != nullptr) {
        rtFreeHost(host_input_pinned_);
        host_input_pinned_ = nullptr;
    }
    releaseSramBuffers();
}

/**
 * @brief Release SRAM workspace owned by preprocessing.
 */
void RppYoloPreprocessor::releaseSramBuffers()
{
    if (workspace_sram_ != nullptr) {
        rtFreeSram(workspace_sram_);
        workspace_sram_ = nullptr;
        workspace_sram_capacity_ = 0;
    }
}

/**
 * @brief Store preprocessing limits and model input dimensions.
 */
bool RppYoloPreprocessor::init(int max_input_width, int max_input_height, int model_width, int model_height)
{
    // Store shape limits up front so each run can validate input cheaply.
    if (max_input_width <= 0 || max_input_height <= 0 || model_width <= 0 || model_height <= 0) {
        std::cerr << "Invalid RPP preprocessor dimensions." << std::endl;
        return false;
    }

    max_input_width_ = max_input_width;
    max_input_height_ = max_input_height;
    model_width_ = model_width;
    model_height_ = model_height;
    if (run_stream_ == nullptr && !check_rt(rtStreamCreate(&run_stream_), "rtStreamCreate preprocess")) {
        return false;
    }
    if (h2d_start_event_ == nullptr &&
        (!check_rt(rtEventCreateWithFlags(&h2d_start_event_, rtEventEnableTiming),
                   "rtEventCreateWithFlags preprocess H2D start") ||
         !check_rt(rtEventCreateWithFlags(&h2d_end_event_, rtEventEnableTiming),
                   "rtEventCreateWithFlags preprocess H2D end") ||
         !check_rt(rtEventCreateWithFlags(&preprocess_start_event_, rtEventEnableTiming),
                   "rtEventCreateWithFlags preprocess start") ||
         !check_rt(rtEventCreateWithFlags(&preprocess_end_event_, rtEventEnableTiming),
                   "rtEventCreateWithFlags preprocess end"))) {
        return false;
    }
    return true;
}

/**
 * @brief Execute one source frame through the sole per-frame H2D, then RPP resize/normalize.
 */
bool RppYoloPreprocessor::run(const PreprocessInput& input,
                              void* model_input_device,
                              LetterboxInfo& letterbox,
                              rtStream_t stream,
                              RppPreprocessProfile* profile)
{
    PERF_SCOPE_CATE("rpp_yolo_preprocess_run", "preprocess");
    reset_profile(profile);
    // Validate both the input metadata and the model input destination before allocating workspace.
    if (!validateInput(input) || model_input_device == nullptr) {
        return false;
    }

    // Use one persistent stream by default. The pipeline can still provide a composed stream.
    rtStream_t run_stream = stream != nullptr ? stream : run_stream_;
    if (run_stream == nullptr) {
        std::cerr << "RPP preprocessing stream has not been initialized." << std::endl;
        return false;
    }

    // Plan one aligned SRAM allocation for both source input and output workspace.
    size_t input_bytes = rpp_preprocess_input_bytes(input.format, input.width, input.height);
    const size_t model_plane_bytes = static_cast<size_t>(model_width_) *
                                     static_cast<size_t>(model_height_) *
                                     sizeof(float);
    const size_t model_input_bytes = model_plane_bytes * 3U;
    const bool partition_by_channel =
        input_bytes + model_input_bytes > kSafeSramBudgetBytes;
    const size_t output_workspace_bytes = partition_by_channel
        ? model_plane_bytes : model_input_bytes;
    const size_t input_workspace_bytes = align_up(input_bytes, kSramAlignmentBytes);
    const size_t total_workspace_bytes = input_workspace_bytes + output_workspace_bytes;
    if (total_workspace_bytes > kSafeSramBudgetBytes) {
        std::cerr << "Preprocessing cannot fit the source and one output plane in the "
                     "22 MiB SRAM safety budget."
                  << std::endl;
        return false;
    }
    if (!ensureSramBuffer(&workspace_sram_, &workspace_sram_capacity_,
                          total_workspace_bytes)) {
        return false;
    }
    auto* input_sram = static_cast<unsigned char*>(workspace_sram_);
    auto* model_input_sram = input_sram + input_workspace_bytes;

    // Host input crosses the Host/accelerator boundary exactly once, directly
    // into SRAM. Device-backed input remains a device-internal DDR-to-SRAM copy.
    if (!copyHostInputToSram(input, input_sram, run_stream)) {
        return false;
    }
    if (profile != nullptr) {
        profile->host_to_device_bytes = input.memory_type == PreprocessMemoryType::Host ?
                                        input_bytes : 0U;
    }

    // Save letterbox metadata so postprocessing can map boxes back to the original source size.
    letterbox = make_letterbox_info(input.width, input.height, model_width_, model_height_);

    const int current_partition_mode = partition_by_channel ? 1 : 0;
    if (last_partition_mode_ != current_partition_mode) {
        std::cout << "[PREPROC ] SRAM plan: "
                  << (partition_by_channel ? "channel-partitioned" : "full-tensor")
                  << ", source=" << input_bytes
                  << " bytes, output workspace=" << output_workspace_bytes
                  << " bytes" << std::endl;
        last_partition_mode_ = current_partition_mode;
    }
    if (profile != nullptr) {
        profile->model_input_clear_ms = 0.0;
    }

    // Queue the complete preprocessing stage directly on one stream. This remains a plain
    // preprocess -> OpenRT inference -> postprocess pipeline and does not use graph capture.
    if (!check_rt(rtEventRecord(preprocess_start_event_, run_stream),
                  "rtEventRecord preprocess start")) {
        return false;
    }
    if (input.memory_type == PreprocessMemoryType::Device) {
        if (!check_rt(rtMemcpyAsync(input_sram,
                                    input.data,
                                    input_bytes,
                                    rtMemcpyDeviceToSram,
                                    run_stream),
                      "rtMemcpyAsync preprocess DDR to SRAM")) {
            return false;
        }
    }

    const auto launch_channel = [&](int output_channel) {
        if (input.format == PreprocessInputFormat::YUV_I420) {
            launch_letterbox_resize_norm_i420_to_nchw_f32(
                run_stream, input_sram, input.width, input.height,
                reinterpret_cast<float*>(model_input_sram), model_width_, model_height_,
                letterbox.resized_width, letterbox.resized_height, letterbox.scale,
                letterbox.pad_x, letterbox.pad_y, output_channel);
        }
        else if (input.format == PreprocessInputFormat::RGB_CHW) {
            launch_letterbox_resize_norm_chw_u8_to_nchw_f32(
                run_stream, input_sram, input.width, input.height,
                reinterpret_cast<float*>(model_input_sram), model_width_, model_height_,
                letterbox.resized_width, letterbox.resized_height, letterbox.scale,
                letterbox.pad_x, letterbox.pad_y, output_channel);
        }
        else {
            launch_letterbox_resize_norm_hwc_u8_to_nchw_f32(
                run_stream, input_sram, input.width, input.height,
                input.format == PreprocessInputFormat::BGR_HWC,
                reinterpret_cast<float*>(model_input_sram), model_width_, model_height_,
                letterbox.resized_width, letterbox.resized_height, letterbox.scale,
                letterbox.pad_x, letterbox.pad_y, output_channel);
        }
    };

    if (partition_by_channel) {
        for (int channel = 0; channel < 3; ++channel) {
            launch_channel(channel);
            auto* destination = static_cast<unsigned char*>(model_input_device) +
                                static_cast<size_t>(channel) * model_plane_bytes;
            if (!check_rt(rtGetLastError(), "RPP partitioned preprocessing kernel launch") ||
                !check_rt(rtMemcpyAsync(destination, model_input_sram, model_plane_bytes,
                                        rtMemcpySramToDevice, run_stream),
                          "rtMemcpyAsync preprocess plane SRAM to model input")) {
                return false;
            }
        }
    }
    else {
        launch_channel(-1);
        if (!check_rt(rtGetLastError(), "RPP preprocessing kernel launch") ||
            !check_rt(rtMemcpyAsync(model_input_device, model_input_sram, model_input_bytes,
                                    rtMemcpySramToDevice, run_stream),
                      "rtMemcpyAsync preprocess SRAM to model input")) {
            return false;
        }
    }
    if (!check_rt(rtEventRecord(preprocess_end_event_, run_stream),
                  "rtEventRecord preprocess end") ||
        !check_rt(rtEventSynchronize(preprocess_end_event_),
                  "rtEventSynchronize preprocess end")) {
        return false;
    }
    if (profile != nullptr) {
        float preprocess_ms = 0.0F;
        if (!check_rt(rtEventElapsedTime(&preprocess_ms, preprocess_start_event_,
                                         preprocess_end_event_),
                      "rtEventElapsedTime preprocess")) {
            return false;
        }
        profile->resize_normalize_ms = preprocess_ms;
        profile->total_ms = preprocess_ms;
        if (input.memory_type == PreprocessMemoryType::Host) {
            float h2d_ms = 0.0F;
            if (!check_rt(rtEventElapsedTime(&h2d_ms, h2d_start_event_, h2d_end_event_),
                          "rtEventElapsedTime preprocess H2D")) {
                return false;
            }
            profile->host_to_device_ms = h2d_ms;
        }
    }
    return true;
}

/**
 * @brief Grow or reuse a pinned host buffer for asynchronous H2D transfer.
 */
bool RppYoloPreprocessor::ensureHostPinnedBuffer(void** buffer, size_t* capacity, size_t required_bytes)
{
    // Pinned host memory is used as a stable asynchronous H2D staging area.
    if (buffer == nullptr || capacity == nullptr || required_bytes == 0) {
        return false;
    }
    if (*buffer != nullptr && *capacity >= required_bytes) {
        return true;
    }
    if (*buffer != nullptr) {
        if (!check_rt(rtFreeHost(*buffer), "rtFreeHost")) {
            return false;
        }
        *buffer = nullptr;
        *capacity = 0;
    }
    if (!check_rt(rtHostAlloc(buffer, required_bytes, 0), "rtHostAlloc preprocess input")) {
        return false;
    }
    *capacity = required_bytes;
    return true;
}

/**
 * @brief Grow or reuse an SRAM workspace buffer for RPP kernels.
 */
bool RppYoloPreprocessor::ensureSramBuffer(void** buffer, size_t* capacity, size_t required_bytes)
{
    // SRAM buffers are resized lazily because source image size can change between runs.
    if (buffer == nullptr || capacity == nullptr || required_bytes == 0) {
        return false;
    }
    if (*buffer != nullptr && *capacity >= required_bytes) {
        return true;
    }
    if (*buffer != nullptr) {
        if (!check_rt(rtFreeSram(*buffer), "rtFreeSram")) {
            return false;
        }
        *buffer = nullptr;
        *capacity = 0;
    }
    if (!check_rt(rtMallocSram(buffer, required_bytes), "rtMallocSram")) {
        return false;
    }
    *capacity = required_bytes;
    return true;
}

/**
 * @brief Copy host input directly into the source SRAM workspace.
 */
bool RppYoloPreprocessor::copyHostInputToSram(const PreprocessInput& input,
                                              void* input_sram,
                                              rtStream_t stream)
{
    if (input_sram == nullptr) {
        return false;
    }
    if (input.memory_type == PreprocessMemoryType::Device) {
        return true;
    }

    // Copy exactly the bytes required by the declared source format.
    size_t required = rpp_preprocess_input_bytes(input.format, input.width, input.height);
    if (input.bytes < required) {
        std::cerr << "Input bytes are smaller than required preprocessing bytes." << std::endl;
        return false;
    }
    if (!ensureHostPinnedBuffer(&host_input_pinned_, &host_input_pinned_capacity_, required)) {
        return false;
    }
    std::memcpy(host_input_pinned_, input.data, required);
    if (!check_rt(rtEventRecord(h2d_start_event_, stream),
                  "rtEventRecord preprocess H2D start") ||
        !check_rt(rtMemcpyAsync(input_sram,
                                host_input_pinned_,
                                required,
                                rtMemcpyHostToSram,
                                stream),
                  "rtMemcpyAsync preprocess Host to SRAM") ||
        !check_rt(rtEventRecord(h2d_end_event_, stream),
                  "rtEventRecord preprocess H2D end")) {
        return false;
    }
    return true;
}

/**
 * @brief Validate source metadata before preprocessing allocates runtime resources.
 */
bool RppYoloPreprocessor::validateInput(const PreprocessInput& input) const
{
    // Reject malformed shape and buffer metadata before touching runtime memory.
    if (input.data == nullptr || input.width <= 0 || input.height <= 0) {
        std::cerr << "Invalid preprocessing input." << std::endl;
        return false;
    }
    if (input.width > max_input_width_ || input.height > max_input_height_) {
        std::cerr << "Preprocessing input exceeds initialized maximum dimensions." << std::endl;
        return false;
    }
    if (input.format == PreprocessInputFormat::YUV_I420 &&
        ((input.width % 2) != 0 || (input.height % 2) != 0)) {
        std::cerr << "I420 input width and height must be even." << std::endl;
        return false;
    }
    if (!is_supported_format(input.format)) {
        std::cerr << "Unsupported preprocessing input format." << std::endl;
        return false;
    }
    size_t required = rpp_preprocess_input_bytes(input.format, input.width, input.height);
    if (required == 0 || input.bytes < required) {
        std::cerr << "Invalid preprocessing input byte size." << std::endl;
        return false;
    }
    return true;
}

/**
 * @brief Return required raw input bytes for the selected preprocessing format.
 */
size_t rpp_preprocess_input_bytes(PreprocessInputFormat format, int width, int height)
{
    // The byte count must match the raw host buffer layout accepted by each application.
    if (width <= 0 || height <= 0) {
        return 0;
    }
    size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    switch (format) {
        case PreprocessInputFormat::YUV_I420:
            return pixels * 3U / 2U;
        case PreprocessInputFormat::RGB_HWC:
        case PreprocessInputFormat::BGR_HWC:
        case PreprocessInputFormat::RGB_CHW:
            return pixels * 3U;
        default:
            return 0;
    }
}

/**
 * @brief Compute YOLOv8 letterbox geometry for a source image and model input.
 */
LetterboxInfo make_letterbox_info(int source_width, int source_height, int model_width, int model_height)
{
    // Match YOLOv8 letterbox behavior: preserve aspect ratio and center the resized image.
    LetterboxInfo info;
    info.source_width = source_width;
    info.source_height = source_height;
    info.model_width = model_width;
    info.model_height = model_height;

    float scale_w = static_cast<float>(model_width) / static_cast<float>(source_width);
    float scale_h = static_cast<float>(model_height) / static_cast<float>(source_height);
    info.scale = std::min(scale_w, scale_h);
    info.resized_width = std::max(1, static_cast<int>(std::round(static_cast<float>(source_width) * info.scale)));
    info.resized_height = std::max(1, static_cast<int>(std::round(static_cast<float>(source_height) * info.scale)));
    float half_pad_x = (static_cast<float>(model_width) - static_cast<float>(info.resized_width)) * 0.5f;
    float half_pad_y = (static_cast<float>(model_height) - static_cast<float>(info.resized_height)) * 0.5f;
    info.pad_x = static_cast<float>(static_cast<int>(std::round(half_pad_x - 0.1f)));
    info.pad_y = static_cast<float>(static_cast<int>(std::round(half_pad_y - 0.1f)));
    return info;
}
