#include "rpp_yolo_preprocessor.h"

#include "rpp_preprocess_kernels.cuh"
#include "perf_trace_session.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>

namespace
{
constexpr size_t kSafeSramBudgetBytes = 22U * 1024U * 1024U;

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
    // Release persistent DDR and pinned host staging buffers owned by this preprocessor.
    if (host_input_device_ != nullptr) {
        rtFree(host_input_device_);
        host_input_device_ = nullptr;
    }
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
    // These buffers persist across frames and are released only when this preprocessor is replaced.
    if (input_sram_ != nullptr) {
        rtFreeSram(input_sram_);
        input_sram_ = nullptr;
        input_sram_capacity_ = 0;
    }
    if (model_input_sram_ != nullptr) {
        rtFreeSram(model_input_sram_);
        model_input_sram_ = nullptr;
        model_input_sram_capacity_ = 0;
    }
}

/**
 * @brief Store preprocessing limits and model input dimensions.
 */
bool RppYoloPreprocessor::init(int max_input_width, int max_input_height, int model_width, int model_height,
                              bool bf16_output)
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
    bf16_output_ = bf16_output;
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

    // Stage host input once in reusable device DDR. All remaining copies are device-internal.
    void* device_input = nullptr;
    if (!copyHostInputToDevice(input, run_stream, &device_input)) {
        return false;
    }
    if (profile != nullptr) {
        profile->host_to_device_bytes = input.memory_type == PreprocessMemoryType::Host ?
                                        rpp_preprocess_input_bytes(input.format, input.width, input.height) :
                                        0U;
    }

    // Allocate SRAM workspace once and reuse it across independent preprocessing calls.
    size_t input_bytes = rpp_preprocess_input_bytes(input.format, input.width, input.height);
    const size_t element_bytes = bf16_output_ ? sizeof(std::uint16_t) : sizeof(float);
    const size_t row_bytes = static_cast<size_t>(model_width_) * element_bytes;
    const size_t model_plane_bytes = row_bytes * static_cast<size_t>(model_height_);
    const size_t model_input_bytes = model_plane_bytes * 3U;
    const bool partition_by_channel =
        input_bytes + model_input_bytes > kSafeSramBudgetBytes;
    int tile_rows = 0;
    if (input.format == PreprocessInputFormat::YUV_I420 && model_width_ >= 64 &&
        model_width_ <= 8191 && row_bytes % 64U == 0 && input_bytes < kSafeSramBudgetBytes) {
        const size_t available = kSafeSramBudgetBytes - input_bytes;
        tile_rows = static_cast<int>(std::min(static_cast<size_t>(model_height_),
                                              available / (3U * row_bytes)));
        if (tile_rows > 2 && tile_rows < model_height_) tile_rows -= tile_rows % 2;
    }
    const size_t output_workspace_bytes = tile_rows > 0 ? 3U * row_bytes * tile_rows :
        (partition_by_channel ? model_plane_bytes : model_input_bytes);
    if (input_bytes + output_workspace_bytes > kSafeSramBudgetBytes) {
        std::cerr << "Preprocessing cannot fit the source and one output plane in the "
                     "22 MiB SRAM safety budget."
                  << std::endl;
        return false;
    }
    // A changed frame geometry can need more source storage and less tile
    // storage. Bound the pair even when one of the existing buffers still fits.
    if (std::max(input_bytes, input_sram_capacity_) +
        std::max(output_workspace_bytes, model_input_sram_capacity_) > kSafeSramBudgetBytes) {
        releaseSramBuffers();
    }
    if (!ensureSramBuffer(&input_sram_, &input_sram_capacity_, input_bytes)) {
        return false;
    }

    // Save letterbox metadata so postprocessing can map boxes back to the original source size.
    letterbox = make_letterbox_info(input.width, input.height, model_width_, model_height_);

    // Report the actual geometry once per source/resize shape. This makes it explicit whether
    // a benchmark is measuring a production-style downscale, an identity resize, or an upscale.
    if (last_source_width_ != input.width || last_source_height_ != input.height ||
        last_resized_width_ != letterbox.resized_width ||
        last_resized_height_ != letterbox.resized_height) {
        const bool identity = input.width == letterbox.resized_width &&
                              input.height == letterbox.resized_height;
        const bool downscale = letterbox.resized_width <= input.width &&
                               letterbox.resized_height <= input.height;
        const int pad_left = static_cast<int>(letterbox.pad_x);
        const int pad_top = static_cast<int>(letterbox.pad_y);
        const int pad_right = model_width_ - letterbox.resized_width - pad_left;
        const int pad_bottom = model_height_ - letterbox.resized_height - pad_top;
        std::cout << "[PREPROC ] Letterbox: "
                  << (identity ? "identity" : (downscale ? "downscale" : "upscale"))
                  << ", source=" << input.width << 'x' << input.height
                  << ", content=" << letterbox.resized_width << 'x'
                  << letterbox.resized_height
                  << ", model=" << model_width_ << 'x' << model_height_
                  << ", padding=(left=" << pad_left << ", top=" << pad_top
                  << ", right=" << pad_right << ", bottom=" << pad_bottom << ')'
                  << std::endl;
        last_source_width_ = input.width;
        last_source_height_ = input.height;
        last_resized_width_ = letterbox.resized_width;
        last_resized_height_ = letterbox.resized_height;
    }

    if (!ensureSramBuffer(&model_input_sram_, &model_input_sram_capacity_,
                          output_workspace_bytes)) {
        return false;
    }
    const bool tiled_i420 = tile_rows > 0 && tile_rows < model_height_;
    const bool channel_partitioned = tile_rows == 0 && partition_by_channel;
    const int current_partition_mode = tiled_i420 ? 2 : (channel_partitioned ? 1 : 0);
    if (last_partition_mode_ != current_partition_mode) {
        std::cout << "[PREPROC ] SRAM plan: "
                  << (tiled_i420 ? "row-tiled I420" :
                      (channel_partitioned ? "channel-partitioned" : "full-tensor"))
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
    if (!check_rt(rtMemcpyAsync(input_sram_,
                                device_input,
                                input_bytes,
                                rtMemcpyDeviceToSram,
                                run_stream),
                  "rtMemcpyAsync preprocess DDR to SRAM")) {
        return false;
    }

    const auto launch_channel = [&](int output_channel) {
        launch_letterbox_resize_norm(
            run_stream, input_sram_, input.width, input.height, input.format,
            model_input_sram_, model_width_, model_height_,
            letterbox.resized_width, letterbox.resized_height,
            static_cast<int>(letterbox.pad_x), static_cast<int>(letterbox.pad_y),
            output_channel, bf16_output_);
    };

    if (tile_rows > 0) {
        for (int first = 0; first < model_height_; first += tile_rows) {
            const int rows = std::min(tile_rows, model_height_ - first);
            const size_t bytes = row_bytes * rows;
            launch_letterbox_i420_tile(
                run_stream, input_sram_, input.width, input.height, model_input_sram_, model_width_,
                letterbox.resized_width, letterbox.resized_height,
                static_cast<int>(letterbox.pad_x), static_cast<int>(letterbox.pad_y),
                first, rows, bf16_output_);
            if (!check_rt(rtGetLastError(), "RPP I420 preprocessing kernel launch")) return false;
            if (!tiled_i420) {
                if (!check_rt(rtMemcpyAsync(model_input_device, model_input_sram_, 3U * bytes,
                                            rtMemcpySramToDevice, run_stream),
                              "rtMemcpyAsync preprocess SRAM to model input")) return false;
            }
            else {
                auto* destination = static_cast<unsigned char*>(model_input_device) + row_bytes * first;
                if (!check_rt(rtMemcpy2DAsync(destination, model_plane_bytes,
                                              model_input_sram_, bytes, bytes, 3,
                                              rtMemcpySramToDevice, run_stream),
                              "rtMemcpy2DAsync I420 tile SRAM to model input")) return false;
            }
        }
    }
    else if (channel_partitioned) {
        for (int channel = 0; channel < 3; ++channel) {
            launch_channel(channel);
            auto* destination = static_cast<unsigned char*>(model_input_device) +
                                static_cast<size_t>(channel) * model_plane_bytes;
            if (!check_rt(rtGetLastError(), "RPP partitioned preprocessing kernel launch") ||
                !check_rt(rtMemcpyAsync(destination, model_input_sram_, model_plane_bytes,
                                        rtMemcpySramToDevice, run_stream),
                          "rtMemcpyAsync preprocess plane SRAM to model input")) {
                return false;
            }
        }
    }
    else {
        launch_channel(-1);
        if (!check_rt(rtGetLastError(), "RPP preprocessing kernel launch") ||
            !check_rt(rtMemcpyAsync(model_input_device, model_input_sram_, model_input_bytes,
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
 * @brief Grow or reuse a device DDR buffer for preprocessing input staging.
 */
bool RppYoloPreprocessor::ensureDeviceBuffer(void** buffer, size_t* capacity, size_t required_bytes)
{
    // Reuse the current allocation when it is already large enough for this frame.
    if (buffer == nullptr || capacity == nullptr || required_bytes == 0) {
        return false;
    }
    if (*buffer != nullptr && *capacity >= required_bytes) {
        return true;
    }
    if (*buffer != nullptr) {
        if (!check_rt(rtFree(*buffer), "rtFree")) {
            return false;
        }
        *buffer = nullptr;
        *capacity = 0;
    }
    if (!check_rt(rtMalloc(buffer, required_bytes), "rtMalloc")) {
        return false;
    }
    *capacity = required_bytes;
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
 * @brief Copy host input into device DDR or forward an existing device input pointer.
 */
bool RppYoloPreprocessor::copyHostInputToDevice(const PreprocessInput& input,
                                                rtStream_t stream,
                                                void** device_input)
{
    // Device-backed inputs are already in the address space expected by downstream stages.
    if (device_input == nullptr) {
        return false;
    }
    if (input.memory_type == PreprocessMemoryType::Device) {
        *device_input = const_cast<void*>(input.data);
        return true;
    }

    // Copy exactly the bytes required by the declared source format.
    size_t required = rpp_preprocess_input_bytes(input.format, input.width, input.height);
    if (input.bytes < required) {
        std::cerr << "Input bytes are smaller than required preprocessing bytes." << std::endl;
        return false;
    }
    if (!ensureDeviceBuffer(&host_input_device_, &host_input_capacity_, required)) {
        return false;
    }
    if (!ensureHostPinnedBuffer(&host_input_pinned_, &host_input_pinned_capacity_, required)) {
        return false;
    }
    std::memcpy(host_input_pinned_, input.data, required);
    if (!check_rt(rtEventRecord(h2d_start_event_, stream),
                  "rtEventRecord preprocess H2D start") ||
        !check_rt(rtMemcpyAsync(host_input_device_,
                                host_input_pinned_,
                                required,
                                rtMemcpyHostToDevice,
                                stream),
                  "rtMemcpyAsync preprocess H2D") ||
        !check_rt(rtEventRecord(h2d_end_event_, stream),
                  "rtEventRecord preprocess H2D end")) {
        return false;
    }
    *device_input = host_input_device_;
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
