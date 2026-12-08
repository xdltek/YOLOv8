#include "rpp_preprocess_kernels.cuh"

#include <__clang_cuda_builtin_vars.h>
#include <drvapi_error_string.h>
#include <rpp_com.h>
#include <rpp_drv_api.h>
#include <rpp_math.h>
#include <rpp_runtime.h>

#include <cstdint>

// OpenRT's FP32 input reformat reads the high halfword of the normalized
// float. Store the same bits directly when the engine accepts BF16 input.
template<typename Output>
__device__ __attribute__((always_inline)) inline Output model_input_value(float value);

template<>
__device__ __attribute__((always_inline)) inline float model_input_value<float>(float value)
{
    return value;
}

template<>
__device__ __attribute__((always_inline)) inline std::uint16_t
model_input_value<std::uint16_t>(float value)
{
    union {
        float value;
        std::uint32_t bits;
    } converted;
    converted.value = value;
    return static_cast<std::uint16_t>(converted.bits >> 16U);
}

/**
 * @brief Resize, letterbox, convert I420 to RGB, and normalize into NCHW.
 */
template<typename Output>
__global__ void letterbox_resize_norm_i420_kernel(const unsigned char* y_base,
                                                  const unsigned char* u_base,
                                                  const unsigned char* v_base,
                                                  int input_width,
                                                  int input_height,
                                                  float scale_x,
                                                  float scale_y,
                                                  int integer_scale_x,
                                                  int integer_scale_y,
                                                  Output* output,
                                                  int output_width,
                                                  int output_height,
                                                  int resized_width,
                                                  int resized_height,
                                                  int pad_left,
                                                  int pad_top,
                                                  int content_only,
                                                  int requested_channel)
{
    // Each launch lane writes one output pixel for one NCHW channel.
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int c = requested_channel >= 0 ? requested_channel : blockIdx.z;
    int output_plane = requested_channel >= 0 ? 0 : c;

    // Content-only launches already point at the top-left model tensor content offset.
    // This scalar branch removes padding predicates from the common optimized path.
    int sample_x = x;
    int sample_y = y;
    short inside = 1;
    if (content_only == 0) {
        int rel_x = x - pad_left;
        int rel_y = y - pad_top;
        inside = static_cast<short>((rel_x >= 0) & (rel_x < resized_width) &
                                    (rel_y >= 0) & (rel_y < resized_height));
        // Clamp sampling coordinates so padding lanes never read outside the source frame.
        sample_x = rpp_min(rpp_max(rel_x, 0), resized_width - 1);
        sample_y = rpp_min(rpp_max(rel_y, 0), resized_height - 1);
    }

    // Use exact integer center mapping for identity/integer downscales. Arbitrary ratios
    // retain the guarded floating-point mapping so half-pixel boundaries stay stable on
    // the target compiler.
    int sx = 0;
    int sy = 0;
    if (integer_scale_x > 0 && integer_scale_y > 0) {
        sx = sample_x * integer_scale_x + integer_scale_x / 2;
        sy = sample_y * integer_scale_y + integer_scale_y / 2;
    }
    else {
        constexpr float kCenterBoundaryGuard = 1.0e-4f;
        sx = static_cast<int>((static_cast<float>(sample_x) + 0.5f) * scale_x +
                              kCenterBoundaryGuard);
        sy = static_cast<int>((static_cast<float>(sample_y) + 0.5f) * scale_y +
                              kCenterBoundaryGuard);
    }
    sx = rpp_min(rpp_max(sx, 0), input_width - 1);
    sy = rpp_min(rpp_max(sy, 0), input_height - 1);

    // Clamped coordinates are nonnegative. Use unsigned shifts for the
    // half-size chroma planes to avoid signed-division correction per lane.
    const unsigned uv_width = static_cast<unsigned>(input_width) >> 1;
    int y_offset = sy * input_width + sx;
    const int uv_offset = (static_cast<unsigned>(sy) >> 1) * uv_width +
                               (static_cast<unsigned>(sx) >> 1);

    unsigned char Y = y_base[y_offset];
    unsigned char U = u_base[uv_offset];
    unsigned char V = v_base[uv_offset];

    // Convert sampled I420 value to RGB before selecting the requested output channel.
    int C = static_cast<int>(Y) - 16;
    int D = static_cast<int>(U) - 128;
    int E = static_cast<int>(V) - 128;
    int C298 = 298 * C;
    // Channel is uniform for each grid-z slice, so calculate only the color
    // expression that this slice writes instead of evaluating R, G, and B in
    // every lane and discarding two results.
    int rgb_value = 0;
    if (c == 0) {
        rgb_value = (C298 + 409 * E + 128) >> 8;
    }
    else if (c == 1) {
        rgb_value = (C298 - 100 * D - 208 * E + 128) >> 8;
    }
    else {
        rgb_value = (C298 + 516 * D + 128) >> 8;
    }
    rgb_value = rpp_min(rpp_max(rgb_value, 0), 255);
    float resized_value = static_cast<float>(rgb_value) * (1.0f / 255.0f);
    float normalized = rpp_select(0.0f, resized_value, inside);
    int dst_idx = output_plane * output_width * output_height + y * output_width + x;
    output[dst_idx] = model_input_value<Output>(normalized);
}

#define DEFINE_I420_CHANNEL_KERNEL(kernel_name, channel_expression)                 \
template<typename Output>                                                        \
__global__ void kernel_name(                                                       \
    const unsigned char* y_base, const unsigned char* u_base,                      \
    const unsigned char* v_base, int input_width, int input_height,                \
    float scale_x, float scale_y, int integer_scale_x, int integer_scale_y,        \
    Output* output, int output_width, int resized_width, int resized_height,        \
    int pad_left, int pad_top, int content_only)                                   \
{                                                                                  \
    int x = blockIdx.x * blockDim.x + threadIdx.x;                                 \
    int y = blockIdx.y * blockDim.y + threadIdx.y;                                 \
    int sample_x = x;                                                              \
    int sample_y = y;                                                              \
    short inside = 1;                                                              \
    if (content_only == 0) {                                                       \
        int rel_x = x - pad_left;                                                  \
        int rel_y = y - pad_top;                                                   \
        inside = static_cast<short>((rel_x >= 0) & (rel_x < resized_width) &       \
                                    (rel_y >= 0) & (rel_y < resized_height));       \
        sample_x = rpp_min(rpp_max(rel_x, 0), resized_width - 1);                  \
        sample_y = rpp_min(rpp_max(rel_y, 0), resized_height - 1);                 \
    }                                                                              \
    int sx = 0;                                                                    \
    int sy = 0;                                                                    \
    if (integer_scale_x > 0 && integer_scale_y > 0) {                              \
        sx = sample_x * integer_scale_x + integer_scale_x / 2;                    \
        sy = sample_y * integer_scale_y + integer_scale_y / 2;                    \
    }                                                                              \
    else {                                                                         \
        constexpr float kCenterBoundaryGuard = 1.0e-4f;                           \
        sx = static_cast<int>((static_cast<float>(sample_x) + 0.5f) * scale_x +   \
                              kCenterBoundaryGuard);                               \
        sy = static_cast<int>((static_cast<float>(sample_y) + 0.5f) * scale_y +   \
                              kCenterBoundaryGuard);                               \
    }                                                                              \
    sx = rpp_min(rpp_max(sx, 0), input_width - 1);                                 \
    sy = rpp_min(rpp_max(sy, 0), input_height - 1);                                \
    const unsigned uv_width = static_cast<unsigned>(input_width) >> 1;            \
    int y_offset = sy * input_width + sx;                                          \
    const int uv_offset = (static_cast<unsigned>(sy) >> 1) * uv_width +      \
                               (static_cast<unsigned>(sx) >> 1);                  \
    int c = static_cast<int>(y_base[y_offset]) - 16;                               \
    int d = static_cast<int>(u_base[uv_offset]) - 128;                             \
    int e = static_cast<int>(v_base[uv_offset]) - 128;                             \
    int c298 = 298 * c;                                                            \
    int value = channel_expression;                                                \
    value = rpp_min(rpp_max(value, 0), 255);                                       \
    float resized_value = static_cast<float>(value) * (1.0f / 255.0f);             \
    output[y * output_width + x] =                                                  \
        model_input_value<Output>(rpp_select(0.0f, resized_value, inside));           \
}

DEFINE_I420_CHANNEL_KERNEL(
    letterbox_resize_norm_i420_r_kernel, (c298 + 409 * e + 128) >> 8)
DEFINE_I420_CHANNEL_KERNEL(
    letterbox_resize_norm_i420_g_kernel, (c298 - 100 * d - 208 * e + 128) >> 8)
DEFINE_I420_CHANNEL_KERNEL(
    letterbox_resize_norm_i420_b_kernel, (c298 + 516 * d + 128) >> 8)

#undef DEFINE_I420_CHANNEL_KERNEL
/**
 * @brief Clear a side band or the combined top and bottom padding.
 */
__global__ void zero_nchw_rect_kernel(float* output,
                                          int output_width,
                                          int output_height,
                                          int rect_left,
                                          int rect_top,
                                          int top_band_height,
                                          int content_height)
{
    // The launch dimensions are exactly the rectangle width and height.
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;
    if (content_height > 0 && y >= top_band_height) y += content_height;
    int c = blockIdx.z;
    int dst_idx = c * output_width * output_height +
                  (rect_top + y) * output_width + rect_left + x;
    output[dst_idx] = 0.0f;
}

template<typename Output>
static bool can_clear_padding_by_band(int width, int resized_width, int pad_left)
{
    // A 32-bit zero clears two BF16 elements. Fall back to the per-pixel
    // kernel if a BF16 band starts or ends between those pairs.
    return sizeof(Output) == sizeof(float) ||
        (width % 2 == 0 && resized_width % 2 == 0 && pad_left % 2 == 0);
}

template<typename Output>
static void launch_zero_nchw_padding(rtStream_t stream,
                              Output* output,
                              int output_width,
                              int output_height,
                              int resized_width,
                              int resized_height,
                              int pad_left,
                              int pad_top,
                              int output_channels)
{
    constexpr int elements_per_word = sizeof(float) / sizeof(Output);
    output_width /= elements_per_word;
    resized_width /= elements_per_word;
    pad_left /= elements_per_word;
    const int pad_right = output_width - pad_left - resized_width;
    const int pad_bottom = output_height - pad_top - resized_height;
    const int channels = output_channels > 0 ? output_channels : 1;

    auto clear_rect = [&](int left, int top, int width, int height,
                          int top_band_height, int content_height) {
        if (width <= 0 || height <= 0) return;
        dim3 threads = {0};
        dim3 blocks = {0};
        threads.x = width;
        threads.y = 1;
        threads.z = 1;
        blocks.x = 1;
        blocks.y = height;
        blocks.z = channels;
        zero_nchw_rect_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<float*>(output), output_width, output_height, left, top,
            top_band_height, content_height);
    };

    // Clear top and bottom in one launch. The side bands cover content rows only.
    clear_rect(0, 0, output_width, pad_top + pad_bottom, pad_top, resized_height);
    clear_rect(0, pad_top, pad_left, resized_height, 0, 0);
    clear_rect(pad_left + resized_width, pad_top, pad_right, resized_height, 0, 0);
}

/**
 * @brief Resize and normalize RGB/BGR HWC input into NCHW.
 */
template<typename Output, bool ContentOnly, bool AllChannels = false>
__global__ void letterbox_resize_norm_hwc_kernel(const unsigned char* input,
                                                 int input_width,
                                                 int input_height,
                                                 int channel_base,
                                                 int channel_step,
                                                 Output* output,
                                                 int output_width,
                                                 int output_height,
                                                 int resized_width,
                                                 int resized_height,
                                                 float scale_x,
                                                 float scale_y,
                                                 int pad_left,
                                                 int pad_top,
                                                 int requested_channel)
{
    // Full-tensor launches share one coordinate across the three channels.
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int c = requested_channel >= 0 ? requested_channel : blockIdx.z;
    int output_plane = requested_channel >= 0 ? 0 : c;
    int rel_x = x - pad_left;
    int rel_y = y - pad_top;
    const short inside = ContentOnly ? 1 :
        static_cast<short>((rel_x >= 0) & (rel_x < resized_width) &
                           (rel_y >= 0) & (rel_y < resized_height));

    // Compute source nearest-neighbor coordinates in the resized content area.
    int sample_x = ContentOnly ? x : rpp_min(rpp_max(rel_x, 0), resized_width - 1);
    int sample_y = ContentOnly ? y : rpp_min(rpp_max(rel_y, 0), resized_height - 1);
    int sx = static_cast<int>((static_cast<float>(sample_x) + 0.5f) * scale_x);
    int sy = static_cast<int>((static_cast<float>(sample_y) + 0.5f) * scale_y);
    // The content-only launch has exactly the resized dimensions. Its
    // half-pixel coordinates lie inside the source by half a sampling step.
    if (!ContentOnly) {
        sx = rpp_min(rpp_max(sx, 0), input_width - 1);
        sy = rpp_min(rpp_max(sy, 0), input_height - 1);
    }

    const int src_idx = (sy * input_width + sx) * 3;
    const int dst_idx = y * output_width + x;
    const int plane_size = output_width * output_height;
    if (AllChannels) {
        output[dst_idx] = model_input_value<Output>(
            static_cast<float>(input[src_idx + channel_base]) * (1.0f / 255.0f));
        output[plane_size + dst_idx] = model_input_value<Output>(
            static_cast<float>(input[src_idx + 1]) * (1.0f / 255.0f));
        output[2 * plane_size + dst_idx] = model_input_value<Output>(
            static_cast<float>(input[src_idx + channel_base + 2 * channel_step]) * (1.0f / 255.0f));
        return;
    }
    const int input_channel = channel_base + c * channel_step;
    const float value = static_cast<float>(input[src_idx + input_channel]) * (1.0f / 255.0f);
    output[output_plane * plane_size + dst_idx] =
        model_input_value<Output>(ContentOnly ? value : rpp_select(0.0f, value, inside));
}

/**
 * @brief Fast HWC RGB/BGR path for exact integer downscale or identity mapping.
 */
template<typename Output>
__global__ void letterbox_resize_norm_hwc_integer_kernel(const unsigned char* input,
                                                         int input_width,
                                                         int channel_base,
                                                         int channel_step,
                                                         int integer_scale_x,
                                                         int integer_scale_y,
                                                         Output* output,
                                                         int output_width,
                                                         int output_height,
                                                         int requested_channel)
{
    // This kernel is launched only over the resized content rectangle. Padding was cleared
    // separately, and integer center sampling replaces two per-lane floating-point divides.
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;
    int c = requested_channel >= 0 ? requested_channel : blockIdx.z;
    int output_plane = requested_channel >= 0 ? 0 : c;
    int sx = x * integer_scale_x + integer_scale_x / 2;
    int sy = y * integer_scale_y + integer_scale_y / 2;
    int input_channel = channel_base + c * channel_step;
    float normalized = static_cast<float>(
        input[(sy * input_width + sx) * 3 + input_channel]) * (1.0f / 255.0f);
    int dst_idx = output_plane * output_width * output_height + y * output_width + x;
    output[dst_idx] = model_input_value<Output>(normalized);
}

/**
 * @brief Resize and normalize planar RGB CHW input into NCHW.
 */
template<typename Output>
__global__ void letterbox_resize_norm_chw_kernel(const unsigned char* input,
                                                 int input_width,
                                                 int input_height,
                                                 Output* output,
                                                 int output_width,
                                                 int output_height,
                                                 int resized_width,
                                                 int resized_height,
                                                 int pad_left,
                                                 int pad_top,
                                                 int requested_channel)
{
    // The source and destination are both planar, so channel selects the source plane directly.
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int c = requested_channel >= 0 ? requested_channel : blockIdx.z;
    int output_plane = requested_channel >= 0 ? 0 : c;
    int rel_x = x - pad_left;
    int rel_y = y - pad_top;
    short inside = static_cast<short>((rel_x >= 0) & (rel_x < resized_width) &
                                      (rel_y >= 0) & (rel_y < resized_height));

    float scale_x = static_cast<float>(input_width) / static_cast<float>(resized_width);
    float scale_y = static_cast<float>(input_height) / static_cast<float>(resized_height);
    int sample_x = rpp_min(rpp_max(rel_x, 0), resized_width - 1);
    int sample_y = rpp_min(rpp_max(rel_y, 0), resized_height - 1);
    int sx = static_cast<int>((static_cast<float>(sample_x) + 0.5f) * scale_x);
    int sy = static_cast<int>((static_cast<float>(sample_y) + 0.5f) * scale_y);
    sx = rpp_min(rpp_max(sx, 0), input_width - 1);
    sy = rpp_min(rpp_max(sy, 0), input_height - 1);

    int input_plane = c * input_width * input_height;
    float resized_value = static_cast<float>(input[input_plane + sy * input_width + sx]) * (1.0f / 255.0f);
    float normalized = rpp_select(0.0f, resized_value, inside);
    int dst_idx = output_plane * output_width * output_height + y * output_width + x;
    output[dst_idx] = model_input_value<Output>(normalized);
}

void prepare_resize_mapping(int input_width,
                            int input_height,
                            int resized_width,
                            int resized_height,
                            float* scale_x,
                            float* scale_y,
                            int* integer_scale_x,
                            int* integer_scale_y)
{
    *scale_x = static_cast<float>(input_width) / static_cast<float>(resized_width);
    *scale_y = static_cast<float>(input_height) / static_cast<float>(resized_height);
    *integer_scale_x = input_width >= resized_width &&
                               input_width % resized_width == 0
                           ? input_width / resized_width
                           : 0;
    *integer_scale_y = input_height >= resized_height &&
                               input_height % resized_height == 0
                           ? input_height / resized_height
                           : 0;
    if (*integer_scale_x == 0 || *integer_scale_y == 0) {
        *integer_scale_x = 0;
        *integer_scale_y = 0;
    }
}

template<typename Output>
static void launch_partitioned_i420_channel(
    rtStream_t stream,
    dim3 grid,
    dim3 block,
    const unsigned char* y_base,
    const unsigned char* u_base,
    const unsigned char* v_base,
    int input_width,
    int input_height,
    float scale_x,
    float scale_y,
    int integer_scale_x,
    int integer_scale_y,
    Output* output,
    int output_width,
    int resized_width,
    int resized_height,
    int pad_left,
    int pad_top,
    int content_only,
    int output_channel)
{
    if (output_channel == 0) {
        letterbox_resize_norm_i420_r_kernel<Output><<<grid, block, 0, stream>>>(
            y_base, u_base, v_base, input_width, input_height,
            scale_x, scale_y, integer_scale_x, integer_scale_y, output,
            output_width, resized_width, resized_height,
            pad_left, pad_top, content_only);
    } else if (output_channel == 1) {
        letterbox_resize_norm_i420_g_kernel<Output><<<grid, block, 0, stream>>>(
            y_base, u_base, v_base, input_width, input_height,
            scale_x, scale_y, integer_scale_x, integer_scale_y, output,
            output_width, resized_width, resized_height,
            pad_left, pad_top, content_only);
    } else {
        letterbox_resize_norm_i420_b_kernel<Output><<<grid, block, 0, stream>>>(
            y_base, u_base, v_base, input_width, input_height,
            scale_x, scale_y, integer_scale_x, integer_scale_y, output,
            output_width, resized_width, resized_height,
            pad_left, pad_top, content_only);
    }
}

/**
 * @brief Launch the I420-to-NCHW preprocessing kernel for one frame.
 */
template<typename Output>
static void launch_letterbox_resize_norm_i420_to_nchw(rtStream_t stream,
                                                   const void* yuv,
                                                   int input_width,
                                                   int input_height,
                                                   Output* output,
                                                   int output_width,
                                                   int output_height,
                                                   int resized_width,
                                                   int resized_height,
                                                   int pad_left,
                                                   int pad_top,
                                                   int output_channel)
{

    // Split packed I420 into planes before launching the channel-wise output kernel.
    const unsigned char* y_base = static_cast<const unsigned char*>(yuv);
    const unsigned char* u_base = y_base + input_width * input_height;
    const unsigned char* v_base = u_base + input_width * input_height / 4;
    float scale_x = 0.0f;
    float scale_y = 0.0f;
    int integer_scale_x = 0;
    int integer_scale_y = 0;
    prepare_resize_mapping(input_width, input_height,
                           resized_width, resized_height,
                           &scale_x, &scale_y,
                           &integer_scale_x, &integer_scale_y);

    // Launch one output row per block and one grid z-slice per output channel.
    dim3 threadsPerBlock = {0};
    dim3 blocksPerGrid = {0};
    threadsPerBlock.x = output_width;
    threadsPerBlock.y = 1;
    threadsPerBlock.z = 1;
    blocksPerGrid.x = 1;
    blocksPerGrid.y = output_height;
    blocksPerGrid.z = output_channel >= 0 ? 1 : 3;

    // Fast path: initialize only the actual padding bands, then launch resize
    // over the content rectangle. Every model-input element is still written.
    if (resized_width > 0 && resized_height > 0 && output_width <= 8191 && resized_width <= 8191 &&
        can_clear_padding_by_band<Output>(output_width, resized_width, pad_left)) {
        launch_zero_nchw_padding(
            stream, output, output_width, output_height,
            resized_width, resized_height, pad_left, pad_top,
            output_channel >= 0 ? 1 : 3);

        threadsPerBlock.x = resized_width;
        blocksPerGrid.y = resized_height;
        Output* content_output = output +
                                static_cast<size_t>(pad_top) * static_cast<size_t>(output_width) +
                                static_cast<size_t>(pad_left);

        if (output_channel >= 0) {
            launch_partitioned_i420_channel(
                stream, blocksPerGrid, threadsPerBlock,
                y_base, u_base, v_base, input_width, input_height,
                scale_x, scale_y, integer_scale_x, integer_scale_y,
                content_output, output_width, resized_width, resized_height,
                0, 0, 1, output_channel);
        } else {
            letterbox_resize_norm_i420_kernel<Output><<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
                y_base, u_base, v_base, input_width, input_height,
                scale_x, scale_y, integer_scale_x, integer_scale_y, content_output,
                output_width, output_height, resized_width, resized_height,
                0, 0, 1, output_channel);
        }
        return;
    }

    if (output_channel >= 0) {
        launch_partitioned_i420_channel(
            stream, blocksPerGrid, threadsPerBlock,
            y_base, u_base, v_base, input_width, input_height,
            scale_x, scale_y, integer_scale_x, integer_scale_y,
            output, output_width, resized_width, resized_height,
            pad_left, pad_top, 0, output_channel);
    } else {
        letterbox_resize_norm_i420_kernel<Output><<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
            y_base, u_base, v_base, input_width, input_height,
            scale_x, scale_y, integer_scale_x, integer_scale_y, output,
            output_width, output_height, resized_width, resized_height,
            pad_left, pad_top, 0, output_channel);
    }
}
/**
 * @brief Launch the HWC RGB/BGR-to-NCHW preprocessing kernel for one image.
 */
template<typename Output>
static void launch_letterbox_resize_norm_hwc_u8_to_nchw(rtStream_t stream,
                                                     const void* input,
                                                     int input_width,
                                                     int input_height,
                                                     bool input_is_bgr,
                                                     Output* output,
                                                     int output_width,
                                                     int output_height,
                                                     int resized_width,
                                                     int resized_height,
                                                     int pad_left,
                                                     int pad_top,
                                                     int output_channel)
{
    const float scale_x = static_cast<float>(input_width) / static_cast<float>(resized_width);
    const float scale_y = static_cast<float>(input_height) / static_cast<float>(resized_height);

    // Default to one row per block. The full-tensor fractional resize can
    // group aligned rows and share coordinate work across channels.
    dim3 threadsPerBlock = {0};
    dim3 blocksPerGrid = {0};
    threadsPerBlock.x = output_width;
    threadsPerBlock.y = 1;
    threadsPerBlock.z = 1;
    blocksPerGrid.x = 1;
    blocksPerGrid.y = output_height;
    blocksPerGrid.z = output_channel >= 0 ? 1 : 3;

    if (resized_width > 0 && resized_height > 0 && output_width <= 8191 && resized_width <= 8191 &&
        can_clear_padding_by_band<Output>(output_width, resized_width, pad_left)) {
        launch_zero_nchw_padding(
            stream, output, output_width, output_height,
            resized_width, resized_height, pad_left, pad_top,
            output_channel >= 0 ? 1 : 3);

        threadsPerBlock.x = resized_width;
        blocksPerGrid.y = resized_height;
        Output* content_output = output +
                                static_cast<size_t>(pad_top) * static_cast<size_t>(output_width) +
                                static_cast<size_t>(pad_left);

        // Odd integer factors (including identity) preserve the generic kernel's center
        // coordinate exactly. Keep even factors on the generic floating-point path because
        // the target compiler's boundary rounding is not equivalent to factor / 2.
        const bool integer_mapping = input_width >= resized_width &&
                                     input_height >= resized_height &&
                                     input_width % resized_width == 0 &&
                                     input_height % resized_height == 0 &&
                                     (input_width / resized_width) % 2 == 1 &&
                                     (input_height / resized_height) % 2 == 1;
        if (integer_mapping) {
            letterbox_resize_norm_hwc_integer_kernel<Output><<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
                static_cast<const unsigned char*>(input),
                input_width,
                input_is_bgr ? 2 : 0,
                input_is_bgr ? -1 : 1,
                input_width / resized_width,
                input_height / resized_height,
                content_output,
                output_width,
                output_height,
                output_channel);
        }
        else if (output_channel < 0) {
            blocksPerGrid.z = 1;
            // Group complete, lane-aligned rows to amortize block setup.
            if (resized_width % 32 == 0 && resized_width <= 8191 / 4 &&
                resized_height % 4 == 0) {
                threadsPerBlock.y = 4;
                blocksPerGrid.y = resized_height / 4;
            }
            letterbox_resize_norm_hwc_kernel<Output, true, true><<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
                static_cast<const unsigned char*>(input),
                input_width, input_height, input_is_bgr ? 2 : 0, input_is_bgr ? -1 : 1,
                content_output, output_width, output_height, resized_width, resized_height,
                scale_x, scale_y, 0, 0, output_channel);
        }
        else {
            letterbox_resize_norm_hwc_kernel<Output, true><<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
                static_cast<const unsigned char*>(input),
                input_width,
                input_height,
                input_is_bgr ? 2 : 0,
                input_is_bgr ? -1 : 1,
                content_output,
                output_width,
                output_height,
                resized_width,
                resized_height,
                scale_x,
                scale_y,
                0,
                0,
                output_channel);
        }
        return;
    }

    letterbox_resize_norm_hwc_kernel<Output, false><<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
        static_cast<const unsigned char*>(input),
        input_width,
        input_height,
        input_is_bgr ? 2 : 0,
        input_is_bgr ? -1 : 1,
        output,
        output_width,
        output_height,
        resized_width,
        resized_height,
        scale_x,
        scale_y,
        pad_left,
        pad_top,
        output_channel);
}
/**
 * @brief Launch the planar RGB CHW-to-NCHW preprocessing kernel for one image.
 */
template<typename Output>
static void launch_letterbox_resize_norm_chw_u8_to_nchw(rtStream_t stream,
                                                     const void* input,
                                                     int input_width,
                                                     int input_height,
                                                     Output* output,
                                                     int output_width,
                                                     int output_height,
                                                     int resized_width,
                                                     int resized_height,
                                                     int pad_left,
                                                     int pad_top,
                                                     int output_channel)
{

    // Launch one output row per block and one grid z-slice per source channel plane.
    dim3 threadsPerBlock = {0};
    dim3 blocksPerGrid = {0};
    threadsPerBlock.x = output_width;
    threadsPerBlock.y = 1;
    threadsPerBlock.z = 1;
    blocksPerGrid.x = 1;
    blocksPerGrid.y = output_height;
    blocksPerGrid.z = output_channel >= 0 ? 1 : 3;

    letterbox_resize_norm_chw_kernel<Output><<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
        static_cast<const unsigned char*>(input),
        input_width,
        input_height,
        output,
        output_width,
        output_height,
        resized_width,
        resized_height,
        pad_left,
        pad_top,
        output_channel);
}
template<typename Output>
static void launch_letterbox_resize_norm_typed(rtStream_t stream,
                                               const void* input,
                                               int width,
                                               int height,
                                               PreprocessInputFormat format,
                                               Output* output,
                                               int output_width,
                                               int output_height,
                                               int resized_width, int resized_height,
                                               int pad_left, int pad_top,
                                               int channel)
{
    if (format == PreprocessInputFormat::YUV_I420) {
        launch_letterbox_resize_norm_i420_to_nchw(
            stream, input, width, height, output, output_width, output_height,
            resized_width, resized_height, pad_left, pad_top, channel);
    }
    else if (format == PreprocessInputFormat::RGB_CHW) {
        launch_letterbox_resize_norm_chw_u8_to_nchw(
            stream, input, width, height, output, output_width, output_height,
            resized_width, resized_height, pad_left, pad_top, channel);
    }
    else {
        launch_letterbox_resize_norm_hwc_u8_to_nchw(
            stream, input, width, height, format == PreprocessInputFormat::BGR_HWC,
            output, output_width, output_height, resized_width, resized_height,
            pad_left, pad_top, channel);
    }
}

void launch_letterbox_resize_norm(rtStream_t stream,
                                  const void* input,
                                  int input_width,
                                  int input_height,
                                  PreprocessInputFormat format,
                                  void* output,
                                  int output_width,
                                  int output_height,
                                  int resized_width, int resized_height,
                                  int pad_left, int pad_top,
                                  int output_channel,
                                  bool bf16_output)
{
    if (!bf16_output) {
        launch_letterbox_resize_norm_typed(
            stream, input, input_width, input_height, format, static_cast<float*>(output),
            output_width, output_height, resized_width, resized_height, pad_left, pad_top, output_channel);
    }
    else {
        launch_letterbox_resize_norm_typed(
            stream, input, input_width, input_height, format, static_cast<std::uint16_t*>(output),
            output_width, output_height, resized_width, resized_height, pad_left, pad_top, output_channel);
    }
}
