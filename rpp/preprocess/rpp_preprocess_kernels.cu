#include "rpp_preprocess_kernels.cuh"

#include <__clang_cuda_builtin_vars.h>
#include <drvapi_error_string.h>
#include <rpp_com.h>
#include <rpp_drv_api.h>
#include <rpp_math.h>
#include <rpp_runtime.h>

/**
 * @brief Resize, letterbox, convert I420 to RGB, and normalize into NCHW float output.
 */
__global__ void letterbox_resize_norm_i420_kernel(const unsigned char* y_base,
                                                  const unsigned char* u_base,
                                                  const unsigned char* v_base,
                                                  int input_width,
                                                  int input_height,
                                                  float scale_x,
                                                  float scale_y,
                                                  int integer_scale_x,
                                                  int integer_scale_y,
                                                  float* output,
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

    int uv_width = input_width / 2;
    int y_offset = sy * input_width + sx;
    int uv_offset = (sy / 2) * uv_width + (sx / 2);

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
    output[dst_idx] = normalized;
}

#define DEFINE_I420_CHANNEL_KERNEL(kernel_name, channel_expression)                 \
__global__ void kernel_name(                                                       \
    const unsigned char* y_base, const unsigned char* u_base,                      \
    const unsigned char* v_base, int input_width, int input_height,                \
    float scale_x, float scale_y, int integer_scale_x, int integer_scale_y,        \
    float* output, int output_width, int resized_width, int resized_height,        \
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
    int uv_width = input_width / 2;                                                \
    int y_offset = sy * input_width + sx;                                          \
    int uv_offset = (sy / 2) * uv_width + (sx / 2);                               \
    int c = static_cast<int>(y_base[y_offset]) - 16;                               \
    int d = static_cast<int>(u_base[uv_offset]) - 128;                             \
    int e = static_cast<int>(v_base[uv_offset]) - 128;                             \
    int c298 = 298 * c;                                                            \
    int value = channel_expression;                                                \
    value = rpp_min(rpp_max(value, 0), 255);                                       \
    float resized_value = static_cast<float>(value) * (1.0f / 255.0f);             \
    output[y * output_width + x] = rpp_select(0.0f, resized_value, inside);        \
}

DEFINE_I420_CHANNEL_KERNEL(
    letterbox_resize_norm_i420_r_kernel, (c298 + 409 * e + 128) >> 8)
DEFINE_I420_CHANNEL_KERNEL(
    letterbox_resize_norm_i420_g_kernel, (c298 - 100 * d - 208 * e + 128) >> 8)
DEFINE_I420_CHANNEL_KERNEL(
    letterbox_resize_norm_i420_b_kernel, (c298 + 516 * d + 128) >> 8)

#undef DEFINE_I420_CHANNEL_KERNEL
/**
 * @brief Clear one rectangular padding band in an NCHW float tensor.
 */
__global__ void zero_nchw_f32_rect_kernel(float* output,
                                          int output_width,
                                          int output_height,
                                          int rect_left,
                                          int rect_top)
{
    // The launch dimensions are exactly the rectangle width and height.
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;
    int c = blockIdx.z;
    int dst_idx = c * output_width * output_height +
                  (rect_top + y) * output_width + rect_left + x;
    output[dst_idx] = 0.0f;
}

void launch_zero_nchw_padding(rtStream_t stream,
                              float* output,
                              int output_width,
                              int output_height,
                              int resized_width,
                              int resized_height,
                              int pad_left,
                              int pad_top,
                              int output_channels)
{
    const int pad_right = output_width - pad_left - resized_width;
    const int pad_bottom = output_height - pad_top - resized_height;
    const int channels = output_channels > 0 ? output_channels : 1;

    auto clear_rect = [&](int left, int top, int width, int height) {
        if (width <= 0 || height <= 0) return;
        dim3 threads = {0};
        dim3 blocks = {0};
        threads.x = width;
        threads.y = 1;
        threads.z = 1;
        blocks.x = 1;
        blocks.y = height;
        blocks.z = channels;
        zero_nchw_f32_rect_kernel<<<blocks, threads, 0, stream>>>(
            output, output_width, output_height, left, top);
    };

    // Four non-overlapping bands cover the complete letterbox border. Left and
    // right exclude the top/bottom rows, so every padding element is written once.
    clear_rect(0, 0, output_width, pad_top);
    clear_rect(0, pad_top + resized_height, output_width, pad_bottom);
    clear_rect(0, pad_top, pad_left, resized_height);
    clear_rect(pad_left + resized_width, pad_top, pad_right, resized_height);
}

/**
 * @brief Resize and normalize RGB/BGR HWC input into NCHW float output.
 */
__global__ void letterbox_resize_norm_hwc_kernel(const unsigned char* input,
                                                 int input_width,
                                                 int input_height,
                                                 int channel_base,
                                                 int channel_step,
                                                 float* output,
                                                 int output_width,
                                                 int output_height,
                                                 int resized_width,
                                                 int resized_height,
                                                 int pad_left,
                                                 int pad_top,
                                                 int requested_channel)
{
    // Each lane owns one output coordinate and one channel plane.
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int c = requested_channel >= 0 ? requested_channel : blockIdx.z;
    int output_plane = requested_channel >= 0 ? 0 : c;
    int rel_x = x - pad_left;
    int rel_y = y - pad_top;
    short inside = static_cast<short>((rel_x >= 0) & (rel_x < resized_width) &
                                      (rel_y >= 0) & (rel_y < resized_height));

    // Compute source nearest-neighbor coordinates in the resized content area.
    float scale_x = static_cast<float>(input_width) / static_cast<float>(resized_width);
    float scale_y = static_cast<float>(input_height) / static_cast<float>(resized_height);
    int sample_x = rpp_min(rpp_max(rel_x, 0), resized_width - 1);
    int sample_y = rpp_min(rpp_max(rel_y, 0), resized_height - 1);
    int sx = static_cast<int>((static_cast<float>(sample_x) + 0.5f) * scale_x);
    int sy = static_cast<int>((static_cast<float>(sample_y) + 0.5f) * scale_y);
    sx = rpp_min(rpp_max(sx, 0), input_width - 1);
    sy = rpp_min(rpp_max(sy, 0), input_height - 1);

    int input_channel = channel_base + c * channel_step;
    float resized_value = static_cast<float>(input[(sy * input_width + sx) * 3 + input_channel]) * (1.0f / 255.0f);
    float normalized = rpp_select(0.0f, resized_value, inside);
    int dst_idx = output_plane * output_width * output_height + y * output_width + x;
    output[dst_idx] = normalized;
}

/**
 * @brief Fast HWC RGB/BGR path for exact integer downscale or identity mapping.
 */
__global__ void letterbox_resize_norm_hwc_integer_kernel(const unsigned char* input,
                                                         int input_width,
                                                         int channel_base,
                                                         int channel_step,
                                                         int integer_scale_x,
                                                         int integer_scale_y,
                                                         float* output,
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
    output[dst_idx] = normalized;
}

/**
 * @brief Resize and normalize planar RGB CHW input into NCHW float output.
 */
__global__ void letterbox_resize_norm_chw_kernel(const unsigned char* input,
                                                 int input_width,
                                                 int input_height,
                                                 float* output,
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
    output[dst_idx] = normalized;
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

void launch_partitioned_i420_channel(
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
    float* output,
    int output_width,
    int resized_width,
    int resized_height,
    int pad_left,
    int pad_top,
    int content_only,
    int output_channel)
{
    if (output_channel == 0) {
        letterbox_resize_norm_i420_r_kernel<<<grid, block, 0, stream>>>(
            y_base, u_base, v_base, input_width, input_height,
            scale_x, scale_y, integer_scale_x, integer_scale_y, output,
            output_width, resized_width, resized_height,
            pad_left, pad_top, content_only);
    } else if (output_channel == 1) {
        letterbox_resize_norm_i420_g_kernel<<<grid, block, 0, stream>>>(
            y_base, u_base, v_base, input_width, input_height,
            scale_x, scale_y, integer_scale_x, integer_scale_y, output,
            output_width, resized_width, resized_height,
            pad_left, pad_top, content_only);
    } else {
        letterbox_resize_norm_i420_b_kernel<<<grid, block, 0, stream>>>(
            y_base, u_base, v_base, input_width, input_height,
            scale_x, scale_y, integer_scale_x, integer_scale_y, output,
            output_width, resized_width, resized_height,
            pad_left, pad_top, content_only);
    }
}

/**
 * @brief Launch the I420-to-NCHW preprocessing kernel for one frame.
 */
void launch_letterbox_resize_norm_i420_to_nchw_f32(rtStream_t stream,
                                                   const void* yuv,
                                                   int input_width,
                                                   int input_height,
                                                   float* output,
                                                   int output_width,
                                                   int output_height,
                                                   int resized_width,
                                                   int resized_height,
                                                   float,
                                                   float pad_x,
                                                   float pad_y,
                                                   int output_channel)
{
    // Convert letterbox padding from metadata floats to kernel integer offsets.
    int pad_left = static_cast<int>(pad_x);
    int pad_top = static_cast<int>(pad_y);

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
    if (resized_width > 0 && resized_height > 0 && output_width <= 8191 && resized_width <= 8191) {
        launch_zero_nchw_padding(
            stream, output, output_width, output_height,
            resized_width, resized_height, pad_left, pad_top,
            output_channel >= 0 ? 1 : 3);

        threadsPerBlock.x = resized_width;
        blocksPerGrid.y = resized_height;
        float* content_output = output +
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
            letterbox_resize_norm_i420_kernel<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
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
        letterbox_resize_norm_i420_kernel<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
            y_base, u_base, v_base, input_width, input_height,
            scale_x, scale_y, integer_scale_x, integer_scale_y, output,
            output_width, output_height, resized_width, resized_height,
            pad_left, pad_top, 0, output_channel);
    }
}
/**
 * @brief Launch the HWC RGB/BGR-to-NCHW preprocessing kernel for one image.
 */
void launch_letterbox_resize_norm_hwc_u8_to_nchw_f32(rtStream_t stream,
                                                     const void* input,
                                                     int input_width,
                                                     int input_height,
                                                     bool input_is_bgr,
                                                     float* output,
                                                     int output_width,
                                                     int output_height,
                                                     int resized_width,
                                                     int resized_height,
                                                     float,
                                                     float pad_x,
                                                     float pad_y,
                                                     int output_channel)
{
    // Convert letterbox padding from metadata floats to kernel integer offsets.
    int pad_left = static_cast<int>(pad_x);
    int pad_top = static_cast<int>(pad_y);

    // Launch one output row per block and switch channel order for BGR inputs.
    dim3 threadsPerBlock = {0};
    dim3 blocksPerGrid = {0};
    threadsPerBlock.x = output_width;
    threadsPerBlock.y = 1;
    threadsPerBlock.z = 1;
    blocksPerGrid.x = 1;
    blocksPerGrid.y = output_height;
    blocksPerGrid.z = output_channel >= 0 ? 1 : 3;

    if (resized_width > 0 && resized_height > 0 && output_width <= 8191 && resized_width <= 8191) {
        launch_zero_nchw_padding(
            stream, output, output_width, output_height,
            resized_width, resized_height, pad_left, pad_top,
            output_channel >= 0 ? 1 : 3);

        threadsPerBlock.x = resized_width;
        blocksPerGrid.y = resized_height;
        float* content_output = output +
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
            letterbox_resize_norm_hwc_integer_kernel<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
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
        else {
            letterbox_resize_norm_hwc_kernel<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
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
                0,
                0,
                output_channel);
        }
        return;
    }

    letterbox_resize_norm_hwc_kernel<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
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
        pad_left,
        pad_top,
        output_channel);
}
/**
 * @brief Launch the planar RGB CHW-to-NCHW preprocessing kernel for one image.
 */
void launch_letterbox_resize_norm_chw_u8_to_nchw_f32(rtStream_t stream,
                                                     const void* input,
                                                     int input_width,
                                                     int input_height,
                                                     float* output,
                                                     int output_width,
                                                     int output_height,
                                                     int resized_width,
                                                     int resized_height,
                                                     float,
                                                     float pad_x,
                                                     float pad_y,
                                                     int output_channel)
{
    // Convert letterbox padding from metadata floats to kernel integer offsets.
    int pad_left = static_cast<int>(pad_x);
    int pad_top = static_cast<int>(pad_y);

    // Launch one output row per block and one grid z-slice per source channel plane.
    dim3 threadsPerBlock = {0};
    dim3 blocksPerGrid = {0};
    threadsPerBlock.x = output_width;
    threadsPerBlock.y = 1;
    threadsPerBlock.z = 1;
    blocksPerGrid.x = 1;
    blocksPerGrid.y = output_height;
    blocksPerGrid.z = output_channel >= 0 ? 1 : 3;

    letterbox_resize_norm_chw_kernel<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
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
// End of RPP preprocessing kernel launch wrappers.
