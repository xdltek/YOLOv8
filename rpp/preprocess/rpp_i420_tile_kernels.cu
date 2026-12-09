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
 * @brief Clear a side band or the combined top and bottom padding.
 */
__global__ void zero_i420_tile_padding_kernel(float* output,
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
        zero_i420_tile_padding_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<float*>(output), output_width, output_height, left, top,
            top_band_height, content_height);
    };

    // Clear top and bottom in one launch. The side bands cover content rows only.
    clear_rect(0, 0, output_width, pad_top + pad_bottom, pad_top, resized_height);
    clear_rect(0, pad_top, pad_left, resized_height, 0, 0);
    clear_rect(pad_left + resized_width, pad_top, pad_right, resized_height, 0, 0);
}

static void prepare_resize_mapping(int input_width,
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

// Keep the color products separate. The SDK 1.6.12.1 assembler rejects
// some multiply-subtract forms generated for fused I420 conversion.
__device__ __attribute__((always_inline)) inline int i420_product(int value, int factor)
{
    int product;
    asm("MUL.LO.S32 %0, %1, %2;" : "=r"(product) : "r"(value), "r"(factor));
    return product;
}

template<typename Output>
__device__ __attribute__((always_inline)) inline Output i420_normalize(int value, short inside)
{
    const int clipped = rpp_min(rpp_max(value, 0), 255);
    const float normalized = static_cast<float>(clipped) * (1.0f / 255.0f);
    return model_input_value<Output>(rpp_select(0.0f, normalized, inside));
}

// Each lane reads Y, U and V once and writes the corresponding three NCHW elements.
template<typename Output, bool ContentOnly, bool IdentitySize = false>
__global__ void letterbox_i420_rgb_tile(
    const unsigned char* y_plane, const unsigned char* u_plane, const unsigned char* v_plane,
    int input_width, int input_height, float scale_x, float scale_y,
    int integer_scale_x, int integer_scale_y, Output* red, Output* green, Output* blue,
    int width, int resized_width, int resized_height, int pad_left, int pad_top, int first_row)
{
    const int x = threadIdx.x;
    const int y = blockIdx.y;
    const int relative_x = ContentOnly ? x : x - pad_left;
    const int relative_y = y + first_row - (ContentOnly ? 0 : pad_top);
    const short inside = ContentOnly ? 1 : static_cast<short>((relative_x >= 0) & (relative_x < resized_width) &
                                            (relative_y >= 0) & (relative_y < resized_height));
    const int sample_x = ContentOnly ? relative_x : rpp_min(rpp_max(relative_x, 0), resized_width - 1);
    const int sample_y = ContentOnly ? relative_y : rpp_min(rpp_max(relative_y, 0), resized_height - 1);

    int sx;
    int sy;
    if (IdentitySize) {
        sx = relative_x;
        sy = relative_y;
    }
    else if (integer_scale_x > 0 && integer_scale_y > 0) {
        sx = sample_x * integer_scale_x + integer_scale_x / 2;
        sy = sample_y * integer_scale_y + integer_scale_y / 2;
    }
    else {
        constexpr float kCenterBoundaryGuard = 1.0e-4f;
        sx = static_cast<int>((static_cast<float>(sample_x) + 0.5f) * scale_x + kCenterBoundaryGuard);
        sy = static_cast<int>((static_cast<float>(sample_y) + 0.5f) * scale_y + kCenterBoundaryGuard);
    }
    if (!IdentitySize) {
        sx = rpp_min(rpp_max(sx, 0), input_width - 1);
        sy = rpp_min(rpp_max(sy, 0), input_height - 1);
    }
    const unsigned chroma_index = (static_cast<unsigned>(sy) >> 1) *
                                  (static_cast<unsigned>(input_width) >> 1) +
                                  (static_cast<unsigned>(sx) >> 1);
    const int luma = i420_product(static_cast<int>(y_plane[sy * input_width + sx]) - 16, 298);
    const int cb = static_cast<int>(u_plane[chroma_index]) - 128;
    const int cr = static_cast<int>(v_plane[chroma_index]) - 128;
    const int output_index = y * width + x;
    red[output_index] = i420_normalize<Output>((luma + i420_product(cr, 409) + 128) >> 8, inside);
    green[output_index] = i420_normalize<Output>((luma + i420_product(cb, -100) +
                                                  i420_product(cr, -208) + 128) >> 8, inside);
    blue[output_index] = i420_normalize<Output>((luma + i420_product(cb, 516) + 128) >> 8, inside);
}

struct I420Rgb
{
    int red;
    int green;
    int blue;
};

__device__ __attribute__((always_inline)) inline I420Rgb i420_rgb_at(
    const unsigned char* y_plane, const unsigned char* u_plane, const unsigned char* v_plane,
    int width, int x, int y)
{
    const int chroma_index = (y >> 1) * (width >> 1) + (x >> 1);
    const int luma = i420_product(static_cast<int>(y_plane[y * width + x]) - 16, 298);
    const int cb = static_cast<int>(u_plane[chroma_index]) - 128;
    const int cr = static_cast<int>(v_plane[chroma_index]) - 128;
    return {
        rpp_min(rpp_max((luma + i420_product(cr, 409) + 128) >> 8, 0), 255),
        rpp_min(rpp_max((luma + i420_product(cb, -100) + i420_product(cr, -208) + 128) >> 8, 0), 255),
        rpp_min(rpp_max((luma + i420_product(cb, 516) + 128) >> 8, 0), 255),
    };
}

__device__ __attribute__((always_inline)) inline int bilinear_2x(
    int center, int horizontal, int vertical, int diagonal)
{
    // Half-pixel mapping puts the output 1/4 of a pixel from the closest sample.
    const int near_row = 3 * center + horizontal;
    const int far_row = 3 * vertical + diagonal;
    return (3 * near_row + far_row + 8) >> 4;
}

template<typename Output>
__global__ void letterbox_i420_rgb_bilinear_2x(
    const unsigned char* y_plane, const unsigned char* u_plane, const unsigned char* v_plane,
    int input_width, int input_height, Output* red, Output* green, Output* blue,
    int width, int first_content_row)
{
    const int x = threadIdx.x;
    const int y = blockIdx.y;
    const int content_y = y + first_content_row;
    const int sx = x >> 1;
    const int sy = content_y >> 1;
    const int nx = rpp_min(rpp_max(sx + 2 * (x & 1) - 1, 0), input_width - 1);
    const int ny = rpp_min(rpp_max(sy + 2 * (content_y & 1) - 1, 0), input_height - 1);
    const auto center = i420_rgb_at(y_plane, u_plane, v_plane, input_width, sx, sy);
    const auto horizontal = i420_rgb_at(y_plane, u_plane, v_plane, input_width, nx, sy);
    const auto vertical = i420_rgb_at(y_plane, u_plane, v_plane, input_width, sx, ny);
    const auto diagonal = i420_rgb_at(y_plane, u_plane, v_plane, input_width, nx, ny);
    const int index = y * width + x;
    constexpr float normalize = 1.0f / 255.0f;
    red[index] = model_input_value<Output>(normalize *
        bilinear_2x(center.red, horizontal.red, vertical.red, diagonal.red));
    green[index] = model_input_value<Output>(normalize *
        bilinear_2x(center.green, horizontal.green, vertical.green, diagonal.green));
    blue[index] = model_input_value<Output>(normalize *
        bilinear_2x(center.blue, horizontal.blue, vertical.blue, diagonal.blue));
}

template<typename Output>
static void launch_i420_tile_typed(rtStream_t stream, const void* input,
                                   int input_width, int input_height, Output* output, int width,
                                   int resized_width, int resized_height, int pad_left, int pad_top,
                                   int first_row, int rows)
{
    const size_t tile_stride_elements = static_cast<size_t>(width) * rows;
    const auto* y_plane = static_cast<const unsigned char*>(input);
    const auto* u_plane = y_plane + static_cast<size_t>(input_width) * input_height;
    const auto* v_plane = u_plane + static_cast<size_t>(input_width) * input_height / 4U;
    float scale_x;
    float scale_y;
    int integer_scale_x;
    int integer_scale_y;
    prepare_resize_mapping(input_width, input_height, resized_width, resized_height,
                           &scale_x, &scale_y, &integer_scale_x, &integer_scale_y);
    dim3 grid = {0};
    grid.x = 1;
    grid.y = rows;
    grid.z = 1;
    dim3 block = {0};
    block.x = width;
    block.y = 1;
    block.z = 1;
    if (resized_width >= 64 && can_clear_padding_by_band<Output>(width, resized_width, pad_left)) {
        const int content_first = first_row > pad_top ? first_row : pad_top;
        const int content_end = first_row + rows < pad_top + resized_height
            ? first_row + rows : pad_top + resized_height;
        const int content_rows = content_end > content_first ? content_end - content_first : 0;
        const int local_top = content_rows == 0 ? 0 : content_first - first_row;
        launch_zero_nchw_padding(stream, output, width, rows, resized_width,
                                  content_rows, pad_left, local_top, 3);
        if (content_rows == 0) return;
        grid.y = content_rows;
        block.x = resized_width;
        Output* content = output + static_cast<size_t>(local_top) * width + pad_left;
        if (resized_width == 2 * input_width && resized_height == 2 * input_height) {
            letterbox_i420_rgb_bilinear_2x<<<grid, block, 0, stream>>>(
                y_plane, u_plane, v_plane, input_width, input_height, content,
                content + tile_stride_elements, content + 2U * tile_stride_elements,
                width, content_first - pad_top);
        }
        else if (resized_width == input_width && resized_height == input_height) {
            letterbox_i420_rgb_tile<Output, true, true><<<grid, block, 0, stream>>>(
                y_plane, u_plane, v_plane, input_width, input_height, scale_x, scale_y,
                integer_scale_x, integer_scale_y, content, content + tile_stride_elements,
                content + 2U * tile_stride_elements, width, resized_width, resized_height,
                0, 0, content_first - pad_top);
        }
        else {
            letterbox_i420_rgb_tile<Output, true><<<grid, block, 0, stream>>>(
                y_plane, u_plane, v_plane, input_width, input_height, scale_x, scale_y,
                integer_scale_x, integer_scale_y, content, content + tile_stride_elements,
                content + 2U * tile_stride_elements, width, resized_width, resized_height,
                0, 0, content_first - pad_top);
        }
        return;
    }
    letterbox_i420_rgb_tile<Output, false><<<grid, block, 0, stream>>>(
        y_plane, u_plane, v_plane, input_width, input_height, scale_x, scale_y,
        integer_scale_x, integer_scale_y, output, output + tile_stride_elements,
        output + 2U * tile_stride_elements, width, resized_width, resized_height,
        pad_left, pad_top, first_row);
}

void launch_letterbox_i420_tile(rtStream_t stream, const void* input,
                                int input_width, int input_height, void* output, int width,
                                int resized_width, int resized_height, int pad_left, int pad_top,
                                int first_row, int rows, bool bf16)
{
    if (bf16) {
        launch_i420_tile_typed(stream, input, input_width, input_height,
                              static_cast<std::uint16_t*>(output), width, resized_width, resized_height,
                              pad_left, pad_top, first_row, rows);
    }
    else {
        launch_i420_tile_typed(stream, input, input_width, input_height,
                              static_cast<float*>(output), width, resized_width, resized_height,
                              pad_left, pad_top, first_row, rows);
    }
}
