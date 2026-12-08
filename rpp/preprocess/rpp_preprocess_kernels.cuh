#ifndef XDLTEK_SAMPLES_RPP_PREPROCESS_KERNELS_CUH
#define XDLTEK_SAMPLES_RPP_PREPROCESS_KERNELS_CUH

#include <rpp_runtime.h>

enum class PreprocessInputFormat
{
    YUV_I420,
    RGB_HWC,
    BGR_HWC,
    RGB_CHW,
};

void launch_letterbox_resize_norm(rtStream_t stream,
                                  const void* input,
                                  int input_width,
                                  int input_height,
                                  PreprocessInputFormat format,
                                  void* output,
                                  int output_width,
                                  int output_height,
                                  int resized_width,
                                  int resized_height,
                                  int pad_left,
                                  int pad_top,
                                  int output_channel,
                                  bool bf16_output);

// Convert one I420 output band into three consecutive, tightly packed RGB planes.
void launch_letterbox_i420_tile(rtStream_t stream, const void* input,
                                int input_width, int input_height, void* output, int width,
                                int resized_width, int resized_height, int pad_left, int pad_top,
                                int first_row, int rows, bool bf16);

#endif // XDLTEK_SAMPLES_RPP_PREPROCESS_KERNELS_CUH
