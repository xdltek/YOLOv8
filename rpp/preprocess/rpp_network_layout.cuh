#pragma once
#include <rpp_runtime.h>
/// Enqueue HWC-to-CHW channel packing, optionally swapping BGR to RGB.
void launch_network_pack_rgb(rtStream_t stream, const void* source, void* target,
                             int width, int height, bool bgr);
/// Enqueue FP32 normalization for the supplied image plane geometry.
void launch_network_normalize(rtStream_t stream, const void* source, void* target,
                              int width, int height);
/// Choose and launch the configured bilinear resize kernel.
void launch_network_linear_resize(rtStream_t stream, const void* source, void* target,
                                  int input_width, int input_height, int width, int height, bool precise = false);

/// Enqueue the nearest-neighbor RGB resize kernel.
void launch_network_nearest_resize(rtStream_t stream,const void* source,void* target,
 int input_width,int input_height,int width,int height);

/// Validate packed BF16 alignment and enqueue FP32-to-BF16 truncation.
rtError_t launch_network_bf16_truncate(rtStream_t stream,const void* input,void* output,int elements);

// UINT8 -> FP32 multiply by the original reciprocal -> truncate to packed BF16.
rtError_t launch_network_normalize_bf16(rtStream_t stream,const void* input,void* output,int elements);

// Copy a complete BF16 tensor for isolated legacy NMS inputs.
rtError_t launch_network_copy_bf16(rtStream_t stream,const void* input,void* output,int elements);
