// Adapted from OpenStream commons/aeos-ort-op; see the upstream BSD/GPL license notice.
/*
 * This file is part of the Azurengine OpenStream software.
 *
 * Copyright (c) 2024-present,  Azurengine, Inc.
 * All rights reserved.
 *
 * This source code is licensed under both the BSD-style license (found in the
 * LICENSE file in the root directory of this source tree) and the GPLv2 (found
 * in the COPYING file in the root directory of this source tree).
 * You may select, at your option, one of the above-listed licenses.
 */

#include "yuv2rgb_kernel.cuh"
#include <__clang_cuda_builtin_vars.h>
#include <rpp_drv_api.h>
#include <rpp_math.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>

/// Convert one I420 tile into RGB with integer BT.601 limited-range arithmetic.
__global__ void YoloYUVI420ToRGBKernel_int(const unsigned char *y_base, const unsigned char *u_base, const unsigned char *v_base,
                                       unsigned char *r_base, unsigned char *g_base, unsigned char *b_base)
{
  uint32_t block_size = blockDim.x * blockDim.y;
  uint32_t block_offset = block_size * blockIdx.x;
  uint32_t y_offset = block_offset + threadIdx.y * blockDim.x + threadIdx.x;
  uint32_t row_index = blockIdx.x * blockDim.y + threadIdx.y;
  uint32_t uv_offset = (row_index / 2) * (blockDim.x / 2) + (threadIdx.x / 2);

  unsigned char Y = y_base[y_offset];
  unsigned char U = u_base[uv_offset];
  unsigned char V = v_base[uv_offset];

  int C = (int)Y - 16;
  int D = (int)U - 128;
  int E = (int)V - 128;
  int C298 = 298 * C;
  int R = (C298 + 409 * E + 128) >> 8;
  int G = (C298 - 100 * D - 208 * E + 128) >> 8;
  int B = (C298 + 516 * D + 128) >> 8;
  if (R < 0)
  {
    R = 0;
  }
  if (G < 0)
  {
    G = 0;
  }
  if (B < 0)
  {
    B = 0;
  }
  if (R > 255)
  {
    R = 255;
  }
  if (G > 255)
  {
    G = 255;
  }
  if (B > 255)
  {
    B = 255;
  }

  rpp_storecont_ben(r_base + block_offset, (uint16_t)R);
  rpp_storecont_ben(g_base + block_offset, (uint16_t)G);
  rpp_storecont_ben(b_base + block_offset, (uint16_t)B);
}

// Ported from rpprt_sample 958f9013. Integer decomposition preserves the
// original rounding exactly; explicit S16 operations avoid 32-bit color math.
__CUDA_DEVICE__ short yuv_m16(short a, short b){short o; asm("{MUL.LO.S16 %0, %1, %2;\n}":"=h"(o):"h"(a),"h"(b)); return o;}
/// Add packed signed 16-bit color terms using the supported intrinsic path.
__CUDA_DEVICE__ short yuv_a16(short a, short b){short o; asm("{ADD.S16 %0, %1, %2;\n}":"=h"(o):"h"(a),"h"(b)); return o;}
/// Subtract packed signed 16-bit color terms using the supported intrinsic path.
__CUDA_DEVICE__ short yuv_s16(short a, short b){short o; asm("{SUB.S16 %0, %1, %2;\n}":"=h"(o):"h"(a),"h"(b)); return o;}
/// Apply the eight-bit fixed-point shift to packed color accumulators.
__CUDA_DEVICE__ short yuv_sr8(short a){short o; asm("{SHR.S16 %0, %1, 8;\n}":"=h"(o):"h"(a)); return o;}

// OPT: asm16 math + all loads first + 16-bit index math.
// Requires blockDim.x*blockDim.y <= 65535 and image height <= 65535.
__global__ void YoloYUVI420ToRGBKernel_opt(const unsigned char* y_base, const unsigned char* u_base, const unsigned char* v_base,
                                       unsigned char* r_base, unsigned char* g_base, unsigned char* b_base)
{
    uint16_t bdx = blockDim.x, bdy = blockDim.y, bx = blockIdx.x, tx = threadIdx.x, ty = threadIdx.y;
    uint32_t block_offset = (uint32_t)(uint16_t)(bdx * bdy) * bx;
    uint32_t y_offset = block_offset + ((uint32_t)ty * bdx + tx);
    uint16_t row_index = (uint16_t)(bx * bdy + ty);
    uint32_t uv_offset = (uint32_t)(uint16_t)(row_index >> 1) * (uint16_t)(bdx >> 1) + (uint16_t)(tx >> 1);

    short Ys = (short)y_base[y_offset];
    short Vs = (short)v_base[uv_offset];
    short Us = (short)u_base[uv_offset];

    short c = yuv_s16(Ys, 16);
    short c42 = yuv_a16(yuv_m16(c, 42), 128);
    short e = yuv_s16(Vs, 128);
    short R = yuv_a16(yuv_a16(c, e), yuv_sr8(yuv_a16(c42, yuv_m16(e, 153))));
    R = rpp_min(rpp_max(R, (short)0), (short)255);
    rpp_storecont_ben(r_base+block_offset, (uint16_t)R);

    short d = yuv_s16(Us, 128);
    short G = yuv_a16(yuv_s16(c, e), yuv_sr8(yuv_a16(yuv_s16(c42, yuv_m16(d, 100)), yuv_m16(e, 48))));
    G = rpp_min(rpp_max(G, (short)0), (short)255);
    rpp_storecont_ben(g_base+block_offset, (uint16_t)G);

    short B = yuv_a16(yuv_a16(c, yuv_a16(d, d)), yuv_sr8(yuv_a16(c42, yuv_m16(d, 4))));
    B = rpp_min(rpp_max(B, (short)0), (short)255);
    rpp_storecont_ben(b_base+block_offset, (uint16_t)B);
}

// CPU decoder path: honor the padded I420 row pitch and JPEG full range.
__global__ void YoloYUVI420ToRGBKernel_image(const unsigned char* y, const unsigned char* u, const unsigned char* v,
                                       unsigned char* r, unsigned char* g, unsigned char* b,
                                       int yuv_width, int full_range)
{
  uint32_t block_offset = blockDim.x * blockDim.y * blockIdx.x;
  uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
  uint32_t uv = (row / 2) * (yuv_width / 2) + threadIdx.x / 2;
  int Y = y[row * yuv_width + threadIdx.x];
  int U = (int)u[uv] - 128, V = (int)v[uv] - 128;
  int R, G, B;
  if (full_range) {
    R = Y + ((359 * V + 128) >> 8);
    G = Y - ((88 * U + 183 * V + 128) >> 8);
    B = Y + ((454 * U + 128) >> 8);
  } else {
    int C = 298 * (Y - 16);
    R = (C + 409 * V + 128) >> 8;
    G = (C - 100 * U - 208 * V + 128) >> 8;
    B = (C + 516 * U + 128) >> 8;
  }
  uint32_t output = block_offset + threadIdx.y * blockDim.x + threadIdx.x;
  // Byte-addressed stores preserve adjacent planes/buffers for unaligned sizes.
  r[output] = (unsigned char)rpp_min(rpp_max(R, 0), 255);
  g[output] = (unsigned char)rpp_min(rpp_max(G, 0), 255);
  b[output] = (unsigned char)rpp_min(rpp_max(B, 0), 255);
}

// Select once per enqueue/capture, using the same implementation for tail rows.
static void LaunchYuvToRgb(bool optimized, dim3 grid, dim3 block, rtStream_t stream,
                           const unsigned char* y, const unsigned char* u, const unsigned char* v,
                           unsigned char* r, unsigned char* g, unsigned char* b, int yuv_width, bool full_range)
{
  if (full_range || yuv_width != (int)block.x || (block.x % 64) != 0)
    YoloYUVI420ToRGBKernel_image<<<grid, block, 0, stream>>>(y, u, v, r, g, b, yuv_width, full_range);
  else if (optimized)
    YoloYUVI420ToRGBKernel_opt<<<grid, block, 0, stream>>>(y, u, v, r, g, b);
  else
    YoloYUVI420ToRGBKernel_int<<<grid, block, 0, stream>>>(y, u, v, r, g, b);
}
/// Validate I420 tile geometry and launch the selected integer color-conversion path.
void YoloRPPYUVI420ToRGB(rtStream_t stream, const void *y, const void *u, const void *v, int yuv_width, int yuv_height, void *rgb, int rgb_width, int rgb_height, bool full_range)
{
  if (rgb_width <= 0 || rgb_width > 8191 || rgb_height <= 0 || yuv_width < rgb_width ||
      yuv_height < rgb_height || (yuv_width & 1) || (yuv_height & 1))
    return;
  const int max_thread_number = 8191;
  uint32_t main_block_row_number = std::min(max_thread_number / rgb_width, rgb_height);
  if (main_block_row_number % 2 != 0)
    main_block_row_number--;
  if (main_block_row_number == 0)
    main_block_row_number = 1;
  uint32_t tail_block_row_number = rgb_height % main_block_row_number;

  dim3 threadsPerBlock = {0};
  dim3 blocksPerGrid = {0};
  threadsPerBlock.x = rgb_width;
  threadsPerBlock.y = main_block_row_number;
  threadsPerBlock.z = 1;
  blocksPerGrid.x = rgb_height / main_block_row_number;
  blocksPerGrid.y = 1;
  blocksPerGrid.z = 1;

  const auto *y_base = static_cast<const unsigned char*>(y);
  const auto *u_base = static_cast<const unsigned char*>(u);
  const auto *v_base = static_cast<const unsigned char*>(v);
  unsigned char *r_base = (unsigned char *)rgb;
  unsigned char *g_base = r_base + rgb_width * rgb_height;
  unsigned char *b_base = g_base + rgb_width * rgb_height;
  // Default to opt. YUV2RGB_MODE=legacy (or int) restores the original kernel.
  // Other explicit modes also use the legacy implementation.
  const char* mode = std::getenv("YUV2RGB_MODE");
  const bool optimized = (mode == nullptr || std::strcmp(mode, "opt") == 0) &&
      rgb_width > 0 && rgb_width <= 65535 && rgb_height > 0 && rgb_height <= 65535 &&
      static_cast<uint64_t>(threadsPerBlock.x) * threadsPerBlock.y <= 65535;
  LaunchYuvToRgb(optimized, blocksPerGrid, threadsPerBlock, stream,
                y_base, u_base, v_base, r_base, g_base, b_base, yuv_width, full_range);

  if (tail_block_row_number != 0)
  {
    uint32_t main_total_row_number = threadsPerBlock.y * blocksPerGrid.x;
    uint32_t tail_block_offset_rgb = main_total_row_number * rgb_width;
    uint32_t tail_block_offset_yuv = main_total_row_number * yuv_width;

    threadsPerBlock.x = rgb_width;
    threadsPerBlock.y = tail_block_row_number;
    threadsPerBlock.z = 1;
    blocksPerGrid.x = 1;
    blocksPerGrid.y = 1;
    blocksPerGrid.z = 1;
    LaunchYuvToRgb(optimized, blocksPerGrid, threadsPerBlock, stream,
        y_base + tail_block_offset_yuv, u_base + tail_block_offset_yuv / 4, v_base + tail_block_offset_yuv / 4,
        r_base + tail_block_offset_rgb, g_base + tail_block_offset_rgb, b_base + tail_block_offset_rgb, yuv_width, full_range);
  }
}

// Packed compatibility entry point; the graph uses the independent planes.
void YoloRPPYUVI420ToRGB(rtStream_t stream,const void* yuv,int sw,int sh,const void* rgb,int w,int h,bool full) {
  auto* y=static_cast<const unsigned char*>(yuv);
  size_t plane=size_t(sw)*sh;
  YoloRPPYUVI420ToRGB(stream,y,y+plane,y+plane+plane/4,sw,sh,const_cast<void*>(rgb),w,h,full);
}

// Keep the existing limited-range entry point for existing callers.
void YoloRPPYUVI420ToRGB(rtStream_t stream, const void *yuv, int yuv_width, int yuv_height, const void *rgb, int rgb_width, int rgb_height)
{
  YoloRPPYUVI420ToRGB(stream, yuv, yuv_width, yuv_height, rgb, rgb_width, rgb_height, false);
}
