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

#pragma once
#include <rpp_runtime.h>

// Even-sized packed I420 input and UINT8 planar RGB output. Output may crop
// the padded bottom row/right column of CPU-decoded odd-sized images.
// Separate heights preserve the decoder's 1088-row input / 1080-row output.
// Aligned, limited-range input defaults to the bit-exact S16 opt kernel.
// Set YUV2RGB_MODE=legacy (or int) before engine construction/first capture
// to use the original kernel for that path. Full-range/padded-width/unaligned
// images use the byte-addressed kernel. Captured graphs retain the selection.
void YoloRPPYUVI420ToRGB(rtStream_t stream, const void *yuv, int yuv_width, int yuv_height, const void *rgb, int rgb_width, int rgb_height);
/// Validate I420 tile geometry and launch the selected integer color-conversion path.
void YoloRPPYUVI420ToRGB(rtStream_t stream, const void *yuv, int yuv_width, int yuv_height, const void *rgb, int rgb_width, int rgb_height, bool full_range);

// Independently bound Y/U/V planes for scheduler-controlled width tiles.
void YoloRPPYUVI420ToRGB(rtStream_t stream,const void* y,const void* u,const void* v,
 int yuv_width,int yuv_height,void* rgb,int rgb_width,int rgb_height,bool full_range);
