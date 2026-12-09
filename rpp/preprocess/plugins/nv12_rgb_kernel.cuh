#pragma once
#include <rpp_runtime.h>
/// Convert tight NV12 SRAM planes to original-size RGB CHW using BT.601.
void launch_yolov8_nv12_rgb(rtStream_t stream,const void* y,const void* uv,void* rgb,
                     int width,int height,bool full_range);
/// Resize RGB CHW proportionally and fill centered model padding with 114.
void launch_yolov8_nv12_letterbox(rtStream_t stream,const void* input,void* output,
    int width,int height,int out_width,int out_height,int resized_width,int resized_height,int left,int top);
