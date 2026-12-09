#pragma once

#include <rpp_runtime.h>
#include <cstdint>

// Wire format: four BF16 cx/cy/w/h values, BF16 confidence, padding, INT32 class.
// Retaining BF16 bits preserves the existing Host decode and coordinate rounding.
struct YoloV8SelectedDetection
{
    uint16_t box[4];
    uint16_t confidence;
    uint16_t reserved;
    int32_t class_id;
};
static_assert(sizeof(YoloV8SelectedDetection) == 16, "Unexpected detection wire layout");

// All pointers passed to the raw kernel must refer to SRAM.
rtError_t launch_yolov8_collect_selected(rtStream_t stream,
                                        const void* boxes, const void* scores,
                                        const void* indices, void* selected,
                                        int count, int anchors, int classes,
                                        int index_tuple_size, bool agnostic,
                                        int score_row_start = 0, int score_rows = 0);

/// Enqueue the fixed-capacity graph gather using SRAM-resident tensors.
rtError_t launch_yolov8_collect_graph(rtStream_t stream,const void* boxes,const void* scores,const void* indices,const void* count,void* selected,int capacity,int anchors,int classes,int tuple,bool agnostic);
