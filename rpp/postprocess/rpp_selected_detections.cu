#include "rpp_selected_detections.cuh"

#include <__clang_cuda_builtin_vars.h>
#include <rpp_drv_api.h>
#include <rpp_math.h>

/// Load one BF16 value from the packed score representation.
__device__ inline uint32_t selected_bf16_bits(const uint32_t* packed, int index)
{
    const uint32_t word = packed[index >> 1];
    return ((word >> ((index & 1) * 16)) & 0xffffU) << 16;
}

/// Gather selected box/score/class records from staged SRAM tensors.
__global__ void yolov8_collect_selected(const uint32_t* boxes, const uint32_t* scores,
                                       const int32_t* indices, uint32_t* output,
                                       int anchors, int classes, int tuple, int agnostic,
                                       int score_row_start, int score_rows)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int box_index = indices[i * tuple + tuple - 1];
    const int nms_class = indices[i * tuple + tuple - 2];
    const int valid_box = (box_index >= 0) & (box_index < anchors);
    const int row = rpp_min(rpp_max(box_index, 0), anchors - 1);
    const int score_row = rpp_min(rpp_max(row - score_row_start, 0), score_rows - 1);
    int class_id = rpp_min(rpp_max(nms_class, 0), classes - 1);

    if (agnostic) {
        class_id = 0;
        uint32_t best_bits = selected_bf16_bits(scores, score_row * classes);
        float best = *reinterpret_cast<float*>(&best_bits);
        // Strict comparison and ascending class order match the previous CPU
        // argmax, including BF16 ties choosing the first class.
        for (int c = 1; c < classes; ++c) {
            uint32_t bits = selected_bf16_bits(scores, score_row * classes + c);
            float value = *reinterpret_cast<float*>(&bits);
            short better = static_cast<short>(value > best);
            class_id = rpp_select(class_id, c, better);
            best = rpp_select(best, value, better);
        }
    }
    const int valid_class = agnostic | ((nms_class >= 0) & (nms_class < classes));
    const short in_chunk = static_cast<short>((box_index >= score_row_start) &
                                             (box_index < score_row_start + score_rows));
    uint32_t old0 = 0, old1 = 0, old2 = 0, old_class = 0xffffffffU;
    if (score_row_start != 0) {
        old0 = output[i * 4]; old1 = output[i * 4 + 1];
        old2 = output[i * 4 + 2]; old_class = output[i * 4 + 3];
    }
    output[i * 4] = rpp_select(old0, boxes[row * 2], in_chunk);
    output[i * 4 + 1] = rpp_select(old1, boxes[row * 2 + 1], in_chunk);
    output[i * 4 + 2] = rpp_select(old2,
        selected_bf16_bits(scores, score_row * classes + class_id) >> 16, in_chunk);
    const uint32_t result_class = static_cast<uint32_t>(
        rpp_select(-1, class_id, static_cast<short>(valid_box & valid_class)));
    output[i * 4 + 3] = rpp_select(old_class, result_class, in_chunk);
}

/// Validate the selected-record gather shape and enqueue its SRAM kernel.
rtError_t launch_yolov8_collect_selected(rtStream_t stream,
                                        const void* boxes, const void* scores,
                                        const void* indices, void* selected,
                                        int count, int anchors, int classes,
                                        int index_tuple_size, bool agnostic,
                                        int score_row_start, int score_rows)
{
    if (count <= 0) {
        return rtSuccess;
    }
    // Exact coverage avoids extra lanes reading past NMS indices. Normal NMS
    // outputs fit in one block; larger counts use an exact divisor.
    int threads = count < 512 ? count : 512;
    while (count % threads != 0) {
        --threads;
    }
    dim3 block = {static_cast<unsigned>(threads), 1, 1};
    dim3 grid = {static_cast<unsigned>(count / threads), 1, 1};
    yolov8_collect_selected<<<grid, block, 0, stream>>>(
        static_cast<const uint32_t*>(boxes), static_cast<const uint32_t*>(scores),
        static_cast<const int32_t*>(indices), static_cast<uint32_t*>(selected),
        anchors, classes, index_tuple_size, agnostic ? 1 : 0,
        score_row_start, score_rows > 0 ? score_rows : anchors);
    return rtGetLastError();
}

/// Gather a bounded selected-record output using the graph-provided device count.
__global__ void yolov8_collect_graph(const uint32_t* boxes, const uint32_t* scores,
                                       const int32_t* indices, uint32_t* output,
                                       int anchors, int classes, int tuple, int agnostic,
                                       int score_row_start, int score_rows,const int32_t* count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int box_index = indices[i * tuple + tuple - 1];
    const int nms_class = indices[i * tuple + tuple - 2];
    const int valid_box = (box_index >= 0) & (box_index < anchors);
    const int row = rpp_min(rpp_max(box_index, 0), anchors - 1);
    const int score_row = rpp_min(rpp_max(row - score_row_start, 0), score_rows - 1);
    int class_id = rpp_min(rpp_max(nms_class, 0), classes - 1);

    if (agnostic) {
        class_id = 0;
        uint32_t best_bits = selected_bf16_bits(scores, score_row * classes);
        float best = *reinterpret_cast<float*>(&best_bits);
        // Strict comparison and ascending class order match the previous CPU
        // argmax, including BF16 ties choosing the first class.
        for (int c = 1; c < classes; ++c) {
            uint32_t bits = selected_bf16_bits(scores, score_row * classes + c);
            float value = *reinterpret_cast<float*>(&bits);
            short better = static_cast<short>(value > best);
            class_id = rpp_select(class_id, c, better);
            best = rpp_select(best, value, better);
        }
    }
    const int valid_class = agnostic | ((nms_class >= 0) & (nms_class < classes));
    const short in_chunk = static_cast<short>((box_index >= score_row_start) &
                                             (box_index < score_row_start + score_rows));
    uint32_t old0 = 0, old1 = 0, old2 = 0, old_class = 0xffffffffU;
    if (score_row_start != 0) {
        old0 = output[i * 4]; old1 = output[i * 4 + 1];
        old2 = output[i * 4 + 2]; old_class = output[i * 4 + 3];
    }
    output[i * 4] = rpp_select(old0, boxes[row * 2], in_chunk);
    output[i * 4 + 1] = rpp_select(old1, boxes[row * 2 + 1], in_chunk);
    output[i * 4 + 2] = rpp_select(old2,
        selected_bf16_bits(scores, score_row * classes + class_id) >> 16, in_chunk);
    const uint32_t result_class = static_cast<uint32_t>(
        rpp_select(-1, class_id, static_cast<short>(valid_box & valid_class & (i<count[0]))));
    output[i * 4 + 3] = rpp_select(old_class, result_class, in_chunk);
}

/// Enqueue the fixed-capacity graph gather using SRAM-resident tensors.
rtError_t launch_yolov8_collect_graph(rtStream_t stream,const void* boxes,const void* scores,const void* indices,const void* count,void* selected,int capacity,int anchors,int classes,int tuple,bool agnostic) {
 if(capacity<=0||anchors<=0||classes<=0)return rtErrorInvalidValue;
 int threads=capacity<512?capacity:512;while(capacity%threads)--threads;
 dim3 block={static_cast<unsigned>(threads),1,1},grid={static_cast<unsigned>(capacity/threads),1,1};
 yolov8_collect_graph<<<grid,block,0,stream>>>(static_cast<const uint32_t*>(boxes),static_cast<const uint32_t*>(scores),static_cast<const int32_t*>(indices),static_cast<uint32_t*>(selected),anchors,classes,tuple,agnostic?1:0,0,anchors,static_cast<const int32_t*>(count));
 return rtGetLastError();
}
