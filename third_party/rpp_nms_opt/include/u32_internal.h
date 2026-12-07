#pragma once

#include "rpp_nms_opt.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include <rpp_drv_api.h>

namespace rpp_nms_opt::u32_internal
{
constexpr uint16_t kMinCandidateCount = 128U;
constexpr uint16_t kMaxCandidateCount = 4096U;
constexpr std::size_t kVirtualSramBytes = 22U * 1024U * 1024U;
constexpr std::size_t kWorkspaceAlignment = 64U;

struct RequestedConfig
{
    uint32_t N = 0U;
    uint16_t row_stride = 0U;
    uint16_t num_classes = 0U;
    uint16_t class_offset = 0U;
    uint16_t bucket_input_row = 0U;
    uint16_t bucket_block_dim_x = 0U;
    uint16_t bucket_block_dim_y = 0U;
    bool input_is_fp32 = false;
    bool has_box_confidence = true;
    bool class_agnostic = false;
    NmsOutputFormat output_format = NmsOutputFormat::Finalize;
    NmsIouMatrixFormat iou_matrix_format = NmsIouMatrixFormat::Auto;
};

struct PackedIouStrip
{
    uint16_t row_begin = 0U;
    uint16_t height = 0U;
    uint16_t width = 0U;
    uint32_t matrix_offset = 0U;
};

struct DeviceWorkspaceLayout
{
    std::size_t total_bytes = 0U;
    std::size_t detections = 0U;
    std::size_t bucket_source_score = 0U;
    std::size_t bucket_source_class_id = 0U;
    std::size_t scores = 0U;
    std::size_t class_source = 0U;
    std::size_t box_source_low = 0U;
    std::size_t box_source_high = 0U;
    std::size_t slots = 0U;
    std::size_t cx = 0U;
    std::size_t cy = 0U;
    std::size_t width = 0U;
    std::size_t height = 0U;
    std::size_t iou_threshold = 0U;
};

struct MacroSramLayout
{
    std::size_t total_bytes = 0U;
    bool has_detections_f32 = false;
    uint32_t f32_stage_rows = 0U;
    // This region is reused in capture order by the pre-Top1 stages only:
    // FP32 input staging, then identify's dead U32 source-box output.
    std::size_t detections_f32 = 0U;
    std::size_t detections = 0U;
    std::size_t bucket_source_score = 0U;
    std::size_t bucket_source_class_id = 0U;
    std::size_t bucket_source_box_index = 0U;
    std::size_t scores = 0U;
    std::size_t class_source = 0U;
    std::size_t box_source_low = 0U;
    std::size_t box_source_high = 0U;
    std::size_t slots = 0U;
    std::size_t winner_local = 0U;
    std::size_t cx = 0U;
    std::size_t cy = 0U;
    std::size_t width = 0U;
    std::size_t height = 0U;
};

struct ReduceSramLayout
{
    std::size_t total_bytes = 0U;
    std::size_t scores = 0U;
    std::size_t slots = 0U;
    std::size_t class_source = 0U;
    std::size_t box_source_low = 0U;
    std::size_t box_source_high = 0U;
    std::size_t cx = 0U;
    std::size_t cy = 0U;
    std::size_t width = 0U;
    std::size_t height = 0U;
    std::size_t left_up_x = 0U;
    std::size_t left_up_y = 0U;
    std::size_t right_down_x = 0U;
    std::size_t right_down_y = 0U;
    std::size_t area = 0U;
    std::size_t class_id = 0U;
    std::size_t iou_matrix = 0U;
    std::size_t score_status = 0U;
    std::size_t finalized = 0U;
    std::size_t num_selected = 0U;
    std::size_t iou_threshold = 0U;
    std::size_t selected_detections = 0U;
};

struct MacroTile
{
    uint32_t bucket_y_begin = 0U;
    uint32_t bucket_y_count = 0U;
    uint32_t input_row_begin = 0U;
    uint32_t physical_row_count = 0U;
    uint32_t valid_row_count = 0U;
    uint32_t bucket_begin = 0U;
    uint32_t bucket_count = 0U;
    uint16_t identify_block_x = 0U;
    uint16_t identify_grid_y = 0U;
    MacroSramLayout sram{};
};

struct PreparedPlan
{
    RequestedConfig config{};
    uint32_t bucket_input_col = 0U;
    uint32_t padded_N = 0U;
    uint32_t input_padding = 0U;
    uint16_t bucket_grid_dim_x = 0U;
    uint32_t bucket_grid_dim_y = 0U;
    uint16_t candidate_count = 0U;
    uint16_t physical_N = 0U;
    uint16_t sort_padding = 0U;
    NmsIouMatrixFormat resolved_iou_matrix_format = NmsIouMatrixFormat::PackedU8;
    NmsIouFallbackReason iou_fallback_reason = NmsIouFallbackReason::None;
    uint32_t iou_matrix_bytes = 0U;
    std::vector<PackedIouStrip> iou_strips;
    std::vector<MacroTile> macros;
    DeviceWorkspaceLayout device_workspace{};
    ReduceSramLayout reduce_sram{};
    std::size_t macro_sram_peak_bytes = 0U;
    std::size_t sram_workspace_bytes = 0U;
    std::size_t input_bytes = 0U;
    std::size_t selected_indices_bytes = 0U;
    std::size_t selected_count_bytes = 0U;
    std::size_t selected_boxes_bytes = 0U;
    std::size_t selected_detections_bytes = 0U;
};

struct DeviceWorkspaceView
{
    RPPdeviceptr detections = 0U;
    RPPdeviceptr bucket_source_score = 0U;
    RPPdeviceptr bucket_source_class_id = 0U;
    RPPdeviceptr scores = 0U;
    RPPdeviceptr class_source = 0U;
    RPPdeviceptr box_source_low = 0U;
    RPPdeviceptr box_source_high = 0U;
    RPPdeviceptr slots = 0U;
    RPPdeviceptr cx = 0U;
    RPPdeviceptr cy = 0U;
    RPPdeviceptr width = 0U;
    RPPdeviceptr height = 0U;
    RPPdeviceptr iou_threshold = 0U;
};

struct InputSramView
{
    RPPdeviceptr detections_f32 = 0U;
    RPPdeviceptr detections = 0U;
};

struct IdentifySramView
{
    RPPdeviceptr detections = 0U;
    RPPdeviceptr bucket_source_score = 0U;
    RPPdeviceptr bucket_source_class_id = 0U;
    RPPdeviceptr bucket_source_box_index = 0U;
};

struct Top1SramView
{
    RPPdeviceptr source_score = 0U;
    RPPdeviceptr source_class_id = 0U;
    RPPdeviceptr scores = 0U;
    RPPdeviceptr class_source = 0U;
    RPPdeviceptr box_source_low = 0U;
    RPPdeviceptr box_source_high = 0U;
    RPPdeviceptr slots = 0U;
    RPPdeviceptr winner_local = 0U;
};

struct BoxGatherSramView
{
    RPPdeviceptr detections = 0U;
    RPPdeviceptr scores = 0U;
    RPPdeviceptr winner_local = 0U;
    RPPdeviceptr cx = 0U;
    RPPdeviceptr cy = 0U;
    RPPdeviceptr width = 0U;
    RPPdeviceptr height = 0U;
};

struct ReduceSramView
{
    RPPdeviceptr scores = 0U;
    RPPdeviceptr slots = 0U;
    RPPdeviceptr class_source = 0U;
    RPPdeviceptr box_source_low = 0U;
    RPPdeviceptr box_source_high = 0U;
    RPPdeviceptr cx = 0U;
    RPPdeviceptr cy = 0U;
    RPPdeviceptr width = 0U;
    RPPdeviceptr height = 0U;
    RPPdeviceptr left_up_x = 0U;
    RPPdeviceptr left_up_y = 0U;
    RPPdeviceptr right_down_x = 0U;
    RPPdeviceptr right_down_y = 0U;
    RPPdeviceptr area = 0U;
    RPPdeviceptr class_id = 0U;
    RPPdeviceptr iou_matrix = 0U;
    RPPdeviceptr score_status = 0U;
    RPPdeviceptr finalized = 0U;
    RPPdeviceptr num_selected = 0U;
    RPPdeviceptr iou_threshold = 0U;
    RPPdeviceptr selected_detections = 0U;
};

struct DeviceOutputs
{
    uint32_t *selected_indices = nullptr;
    uint32_t *num_selected = nullptr;
    uint16_t *selected_boxes = nullptr;
    float *selected_detections = nullptr;
};

struct RuntimeBindings
{
    const void *input = nullptr;
    DeviceOutputs outputs{};
};

struct GraphState
{
    rtGraph_t graph = nullptr;
    rtGraphExec_t graph_exec = nullptr;
    void *owner = nullptr;
    const void *captured_input = nullptr;
};

uint32_t ceil_div(uint32_t value, uint32_t divisor);
std::size_t align_up(std::size_t value, std::size_t alignment = kWorkspaceAlignment);
std::vector<PackedIouStrip> packed_iou_strips(uint16_t logical_N);
uint32_t packed_iou_matrix_bytes(uint16_t logical_N, uint32_t element_bytes);
PreparedPlan evaluate_plan(const RequestedConfig &config,
                           std::size_t available_sram_bytes = kVirtualSramBytes);

DeviceWorkspaceView make_device_workspace_view(const PreparedPlan &plan,
                                               void *base,
                                               std::size_t bytes);
InputSramView make_input_sram_view(const MacroTile &macro,
                                   void *base,
                                   std::size_t bytes);
IdentifySramView make_identify_sram_view(const MacroTile &macro,
                                         void *base,
                                         std::size_t bytes);
Top1SramView make_top1_sram_view(const MacroTile &macro,
                                 void *base,
                                 std::size_t bytes);
BoxGatherSramView make_box_gather_sram_view(const MacroTile &macro,
                                            void *base,
                                            std::size_t bytes);
ReduceSramView make_reduce_sram_view(const PreparedPlan &plan,
                                     void *base,
                                     std::size_t bytes);

void build_graph(GraphState &state,
                 const PreparedPlan &plan,
                 const RuntimeBindings &bindings,
                 const DeviceWorkspaceView &device,
                 void *sram,
                 std::size_t sram_bytes,
                 RPPmodule module,
                 uint16_t score_threshold);
void record_sequence(const PreparedPlan &plan,
                     const RuntimeBindings &bindings,
                     const DeviceWorkspaceView &device,
                     void *sram,
                     std::size_t sram_bytes,
                     RPPmodule module,
                     RPPstream stream,
                     uint16_t score_threshold);
void launch_graph(GraphState &state, void *stream);
void *execution_stream(const GraphState &state, void *stream) noexcept;
void destroy_graph(GraphState &state) noexcept;
bool is_graph_built(const GraphState &state) noexcept;

uint32_t input_padding_tile_elements(uint32_t total_elements);
void launch_input_padding(RPPmodule, RPPstream, RPPdeviceptr, uint32_t);
void launch_input_padding_tail(RPPmodule, RPPstream, RPPdeviceptr, uint32_t);
void launch_f32_to_bf16(RPPmodule, RPPstream, RPPdeviceptr, RPPdeviceptr, uint32_t);
void launch_bucket_identify(RPPmodule, RPPstream, RPPdeviceptr, RPPdeviceptr,
                            RPPdeviceptr, RPPdeviceptr, uint16_t, uint16_t,
                            uint16_t, uint16_t, uint16_t, bool, uint16_t,
                            uint16_t, uint16_t);
void launch_bucket_top1(RPPmodule, RPPstream, RPPdeviceptr, RPPdeviceptr,
                        RPPdeviceptr, RPPdeviceptr, RPPdeviceptr, RPPdeviceptr,
                        RPPdeviceptr, RPPdeviceptr, uint16_t, uint16_t,
                        uint16_t, uint16_t, uint16_t, uint16_t, uint32_t,
                        uint16_t);
void launch_bucket_top1_box_gather(
    RPPmodule, RPPstream, RPPdeviceptr, RPPdeviceptr, RPPdeviceptr,
    RPPdeviceptr, RPPdeviceptr, RPPdeviceptr, RPPdeviceptr, uint16_t,
    uint16_t, uint16_t, uint16_t, uint16_t, uint16_t);
void launch_bitonic_sort(RPPmodule, RPPstream, RPPdeviceptr, RPPdeviceptr, uint16_t);
void launch_pre_iou_gather(
    RPPmodule, RPPstream, RPPdeviceptr, RPPdeviceptr, RPPdeviceptr,
    RPPdeviceptr, RPPdeviceptr, RPPdeviceptr, RPPdeviceptr, RPPdeviceptr,
    RPPdeviceptr, RPPdeviceptr, RPPdeviceptr, RPPdeviceptr, RPPdeviceptr,
    uint16_t, uint16_t);
void launch_selected_box_gather(
    RPPmodule, RPPstream, RPPdeviceptr, RPPdeviceptr, RPPdeviceptr,
    RPPdeviceptr, RPPdeviceptr, RPPdeviceptr, RPPdeviceptr, RPPdeviceptr,
    RPPdeviceptr, RPPdeviceptr, uint16_t, uint16_t);
void launch_box_scores_gather(
    RPPmodule, RPPstream, RPPdeviceptr, RPPdeviceptr, RPPdeviceptr,
    RPPdeviceptr, RPPdeviceptr, RPPdeviceptr, RPPdeviceptr, RPPdeviceptr,
    uint16_t, uint16_t);
void launch_iou_u8(RPPmodule, RPPstream, const PreparedPlan &,
                   const ReduceSramView &);
void launch_post_iou_u8(RPPmodule, RPPstream, const PreparedPlan &,
                        const ReduceSramView &);
void launch_pre_count(RPPmodule, RPPstream, RPPdeviceptr, RPPdeviceptr, uint16_t);
void launch_count(RPPmodule, RPPstream, RPPdeviceptr, RPPdeviceptr, uint16_t);
void launch_finalize(RPPmodule, RPPstream, RPPdeviceptr, RPPdeviceptr,
                     RPPdeviceptr, RPPdeviceptr, RPPdeviceptr, uint16_t,
                     uint16_t);
}  // namespace rpp_nms_opt::u32_internal
