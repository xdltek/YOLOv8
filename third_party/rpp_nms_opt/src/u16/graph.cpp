#include "u16_internal.h"

#include <memory>
#include <stdexcept>

namespace rpp_nms_opt::u16_internal
{
namespace
{
void check_rt(int status, const char *message)
{
    if (status != rtSuccess) throw std::runtime_error(message);
}

void check_rpp(RPPresult status, const char *message)
{
    if (status != RPP_SUCCESS) throw std::runtime_error(message);
}

struct OwnedGraph
{
    RPPstream stream = nullptr;
    RPPgraph graph = nullptr;
    RPPgraphExec graph_exec = nullptr;

    OwnedGraph()
    {
        check_rpp(rppStreamCreate(&stream, 0), "rpp_nms_opt U16 graph stream creation failed");
        try {
            check_rpp(rppGraphCreate(&graph, 0), "rpp_nms_opt U16 graph creation failed");
        } catch (...) {
            rppStreamDestroy(stream);
            stream = nullptr;
            throw;
        }
    }

    ~OwnedGraph()
    {
        if (graph_exec != nullptr) rppGraphExecDestroy(graph_exec);
        if (graph != nullptr) rppGraphDestroy(graph);
        if (stream != nullptr) rppStreamDestroy(stream);
    }

    OwnedGraph(const OwnedGraph &) = delete;
    OwnedGraph &operator=(const OwnedGraph &) = delete;
};

RPPdeviceptr device_pointer(const void *pointer)
{
    return static_cast<RPPdeviceptr>(reinterpret_cast<uintptr_t>(pointer));
}

void validate_bindings(const PreparedPlan &plan, const RuntimeBindings &bindings,
                       bool require_selected_indices)
{
    if (bindings.input == nullptr ||
        (require_selected_indices && bindings.outputs.selected_indices == nullptr) ||
        bindings.outputs.num_selected == nullptr ||
        (plan.config.output_format == NmsOutputFormat::Box &&
         bindings.outputs.selected_boxes == nullptr) ||
        (plan.config.output_format == NmsOutputFormat::BoxScores &&
         bindings.outputs.selected_detections == nullptr)) {
        throw std::invalid_argument("rpp_nms_opt U16 has incomplete runtime bindings");
    }
}

void zero_elements(RPPmodule module,
                   RPPstream stream,
                   RPPdeviceptr base,
                   uint32_t elements)
{
    if (elements == 0U) return;
    if (elements <= 32U) {
        launch_input_padding_tail(module, stream, base, elements);
        return;
    }
    if (elements < 64U) {
        launch_input_padding_tail(module, stream, base, elements);
        return;
    }

    uint32_t normal = 0U;
    uint32_t tail = elements % 32U;
    if (tail != 0U && tail <= 32U) tail += 32U;
    for (; tail < elements && tail < 8160U; tail += 32U) {
        const uint32_t candidate = elements - tail;
        if (candidate > 32U && input_padding_tile_elements(candidate) != 0U) {
            normal = candidate;
            break;
        }
    }
    if (normal == 0U) {
        if (elements < 8160U) {
            launch_input_padding_tail(module, stream, base, elements);
            return;
        }
        normal = elements / 32U * 32U;
        tail = elements - normal;
        if (tail != 0U) {
            normal -= 32U;
            tail += 32U;
        }
    }
    launch_input_padding(module, stream, base, normal);
    if (tail != 0U && tail != elements) {
        launch_input_padding_tail(
            module, stream, base + static_cast<RPPdeviceptr>(normal) * sizeof(uint16_t), tail);
    }
}

void zero_sort_suffix(RPPmodule module,
                      RPPstream stream,
                      RPPdeviceptr base,
                      const PreparedPlan &plan)
{
    const uint32_t padding = static_cast<uint32_t>(plan.physical_N - plan.candidate_count);
    zero_elements(module, stream,
                  base + static_cast<RPPdeviceptr>(plan.candidate_count) * sizeof(uint16_t),
                  padding);
}
}  // namespace

void record_sequence(const PreparedPlan &plan,
                     const RuntimeBindings &bindings,
                     const WorkspaceView &workspace,
                     RPPmodule module,
                     RPPstream stream,
                     uint16_t score_threshold,
                     uint16_t iou_threshold,
                     bool sram_io)
{
    validate_bindings(plan, bindings, !sram_io);
    if (module == nullptr) throw std::invalid_argument("rpp_nms_opt U16 module is not loaded");
    if (stream == nullptr) throw std::invalid_argument("rpp_nms_opt U16 record requires a stream");

    const std::size_t input_elements =
        static_cast<std::size_t>(plan.config.N) * plan.config.row_stride;
    const RPPdeviceptr input = device_pointer(bindings.input);
    const RPPdeviceptr selected_indices = device_pointer(bindings.outputs.selected_indices);
    const RPPdeviceptr num_selected = device_pointer(bindings.outputs.num_selected);
    const RPPdeviceptr selected_boxes = device_pointer(bindings.outputs.selected_boxes);
    const RPPdeviceptr selected_detections =
        device_pointer(bindings.outputs.selected_detections);
    RPPdeviceptr detections = workspace.detections;

    if (plan.config.input_is_fp32) {
        if (!sram_io) {
            check_rt(rtMemcpyAsync(reinterpret_cast<void *>(workspace.detections_f32),
                                   reinterpret_cast<const void *>(input),
                                   input_elements * sizeof(float),
                                   rtMemcpyDeviceToSram, stream),
                     "rpp_nms_opt U16 FP32 input staging failed");
        }
        launch_f32_to_bf16(module, stream,
                           sram_io ? input : workspace.detections_f32,
                           workspace.detections, static_cast<uint32_t>(input_elements));
    } else {
        if (sram_io) {
            if (plan.input_padding != 0U) {
                throw std::invalid_argument(
                    "SRAM-direct BF16 NMS requires an unpadded model input");
            }
            detections = input;
        } else {
            check_rt(rtMemcpyAsync(reinterpret_cast<void *>(workspace.detections),
                                   reinterpret_cast<const void *>(input),
                                   input_elements * sizeof(uint16_t),
                                   rtMemcpyDeviceToSram, stream),
                     "rpp_nms_opt U16 BF16 input staging failed");
        }
    }

    if (plan.input_padding != 0U) {
        zero_elements(module, stream,
                      detections +
                          static_cast<RPPdeviceptr>(input_elements) * sizeof(uint16_t),
                      plan.input_padding * plan.config.row_stride);
    }

    launch_bucket_identify(
        module, stream, detections, workspace.bucket_source_score,
        workspace.bucket_source_class_id, workspace.bucket_source_box_index,
        score_threshold, static_cast<uint16_t>(plan.padded_N),
        plan.config.row_stride, plan.config.num_classes, plan.config.class_offset,
        plan.config.has_box_confidence, 0U, plan.identify_block_x,
        plan.identify_grid_y);
    launch_bucket_top1(
        module, stream, workspace.bucket_source_score, workspace.bucket_source_class_id,
        workspace.scores, workspace.class_source, workspace.box_source,
        workspace.slots, static_cast<uint16_t>(plan.padded_N),
        plan.config.bucket_input_row, plan.config.bucket_block_dim_x,
        plan.config.bucket_block_dim_y, plan.bucket_grid_dim_x,
        plan.bucket_grid_dim_y, 0U);

    zero_sort_suffix(module, stream, workspace.scores, plan);
    zero_sort_suffix(module, stream, workspace.slots, plan);
    launch_bitonic_sort(module, stream, workspace.scores, workspace.slots, plan.physical_N);
    launch_pre_iou_gather(
        module, stream, detections, workspace.scores, workspace.slots,
        workspace.class_source, workspace.box_source, workspace.left_up_x,
        workspace.left_up_y, workspace.right_down_x, workspace.right_down_y,
        workspace.area, workspace.class_id, static_cast<uint16_t>(plan.padded_N),
        plan.candidate_count, plan.physical_N, plan.config.row_stride,
        0U, 2U, 4U, 6U, 0U);

    if (plan.resolved_iou_matrix_format == NmsIouMatrixFormat::PackedU8) {
        launch_iou_u8(module, stream, plan, workspace, iou_threshold);
        launch_post_iou_u8(module, stream, plan, workspace);
    } else {
        launch_iou_u16(module, stream, plan, workspace, iou_threshold);
        launch_post_iou_u16(module, stream, plan, workspace);
    }

    zero_sort_suffix(module, stream, workspace.scores, plan);
    zero_sort_suffix(module, stream, workspace.slots, plan);
    launch_bitonic_sort(module, stream, workspace.scores, workspace.slots, plan.physical_N);
    launch_pre_count(module, stream, workspace.scores, workspace.score_status, plan.physical_N);
    launch_count(module, stream, workspace.score_status,
                 sram_io ? num_selected : workspace.num_selected,
                 plan.physical_N);
    if (selected_indices != 0U) {
        launch_finalize(module, stream, workspace.slots, workspace.class_source,
                        workspace.box_source, workspace.finalized,
                        plan.candidate_count, plan.physical_N);
    }

    switch (plan.config.output_format) {
    case NmsOutputFormat::Finalize:
        break;
    case NmsOutputFormat::Box: {
        launch_selected_box_gather(
            module, stream, detections, workspace.scores, workspace.slots,
            workspace.box_source, workspace.left_up_x, workspace.left_up_y,
            workspace.right_down_x, workspace.right_down_y,
            plan.output_capacity, plan.physical_N, plan.config.row_stride,
            0U, 2U, 4U, 6U, 0U);
        const RPPdeviceptr box_planes[] = {
            workspace.left_up_x, workspace.left_up_y,
            workspace.right_down_x, workspace.right_down_y};
        const std::size_t plane_bytes =
            static_cast<std::size_t>(plan.output_capacity) * sizeof(uint16_t);
        for (std::size_t plane = 0U; plane < 4U; ++plane) {
            check_rt(rtMemcpyAsync(
                         reinterpret_cast<void *>(selected_boxes + plane * plane_bytes),
                         reinterpret_cast<const void *>(box_planes[plane]), plane_bytes,
                         rtMemcpySramToDevice, stream),
                     "rpp_nms_opt U16 selected-box output copy failed");
        }
        break;
    }
    case NmsOutputFormat::BoxScores:
        launch_box_scores_gather(
            module, stream, detections, workspace.scores, workspace.slots,
            workspace.class_source, workspace.box_source,
            sram_io ? selected_detections : workspace.selected_detections,
            plan.output_capacity, plan.config.row_stride, 0U, 2U, 4U, 6U, 0U);
        if (!sram_io) {
            check_rt(rtMemcpyAsync(
                         reinterpret_cast<void *>(selected_detections),
                         reinterpret_cast<const void *>(workspace.selected_detections),
                         plan.selected_detections_bytes,
                         rtMemcpySramToDevice, stream),
                     "rpp_nms_opt U16 selected-detection output copy failed");
        }
        break;
    }

    if (selected_indices != 0U) {
        check_rt(rtMemcpyAsync(reinterpret_cast<void *>(selected_indices),
                               reinterpret_cast<const void *>(workspace.finalized),
                               plan.selected_indices_bytes,
                               sram_io ? rtMemcpySramToSram
                                       : rtMemcpySramToDevice,
                               stream),
                 "rpp_nms_opt U16 selected-index output copy failed");
    }
    if (!sram_io) {
        check_rt(rtMemcpyAsync(reinterpret_cast<void *>(num_selected),
                               reinterpret_cast<const void *>(workspace.num_selected),
                               sizeof(uint32_t), rtMemcpySramToDevice, stream),
                 "rpp_nms_opt U16 selected-count output copy failed");
    }
}

void build_graph(GraphState &state,
                 const PreparedPlan &plan,
                 const RuntimeBindings &bindings,
                 const WorkspaceView &workspace,
                 RPPmodule module,
                 uint16_t score_threshold,
                 uint16_t iou_threshold)
{
    if (is_graph_built(state)) {
        if (state.captured_input == bindings.input) return;
        destroy_graph(state);
    }
    validate_bindings(plan, bindings, true);

    auto owner = std::make_unique<OwnedGraph>();
    check_rpp(rppStreamBeginCapture(owner->stream, RPP_STREAM_CAPTURE_MODE_GLOBAL),
              "rpp_nms_opt U16 graph capture begin failed");
    bool capture_active = true;
    try {
        record_sequence(plan, bindings, workspace, module, owner->stream,
                        score_threshold, iou_threshold);
        check_rpp(rppStreamEndCapture(owner->stream, &owner->graph),
                  "rpp_nms_opt U16 graph capture end failed");
        capture_active = false;
        check_rpp(rppGraphInstantiate(&owner->graph_exec, owner->graph,
                                      nullptr, nullptr, 0),
                  "rpp_nms_opt U16 graph instantiate failed");
    } catch (...) {
        if (capture_active) (void)rppStreamEndCapture(owner->stream, &owner->graph);
        throw;
    }

    state.graph = reinterpret_cast<rtGraph_t>(owner->graph);
    state.graph_exec = reinterpret_cast<rtGraphExec_t>(owner->graph_exec);
    state.owner = owner.release();
    state.captured_input = bindings.input;
}

void launch_graph(GraphState &state, void *stream)
{
    if (!is_graph_built(state)) {
        throw std::runtime_error("rpp_nms_opt U16 graph is not built");
    }
    auto *owner = static_cast<OwnedGraph *>(state.owner);
    RPPstream launch_stream = stream == nullptr
        ? owner->stream : reinterpret_cast<RPPstream>(stream);
    check_rpp(rppGraphLaunch(owner->graph_exec, launch_stream),
              "rpp_nms_opt U16 graph launch failed");
}

void *execution_stream(const GraphState &state, void *stream) noexcept
{
    if (stream != nullptr) return stream;
    if (state.owner == nullptr) return nullptr;
    return reinterpret_cast<void *>(static_cast<OwnedGraph *>(state.owner)->stream);
}

void destroy_graph(GraphState &state) noexcept
{
    delete static_cast<OwnedGraph *>(state.owner);
    state = {};
}

bool is_graph_built(const GraphState &state) noexcept
{
    return state.owner != nullptr && state.graph_exec != nullptr;
}
}  // namespace rpp_nms_opt::u16_internal
