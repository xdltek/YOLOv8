#include "u32_internal.h"

#include <algorithm>
#include <memory>
#include <stdexcept>

namespace rpp_nms_opt::u32_internal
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
        check_rpp(rppStreamCreate(&stream, 0), "rpp_nms_opt U32 graph stream creation failed");
        try {
            check_rpp(rppGraphCreate(&graph, 0), "rpp_nms_opt U32 graph creation failed");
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

void validate_bindings(const PreparedPlan &plan, const RuntimeBindings &bindings)
{
    if (bindings.input == nullptr || bindings.outputs.selected_indices == nullptr ||
        bindings.outputs.num_selected == nullptr ||
        (plan.config.output_format == NmsOutputFormat::Box &&
         bindings.outputs.selected_boxes == nullptr) ||
        (plan.config.output_format == NmsOutputFormat::BoxScores &&
         bindings.outputs.selected_detections == nullptr)) {
        throw std::invalid_argument("rpp_nms_opt U32 has incomplete runtime bindings");
    }
}

void zero_elements(RPPmodule module, RPPstream stream,
                   RPPdeviceptr destination, uint32_t elements)
{
    if (elements == 0U) return;
    // Use the exact repository kernel for small spans as well. Runtime SRAM
    // memset is not capturable by the SDK GraphIR exporter and can terminate
    // rpp_server inside an outer OpenRT capture.
    if (elements <= 32U) {
        launch_input_padding_tail(module, stream, destination, elements);
        return;
    }

    uint32_t normal = elements / 32U * 32U;
    uint32_t tail = elements - normal;
    if (tail != 0U) {
        normal -= 32U;
        tail += 32U;
    }
    if (normal != 0U) launch_input_padding(module, stream, destination, normal);
    if (tail != 0U) {
        launch_input_padding_tail(
            module, stream,
            destination + static_cast<RPPdeviceptr>(normal) * sizeof(uint16_t), tail);
    }
}

void copy_candidate_plane(RPPstream stream, RPPdeviceptr destination,
                           RPPdeviceptr source, const MacroTile &macro)
{
    check_rt(rtMemcpyAsync(
                 reinterpret_cast<void *>(destination +
                     static_cast<RPPdeviceptr>(macro.bucket_begin) * sizeof(uint16_t)),
                 reinterpret_cast<const void *>(source),
                 static_cast<std::size_t>(macro.bucket_count) * sizeof(uint16_t),
                 rtMemcpySramToDevice, stream),
              "rpp_nms_opt U32 candidate plane copy failed");
}

}  // namespace

void record_sequence(const PreparedPlan &plan,
                     const RuntimeBindings &bindings,
                     const DeviceWorkspaceView &device,
                     void *sram_pointer,
                     std::size_t sram_bytes,
                     RPPmodule module,
                     RPPstream stream,
                     uint16_t score_threshold)
{
    validate_bindings(plan, bindings);
    if (module == nullptr) throw std::invalid_argument("rpp_nms_opt U32 module is not loaded");
    if (stream == nullptr) throw std::invalid_argument("rpp_nms_opt U32 record requires a stream");
    if (sram_pointer == nullptr || sram_bytes < plan.sram_workspace_bytes) {
        throw std::invalid_argument("rpp_nms_opt U32 SRAM binding is smaller than the plan");
    }

    const bool input_is_fp32 = plan.config.input_is_fp32;
    const RPPdeviceptr input = device_pointer(bindings.input);

    for (const auto &macro : plan.macros) {
        const auto input_sram = make_input_sram_view(macro, sram_pointer, sram_bytes);
        const std::size_t valid_elements =
            static_cast<std::size_t>(macro.valid_row_count) * plan.config.row_stride;
        const std::size_t physical_elements =
            static_cast<std::size_t>(macro.physical_row_count) * plan.config.row_stride;
        const RPPdeviceptr input_offset = input +
            static_cast<RPPdeviceptr>(macro.input_row_begin) * plan.config.row_stride *
                (input_is_fp32 ? sizeof(float) : sizeof(uint16_t));

        if (input_is_fp32) {
            const uint32_t stage_rows = macro.sram.f32_stage_rows;
            if (stage_rows == 0U) {
                throw std::logic_error("rpp_nms_opt U32 FP32 macro has no staging rows");
            }
            for (uint32_t row_begin = 0U; row_begin < macro.valid_row_count;) {
                const uint32_t rows = std::min(stage_rows, macro.valid_row_count - row_begin);
                const uint32_t elements = rows * plan.config.row_stride;
                const RPPdeviceptr source = input_offset +
                    static_cast<RPPdeviceptr>(row_begin) * plan.config.row_stride * sizeof(float);
                const RPPdeviceptr destination = input_sram.detections +
                    static_cast<RPPdeviceptr>(row_begin) * plan.config.row_stride * sizeof(uint16_t);
                check_rt(rtMemcpyAsync(reinterpret_cast<void *>(input_sram.detections_f32),
                                       reinterpret_cast<const void *>(source),
                                       static_cast<std::size_t>(elements) * sizeof(float),
                                       rtMemcpyDeviceToSram, stream),
                         "rpp_nms_opt U32 FP32 macro input copy failed");
                launch_f32_to_bf16(
                    module, stream, input_sram.detections_f32, destination, elements);
                row_begin += rows;
            }
        } else {
            check_rt(rtMemcpyAsync(reinterpret_cast<void *>(input_sram.detections),
                                   reinterpret_cast<const void *>(input_offset),
                                   valid_elements * sizeof(uint16_t),
                                   rtMemcpyDeviceToSram, stream),
                     "rpp_nms_opt U32 BF16 macro input copy failed");
        }
        zero_elements(
            module, stream,
            input_sram.detections +
                static_cast<RPPdeviceptr>(valid_elements) * sizeof(uint16_t),
            static_cast<uint32_t>(physical_elements - valid_elements));

        const auto identify_sram = make_identify_sram_view(macro, sram_pointer, sram_bytes);
        launch_bucket_identify(
            module, stream, identify_sram.detections, identify_sram.bucket_source_score,
            identify_sram.bucket_source_class_id, identify_sram.bucket_source_box_index,
            score_threshold, static_cast<uint16_t>(macro.physical_row_count),
            plan.config.row_stride, plan.config.num_classes,
            plan.config.class_offset, plan.config.has_box_confidence, 0U,
            macro.identify_block_x, macro.identify_grid_y);

        const auto top1_sram = make_top1_sram_view(macro, sram_pointer, sram_bytes);
        launch_bucket_top1(
            module, stream, top1_sram.source_score,
            top1_sram.source_class_id, top1_sram.scores, top1_sram.class_source,
            top1_sram.box_source_low, top1_sram.box_source_high, top1_sram.slots,
            top1_sram.winner_local, static_cast<uint16_t>(macro.physical_row_count),
            plan.config.bucket_input_row, plan.config.bucket_block_dim_x,
            plan.config.bucket_block_dim_y, plan.bucket_grid_dim_x,
            static_cast<uint16_t>(macro.bucket_y_count), macro.input_row_begin,
            static_cast<uint16_t>(macro.bucket_begin));
        const auto gather_sram = make_box_gather_sram_view(macro, sram_pointer, sram_bytes);
        launch_bucket_top1_box_gather(
            module, stream, gather_sram.detections, gather_sram.scores,
            gather_sram.winner_local, gather_sram.cx, gather_sram.cy,
            gather_sram.width, gather_sram.height,
            static_cast<uint16_t>(macro.bucket_count), plan.config.row_stride,
            0U, 2U, 4U, 6U);

        copy_candidate_plane(stream, device.scores, top1_sram.scores, macro);
        copy_candidate_plane(stream, device.class_source, top1_sram.class_source, macro);
        copy_candidate_plane(stream, device.box_source_low, top1_sram.box_source_low, macro);
        copy_candidate_plane(stream, device.box_source_high, top1_sram.box_source_high, macro);
        copy_candidate_plane(stream, device.slots, top1_sram.slots, macro);
        copy_candidate_plane(stream, device.cx, gather_sram.cx, macro);
        copy_candidate_plane(stream, device.cy, gather_sram.cy, macro);
        copy_candidate_plane(stream, device.width, gather_sram.width, macro);
        copy_candidate_plane(stream, device.height, gather_sram.height, macro);
    }

    const auto workspace = make_reduce_sram_view(plan, sram_pointer, sram_bytes);
    const std::size_t logical_bytes =
        static_cast<std::size_t>(plan.candidate_count) * sizeof(uint16_t);
    const RPPdeviceptr device_planes[] = {
        device.scores, device.slots, device.class_source,
        device.box_source_low, device.box_source_high,
        device.cx, device.cy, device.width, device.height};
    const RPPdeviceptr sram_planes[] = {
        workspace.scores, workspace.slots, workspace.class_source,
        workspace.box_source_low, workspace.box_source_high,
        workspace.cx, workspace.cy, workspace.width, workspace.height};
    for (std::size_t index = 0U; index < 9U; ++index) {
        check_rt(rtMemcpyAsync(reinterpret_cast<void *>(sram_planes[index]),
                               reinterpret_cast<const void *>(device_planes[index]),
                               logical_bytes, rtMemcpyDeviceToSram, stream),
                 "rpp_nms_opt U32 reduce plane copy failed");
    }
    check_rt(rtMemcpyAsync(reinterpret_cast<void *>(workspace.iou_threshold),
                           reinterpret_cast<const void *>(device.iou_threshold),
                           sizeof(uint16_t), rtMemcpyDeviceToSram, stream),
             "rpp_nms_opt U32 IoU threshold SRAM copy failed");

    zero_elements(module, stream, workspace.scores + logical_bytes, plan.sort_padding);
    zero_elements(module, stream, workspace.slots + logical_bytes, plan.sort_padding);
    launch_bitonic_sort(module, stream, workspace.scores, workspace.slots, plan.physical_N);
    launch_pre_iou_gather(
        module, stream, workspace.scores, workspace.slots, workspace.class_source,
        workspace.cx, workspace.cy, workspace.width, workspace.height,
        workspace.left_up_x, workspace.left_up_y, workspace.right_down_x,
        workspace.right_down_y, workspace.area, workspace.class_id,
        plan.candidate_count, plan.physical_N);
    launch_iou_u8(module, stream, plan, workspace);
    launch_post_iou_u8(module, stream, plan, workspace);
    zero_elements(module, stream, workspace.scores + logical_bytes, plan.sort_padding);
    zero_elements(module, stream, workspace.slots + logical_bytes, plan.sort_padding);
    launch_bitonic_sort(module, stream, workspace.scores, workspace.slots, plan.physical_N);
    launch_pre_count(module, stream, workspace.scores, workspace.score_status, plan.physical_N);
    launch_count(module, stream, workspace.score_status, workspace.num_selected, plan.physical_N);
    launch_finalize(module, stream, workspace.slots, workspace.class_source,
                    workspace.box_source_low, workspace.box_source_high, workspace.finalized,
                    plan.candidate_count, plan.physical_N);

    switch (plan.config.output_format) {
    case NmsOutputFormat::Finalize:
        break;
    case NmsOutputFormat::Box: {
        launch_selected_box_gather(
            module, stream, workspace.scores, workspace.slots,
            workspace.cx, workspace.cy, workspace.width, workspace.height,
            workspace.left_up_x, workspace.left_up_y,
            workspace.right_down_x, workspace.right_down_y,
            plan.candidate_count, plan.physical_N);
        const RPPdeviceptr selected_boxes = device_pointer(bindings.outputs.selected_boxes);
        const RPPdeviceptr box_planes[] = {
            workspace.left_up_x, workspace.left_up_y,
            workspace.right_down_x, workspace.right_down_y};
        const std::size_t plane_bytes =
            static_cast<std::size_t>(plan.candidate_count) * sizeof(uint16_t);
        for (std::size_t plane = 0U; plane < 4U; ++plane) {
            check_rt(rtMemcpyAsync(
                         reinterpret_cast<void *>(selected_boxes + plane * plane_bytes),
                         reinterpret_cast<const void *>(box_planes[plane]),
                         plane_bytes, rtMemcpySramToDevice, stream),
                     "rpp_nms_opt U32 selected-box output copy failed");
        }
        break;
    }
    case NmsOutputFormat::BoxScores:
        launch_box_scores_gather(
            module, stream, workspace.scores, workspace.slots,
            workspace.class_source, workspace.cx, workspace.cy,
            workspace.width, workspace.height,
            workspace.selected_detections,
            plan.candidate_count, plan.physical_N);
        check_rt(rtMemcpyAsync(bindings.outputs.selected_detections,
                               reinterpret_cast<const void *>(workspace.selected_detections),
                               plan.selected_detections_bytes,
                               rtMemcpySramToDevice, stream),
                 "rpp_nms_opt U32 selected-detection output copy failed");
        break;
    }

    check_rt(rtMemcpyAsync(bindings.outputs.selected_indices,
                           reinterpret_cast<const void *>(workspace.finalized),
                           plan.selected_indices_bytes,
                           rtMemcpySramToDevice, stream),
             "rpp_nms_opt U32 selected-index output copy failed");
    check_rt(rtMemcpyAsync(bindings.outputs.num_selected,
                           reinterpret_cast<const void *>(workspace.num_selected),
                           plan.selected_count_bytes,
                           rtMemcpySramToDevice, stream),
             "rpp_nms_opt U32 selected-count output copy failed");
}

void build_graph(GraphState &state,
                 const PreparedPlan &plan,
                 const RuntimeBindings &bindings,
                 const DeviceWorkspaceView &device,
                 void *sram,
                 std::size_t sram_bytes,
                 RPPmodule module,
                 uint16_t score_threshold)
{
    if (is_graph_built(state)) {
        if (state.captured_input == bindings.input) return;
        destroy_graph(state);
    }
    validate_bindings(plan, bindings);

    auto owner = std::make_unique<OwnedGraph>();
    check_rpp(rppStreamBeginCapture(owner->stream, RPP_STREAM_CAPTURE_MODE_GLOBAL),
              "rpp_nms_opt U32 graph capture begin failed");
    bool capture_active = true;
    try {
        record_sequence(plan, bindings, device, sram, sram_bytes, module,
                        owner->stream, score_threshold);
        check_rpp(rppStreamEndCapture(owner->stream, &owner->graph),
                  "rpp_nms_opt U32 graph capture end failed");
        capture_active = false;
        check_rpp(rppGraphInstantiate(&owner->graph_exec, owner->graph,
                                      nullptr, nullptr, 0),
                  "rpp_nms_opt U32 graph instantiate failed");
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
    if (!is_graph_built(state)) throw std::runtime_error("rpp_nms_opt U32 graph is not built");
    auto *owner = static_cast<OwnedGraph *>(state.owner);
    RPPstream launch_stream = stream == nullptr
        ? owner->stream : reinterpret_cast<RPPstream>(stream);
    check_rpp(rppGraphLaunch(owner->graph_exec, launch_stream),
              "rpp_nms_opt U32 graph launch failed");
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
}  // namespace rpp_nms_opt::u32_internal
