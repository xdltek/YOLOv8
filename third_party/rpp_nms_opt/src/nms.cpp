#include "rpp_nms_opt.h"

#include "geometry_compiler.h"
#include "u16_backend.h"
#include "u32_backend.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace rpp_nms_opt
{
namespace
{
void check_rt(rtError_t status, const char *message)
{
    if (status != rtSuccess) throw std::runtime_error(message);
}

class HostBuffer
{
public:
    HostBuffer() = default;
    ~HostBuffer() { reset(); }
    HostBuffer(HostBuffer &&other) noexcept : pointer_(std::exchange(other.pointer_, nullptr)),
                                              bytes_(std::exchange(other.bytes_, 0U)) {}
    HostBuffer &operator=(HostBuffer &&other) noexcept
    {
        if (this != &other) {
            reset();
            pointer_ = std::exchange(other.pointer_, nullptr);
            bytes_ = std::exchange(other.bytes_, 0U);
        }
        return *this;
    }
    HostBuffer(const HostBuffer &) = delete;
    HostBuffer &operator=(const HostBuffer &) = delete;

    void allocate(std::size_t bytes)
    {
        reset();
        if (bytes == 0U) return;
        check_rt(rtHostAlloc(&pointer_, bytes, 0), "rpp_nms_opt::Nms host output allocation failed");
        bytes_ = bytes;
    }

    void reset() noexcept
    {
        if (pointer_ != nullptr) rtFreeHost(pointer_);
        pointer_ = nullptr;
        bytes_ = 0U;
    }

    void *get() const noexcept { return pointer_; }

private:
    void *pointer_ = nullptr;
    std::size_t bytes_ = 0U;
};
}  // namespace

struct Nms::Impl
{
    NmsArgs requested{};
    NmsWorkspace requested_workspace{};
    NmsArgs active_args{};
    NmsWorkspace active_workspace{};
    NmsPlan active_plan{};
    std::unique_ptr<detail::U16Backend> u16;
    std::unique_ptr<detail::U32Backend> u32;
    HostBuffer host_indices;
    HostBuffer host_count;
    HostBuffer host_boxes;
    HostBuffer host_detections;
    NmsOutputs host_outputs{};
    bool initialized = false;

    explicit Impl(uint32_t N, uint16_t classes)
    {
        if (classes == 0U || static_cast<uint32_t>(classes) + 5U > 0xFFFFU) {
            throw std::invalid_argument("rpp_nms_opt::Nms requires a valid class count");
        }
        requested.model.N = N;
        requested.model.num_classes = classes;
        requested.model.row_stride = static_cast<uint16_t>(classes + 5U);
        requested.model.box_offset = 0U;
        requested.model.confidence_offset = 4U;
        requested.model.class_offset = 5U;
        requested.model.has_box_confidence = true;
        requested.model.output_layout = NmsOutputLayout::RowMajor;
    }

    void prepare_u16(const u16_internal::PreparedPlan &next_u16_plan,
                     const detail::GeometrySelection &selection)
    {
        auto next_backend = detail::U16Backend::create(
            requested, requested_workspace, next_u16_plan);
        const NmsPlan &next_plan = selection.public_plan;

        HostBuffer next_indices;
        HostBuffer next_count;
        HostBuffer next_boxes;
        HostBuffer next_detections;
        next_indices.allocate(next_plan.selected_indices_bytes);
        next_count.allocate(sizeof(uint32_t));
        next_boxes.allocate(next_plan.selected_boxes_bytes);
        next_detections.allocate(next_plan.selected_detections_bytes);

        u16 = std::move(next_backend);
        u32.reset();
        host_indices = std::move(next_indices);
        host_count = std::move(next_count);
        host_boxes = std::move(next_boxes);
        host_detections = std::move(next_detections);
        active_args = requested;
        active_workspace = requested_workspace;
        active_plan = next_plan;
        host_outputs = {};
        initialized = true;
    }

    void prepare_u32(const u32_internal::PreparedPlan &next_u32_plan,
                     const detail::GeometrySelection &selection)
    {
        auto next_backend = detail::U32Backend::create(
            requested, requested_workspace, next_u32_plan);

        const NmsPlan &next_plan = selection.public_plan;

        HostBuffer next_indices;
        HostBuffer next_count;
        HostBuffer next_boxes;
        HostBuffer next_detections;
        next_indices.allocate(next_plan.selected_indices_bytes);
        next_count.allocate(sizeof(uint32_t));
        next_boxes.allocate(next_plan.selected_boxes_bytes);
        next_detections.allocate(next_plan.selected_detections_bytes);

        u32 = std::move(next_backend);
        u16.reset();
        host_indices = std::move(next_indices);
        host_count = std::move(next_count);
        host_boxes = std::move(next_boxes);
        host_detections = std::move(next_detections);
        active_args = requested;
        active_workspace = requested_workspace;
        active_plan = next_plan;
        host_outputs = {};
        initialized = true;
    }

    void prepare()
    {
        requested = detail::resolve_model_layout(requested);
        const auto selection = detail::compile_geometry(requested, requested_workspace);
        if (selection.backend == detail::GeometryBackend::U16) {
            prepare_u16(std::get<u16_internal::PreparedPlan>(selection.prepared_plan),
                        selection);
        } else {
            prepare_u32(std::get<u32_internal::PreparedPlan>(selection.prepared_plan),
                        selection);
        }
    }
};

const uint16_t *NmsOutputs::indicesU16() const
{
    if (index_type != NmsIndexType::U16) {
        throw std::logic_error("rpp_nms_opt::Nms outputs do not contain U16 indices");
    }
    return static_cast<const uint16_t *>(selected_indices);
}

const uint32_t *NmsOutputs::indicesU32() const
{
    if (index_type != NmsIndexType::U32) {
        throw std::logic_error("rpp_nms_opt::Nms outputs do not contain U32 indices");
    }
    return static_cast<const uint32_t *>(selected_indices);
}

uint32_t NmsOutputs::classId(uint32_t rank) const
{
    if (rank >= count) throw std::out_of_range("rpp_nms_opt::Nms output rank is out of range");
    return index_type == NmsIndexType::U16
        ? indicesU16()[2U * rank] : indicesU32()[2U * rank];
}

uint32_t NmsOutputs::boxIndex(uint32_t rank) const
{
    if (rank >= count) throw std::out_of_range("rpp_nms_opt::Nms output rank is out of range");
    return index_type == NmsIndexType::U16
        ? indicesU16()[2U * rank + 1U] : indicesU32()[2U * rank + 1U];
}

Nms::Nms(uint32_t N, uint16_t classes) : impl_(std::make_unique<Impl>(N, classes)) {}

Nms::~Nms() = default;
Nms::Nms(Nms &&) noexcept = default;
Nms &Nms::operator=(Nms &&) noexcept = default;

NmsArgs &Nms::args() noexcept { return impl_->requested; }
const NmsArgs &Nms::args() const noexcept { return impl_->requested; }
void Nms::setArgs(const NmsArgs &args) { impl_->requested = args; }
NmsWorkspace &Nms::workspace() noexcept { return impl_->requested_workspace; }
const NmsWorkspace &Nms::workspace() const noexcept { return impl_->requested_workspace; }

void Nms::init()
{
    impl_->prepare();
}

void Nms::buildGraph(const void *input)
{
    if (!impl_->initialized) throw std::runtime_error("rpp_nms_opt::Nms is not initialized");
    if (impl_->u32) impl_->u32->build_graph(input);
    else {
        acquireWorkspace();
        impl_->u16->build_graph(input);
    }
}

void Nms::record(const void *input, void *stream)
{
    if (!impl_->initialized) throw std::runtime_error("rpp_nms_opt::Nms is not initialized");
    if (stream == nullptr) throw std::invalid_argument("rpp_nms_opt::Nms::record requires a stream");
    if (impl_->u32) impl_->u32->record(input, stream);
    else {
        acquireWorkspace();
        impl_->u16->record(input, stream);
    }
}

void Nms::launch(void *stream)
{
    if (!isGraphBuilt()) throw std::runtime_error("rpp_nms_opt::Nms graph is not built");
    if (impl_->u32) impl_->u32->launch(stream);
    else impl_->u16->launch(stream);
}

NmsDeviceOutputs Nms::deviceOutputs() const
{
    if (!impl_->initialized) throw std::runtime_error("rpp_nms_opt::Nms is not initialized");
    return impl_->u32 ? impl_->u32->outputs() : impl_->u16->outputs();
}

void Nms::acquireWorkspace()
{
    if (!impl_->initialized) {
        throw std::runtime_error("rpp_nms_opt::Nms is not initialized");
    }
    if (impl_->u32) {
        throw std::logic_error(
            "rpp_nms_opt::Nms staged workspace lifecycle requires the U16 backend");
    }
    impl_->u16->acquire_workspace(impl_->active_workspace);
}

void Nms::releaseWorkspace() noexcept
{
    if (impl_ && impl_->u16) impl_->u16->release_workspace();
}

const NmsOutputs &Nms::outputs(void *stream)
{
    if (!impl_->initialized) throw std::runtime_error("rpp_nms_opt::Nms is not initialized");
    void *ordered_stream = impl_->u32
        ? impl_->u32->execution_stream(stream) : impl_->u16->execution_stream(stream);
    if (ordered_stream == nullptr) {
        throw std::invalid_argument(
            "rpp_nms_opt::Nms::outputs requires a stream when no owned graph is built");
    }
    const auto device = deviceOutputs();
    auto runtime_stream = reinterpret_cast<rtStream_t>(ordered_stream);
    check_rt(rtMemcpyAsync(impl_->host_indices.get(), device.selected_indices,
                           impl_->active_plan.selected_indices_bytes,
                           rtMemcpyDeviceToHost, runtime_stream),
             "rpp_nms_opt::Nms selected-index copy failed");
    check_rt(rtMemcpyAsync(impl_->host_count.get(), device.num_selected,
                           sizeof(uint32_t), rtMemcpyDeviceToHost, runtime_stream),
             "rpp_nms_opt::Nms selected-count copy failed");
    if (impl_->active_plan.selected_boxes_bytes != 0U) {
        check_rt(rtMemcpyAsync(impl_->host_boxes.get(), device.selected_boxes,
                               impl_->active_plan.selected_boxes_bytes,
                               rtMemcpyDeviceToHost, runtime_stream),
                  "rpp_nms_opt::Nms selected-box copy failed");
    }
    if (impl_->active_plan.selected_detections_bytes != 0U) {
        check_rt(rtMemcpyAsync(impl_->host_detections.get(), device.selected_detections,
                               impl_->active_plan.selected_detections_bytes,
                               rtMemcpyDeviceToHost, runtime_stream),
                 "rpp_nms_opt::Nms selected-detection copy failed");
    }
    check_rt(rtStreamSynchronize(runtime_stream), "rpp_nms_opt::Nms output synchronization failed");

    const uint32_t count = std::min<uint32_t>(
        *static_cast<const uint32_t *>(impl_->host_count.get()),
        impl_->active_plan.output_capacity);
    impl_->host_outputs = {impl_->host_indices.get(),
                           static_cast<const uint32_t *>(impl_->host_count.get()),
                           static_cast<const uint16_t *>(impl_->host_boxes.get()),
                           static_cast<const float *>(impl_->host_detections.get()),
                           impl_->active_plan.resolved_index_type, count,
                           impl_->active_plan.output_capacity};
    return impl_->host_outputs;
}

const NmsPlan &Nms::plan() const
{
    if (!impl_->initialized) throw std::runtime_error("rpp_nms_opt::Nms is not initialized");
    return impl_->active_plan;
}

rtGraph_t Nms::getGraph() const noexcept
{
    if (!impl_) return nullptr;
    return impl_->u32 ? impl_->u32->get_graph()
                      : (impl_->u16 ? impl_->u16->get_graph() : nullptr);
}

bool Nms::initialized() const noexcept { return impl_ && impl_->initialized; }
bool Nms::isGraphBuilt() const noexcept
{
    if (!impl_) return false;
    return impl_->u32 ? impl_->u32->is_graph_built()
                      : (impl_->u16 && impl_->u16->is_graph_built());
}

void Nms::resetGraph() noexcept
{
    if (!impl_ || !impl_->initialized) return;
    if (impl_->u32) impl_->u32->reset_graph();
    else if (impl_->u16) impl_->u16->reset_graph();
}

void Nms::reset() noexcept
{
    if (!impl_) return;
    impl_->u16.reset();
    impl_->u32.reset();
    impl_->host_indices.reset();
    impl_->host_count.reset();
    impl_->host_boxes.reset();
    impl_->host_detections.reset();
    impl_->active_plan = {};
    impl_->host_outputs = {};
    impl_->initialized = false;
}

struct NmsSramRecorder::Impl
{
    NmsArgs requested{};
    NmsArgs active_args{};
    NmsPlan active_plan{};
    std::unique_ptr<detail::U16Backend> backend;
    bool initialized = false;

    explicit Impl(uint32_t N, uint16_t classes)
    {
        if (classes == 0U || static_cast<uint32_t>(classes) + 5U > 0xFFFFU) {
            throw std::invalid_argument(
                "rpp_nms_opt::NmsSramRecorder requires a valid class count");
        }
        requested.model.N = N;
        requested.model.num_classes = classes;
        requested.model.row_stride = static_cast<uint16_t>(classes + 5U);
        requested.model.box_offset = 0U;
        requested.model.confidence_offset = 4U;
        requested.model.class_offset = 5U;
        requested.model.has_box_confidence = true;
        requested.model.output_layout = NmsOutputLayout::RowMajor;
    }

    void prepare()
    {
        const NmsArgs resolved = detail::resolve_model_layout(requested);
        const auto selection = detail::compile_geometry(resolved, {});
        if (selection.backend != detail::GeometryBackend::U16) {
            throw std::invalid_argument(
                "SRAM-domain NMS plugin currently requires the U16 backend");
        }
        auto next = detail::U16Backend::create_recorder(
            resolved,
            std::get<u16_internal::PreparedPlan>(selection.prepared_plan));
        backend = std::move(next);
        active_args = resolved;
        active_plan = selection.public_plan;
        initialized = true;
    }
};

NmsSramRecorder::NmsSramRecorder(uint32_t N, uint16_t classes)
    : impl_(std::make_unique<Impl>(N, classes)) {}
NmsSramRecorder::~NmsSramRecorder() = default;
NmsSramRecorder::NmsSramRecorder(NmsSramRecorder &&) noexcept = default;
NmsSramRecorder &NmsSramRecorder::operator=(NmsSramRecorder &&) noexcept = default;

NmsArgs &NmsSramRecorder::args() noexcept { return impl_->requested; }
const NmsArgs &NmsSramRecorder::args() const noexcept { return impl_->requested; }
void NmsSramRecorder::setArgs(const NmsArgs &args) { impl_->requested = args; }

void NmsSramRecorder::init()
{
    impl_->prepare();
}

void NmsSramRecorder::record(const NmsSramBindings &bindings, void *stream)
{
    if (!impl_->initialized || !impl_->backend) {
        throw std::runtime_error("rpp_nms_opt::NmsSramRecorder is not initialized");
    }
    if (bindings.input == nullptr || bindings.workspace == nullptr ||
        (impl_->active_args.output_format == NmsOutputFormat::BoxScores &&
         bindings.selected_detections == nullptr) || stream == nullptr) {
        throw std::invalid_argument(
            "rpp_nms_opt::NmsSramRecorder has incomplete bindings");
    }
    impl_->backend->record_sram(bindings, stream);
}

const NmsPlan &NmsSramRecorder::plan() const
{
    if (!impl_->initialized) {
        throw std::runtime_error("rpp_nms_opt::NmsSramRecorder is not initialized");
    }
    return impl_->active_plan;
}

bool NmsSramRecorder::initialized() const noexcept
{
    return impl_ && impl_->initialized;
}
}  // namespace rpp_nms_opt
