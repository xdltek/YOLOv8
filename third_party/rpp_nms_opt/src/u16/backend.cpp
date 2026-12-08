#include "u16_backend.h"

#include <dlfcn.h>
#include <unistd.h>

#include <cstring>
#include <rpp_drv_api.h>
#include <stdexcept>
#include <string>
#include <utility>

namespace rpp_nms_opt::detail
{
namespace
{
uint16_t float_to_bf16(float value)
{
    uint32_t bits = 0U;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16U);
}

std::string kernel_object_path()
{
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void *>(&kernel_object_path), &info) == 0 ||
        info.dli_fname == nullptr) {
        return {};
    }
    const std::string library_path(info.dli_fname);
    const std::size_t slash = library_path.find_last_of('/');
    if (slash == std::string::npos) return {};
    const std::string directory = library_path.substr(0U, slash);
    const std::string candidates[] = {
        directory + "/../kernel/rpp_nms_opt_kernel.o",
        directory + "/../include/kernel/rpp_nms_opt_kernel.o",
        directory + "/rpp_nms_opt_kernel.o",
    };
    for (const auto &candidate : candidates) {
        if (access(candidate.c_str(), R_OK) == 0) return candidate;
    }
    return {};
}

class Module
{
public:
    Module() = default;
    ~Module() { reset(); }
    Module(Module &&other) noexcept : value_(std::exchange(other.value_, nullptr)) {}
    Module &operator=(Module &&other) noexcept
    {
        if (this != &other) {
            reset();
            value_ = std::exchange(other.value_, nullptr);
        }
        return *this;
    }
    Module(const Module &) = delete;
    Module &operator=(const Module &) = delete;

    void load()
    {
        const std::string path = kernel_object_path();
        if (path.empty() || rppModuleLoad(&value_, path.c_str()) != RPP_SUCCESS) {
            throw std::runtime_error("rpp_nms_opt U16 kernel module load failed");
        }
    }

    void reset() noexcept
    {
        if (value_ != nullptr) rppModuleUnload(value_);
        value_ = nullptr;
    }

    RPPmodule get() const noexcept { return value_; }

private:
    RPPmodule value_ = nullptr;
};

class Sram
{
public:
    Sram() = default;
    ~Sram() { reset(); }
    Sram(Sram &&other) noexcept
        : pointer_(std::exchange(other.pointer_, nullptr)),
          bytes_(std::exchange(other.bytes_, 0U)),
          owned_(std::exchange(other.owned_, false)) {}
    Sram &operator=(Sram &&other) noexcept
    {
        if (this != &other) {
            reset();
            pointer_ = std::exchange(other.pointer_, nullptr);
            bytes_ = std::exchange(other.bytes_, 0U);
            owned_ = std::exchange(other.owned_, false);
        }
        return *this;
    }
    Sram(const Sram &) = delete;
    Sram &operator=(const Sram &) = delete;

    void prepare(const NmsWorkspace &workspace, std::size_t required_bytes)
    {
        reset();
        if (workspace.sram != nullptr) {
            if (workspace.sram_bytes < required_bytes) {
                throw std::invalid_argument("rpp_nms_opt U16 external SRAM is smaller than required");
            }
            pointer_ = workspace.sram;
            bytes_ = workspace.sram_bytes;
            return;
        }
        if (rtMallocVirtSram(&pointer_, required_bytes) != rtSuccess) {
            throw std::runtime_error("rpp_nms_opt U16 virtual SRAM allocation failed");
        }
        bytes_ = required_bytes;
        owned_ = true;
    }

    void reset() noexcept
    {
        if (owned_ && pointer_ != nullptr) rtFreeVirtSram(pointer_);
        pointer_ = nullptr;
        bytes_ = 0U;
        owned_ = false;
    }

    void *get() const noexcept { return pointer_; }
    std::size_t bytes() const noexcept { return bytes_; }

private:
    void *pointer_ = nullptr;
    std::size_t bytes_ = 0U;
    bool owned_ = false;
};

class DeviceBuffer
{
public:
    DeviceBuffer() = default;
    ~DeviceBuffer() { reset(); }
    DeviceBuffer(DeviceBuffer &&other) noexcept
        : pointer_(std::exchange(other.pointer_, 0U)) {}
    DeviceBuffer &operator=(DeviceBuffer &&other) noexcept
    {
        if (this != &other) {
            reset();
            pointer_ = std::exchange(other.pointer_, 0U);
        }
        return *this;
    }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    void allocate(std::size_t bytes, const char *message)
    {
        if (bytes == 0U) return;
        RPPdeviceptr next = 0U;
        if (rppMemAlloc(&next, bytes) != RPP_SUCCESS) throw std::runtime_error(message);
        reset();
        pointer_ = next;
    }

    void reset() noexcept
    {
        if (pointer_ != 0U) rppMemFree(pointer_);
        pointer_ = 0U;
    }

    void *get() const noexcept { return reinterpret_cast<void *>(pointer_); }

private:
    RPPdeviceptr pointer_ = 0U;
};
}  // namespace

struct U16Backend::Impl
{
    static constexpr std::size_t kResultPacketHeaderBytes = sizeof(std::uint32_t);

    u16_internal::PreparedPlan plan{};
    Module module;
    Sram sram;
    u16_internal::WorkspaceView workspace{};
    DeviceBuffer selected_indices;
    DeviceBuffer selected_boxes;
    // Keep count and BoxScores payload in one Device-DDR allocation. This is
    // ABI-compatible with the existing independent output pointers while also
    // allowing a consumer to export one continuous result packet and issue one
    // D2H transaction.
    DeviceBuffer result_packet;
    u16_internal::GraphState graph{};
    uint16_t score_threshold = 0U;
    uint16_t iou_threshold = 0U;

    ~Impl()
    {
        u16_internal::destroy_graph(graph);
    }

    u16_internal::RuntimeBindings bindings(const void *input) const
    {
        u16_internal::RuntimeBindings result{};
        result.input = input;
        result.outputs.selected_indices =
            static_cast<uint16_t *>(selected_indices.get());
        auto *packet = static_cast<std::uint8_t *>(result_packet.get());
        result.outputs.num_selected = reinterpret_cast<uint32_t *>(packet);
        result.outputs.selected_boxes =
            static_cast<uint16_t *>(selected_boxes.get());
        result.outputs.selected_detections = plan.selected_detections_bytes == 0U
            ? nullptr
            : reinterpret_cast<float *>(packet + kResultPacketHeaderBytes);
        return result;
    }
};

U16Backend::U16Backend() : impl_(std::make_unique<Impl>()) {}
U16Backend::~U16Backend() = default;
U16Backend::U16Backend(U16Backend &&) noexcept = default;
U16Backend &U16Backend::operator=(U16Backend &&) noexcept = default;

std::unique_ptr<U16Backend> U16Backend::create(
    const NmsArgs &args,
    const NmsWorkspace &workspace,
    const u16_internal::PreparedPlan &plan)
{
    static_cast<void>(workspace);
    auto backend = std::unique_ptr<U16Backend>(new U16Backend());
    backend->impl_->plan = plan;
    backend->impl_->score_threshold = float_to_bf16(args.score_threshold);
    backend->impl_->iou_threshold = float_to_bf16(args.iou_threshold);
    backend->impl_->selected_indices.allocate(
        plan.selected_indices_bytes,
        "rpp_nms_opt U16 selected-index allocation failed");
    backend->impl_->selected_boxes.allocate(
        plan.selected_boxes_bytes,
        "rpp_nms_opt U16 selected-box allocation failed");
    backend->impl_->result_packet.allocate(
        U16Backend::Impl::kResultPacketHeaderBytes +
            plan.selected_detections_bytes,
        "rpp_nms_opt U16 result-packet allocation failed");
    backend->impl_->module.load();
    return backend;
}

std::unique_ptr<U16Backend> U16Backend::create_recorder(
    const NmsArgs &args,
    const u16_internal::PreparedPlan &plan)
{
    auto backend = std::unique_ptr<U16Backend>(new U16Backend());
    backend->impl_->plan = plan;
    backend->impl_->score_threshold = float_to_bf16(args.score_threshold);
    backend->impl_->iou_threshold = float_to_bf16(args.iou_threshold);
    backend->impl_->module.load();
    return backend;
}

void U16Backend::build_graph(const void *input)
{
    const auto bindings = impl_->bindings(input);
    u16_internal::build_graph(impl_->graph, impl_->plan, bindings, impl_->workspace,
                              impl_->module.get(),
                              impl_->score_threshold, impl_->iou_threshold);
}

void U16Backend::record(const void *input, void *stream)
{
    if (stream == nullptr) throw std::invalid_argument("rpp_nms_opt U16 record requires a stream");
    if (impl_->sram.get() == nullptr) {
        throw std::runtime_error("rpp_nms_opt U16 workspace is not acquired");
    }
    const auto bindings = impl_->bindings(input);
    u16_internal::record_sequence(
        impl_->plan, bindings, impl_->workspace, impl_->module.get(),
        reinterpret_cast<RPPstream>(stream),
        impl_->score_threshold, impl_->iou_threshold);
}

void U16Backend::acquire_workspace(const NmsWorkspace &workspace)
{
    if (impl_->sram.get() != nullptr) return;
    impl_->sram.prepare(workspace, impl_->plan.workspace.total_bytes);
    impl_->workspace = u16_internal::make_workspace_view(
        impl_->plan, impl_->sram.get(), impl_->sram.bytes());
}

void U16Backend::release_workspace() noexcept
{
    if (!impl_) return;
    impl_->workspace = {};
    impl_->sram.reset();
}

void U16Backend::record_sram(const NmsSramBindings &bindings, void *stream)
{
    if (stream == nullptr) {
        throw std::invalid_argument("rpp_nms_opt U16 SRAM record requires a stream");
    }
    if (bindings.workspace == nullptr ||
        bindings.workspace_bytes < impl_->plan.workspace.total_bytes) {
        throw std::invalid_argument("rpp_nms_opt U16 SRAM workspace is too small");
    }
    const auto workspace = u16_internal::make_workspace_view(
        impl_->plan, bindings.workspace, bindings.workspace_bytes);
    u16_internal::RuntimeBindings runtime{};
    runtime.input = bindings.input;
    runtime.outputs.selected_indices = bindings.selected_indices == nullptr
        ? reinterpret_cast<uint16_t *>(workspace.finalized)
        : static_cast<uint16_t *>(bindings.selected_indices);
    runtime.outputs.num_selected = bindings.num_selected == nullptr
        ? reinterpret_cast<uint32_t *>(workspace.num_selected)
        : bindings.num_selected;
    runtime.outputs.selected_detections = bindings.selected_detections;
    u16_internal::record_sequence(
        impl_->plan, runtime, workspace, impl_->module.get(),
        reinterpret_cast<RPPstream>(stream), impl_->score_threshold,
        impl_->iou_threshold, true);
}

void U16Backend::launch(void *stream)
{
    u16_internal::launch_graph(impl_->graph, stream);
}

void *U16Backend::execution_stream(void *stream) const noexcept
{
    return u16_internal::execution_stream(impl_->graph, stream);
}

NmsDeviceOutputs U16Backend::outputs() const
{
    return {impl_->selected_indices.get(),
            static_cast<const uint32_t *>(impl_->result_packet.get()),
            static_cast<const uint16_t *>(impl_->selected_boxes.get()),
            impl_->plan.selected_detections_bytes == 0U
                ? nullptr
                : reinterpret_cast<const float *>(
                      static_cast<const std::uint8_t *>(impl_->result_packet.get()) +
                      Impl::kResultPacketHeaderBytes),
            NmsIndexType::U16, impl_->plan.output_capacity};
}

rtGraph_t U16Backend::get_graph() const noexcept
{
    return impl_ ? impl_->graph.graph : nullptr;
}

bool U16Backend::is_graph_built() const noexcept
{
    return impl_ && u16_internal::is_graph_built(impl_->graph);
}

void U16Backend::reset_graph() noexcept
{
    if (impl_) u16_internal::destroy_graph(impl_->graph);
}

void U16Backend::reset() noexcept
{
    if (!impl_) return;
    u16_internal::destroy_graph(impl_->graph);
    impl_->selected_indices.reset();
    impl_->selected_boxes.reset();
    impl_->result_packet.reset();
    impl_->sram.reset();
    impl_->module.reset();
    impl_->plan = {};
    impl_->workspace = {};
    impl_->score_threshold = 0U;
    impl_->iou_threshold = 0U;
}
}  // namespace rpp_nms_opt::detail
