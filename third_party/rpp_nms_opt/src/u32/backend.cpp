#include "u32_backend.h"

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
            throw std::runtime_error("rpp_nms_opt U32 kernel module load failed");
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
                throw std::invalid_argument("rpp_nms_opt U32 external SRAM is smaller than required");
            }
            pointer_ = workspace.sram;
            bytes_ = workspace.sram_bytes;
            return;
        }
        if (rtMallocVirtSram(&pointer_, required_bytes) != rtSuccess) {
            throw std::runtime_error("rpp_nms_opt U32 virtual SRAM allocation failed");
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

class DeviceWorkspace
{
public:
    DeviceWorkspace() = default;
    ~DeviceWorkspace() { reset(); }
    DeviceWorkspace(DeviceWorkspace &&other) noexcept
        : pointer_(std::exchange(other.pointer_, 0U)),
          bytes_(std::exchange(other.bytes_, 0U)),
          owned_(std::exchange(other.owned_, false)) {}
    DeviceWorkspace &operator=(DeviceWorkspace &&other) noexcept
    {
        if (this != &other) {
            reset();
            pointer_ = std::exchange(other.pointer_, 0U);
            bytes_ = std::exchange(other.bytes_, 0U);
            owned_ = std::exchange(other.owned_, false);
        }
        return *this;
    }
    DeviceWorkspace(const DeviceWorkspace &) = delete;
    DeviceWorkspace &operator=(const DeviceWorkspace &) = delete;

    void prepare(const NmsWorkspace &workspace, std::size_t required_bytes)
    {
        reset();
        if (workspace.device != nullptr) {
            if (workspace.device_bytes < required_bytes) {
                throw std::invalid_argument(
                    "rpp_nms_opt U32 external device workspace is smaller than required");
            }
            pointer_ = static_cast<RPPdeviceptr>(reinterpret_cast<uintptr_t>(workspace.device));
            bytes_ = workspace.device_bytes;
            return;
        }
        if (rppMemAlloc(&pointer_, required_bytes) != RPP_SUCCESS) {
            throw std::runtime_error("rpp_nms_opt U32 device workspace allocation failed");
        }
        bytes_ = required_bytes;
        owned_ = true;
    }

    void reset() noexcept
    {
        if (owned_ && pointer_ != 0U) rppMemFree(pointer_);
        pointer_ = 0U;
        bytes_ = 0U;
        owned_ = false;
    }

    void *get() const noexcept { return reinterpret_cast<void *>(pointer_); }
    std::size_t bytes() const noexcept { return bytes_; }

private:
    RPPdeviceptr pointer_ = 0U;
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

struct U32Backend::Impl
{
    static constexpr std::size_t kResultPacketHeaderBytes = sizeof(std::uint32_t);

    u32_internal::PreparedPlan plan{};
    Module module;
    Sram sram;
    DeviceWorkspace device_workspace;
    u32_internal::DeviceWorkspaceView device{};
    DeviceBuffer selected_indices;
    DeviceBuffer selected_boxes;
    DeviceBuffer result_packet;
    u32_internal::GraphState graph{};
    uint16_t score_threshold = 0U;

    ~Impl()
    {
        u32_internal::destroy_graph(graph);
    }

    u32_internal::RuntimeBindings bindings(const void *input) const
    {
        u32_internal::RuntimeBindings result{};
        result.input = input;
        result.outputs.selected_indices =
            static_cast<uint32_t *>(selected_indices.get());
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

U32Backend::U32Backend() : impl_(std::make_unique<Impl>()) {}
U32Backend::~U32Backend() = default;
U32Backend::U32Backend(U32Backend &&) noexcept = default;
U32Backend &U32Backend::operator=(U32Backend &&) noexcept = default;

std::unique_ptr<U32Backend> U32Backend::create(
    const NmsArgs &args,
    const NmsWorkspace &workspace,
    const u32_internal::PreparedPlan &plan)
{
    auto backend = std::unique_ptr<U32Backend>(new U32Backend());
    backend->impl_->plan = plan;
    backend->impl_->score_threshold = float_to_bf16(args.score_threshold);
    backend->impl_->selected_indices.allocate(
        plan.selected_indices_bytes,
        "rpp_nms_opt U32 selected-index allocation failed");
    backend->impl_->selected_boxes.allocate(
        plan.selected_boxes_bytes,
        "rpp_nms_opt U32 selected-box allocation failed");
    backend->impl_->result_packet.allocate(
        U32Backend::Impl::kResultPacketHeaderBytes +
            plan.selected_detections_bytes,
        "rpp_nms_opt U32 result-packet allocation failed");
    backend->impl_->module.load();
    backend->impl_->sram.prepare(workspace, plan.sram_workspace_bytes);
    backend->impl_->device_workspace.prepare(
        workspace, plan.device_workspace.total_bytes);
    backend->impl_->device = u32_internal::make_device_workspace_view(
        plan, backend->impl_->device_workspace.get(),
        backend->impl_->device_workspace.bytes());

    const uint16_t iou_threshold = float_to_bf16(args.iou_threshold);
    if (rppMemcpyHtoD(backend->impl_->device.iou_threshold,
                      &iou_threshold, sizeof(iou_threshold)) != RPP_SUCCESS) {
        throw std::runtime_error("rpp_nms_opt U32 IoU threshold staging failed");
    }
    return backend;
}

void U32Backend::build_graph(const void *input)
{
    const auto bindings = impl_->bindings(input);
    u32_internal::build_graph(
        impl_->graph, impl_->plan, bindings, impl_->device,
        impl_->sram.get(), impl_->sram.bytes(), impl_->module.get(),
        impl_->score_threshold);
}

void U32Backend::record(const void *input, void *stream)
{
    if (stream == nullptr) throw std::invalid_argument("rpp_nms_opt U32 record requires a stream");
    const auto bindings = impl_->bindings(input);
    u32_internal::record_sequence(
        impl_->plan, bindings, impl_->device, impl_->sram.get(),
        impl_->sram.bytes(), impl_->module.get(),
        reinterpret_cast<RPPstream>(stream), impl_->score_threshold);
}

void U32Backend::launch(void *stream)
{
    u32_internal::launch_graph(impl_->graph, stream);
}

void *U32Backend::execution_stream(void *stream) const noexcept
{
    return u32_internal::execution_stream(impl_->graph, stream);
}

NmsDeviceOutputs U32Backend::outputs() const
{
    return {impl_->selected_indices.get(),
            static_cast<const uint32_t *>(impl_->result_packet.get()),
            static_cast<const uint16_t *>(impl_->selected_boxes.get()),
            impl_->plan.selected_detections_bytes == 0U
                ? nullptr
                : reinterpret_cast<const float *>(
                      static_cast<const std::uint8_t *>(impl_->result_packet.get()) +
                      Impl::kResultPacketHeaderBytes),
            NmsIndexType::U32, impl_->plan.candidate_count};
}

rtGraph_t U32Backend::get_graph() const noexcept
{
    return impl_ ? impl_->graph.graph : nullptr;
}

bool U32Backend::is_graph_built() const noexcept
{
    return impl_ && u32_internal::is_graph_built(impl_->graph);
}

void U32Backend::reset_graph() noexcept
{
    if (impl_) u32_internal::destroy_graph(impl_->graph);
}

void U32Backend::reset() noexcept
{
    if (!impl_) return;
    u32_internal::destroy_graph(impl_->graph);
    impl_->selected_indices.reset();
    impl_->selected_boxes.reset();
    impl_->result_packet.reset();
    impl_->device_workspace.reset();
    impl_->sram.reset();
    impl_->module.reset();
    impl_->plan = {};
    impl_->device = {};
    impl_->score_threshold = 0U;
}
}  // namespace rpp_nms_opt::detail
