#include "u32_backend.h"

#include <dlfcn.h>
#include <unistd.h>

#include <cstring>
#include <rpp_drv_api.h>
#include <stdexcept>
#include <string>
#include <utility>

namespace yolov8_rpp_nms::detail
{
namespace
{
/// Encode an FP32 value in the BF16 representation used by device thresholds.
uint16_t float_to_bf16(float value)
{
    uint32_t bits = 0U;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16U);
}

/// Locate the project NMS kernel module beside its loaded shared library.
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
        directory + "/yolov8_rpp_nms_kernel.o",
    };
    for (const auto &candidate : candidates) {
        if (access(candidate.c_str(), R_OK) == 0) return candidate;
    }
    return {};
}

class Module
{
public:
    /// Create empty owned runtime state for later configuration and execution.
    Module() = default;
    /// Release the resources owned by this Module object.
    ~Module() { reset(); }
    /// Create empty owned runtime state for later configuration and execution.
    Module(Module &&other) noexcept : value_(std::exchange(other.value_, nullptr)) {}
    /// Transfer resource ownership during move assignment without duplicating runtime handles.
    Module &operator=(Module &&other) noexcept
    {
        if (this != &other) {
            reset();
            value_ = std::exchange(other.value_, nullptr);
        }
        return *this;
    }
    /// Disallow copying this object because it owns runtime state or resource handles.
    Module(const Module &) = delete;
    /// Disallow copying this object because it owns runtime state or resource handles.
    Module &operator=(const Module &) = delete;

    /// Load the isolated project NMS kernel module through the driver.
    void load()
    {
        const std::string path = kernel_object_path();
        if (path.empty() || rppModuleLoad(&value_, path.c_str()) != RPP_SUCCESS) {
            throw std::runtime_error("yolov8_rpp_nms U32 kernel module load failed");
        }
    }

    /// Release owned state and return this object to its uninitialized configuration.
    void reset() noexcept
    {
        if (value_ != nullptr) rppModuleUnload(value_);
        value_ = nullptr;
    }

    /// Borrow the resource handle without transferring ownership.
    RPPmodule get() const noexcept { return value_; }

private:
    RPPmodule value_ = nullptr;
};

class Sram
{
public:
    /// Initialize the owned buffer and allocate the requested memory domain when needed.
    Sram() = default;
    /// Release the resources owned by this Sram object.
    ~Sram() { reset(); }
    /// Initialize the owned buffer and allocate the requested memory domain when needed.
    Sram(Sram &&other) noexcept
        : pointer_(std::exchange(other.pointer_, nullptr)),
          bytes_(std::exchange(other.bytes_, 0U)),
          owned_(std::exchange(other.owned_, false)) {}
    /// Transfer resource ownership during move assignment without duplicating runtime handles.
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
    /// Disallow copying this object because it owns runtime state or resource handles.
    Sram(const Sram &) = delete;
    /// Disallow copying this object because it owns runtime state or resource handles.
    Sram &operator=(const Sram &) = delete;

    /// Allocate the planned workspace and initialize its backend bindings.
    void prepare(const NmsWorkspace &workspace, std::size_t required_bytes)
    {
        reset();
        if (workspace.sram != nullptr) {
            if (workspace.sram_bytes < required_bytes) {
                throw std::invalid_argument("yolov8_rpp_nms U32 external SRAM is smaller than required");
            }
            pointer_ = workspace.sram;
            bytes_ = workspace.sram_bytes;
            return;
        }
        if (rtMallocVirtSram(&pointer_, required_bytes) != rtSuccess) {
            throw std::runtime_error("yolov8_rpp_nms U32 virtual SRAM allocation failed");
        }
        bytes_ = required_bytes;
        owned_ = true;
    }

    /// Release owned state and return this object to its uninitialized configuration.
    void reset() noexcept
    {
        if (owned_ && pointer_ != nullptr) rtFreeVirtSram(pointer_);
        pointer_ = nullptr;
        bytes_ = 0U;
        owned_ = false;
    }

    /// Borrow the resource handle without transferring ownership.
    void *get() const noexcept { return pointer_; }
    /// Return the byte width or allocated byte count of the configured storage.
    std::size_t bytes() const noexcept { return bytes_; }

private:
    void *pointer_ = nullptr;
    std::size_t bytes_ = 0U;
    bool owned_ = false;
};

class DeviceWorkspace
{
public:
    /// Initialize the owned buffer and allocate the requested memory domain when needed.
    DeviceWorkspace() = default;
    /// Release the resources owned by this DeviceWorkspace object.
    ~DeviceWorkspace() { reset(); }
    /// Initialize the owned buffer and allocate the requested memory domain when needed.
    DeviceWorkspace(DeviceWorkspace &&other) noexcept
        : pointer_(std::exchange(other.pointer_, 0U)),
          bytes_(std::exchange(other.bytes_, 0U)),
          owned_(std::exchange(other.owned_, false)) {}
    /// Transfer resource ownership during move assignment without duplicating runtime handles.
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
    /// Disallow copying this object because it owns runtime state or resource handles.
    DeviceWorkspace(const DeviceWorkspace &) = delete;
    /// Disallow copying this object because it owns runtime state or resource handles.
    DeviceWorkspace &operator=(const DeviceWorkspace &) = delete;

    /// Allocate the planned workspace and initialize its backend bindings.
    void prepare(const NmsWorkspace &workspace, std::size_t required_bytes)
    {
        reset();
        if (workspace.device != nullptr) {
            if (workspace.device_bytes < required_bytes) {
                throw std::invalid_argument(
                    "yolov8_rpp_nms U32 external device workspace is smaller than required");
            }
            pointer_ = static_cast<RPPdeviceptr>(reinterpret_cast<uintptr_t>(workspace.device));
            bytes_ = workspace.device_bytes;
            return;
        }
        if (rppMemAlloc(&pointer_, required_bytes) != RPP_SUCCESS) {
            throw std::runtime_error("yolov8_rpp_nms U32 device workspace allocation failed");
        }
        bytes_ = required_bytes;
        owned_ = true;
    }

    /// Release owned state and return this object to its uninitialized configuration.
    void reset() noexcept
    {
        if (owned_ && pointer_ != 0U) rppMemFree(pointer_);
        pointer_ = 0U;
        bytes_ = 0U;
        owned_ = false;
    }

    /// Borrow the resource handle without transferring ownership.
    void *get() const noexcept { return reinterpret_cast<void *>(pointer_); }
    /// Return the byte width or allocated byte count of the configured storage.
    std::size_t bytes() const noexcept { return bytes_; }

private:
    RPPdeviceptr pointer_ = 0U;
    std::size_t bytes_ = 0U;
    bool owned_ = false;
};

class DeviceBuffer
{
public:
    /// Initialize the owned buffer and allocate the requested memory domain when needed.
    DeviceBuffer() = default;
    /// Release the resources owned by this DeviceBuffer object.
    ~DeviceBuffer() { reset(); }
    /// Initialize the owned buffer and allocate the requested memory domain when needed.
    DeviceBuffer(DeviceBuffer &&other) noexcept
        : pointer_(std::exchange(other.pointer_, 0U)) {}
    /// Transfer resource ownership during move assignment without duplicating runtime handles.
    DeviceBuffer &operator=(DeviceBuffer &&other) noexcept
    {
        if (this != &other) {
            reset();
            pointer_ = std::exchange(other.pointer_, 0U);
        }
        return *this;
    }
    /// Disallow copying this object because it owns runtime state or resource handles.
    DeviceBuffer(const DeviceBuffer &) = delete;
    /// Disallow copying this object because it owns runtime state or resource handles.
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    /// Allocate or replace the storage owned by this buffer wrapper.
    void allocate(std::size_t bytes, const char *message)
    {
        if (bytes == 0U) return;
        RPPdeviceptr next = 0U;
        if (rppMemAlloc(&next, bytes) != RPP_SUCCESS) throw std::runtime_error(message);
        reset();
        pointer_ = next;
    }

    /// Release owned state and return this object to its uninitialized configuration.
    void reset() noexcept
    {
        if (pointer_ != 0U) rppMemFree(pointer_);
        pointer_ = 0U;
    }

    /// Borrow the resource handle without transferring ownership.
    void *get() const noexcept { return reinterpret_cast<void *>(pointer_); }

private:
    RPPdeviceptr pointer_ = 0U;
};
}  // namespace

struct U32Backend::Impl
{
    u32_internal::PreparedPlan plan{};
    Module module;
    Sram sram;
    DeviceWorkspace device_workspace;
    u32_internal::DeviceWorkspaceView device{};
    DeviceBuffer selected_indices;
    DeviceBuffer num_selected;
    DeviceBuffer selected_boxes;
    DeviceBuffer selected_detections;
    u32_internal::GraphState graph{};
    uint16_t score_threshold = 0U;

    /// Release the resources owned by this Impl object.
    ~Impl()
    {
        u32_internal::destroy_graph(graph);
    }

    /// Assemble kernel bindings from the prepared plan and allocated workspaces.
    u32_internal::RuntimeBindings bindings(const void *input) const
    {
        u32_internal::RuntimeBindings result{};
        result.input = input;
        result.outputs.selected_indices =
            static_cast<uint32_t *>(selected_indices.get());
        result.outputs.num_selected =
            static_cast<uint32_t *>(num_selected.get());
        result.outputs.selected_boxes =
            static_cast<uint16_t *>(selected_boxes.get());
        result.outputs.selected_detections =
            static_cast<float *>(selected_detections.get());
        return result;
    }
};

/// Create empty owned runtime state for later configuration and execution.
U32Backend::U32Backend() : impl_(std::make_unique<Impl>()) {}
/// Release the resources owned by this U32Backend object.
U32Backend::~U32Backend() = default;
/// Create empty owned runtime state for later configuration and execution.
U32Backend::U32Backend(U32Backend &&) noexcept = default;
/// Transfer resource ownership during move assignment without duplicating runtime handles.
U32Backend &U32Backend::operator=(U32Backend &&) noexcept = default;

/// Create the backend resources for the supplied prepared plan.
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
        "yolov8_rpp_nms U32 selected-index allocation failed");
    backend->impl_->num_selected.allocate(
        plan.selected_count_bytes,
        "yolov8_rpp_nms U32 selected-count allocation failed");
    backend->impl_->selected_boxes.allocate(
        plan.selected_boxes_bytes,
        "yolov8_rpp_nms U32 selected-box allocation failed");
    backend->impl_->selected_detections.allocate(
        plan.selected_detections_bytes,
        "yolov8_rpp_nms U32 selected-detection allocation failed");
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
        throw std::runtime_error("yolov8_rpp_nms U32 IoU threshold staging failed");
    }
    return backend;
}

/// Capture and instantiate the backend NMS sequence for the bound input address.
void U32Backend::build_graph(const void *input)
{
    const auto bindings = impl_->bindings(input);
    u32_internal::build_graph(
        impl_->graph, impl_->plan, bindings, impl_->device,
        impl_->sram.get(), impl_->sram.bytes(), impl_->module.get(),
        impl_->score_threshold);
}

/// Append device NMS work to a caller-owned stream without synchronizing it.
void U32Backend::record(const void *input, void *stream)
{
    if (stream == nullptr) throw std::invalid_argument("yolov8_rpp_nms U32 record requires a stream");
    const auto bindings = impl_->bindings(input);
    u32_internal::record_sequence(
        impl_->plan, bindings, impl_->device, impl_->sram.get(),
        impl_->sram.bytes(), impl_->module.get(),
        reinterpret_cast<RPPstream>(stream), impl_->score_threshold);
}

/// Submit the configured NMS graph or trace window on its execution stream.
void U32Backend::launch(void *stream)
{
    u32_internal::launch_graph(impl_->graph, stream);
}

/// Return the execution stream owned by the captured graph.
void *U32Backend::execution_stream(void *stream) const noexcept
{
    return u32_internal::execution_stream(impl_->graph, stream);
}

/// Download configured NMS outputs and wait for their Host-visible completion.
NmsDeviceOutputs U32Backend::outputs() const
{
    return {impl_->selected_indices.get(),
            static_cast<const uint32_t *>(impl_->num_selected.get()),
            static_cast<const uint16_t *>(impl_->selected_boxes.get()),
            static_cast<const float *>(impl_->selected_detections.get()),
            NmsIndexType::U32, impl_->plan.candidate_count};
}

/// Return the backend graph handle for integration with driver graph execution.
rtGraph_t U32Backend::get_graph() const noexcept
{
    return impl_ ? impl_->graph.graph : nullptr;
}

/// Report whether a backend graph is currently instantiated.
bool U32Backend::is_graph_built() const noexcept
{
    return impl_ && u32_internal::is_graph_built(impl_->graph);
}

/// Discard captured execution state while preserving the configured backend plan.
void U32Backend::reset_graph() noexcept
{
    if (impl_) u32_internal::destroy_graph(impl_->graph);
}

/// Release owned state and return this object to its uninitialized configuration.
void U32Backend::reset() noexcept
{
    if (!impl_) return;
    u32_internal::destroy_graph(impl_->graph);
    impl_->selected_indices.reset();
    impl_->num_selected.reset();
    impl_->selected_boxes.reset();
    impl_->selected_detections.reset();
    impl_->device_workspace.reset();
    impl_->sram.reset();
    impl_->module.reset();
    impl_->plan = {};
    impl_->device = {};
    impl_->score_threshold = 0U;
}
}  // namespace yolov8_rpp_nms::detail
