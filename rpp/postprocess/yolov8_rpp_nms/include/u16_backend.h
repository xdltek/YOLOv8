#pragma once

#include "yolov8_rpp_nms.h"
#include "u16_internal.h"

#include <memory>

namespace yolov8_rpp_nms::detail
{
class U16Backend
{
public:
    /// Release the resources owned by this U16Backend object.
    ~U16Backend();
    /// Create empty owned runtime state for later configuration and execution.
    U16Backend(U16Backend &&) noexcept;
    /// Transfer resource ownership during move assignment without duplicating runtime handles.
    U16Backend &operator=(U16Backend &&) noexcept;
    /// Disallow copying this object because it owns runtime state or resource handles.
    U16Backend(const U16Backend &) = delete;
    /// Disallow copying this object because it owns runtime state or resource handles.
    U16Backend &operator=(const U16Backend &) = delete;

    /// Create the backend resources for the supplied prepared plan.
    static std::unique_ptr<U16Backend> create(
        const NmsArgs &args,
        const NmsWorkspace &workspace,
        const u16_internal::PreparedPlan &plan);

    /// Capture and instantiate the backend NMS sequence for the bound input address.
    void build_graph(const void *input);
    /// Append device NMS work to a caller-owned stream without synchronizing it.
    void record(const void *input, void *stream);
    /// Submit the configured NMS graph or trace window on its execution stream.
    void launch(void *stream);
    /// Return the execution stream owned by the captured graph.
    void *execution_stream(void *stream) const noexcept;
    /// Download configured NMS outputs and wait for their Host-visible completion.
    NmsDeviceOutputs outputs() const;
    /// Return the backend graph handle for integration with driver graph execution.
    rtGraph_t get_graph() const noexcept;
    /// Report whether a backend graph is currently instantiated.
    bool is_graph_built() const noexcept;
    /// Discard captured execution state while preserving the configured backend plan.
    void reset_graph() noexcept;
    /// Release owned state and return this object to its uninitialized configuration.
    void reset() noexcept;

private:
    /// Create empty owned runtime state for later configuration and execution.
    U16Backend();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace yolov8_rpp_nms::detail
