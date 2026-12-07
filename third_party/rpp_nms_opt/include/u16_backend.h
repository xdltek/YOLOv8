#pragma once

#include "rpp_nms_opt.h"
#include "u16_internal.h"

#include <memory>

namespace rpp_nms_opt::detail
{
class U16Backend
{
public:
    ~U16Backend();
    U16Backend(U16Backend &&) noexcept;
    U16Backend &operator=(U16Backend &&) noexcept;
    U16Backend(const U16Backend &) = delete;
    U16Backend &operator=(const U16Backend &) = delete;

    static std::unique_ptr<U16Backend> create(
        const NmsArgs &args,
        const NmsWorkspace &workspace,
        const u16_internal::PreparedPlan &plan);
    static std::unique_ptr<U16Backend> create_recorder(
        const NmsArgs &args,
        const u16_internal::PreparedPlan &plan);

    void build_graph(const void *input);
    void record(const void *input, void *stream);
    void acquire_workspace(const NmsWorkspace &workspace);
    void release_workspace() noexcept;
    void record_sram(const NmsSramBindings &bindings, void *stream);
    void launch(void *stream);
    void *execution_stream(void *stream) const noexcept;
    NmsDeviceOutputs outputs() const;
    rtGraph_t get_graph() const noexcept;
    bool is_graph_built() const noexcept;
    void reset_graph() noexcept;
    void reset() noexcept;

private:
    U16Backend();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace rpp_nms_opt::detail
