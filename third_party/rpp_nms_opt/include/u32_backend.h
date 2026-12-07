#pragma once

#include "rpp_nms_opt.h"
#include "u32_internal.h"

#include <memory>

namespace rpp_nms_opt::detail
{
class U32Backend
{
public:
    ~U32Backend();
    U32Backend(U32Backend &&) noexcept;
    U32Backend &operator=(U32Backend &&) noexcept;
    U32Backend(const U32Backend &) = delete;
    U32Backend &operator=(const U32Backend &) = delete;

    static std::unique_ptr<U32Backend> create(
        const NmsArgs &args,
        const NmsWorkspace &workspace,
        const u32_internal::PreparedPlan &plan);

    void build_graph(const void *input);
    void record(const void *input, void *stream);
    void launch(void *stream);
    void *execution_stream(void *stream) const noexcept;
    NmsDeviceOutputs outputs() const;
    rtGraph_t get_graph() const noexcept;
    bool is_graph_built() const noexcept;
    void reset_graph() noexcept;
    void reset() noexcept;

private:
    U32Backend();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace rpp_nms_opt::detail
