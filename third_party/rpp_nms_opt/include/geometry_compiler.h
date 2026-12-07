#pragma once

#include "rpp_nms_opt.h"
#include "u16_internal.h"
#include "u32_internal.h"

#include <cstdint>
#include <variant>

namespace rpp_nms_opt::detail
{
enum class GeometryBackend : uint8_t
{
    U16,
    U32,
};

enum class GeometrySource : uint8_t
{
    Manual,
    Explicit,
    ExactProfile,
    CompatibleProfile,
    Generated,
};

struct Geometry
{
    uint16_t input_row = 0U;
    uint16_t block_x = 0U;
    uint16_t block_y = 0U;
};

struct GeometrySelection
{
    GeometryBackend backend = GeometryBackend::U16;
    GeometrySource source = GeometrySource::Generated;
    Geometry geometry{};
    uint32_t profile_id = 0U;
    NmsExperienceMatch experience_match = NmsExperienceMatch::None;
    std::variant<u16_internal::PreparedPlan, u32_internal::PreparedPlan> prepared_plan{};
    NmsPlan public_plan{};
};

NmsArgs resolve_model_layout(const NmsArgs &args);
GeometrySelection compile_geometry(const NmsArgs &args,
                                   const NmsWorkspace &workspace);
}  // namespace rpp_nms_opt::detail
