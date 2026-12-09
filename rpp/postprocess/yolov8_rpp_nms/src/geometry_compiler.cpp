#include "geometry_compiler.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace yolov8_rpp_nms::detail
{
namespace
{
struct GeometryProfile
{
    uint32_t id;
    NmsModelFamily family;
    NmsCandidateOrder candidate_order;
    uint32_t N;
    NmsGeometryPolicy policy;
    uint16_t logical_n;
    Geometry geometry;
    uint16_t physical_n;
};

constexpr uint32_t kGeometryCompilerVersion = 2U;
constexpr uint32_t kExperienceRegistryVersion = 4U;
constexpr std::array<GeometryProfile, 16> kProfiles{{
#include "geometry_profiles.inc"
}};

struct GeometrySeed
{
    Geometry geometry{};
    GeometrySource source = GeometrySource::Generated;
    uint32_t profile_id = 0U;
    NmsExperienceMatch experience_match = NmsExperienceMatch::None;
    uint16_t expected_logical_n = 0U;
    uint16_t expected_physical_n = 0U;
};

struct GeometryScore
{
    uint8_t target_band_penalty = 0U;
    uint8_t profile_penalty = 0U;
    uint16_t logical_n_rank = 0U;
    uint16_t grouping_penalty = 0U;
    uint32_t padding_ppm = 0U;
    uint16_t physical_n = 0U;
    std::size_t sram_bytes = 0U;
    std::size_t device_bytes = 0U;
    uint32_t launch_complexity = 0U;
    Geometry geometry{};

    /// Build a stable key from the fields that determine equivalence.
    auto key() const
    {
        return std::tie(target_band_penalty, profile_penalty, logical_n_rank,
                        grouping_penalty, padding_ppm, physical_n, sram_bytes,
                        device_bytes, launch_complexity,
                        geometry.input_row, geometry.block_x, geometry.block_y);
    }
};

struct Evaluation
{
    GeometrySelection selection{};
    GeometryScore score{};
};

struct CacheEntry
{
    NmsArgs args{};
    std::size_t available_sram_bytes = 0U;
    std::size_t available_device_bytes = 0U;
    GeometrySelection selection{};
};

/// Return the process-wide mutex protecting the geometry-plan cache.
std::mutex &cache_mutex()
{
    static std::mutex value;
    return value;
}

/// Return the process-wide cache of resolved NMS geometry plans.
std::vector<CacheEntry> &plan_cache()
{
    static std::vector<CacheEntry> value;
    return value;
}

/// Choose the U16 or U32 index backend for the requested model extent.
GeometryBackend resolve_backend(const NmsArgs &args)
{
    switch (args.index_type) {
    case NmsIndexType::U16: return GeometryBackend::U16;
    case NmsIndexType::U32: return GeometryBackend::U32;
    case NmsIndexType::Auto:
        return args.model.N <= std::numeric_limits<uint16_t>::max()
            ? GeometryBackend::U16 : GeometryBackend::U32;
    }
    throw std::invalid_argument("unsupported NMS index type");
}

/// Divide an element count into complete blocks, rounding the quotient upward.
uint32_t ceil_div(uint32_t value, uint32_t divisor)
{
    if (divisor == 0U) throw std::invalid_argument("geometry divisor is zero");
    return value / divisor + static_cast<uint32_t>(value % divisor != 0U);
}

/// Resolve the SRAM budget available to geometry planning.
std::size_t available_sram_bytes(const NmsWorkspace &workspace)
{
    return workspace.sram == nullptr
        ? u16_internal::kVirtualSramBytes : workspace.sram_bytes;
}

/// Resolve the device-DDR budget available to geometry planning.
std::size_t available_device_bytes(const NmsWorkspace &workspace)
{
    return workspace.device == nullptr ? 0U : workspace.device_bytes;
}

/// Compare all geometry-affecting fields before reusing a cached plan.
bool same_compile_request(const NmsArgs &left,
                          const NmsArgs &right)
{
    return left.model.N == right.model.N &&
        left.model.row_stride == right.model.row_stride &&
        left.model.num_classes == right.model.num_classes &&
        left.model.box_offset == right.model.box_offset &&
        left.model.confidence_offset == right.model.confidence_offset &&
        left.model.class_offset == right.model.class_offset &&
        left.model.has_box_confidence == right.model.has_box_confidence &&
        left.model.output_layout == right.model.output_layout &&
        left.hints.family == right.hints.family &&
        left.hints.candidate_order == right.hints.candidate_order &&
        left.hints.input_width == right.hints.input_width &&
        left.hints.input_height == right.hints.input_height &&
        left.geometry.policy == right.geometry.policy &&
        left.geometry.bucket_input_row == right.geometry.bucket_input_row &&
        left.geometry.bucket_block_dim_x == right.geometry.bucket_block_dim_x &&
        left.geometry.bucket_block_dim_y == right.geometry.bucket_block_dim_y &&
        left.data_type == right.data_type &&
        left.index_type == right.index_type &&
        left.iou_matrix_format == right.iou_matrix_format &&
        left.output_capacity == right.output_capacity &&
        left.class_agnostic == right.class_agnostic &&
        left.output_format == right.output_format;
}

/// Choose the power-of-two reduction extent covering the logical count.
uint16_t next_power_of_two(uint16_t value)
{
    uint32_t result = 1U;
    while (result < value) result <<= 1U;
    if (result >= 8192U) throw std::invalid_argument("physical sort N is unsupported");
    return static_cast<uint16_t>(result);
}

/// Resolve automatic policy selection into a concrete geometry policy.
NmsGeometryPolicy resolved_policy(NmsGeometryPolicy policy)
{
    return policy == NmsGeometryPolicy::Auto ? NmsGeometryPolicy::Balanced : policy;
}

/// Choose the candidate-count band preferred by the geometry policy.
std::pair<uint16_t, uint16_t> target_band(NmsGeometryPolicy policy)
{
    switch (resolved_policy(policy)) {
    case NmsGeometryPolicy::Performance: return {768U, 1280U};
    case NmsGeometryPolicy::Balanced: return {1536U, 2560U};
    case NmsGeometryPolicy::Accuracy: return {3072U, 4096U};
    case NmsGeometryPolicy::Manual: return {128U, 4096U};
    case NmsGeometryPolicy::Auto: break;
    }
    return {128U, 4096U};
}

/// Derive the target candidate count from policy and model hints.
uint16_t geometry_target(NmsGeometryPolicy policy)
{
    switch (resolved_policy(policy)) {
    case NmsGeometryPolicy::Performance: return 1024U;
    case NmsGeometryPolicy::Balanced: return 2048U;
    case NmsGeometryPolicy::Accuracy: return 4096U;
    case NmsGeometryPolicy::Manual: return 0U;
    case NmsGeometryPolicy::Auto: break;
    }
    return 0U;
}

/// Rank a logical candidate extent against the preferred target geometry.
uint16_t logical_n_rank(NmsGeometryPolicy policy, uint16_t logical_n)
{
    switch (resolved_policy(policy)) {
    case NmsGeometryPolicy::Accuracy:
        return static_cast<uint16_t>(4096U - logical_n);
    case NmsGeometryPolicy::Performance: {
        const uint16_t distance = static_cast<uint16_t>(
            logical_n > 1024U ? logical_n - 1024U : 1024U - logical_n);
        return static_cast<uint16_t>(distance * 2U + (logical_n > 1024U ? 1U : 0U));
    }
    case NmsGeometryPolicy::Balanced: {
        const uint16_t distance = static_cast<uint16_t>(
            logical_n > 2048U ? logical_n - 2048U : 2048U - logical_n);
        return static_cast<uint16_t>(distance * 2U + (logical_n > 2048U ? 1U : 0U));
    }
    case NmsGeometryPolicy::Manual:
    case NmsGeometryPolicy::Auto:
        return 0U;
    }
    return 0U;
}

/// Normalize the model-family hint used for geometry profile lookup.
NmsModelFamily canonical_family(NmsModelFamily family)
{
    switch (family) {
    case NmsModelFamily::YoloV7:
        return NmsModelFamily::YoloV5;
    case NmsModelFamily::YoloV10:
    case NmsModelFamily::YoloV11:
    case NmsModelFamily::YoloV12:
        return NmsModelFamily::YoloV8;
    case NmsModelFamily::Auto:
    case NmsModelFamily::YoloV5:
    case NmsModelFamily::YoloV8:
    case NmsModelFamily::GenericYolo:
        return family;
    }
    return family;
}

/// Classify how closely a stored geometry profile matches the requested model.
NmsExperienceMatch profile_match(const GeometryProfile &profile,
                                 const NmsModelHints &hints)
{
    const bool family_exact = canonical_family(hints.family) == profile.family;
    const bool order_exact = hints.candidate_order == profile.candidate_order;
    if (family_exact && order_exact) return NmsExperienceMatch::Exact;
    if ((hints.family == NmsModelFamily::Auto || family_exact) &&
        (hints.candidate_order == NmsCandidateOrder::Unknown || order_exact)) {
        return NmsExperienceMatch::Compatible;
    }
    if (family_exact || order_exact) return NmsExperienceMatch::Hint;
    return NmsExperienceMatch::Compatible;
}

/// Score the mismatch between a profile and the requested geometry hints.
uint8_t profile_penalty(const GeometrySeed &seed)
{
    if (seed.source == GeometrySource::Manual ||
        seed.source == GeometrySource::Explicit) {
        return 0U;
    }
    switch (seed.experience_match) {
    case NmsExperienceMatch::Exact: return 0U;
    case NmsExperienceMatch::Compatible: return 1U;
    case NmsExperienceMatch::Hint: return 2U;
    case NmsExperienceMatch::None: return 3U;
    }
    return 3U;
}

/// Reject unsupported model or geometry arguments before backend planning.
void validate_request(const NmsArgs &args, const NmsWorkspace &workspace)
{
    switch (args.output_format) {
    case NmsOutputFormat::Finalize:
    case NmsOutputFormat::Box:
    case NmsOutputFormat::BoxScores:
        break;
    default:
        throw std::invalid_argument("yolov8_rpp_nms::Nms has an unsupported output format");
    }
    if (args.model.output_layout != NmsOutputLayout::RowMajor) {
        throw std::invalid_argument(
            "yolov8_rpp_nms::Nms currently requires upstream row-major output normalization");
    }
    if (args.model.N == 0U || args.model.num_classes == 0U ||
        args.model.box_offset != 0U) {
        throw std::invalid_argument(
            "yolov8_rpp_nms::Nms requires the current contiguous YOLO row layout");
    }
    const bool any_geometry = args.geometry.bucket_input_row != 0U ||
        args.geometry.bucket_block_dim_x != 0U ||
        args.geometry.bucket_block_dim_y != 0U;
    const bool full_geometry = args.geometry.bucket_input_row != 0U &&
        args.geometry.bucket_block_dim_x != 0U &&
        args.geometry.bucket_block_dim_y != 0U;
    if (any_geometry != full_geometry ||
        (args.geometry.policy == NmsGeometryPolicy::Manual && !full_geometry)) {
        throw std::invalid_argument(
            "yolov8_rpp_nms::Nms manual geometry requires row, block X, and block Y");
    }
    if (workspace.sram != nullptr && workspace.sram_bytes == 0U) {
        throw std::invalid_argument("yolov8_rpp_nms external SRAM has zero capacity");
    }
    if (workspace.device != nullptr && workspace.device_bytes == 0U) {
        throw std::invalid_argument("yolov8_rpp_nms external device workspace has zero capacity");
    }
}

/// Translate the normalized model and geometry request into a U16 backend configuration.
u16_internal::RequestedConfig make_u16_config(const NmsArgs &args,
                                               const Geometry &geometry)
{
    u16_internal::RequestedConfig config{};
    config.N = args.model.N;
    config.row_stride = args.model.row_stride;
    config.num_classes = args.model.num_classes;
    config.class_offset = args.model.class_offset;
    config.bucket_input_row = geometry.input_row;
    config.bucket_block_dim_x = geometry.block_x;
    config.bucket_block_dim_y = geometry.block_y;
    config.input_is_fp32 = args.data_type == NmsDataType::Float32;
    config.has_box_confidence = args.model.has_box_confidence;
    config.class_agnostic = args.class_agnostic;
    config.output_format = args.output_format;
    config.iou_matrix_format = args.iou_matrix_format;
    return config;
}

/// Translate the normalized model and geometry request into a U32 backend configuration.
u32_internal::RequestedConfig make_u32_config(const NmsArgs &args,
                                               const Geometry &geometry)
{
    u32_internal::RequestedConfig config{};
    config.N = args.model.N;
    config.row_stride = args.model.row_stride;
    config.num_classes = args.model.num_classes;
    config.class_offset = args.model.class_offset;
    config.bucket_input_row = geometry.input_row;
    config.bucket_block_dim_x = geometry.block_x;
    config.bucket_block_dim_y = geometry.block_y;
    config.input_is_fp32 = args.data_type == NmsDataType::Float32;
    config.has_box_confidence = args.model.has_box_confidence;
    config.class_agnostic = args.class_agnostic;
    config.output_format = args.output_format;
    config.iou_matrix_format = args.iou_matrix_format;
    return config;
}

/// Score candidate grouping against the requested layout and policy.
uint16_t grouping_penalty(const GeometrySeed &seed)
{
    if (seed.source != GeometrySource::Generated) return 0U;
    if (seed.geometry.block_y == 1U) return 1U;
    return static_cast<uint16_t>(2U + std::min<uint32_t>(seed.geometry.block_y - 1U, 1024U));
}

/// Combine candidate, workspace and geometry costs for plan ranking.
GeometryScore make_score(const NmsArgs &args,
                          const GeometrySeed &seed,
                          uint16_t logical_n,
                         uint16_t physical_n,
                         uint32_t padded_n,
                         std::size_t sram_bytes,
                         std::size_t device_bytes,
                         uint32_t launch_complexity)
{
    const auto band = target_band(args.geometry.policy);
    GeometryScore score{};
    score.target_band_penalty = args.geometry.policy == NmsGeometryPolicy::Manual ||
        (logical_n >= band.first && logical_n <= band.second) ? 0U : 1U;
    score.profile_penalty = profile_penalty(seed);
    score.logical_n_rank = logical_n_rank(args.geometry.policy, logical_n);
    score.grouping_penalty = grouping_penalty(seed);
    const uint64_t padding = padded_n - args.model.N;
    score.padding_ppm = static_cast<uint32_t>(
        std::min<uint64_t>(padding * 1000000ULL / args.model.N,
                           std::numeric_limits<uint32_t>::max()));
    score.physical_n = physical_n;
    score.sram_bytes = sram_bytes;
    score.device_bytes = device_bytes;
    score.launch_complexity = launch_complexity;
    score.geometry = seed.geometry;
    return score;
}

/// Order candidate plans using the deterministic geometry score.
bool better(const Evaluation &left, const Evaluation &right)
{
    return left.score.key() < right.score.key();
}

/// Evaluate a legal U16 candidate geometry and its workspace costs.
std::optional<Evaluation> evaluate_u16(const NmsArgs &args,
                                       const NmsWorkspace &workspace,
                                       const GeometrySeed &seed)
{
    if (resolve_backend(args) != GeometryBackend::U16) return std::nullopt;
    try {
        const std::size_t available_sram = workspace.sram == nullptr
            ? u16_internal::kVirtualSramBytes : workspace.sram_bytes;
        auto plan = u16_internal::evaluate_plan(
            make_u16_config(args, seed.geometry), available_sram);
        if ((args.output_capacity != 0U && args.output_capacity < plan.candidate_count) ||
            (seed.expected_logical_n != 0U &&
             seed.expected_logical_n != plan.candidate_count) ||
            (seed.expected_physical_n != 0U &&
             seed.expected_physical_n != plan.physical_N)) {
            return std::nullopt;
        }
        const uint32_t output_complexity = plan.config.output_format == NmsOutputFormat::Box
            ? 5U : (plan.config.output_format == NmsOutputFormat::BoxScores ? 2U : 0U);
        const uint32_t launch_complexity = 16U +
            static_cast<uint32_t>(u16_internal::packed_iou_strips(plan.candidate_count).size()) * 2U +
            (plan.config.input_is_fp32 ? 1U : 0U) + output_complexity;
        Evaluation result{};
        result.selection.backend = GeometryBackend::U16;
        result.selection.source = seed.source;
        result.selection.geometry = seed.geometry;
        result.selection.profile_id = seed.profile_id;
        result.selection.experience_match = seed.experience_match;
        result.score = make_score(args, seed,
                                  plan.candidate_count, plan.physical_N, plan.padded_N,
                                  plan.workspace.total_bytes, 0U, launch_complexity);
        result.selection.prepared_plan = std::move(plan);
        return result;
    } catch (const std::invalid_argument &) {
        return std::nullopt;
    } catch (const std::overflow_error &) {
        return std::nullopt;
    }
}

/// Evaluate a legal U32 candidate geometry and its workspace costs.
std::optional<Evaluation> evaluate_u32(const NmsArgs &args,
                                       const NmsWorkspace &workspace,
                                       const GeometrySeed &seed)
{
    if (resolve_backend(args) != GeometryBackend::U32) return std::nullopt;
    try {
        const std::size_t available_sram = workspace.sram == nullptr
            ? u32_internal::kVirtualSramBytes : workspace.sram_bytes;
        auto plan = u32_internal::evaluate_plan(
            make_u32_config(args, seed.geometry), available_sram);
        if ((workspace.device != nullptr &&
             workspace.device_bytes < plan.device_workspace.total_bytes) ||
            (args.output_capacity != 0U && args.output_capacity < plan.candidate_count) ||
            (seed.expected_logical_n != 0U &&
             seed.expected_logical_n != plan.candidate_count) ||
            (seed.expected_physical_n != 0U &&
             seed.expected_physical_n != plan.physical_N)) {
            return std::nullopt;
        }
        const uint32_t output_complexity = plan.config.output_format == NmsOutputFormat::Box
            ? 5U : (plan.config.output_format == NmsOutputFormat::BoxScores ? 2U : 0U);
        const uint32_t launch_complexity = 12U +
            static_cast<uint32_t>(plan.macros.size()) * 14U +
            static_cast<uint32_t>(plan.iou_strips.size()) * 2U +
            output_complexity;
        Evaluation result{};
        result.selection.backend = GeometryBackend::U32;
        result.selection.source = seed.source;
        result.selection.geometry = seed.geometry;
        result.selection.profile_id = seed.profile_id;
        result.selection.experience_match = seed.experience_match;
        result.score = make_score(args, seed,
                                  plan.candidate_count, plan.physical_N, plan.padded_N,
                                  plan.sram_workspace_bytes,
                                  plan.device_workspace.total_bytes, launch_complexity);
        result.selection.prepared_plan = std::move(plan);
        return result;
    } catch (const std::invalid_argument &) {
        return std::nullopt;
    } catch (const std::overflow_error &) {
        return std::nullopt;
    }
}

/// Retain the best legal plan according to deterministic score ordering.
void keep_best(std::optional<Evaluation> &best, std::optional<Evaluation> candidate)
{
    if (!candidate) return;
    if (!best || better(*candidate, *best)) best = std::move(candidate);
}

/// Expand and evaluate one candidate geometry seed for the requested backend.
void evaluate_seed(const NmsArgs &args,
                   const NmsWorkspace &workspace,
                   const GeometrySeed &seed,
                   std::optional<Evaluation> &best)
{
    if (resolve_backend(args) == GeometryBackend::U16) {
        keep_best(best, evaluate_u16(args, workspace, seed));
    } else {
        keep_best(best, evaluate_u32(args, workspace, seed));
    }
}

/// Collect geometry seeds from matching experience profiles.
std::vector<GeometrySeed> profile_seeds(const NmsArgs &args)
{
    std::vector<GeometrySeed> result;
    const auto policy = resolved_policy(args.geometry.policy);
    for (const auto &profile : kProfiles) {
        if (profile.N != args.model.N || profile.policy != policy) continue;
        const auto match = profile_match(profile, args.hints);
        result.push_back({profile.geometry,
                          match == NmsExperienceMatch::Exact
                              ? GeometrySource::ExactProfile
                              : GeometrySource::CompatibleProfile,
                          profile.id, match, profile.logical_n, profile.physical_n});
    }
    return result;
}

/// Order logical candidate goals for deterministic geometry search.
std::vector<uint16_t> ordered_logical_goals(NmsGeometryPolicy policy)
{
    std::vector<uint16_t> goals;
    goals.reserve(125U);
    for (uint32_t value = 128U; value <= 4096U; value += 32U) {
        goals.push_back(static_cast<uint16_t>(value));
    }
    const auto band = target_band(policy);
    std::sort(goals.begin(), goals.end(), [=](uint16_t left, uint16_t right) {
        const bool left_in_band = left >= band.first && left <= band.second;
        const bool right_in_band = right >= band.first && right <= band.second;
        if (left_in_band != right_in_band) return left_in_band;
        const uint16_t left_rank = logical_n_rank(policy, left);
        const uint16_t right_rank = logical_n_rank(policy, right);
        if (left_rank != right_rank) return left_rank < right_rank;
        return left < right;
    });
    return goals;
}

/// Enumerate legal factor pairs for the bucket-grid search.
std::vector<std::pair<uint16_t, uint16_t>> factor_pairs(uint32_t area)
{
    std::vector<std::pair<uint16_t, uint16_t>> result;
    for (uint32_t factor = 1U; factor <= area / factor; ++factor) {
        if (area % factor != 0U) continue;
        const uint32_t other = area / factor;
        if (factor <= std::numeric_limits<uint16_t>::max() &&
            other <= std::numeric_limits<uint16_t>::max()) {
            result.emplace_back(static_cast<uint16_t>(factor),
                                static_cast<uint16_t>(other));
            if (factor != other) {
                result.emplace_back(static_cast<uint16_t>(other),
                                    static_cast<uint16_t>(factor));
            }
        }
    }
    return result;
}

/// Check that candidate bucket geometry reproduces the requested input coverage.
bool forward_matches(uint32_t input_n,
                     uint16_t logical_n,
                     uint16_t grid_x,
                     uint16_t grid_y,
                     const Geometry &geometry)
{
    if (geometry.input_row == 0U || geometry.block_x == 0U ||
        geometry.block_y == 0U || geometry.input_row % geometry.block_x != 0U) {
        return false;
    }
    const uint32_t actual_grid_x = geometry.input_row / geometry.block_x;
    const uint32_t input_columns = ceil_div(input_n, geometry.input_row);
    const uint32_t actual_grid_y = ceil_div(input_columns, geometry.block_y);
    return actual_grid_x == grid_x && actual_grid_y == grid_y &&
        actual_grid_x * actual_grid_y == logical_n;
}

/// Search generated bucket geometries when no stored profile is selected.
void compile_generated(const NmsArgs &args,
                       const NmsWorkspace &workspace,
                       std::optional<Evaluation> &best)
{
    for (const uint16_t logical_n : ordered_logical_goals(args.geometry.policy)) {
        (void)next_power_of_two(logical_n);
        bool logical_n_valid = false;
        for (uint32_t grid_x_u32 = 32U; grid_x_u32 <= logical_n; grid_x_u32 += 32U) {
            if (logical_n % grid_x_u32 != 0U) continue;
            const uint16_t grid_x = static_cast<uint16_t>(grid_x_u32);
            const uint16_t grid_y = static_cast<uint16_t>(logical_n / grid_x);
            const uint32_t area_begin = ceil_div(args.model.N, logical_n);
            const uint32_t area_end = grid_y == 1U
                ? std::numeric_limits<uint16_t>::max() / logical_n
                : static_cast<uint32_t>((static_cast<uint64_t>(args.model.N) - 1U) /
                                        (logical_n - grid_x));
            if (area_begin > area_end) continue;

            bool backend_done = false;
            const GeometryBackend backend = resolve_backend(args);
            for (uint32_t area = area_begin; area <= area_end && !backend_done; ++area) {
                const uint64_t padded = static_cast<uint64_t>(logical_n) * area;
                if (padded > std::numeric_limits<uint32_t>::max()) break;
                bool valid_at_area = false;
                for (const auto factors : factor_pairs(area)) {
                    const uint64_t input_row = static_cast<uint64_t>(grid_x) * factors.first;
                    if (input_row == 0U || input_row > std::numeric_limits<uint16_t>::max()) {
                        continue;
                    }
                    GeometrySeed seed{{static_cast<uint16_t>(input_row),
                                       factors.first, factors.second},
                                      GeometrySource::Generated, 0U,
                                      NmsExperienceMatch::None, logical_n,
                                      next_power_of_two(logical_n)};
                    if (!forward_matches(args.model.N, logical_n, grid_x, grid_y,
                                         seed.geometry)) {
                        continue;
                    }
                    auto candidate = backend == GeometryBackend::U16
                        ? evaluate_u16(args, workspace, seed)
                        : evaluate_u32(args, workspace, seed);
                    if (candidate) {
                        valid_at_area = true;
                        logical_n_valid = true;
                        keep_best(best, std::move(candidate));
                    }
                }
                backend_done = valid_at_area;
            }
        }
        if (logical_n_valid) return;
    }
}

/// Copy resolved backend geometry and provenance into the public NMS plan.
void populate_public_plan(const NmsArgs &args, GeometrySelection &selection)
{
    NmsPlan plan{};
    plan.requested_index_type = args.index_type;
    plan.requested_iou_matrix_format = args.iou_matrix_format;
    plan.output_format = args.output_format;
    plan.geometry_policy = args.geometry.policy;
    plan.geometry_target_bucket_count = geometry_target(args.geometry.policy);
    plan.experience_profile_id = selection.profile_id;
    plan.experience_match = selection.experience_match;
    plan.experience_profile_selected =
        selection.source == GeometrySource::ExactProfile ||
        selection.source == GeometrySource::CompatibleProfile;
    switch (selection.source) {
    case GeometrySource::Manual:
        plan.geometry_source = NmsGeometrySource::Manual;
        break;
    case GeometrySource::Explicit:
        plan.geometry_source = NmsGeometrySource::Explicit;
        break;
    case GeometrySource::ExactProfile:
        plan.geometry_source = NmsGeometrySource::ExactProfile;
        break;
    case GeometrySource::CompatibleProfile:
        plan.geometry_source = NmsGeometrySource::CompatibleProfile;
        break;
    case GeometrySource::Generated:
        plan.geometry_source = NmsGeometrySource::Generated;
        break;
    }
    plan.geometry_compiler_version = kGeometryCompilerVersion;
    plan.experience_registry_version = kExperienceRegistryVersion;
    plan.output_format = args.output_format;

    if (selection.backend == GeometryBackend::U16) {
        const auto &backend_plan =
            std::get<u16_internal::PreparedPlan>(selection.prepared_plan);
        plan.resolved_index_type = NmsIndexType::U16;
        plan.resolved_iou_matrix_format = backend_plan.resolved_iou_matrix_format;
        plan.input_N = backend_plan.config.N;
        plan.row_stride = backend_plan.config.row_stride;
        plan.padded_N = backend_plan.padded_N;
        plan.candidate_capacity = backend_plan.candidate_count;
        plan.physical_N = backend_plan.physical_N;
        plan.bucket_input_row = backend_plan.config.bucket_input_row;
        plan.bucket_block_dim_x = backend_plan.config.bucket_block_dim_x;
        plan.bucket_block_dim_y = backend_plan.config.bucket_block_dim_y;
        plan.bucket_grid_dim_x = backend_plan.bucket_grid_dim_x;
        plan.bucket_grid_dim_y = backend_plan.bucket_grid_dim_y;
        plan.input_bytes = backend_plan.input_bytes;
        plan.sram_workspace_bytes = backend_plan.workspace.total_bytes;
        plan.selected_indices_bytes = backend_plan.selected_indices_bytes;
        plan.selected_boxes_bytes = backend_plan.selected_boxes_bytes;
        plan.selected_detections_bytes = backend_plan.selected_detections_bytes;
    } else {
        const auto &backend_plan =
            std::get<u32_internal::PreparedPlan>(selection.prepared_plan);
        plan.resolved_index_type = NmsIndexType::U32;
        plan.resolved_iou_matrix_format = backend_plan.resolved_iou_matrix_format;
        plan.iou_fallback_reason = backend_plan.iou_fallback_reason;
        plan.input_N = backend_plan.config.N;
        plan.row_stride = backend_plan.config.row_stride;
        plan.padded_N = backend_plan.padded_N;
        plan.candidate_capacity = backend_plan.candidate_count;
        plan.physical_N = backend_plan.physical_N;
        plan.bucket_input_row = backend_plan.config.bucket_input_row;
        plan.bucket_block_dim_x = backend_plan.config.bucket_block_dim_x;
        plan.bucket_block_dim_y = backend_plan.config.bucket_block_dim_y;
        plan.bucket_grid_dim_x = backend_plan.bucket_grid_dim_x;
        plan.bucket_grid_dim_y = backend_plan.bucket_grid_dim_y;
        plan.input_bytes = backend_plan.input_bytes;
        plan.device_workspace_bytes = backend_plan.device_workspace.total_bytes;
        plan.sram_workspace_bytes = backend_plan.sram_workspace_bytes;
        plan.selected_indices_bytes = backend_plan.selected_indices_bytes;
        plan.selected_boxes_bytes = backend_plan.selected_boxes_bytes;
        plan.selected_detections_bytes = backend_plan.selected_detections_bytes;
    }

    plan.output_capacity = args.output_capacity == 0U
        ? plan.candidate_capacity : args.output_capacity;
    const auto band = target_band(args.geometry.policy);
    plan.geometry_target_met = args.geometry.policy == NmsGeometryPolicy::Manual ||
        (plan.candidate_capacity >= band.first && plan.candidate_capacity <= band.second);
    selection.public_plan = plan;
}
}  // namespace

/// Resolve and rank NMS geometry without consulting the plan cache.
GeometrySelection compile_geometry_uncached(const NmsArgs &args,
                                            const NmsWorkspace &workspace)
{
    validate_request(args, workspace);
    std::optional<Evaluation> best;

    const bool full_geometry = args.geometry.bucket_input_row != 0U;
    if (full_geometry) {
        GeometrySeed explicit_seed{
            {args.geometry.bucket_input_row,
             args.geometry.bucket_block_dim_x,
             args.geometry.bucket_block_dim_y},
            args.geometry.policy == NmsGeometryPolicy::Manual
                ? GeometrySource::Manual : GeometrySource::Explicit,
            0U, NmsExperienceMatch::None, 0U, 0U};
        evaluate_seed(args, workspace, explicit_seed, best);
        if (args.geometry.policy == NmsGeometryPolicy::Manual) {
            if (!best) throw std::invalid_argument("manual geometry is not backend legal");
            auto selection = std::move(best->selection);
            populate_public_plan(args, selection);
            return selection;
        }
    }

    std::optional<Evaluation> profile_best;
    for (const auto &seed : profile_seeds(args)) {
        evaluate_seed(args, workspace, seed, profile_best);
    }
    if (!full_geometry && profile_best) {
        auto selection = std::move(profile_best->selection);
        populate_public_plan(args, selection);
        return selection;
    }
    keep_best(best, std::move(profile_best));
    compile_generated(args, workspace, best);

    if (!best) {
        std::ostringstream message;
        message << "yolov8_rpp_nms::Nms has no valid geometry for input N="
                << args.model.N;
        throw std::invalid_argument(message.str());
    }
    auto selection = std::move(best->selection);
    populate_public_plan(args, selection);
    return selection;
}
}  // namespace yolov8_rpp_nms::detail

namespace yolov8_rpp_nms::detail
{
/// Derive row/box/class offsets from the public model description.
NmsArgs resolve_model_layout(const NmsArgs &args)
{
    NmsArgs resolved = args;
    if (canonical_family(resolved.hints.family) == NmsModelFamily::YoloV8) {
        resolved.model.has_box_confidence = false;
    }
    const uint16_t class_offset = resolved.model.has_box_confidence ? 5U : 4U;
    const uint32_t row_stride = static_cast<uint32_t>(class_offset) +
        resolved.model.num_classes;
    if (row_stride > std::numeric_limits<uint16_t>::max()) {
        throw std::invalid_argument("yolov8_rpp_nms::Nms row stride exceeds the U16 ABI");
    }
    resolved.model.confidence_offset = 4U;
    resolved.model.class_offset = class_offset;
    resolved.model.row_stride = static_cast<uint16_t>(row_stride);
    return resolved;
}

/// Resolve or reuse a validated geometry plan for the normalized request.
GeometrySelection compile_geometry(const NmsArgs &args,
                                   const NmsWorkspace &workspace)
{
    const NmsArgs resolved_args = resolve_model_layout(args);
    const std::size_t sram_bytes = available_sram_bytes(workspace);
    const std::size_t device_bytes = available_device_bytes(workspace);
    {
        std::lock_guard<std::mutex> lock(cache_mutex());
        for (const auto &entry : plan_cache()) {
            if (entry.available_sram_bytes == sram_bytes &&
                entry.available_device_bytes == device_bytes &&
                same_compile_request(entry.args, resolved_args)) {
                auto selection = entry.selection;
                selection.public_plan.geometry_cache_hit = true;
                return selection;
            }
        }
    }

    auto selection = compile_geometry_uncached(resolved_args, workspace);
    selection.public_plan.geometry_cache_hit = false;
    {
        std::lock_guard<std::mutex> lock(cache_mutex());
        auto &cache = plan_cache();
        if (cache.size() == 32U) cache.erase(cache.begin());
        cache.push_back({resolved_args, sram_bytes, device_bytes, selection});
    }
    return selection;
}
}  // namespace yolov8_rpp_nms::detail

namespace yolov8_rpp_nms
{
NmsPlan compileNmsPlan(const NmsArgs &args, const NmsWorkspace &workspace)
{
    return detail::compile_geometry(args, workspace).public_plan;
}
}  // namespace yolov8_rpp_nms
