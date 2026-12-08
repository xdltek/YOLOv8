#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include <rpp_runtime.h>

#if defined(_WIN32)
#define RPP_NMS_API
#else
#define RPP_NMS_API __attribute__((visibility("default")))
#endif

namespace rpp_nms_opt
{
enum class NmsIndexType : uint8_t
{
    Auto,
    U16,
    U32,
};

enum class NmsDataType : uint8_t
{
    BFloat16,
    Float32,
};

enum class NmsOutputFormat : uint8_t
{
    Finalize,
    Box,
    BoxScores,
};

enum class NmsIouMatrixFormat : uint8_t
{
    Auto,
    DenseU16,
    PackedU16,
    PackedU8,
};

enum class NmsIouFallbackReason : uint8_t
{
    None,
    U32BackendOnlySupportsPackedU8,
};

enum class NmsGeometryPolicy : uint8_t
{
    Auto,
    Performance,
    Balanced,
    Accuracy,
    Manual,
};

enum class NmsOutputLayout : uint8_t
{
    RowMajor,
    ChannelMajor,
};

enum class NmsCandidateOrder : uint8_t
{
    Unknown,
    ScaleMajorSpatial,
    SpatialMajorScale,
    Custom,
};

enum class NmsModelFamily : uint8_t
{
    Auto,
    YoloV5,
    YoloV7,
    YoloV8,
    YoloV10,
    YoloV11,
    YoloV12,
    GenericYolo,
};

enum class NmsExperienceMatch : uint8_t
{
    None,
    Hint,
    Compatible,
    Exact,
};

enum class NmsGeometrySource : uint8_t
{
    Manual,
    Explicit,
    ExactProfile,
    CompatibleProfile,
    Generated,
};

struct NmsModelDesc
{
    uint32_t N = 0U;
    // init() derives row_stride, confidence_offset, and class_offset from
    // num_classes and has_box_confidence.
    uint16_t row_stride = 0U;
    uint16_t num_classes = 0U;
    uint16_t box_offset = 0U;
    uint16_t confidence_offset = 4U;
    uint16_t class_offset = 5U;
    bool has_box_confidence = true;
    NmsOutputLayout output_layout = NmsOutputLayout::RowMajor;
};

struct NmsModelHints
{
    NmsModelFamily family = NmsModelFamily::Auto;
    NmsCandidateOrder candidate_order = NmsCandidateOrder::Unknown;
    uint16_t input_width = 0U;
    uint16_t input_height = 0U;
};

struct NmsGeometryArgs
{
    NmsGeometryPolicy policy = NmsGeometryPolicy::Auto;
    uint16_t bucket_input_row = 0U;
    uint16_t bucket_block_dim_x = 0U;
    uint16_t bucket_block_dim_y = 0U;
};

struct NmsArgs
{
    NmsModelDesc model{};
    NmsModelHints hints{};
    NmsGeometryArgs geometry{};
    NmsDataType data_type = NmsDataType::Float32;
    NmsIndexType index_type = NmsIndexType::Auto;
    NmsIouMatrixFormat iou_matrix_format = NmsIouMatrixFormat::Auto;
    float score_threshold = 0.20F;
    float iou_threshold = 0.45F;
    uint32_t output_capacity = 0U;
    bool class_agnostic = false;
    NmsOutputFormat output_format = NmsOutputFormat::Finalize;
};

struct NmsWorkspace
{
    void *device = nullptr;
    std::size_t device_bytes = 0U;
    void *sram = nullptr;
    std::size_t sram_bytes = 0U;
};

/** Device pointers supplied by an SRAM-domain OpenRT plugin. */
struct NmsSramBindings
{
    const void *input = nullptr;
    void *workspace = nullptr;
    std::size_t workspace_bytes = 0U;
    void *selected_indices = nullptr;
    uint32_t *num_selected = nullptr;
    float *selected_detections = nullptr;
};

struct NmsPlan
{
    NmsIndexType requested_index_type = NmsIndexType::Auto;
    NmsIndexType resolved_index_type = NmsIndexType::Auto;
    NmsIouMatrixFormat requested_iou_matrix_format = NmsIouMatrixFormat::Auto;
    NmsIouMatrixFormat resolved_iou_matrix_format = NmsIouMatrixFormat::Auto;
    NmsIouFallbackReason iou_fallback_reason = NmsIouFallbackReason::None;
    NmsGeometryPolicy geometry_policy = NmsGeometryPolicy::Auto;

    uint32_t input_N = 0U;
    uint16_t row_stride = 0U;
    uint32_t padded_N = 0U;
    uint16_t candidate_capacity = 0U;
    uint16_t physical_N = 0U;
    uint32_t output_capacity = 0U;

    uint16_t bucket_input_row = 0U;
    uint16_t bucket_block_dim_x = 0U;
    uint16_t bucket_block_dim_y = 0U;
    uint16_t bucket_grid_dim_x = 0U;
    uint32_t bucket_grid_dim_y = 0U;

    uint16_t geometry_target_bucket_count = 0U;
    bool geometry_target_met = false;
    uint32_t experience_profile_id = 0U;
    NmsExperienceMatch experience_match = NmsExperienceMatch::None;
    bool experience_profile_selected = false;
    NmsGeometrySource geometry_source = NmsGeometrySource::Generated;
    uint32_t geometry_compiler_version = 0U;
    uint32_t experience_registry_version = 0U;
    bool geometry_cache_hit = false;

    std::size_t input_bytes = 0U;
    std::size_t device_workspace_bytes = 0U;
    std::size_t sram_workspace_bytes = 0U;
    std::size_t sram_selected_indices_offset = 0U;
    std::size_t sram_num_selected_offset = 0U;
    std::size_t selected_indices_bytes = 0U;
    std::size_t selected_boxes_bytes = 0U;
    std::size_t selected_detections_bytes = 0U;
    NmsOutputFormat output_format = NmsOutputFormat::Finalize;

    bool iouFormatFallback() const noexcept
    {
        return iou_fallback_reason != NmsIouFallbackReason::None;
    }
};

/**
 * @brief Resolve the backend, geometry, workspace requirements, and output ABI.
 * @param args YOLO layout, NMS thresholds, backend, and geometry request.
 * @param workspace Optional caller-owned device and SRAM workspace capacities.
 * @return The resolved execution plan without building a device graph.
 */
RPP_NMS_API NmsPlan compileNmsPlan(
    const NmsArgs &args,
    const NmsWorkspace &workspace = {});

/** @brief Device-resident NMS outputs returned without synchronization. */
struct NmsDeviceOutputs
{
    const void *selected_indices = nullptr;
    const uint32_t *num_selected = nullptr;
    const uint16_t *selected_boxes = nullptr;
    const float *selected_detections = nullptr;
    NmsIndexType index_type = NmsIndexType::Auto;
    uint32_t capacity = 0U;
};

/** @brief Host-readable NMS outputs returned by outputs(). */
struct RPP_NMS_API NmsOutputs
{
    const void *selected_indices = nullptr;
    const uint32_t *num_selected = nullptr;
    const uint16_t *selected_boxes = nullptr;
    const float *selected_detections = nullptr;
    NmsIndexType index_type = NmsIndexType::Auto;
    uint32_t count = 0U;
    uint32_t capacity = 0U;

    /** @brief Return selected index pairs as U16 values for a U16 plan. */
    const uint16_t *indicesU16() const;
    /** @brief Return selected index pairs as U32 values for a U32 plan. */
    const uint32_t *indicesU32() const;
    /**
     * @brief Return the class ID of a selected detection.
     * @param rank Zero-based selected detection rank, less than count.
     * @return The selected class ID.
     */
    uint32_t classId(uint32_t rank) const;
    /**
     * @brief Return the source YOLO row index of a selected detection.
     * @param rank Zero-based selected detection rank, less than count.
     * @return The selected source-row index.
     */
    uint32_t boxIndex(uint32_t rank) const;
};

/** @brief Owns one configured unified NMS graph and its output buffers. */
class RPP_NMS_API Nms
{
public:
    /**
     * @brief Create NMS with the standard row-major YOLO [N, 5 + classes] layout.
     * @param N Number of YOLO output rows.
     * @param classes Number of class-score columns.
     */
    Nms(uint32_t N, uint16_t classes);
    /** @brief Release owned graphs, workspaces, and output buffers. */
    ~Nms();

    Nms(Nms &&) noexcept;
    Nms &operator=(Nms &&) noexcept;
    Nms(const Nms &) = delete;
    Nms &operator=(const Nms &) = delete;

    /** @brief Return mutable arguments before init() or a subsequent reset(). */
    NmsArgs &args() noexcept;
    /** @brief Return the current NMS arguments. */
    const NmsArgs &args() const noexcept;
    /**
     * @brief Replace the NMS arguments.
     * @param args Complete NMS configuration to resolve during init().
     */
    void setArgs(const NmsArgs &args);

    /** @brief Return mutable optional caller-owned workspace descriptors. */
    NmsWorkspace &workspace() noexcept;
    /** @brief Return the current optional caller-owned workspace descriptors. */
    const NmsWorkspace &workspace() const noexcept;

    /** @brief Resolve the plan and allocate NMS-owned resources. */
    void init();
    /**
     * @brief Build an NMS-owned graph for a stable YOLO output device address.
     * @param input Device pointer to normalized row-major YOLO output.
     */
    void buildGraph(const void *input);
    /**
     * @brief Append NMS work to an external stream without owning a graph launch.
     * @param input Device pointer to normalized row-major YOLO output.
     * @param stream RPP stream represented as an opaque pointer.
     */
    void record(const void *input, void *stream);
    /**
     * @brief Launch the NMS-owned graph or enqueue it on an optional stream.
     * @param stream Optional RPP stream represented as an opaque pointer.
     */
    void launch(void *stream = nullptr);

    /** @brief Return device-resident outputs without synchronization. */
    NmsDeviceOutputs deviceOutputs() const;
    /** @brief Allocate the planned virtual-SRAM workspace before recording. */
    void acquireWorkspace();
    /** @brief Release virtual SRAM while preserving the plan, module, and DDR outputs. */
    void releaseWorkspace() noexcept;
    /**
     * @brief Copy configured outputs to host memory and synchronize the stream.
     * @param stream Optional RPP stream represented as an opaque pointer.
     * @return Host-readable selected indices, count, and configured optional output.
     */
    const NmsOutputs &outputs(void *stream = nullptr);

    /** @brief Return the plan resolved by init(). */
    const NmsPlan &plan() const;
    /** @brief Return the owned RPP graph, or null before buildGraph(). */
    rtGraph_t getGraph() const noexcept;
    /** @brief Report whether init() completed successfully. */
    bool initialized() const noexcept;
    /** @brief Report whether buildGraph() created an owned graph. */
    bool isGraphBuilt() const noexcept;

    /** @brief Release only the owned graph while preserving the resolved plan. */
    void resetGraph() noexcept;
    /** @brief Release the graph, plan resources, and cached outputs. */
    void reset() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/**
 * @brief Record the optimized U16 NMS sequence inside an enclosing OpenRT graph.
 *
 * Unlike Nms, this recorder owns no input, output, graph, or SRAM allocation.
 * Every address is supplied by the enclosing SRAM-domain plugin and enqueue()
 * only appends capturable work to the caller's stream.
 */
class RPP_NMS_API NmsSramRecorder
{
public:
    NmsSramRecorder(uint32_t N, uint16_t classes);
    ~NmsSramRecorder();

    NmsSramRecorder(NmsSramRecorder &&) noexcept;
    NmsSramRecorder &operator=(NmsSramRecorder &&) noexcept;
    NmsSramRecorder(const NmsSramRecorder &) = delete;
    NmsSramRecorder &operator=(const NmsSramRecorder &) = delete;

    NmsArgs &args() noexcept;
    const NmsArgs &args() const noexcept;
    void setArgs(const NmsArgs &args);
    void init();
    void record(const NmsSramBindings &bindings, void *stream);
    const NmsPlan &plan() const;
    bool initialized() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace rpp_nms_opt
