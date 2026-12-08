/**
 * @file rpp_infer_engine.cpp
 * @brief Reusable OpenRT inference engine wrapper implementation.
 */
#include "rpp_infer_engine.h"

#include "logger.h"
#include "parser_api.h"
#include "sampleCommon.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace
{
/**
 * @brief Read model input tensor dimensions and infer the spatial width and height.
 * @param dims Runtime binding dimensions.
 * @param width Output spatial width.
 * @param height Output spatial height.
 */
bool parseInputSpatialDims(const infer1::Dims& dims, int& width, int& height)
{
    if (dims.nbDims < 2) {
        return false;
    }

    if (dims.nbDims >= 3 && dims.d[dims.nbDims - 1] == 3) {
        height = dims.d[dims.nbDims - 3];
        width = dims.d[dims.nbDims - 2];
    }
    else {
        height = dims.d[dims.nbDims - 2];
        width = dims.d[dims.nbDims - 1];
    }

    return width > 0 && height > 0;
}

infer1::ITensor* findTensorByName(infer1::INetworkDefinition& network,
                                  const std::string& name)
{
    for (int layer_index = 0; layer_index < network.getNbLayers(); ++layer_index) {
        infer1::ILayer* layer = network.getLayer(layer_index);
        for (int output_index = 0; output_index < layer->getNbOutputs(); ++output_index) {
            infer1::ITensor* tensor = layer->getOutput(output_index);
            if (tensor != nullptr && tensor->getName() != nullptr &&
                name == tensor->getName()) {
                return tensor;
            }
        }
    }
    return nullptr;
}

infer1::ITensor* findTensorBySuffixAndShape(
    infer1::INetworkDefinition& network,
    const std::string& suffix,
    int channels)
{
    for (int layer_index = 0; layer_index < network.getNbLayers(); ++layer_index) {
        infer1::ILayer* layer = network.getLayer(layer_index);
        for (int output_index = 0; output_index < layer->getNbOutputs(); ++output_index) {
            infer1::ITensor* tensor = layer->getOutput(output_index);
            if (tensor == nullptr || tensor->getName() == nullptr) continue;
            const std::string name = tensor->getName();
            const infer1::Dims dims = tensor->getDimensions();
            if (name.size() >= suffix.size() &&
                name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0 &&
                dims.nbDims == 2 && dims.d[0] == channels && dims.d[1] > 0) {
                return tensor;
            }
        }
    }
    return nullptr;
}

}

RppInferEngine::~RppInferEngine()
{
    for (void* buffer : stage_boundary_buffers_) {
        if (buffer != nullptr) rtFree(buffer);
    }
    if (stage_combined_buffer_ != nullptr && !stage_direct_boundary_binding_) {
        rtFree(stage_combined_buffer_);
    }
}

/**
 * @brief Build the OpenRT engine from ONNX and prepare device binding buffers.
 */
bool RppInferEngine::init()
{
    std::cout << "[ENGINE  ] Building an in-memory BF16 engine from complete ONNX: "
              << onnx_model_path_ << std::endl;
    // Create the builder, network, and config objects that turn ONNX into an executable engine.
    std::unique_ptr<infer1::IBuilder> builder {infer1::createInferBuilder(sample::gLogger.getLogger())};
    if (builder == nullptr) {
        std::cerr << "Unable to create builder object." << std::endl;
        return false;
    }
    std::unique_ptr<infer1::INetworkDefinition> network {builder->createNetwork()};
    if (network == nullptr) {
        std::cerr << "Unable to create network object." << std::endl;
        return false;
    }

    std::unique_ptr<infer1::IBuilderConfig> config {builder->createBuilderConfig()};
    if (config == nullptr) {
        std::cerr << "Unable to create config object." << std::endl;
        return false;
    }

    // Parse the configured ONNX file into the runtime network definition.
    std::unique_ptr<onnxparser::IParser> parser {onnxparser::createParser(*network, sample::gLogger.getLogger())};
    if (parser == nullptr) {
        std::cerr << "Unable to parse ONNX model file: " << onnx_model_path_ << std::endl;
        return false;
    }
    try {
        if (onnx_parser(onnx_model_path_, builder.get(), network.get(), parser.get()) != 0) {
            return false;
        }
    }
    catch (const std::exception& error) {
        std::cerr << "OpenRT could not import the ONNX model: " << error.what() << std::endl;
        return false;
    }

    // Keep the original ONNX as the only model artifact. Match the validated
    // YOLOv5u flow: the 640-resolution output stays normalized as one row-major tensor,
    // while larger channel-major heads expose the three regression and three
    // class planes already present in the parsed graph. This changes only the
    // engine output boundary; it does not rewrite or generate an ONNX model.
    if (network->getNbOutputs() != 1) {
        std::cerr << "Exactly one YOLOv8 detect output is required." << std::endl;
        return false;
    }

    infer1::ITensor* raw_output = network->getOutput(0);
    const infer1::Dims raw_dims = raw_output->getDimensions();
    if (raw_dims.nbDims != 2 || raw_dims.d[0] <= 4 || raw_dims.d[1] <= 4) {
        std::cerr << "YOLOv8 detect output must be static [C,N] or [N,C]."
                  << std::endl;
        return false;
    }
    const bool channel_major = raw_dims.d[0] < raw_dims.d[1];
    const int feature_count = channel_major ? raw_dims.d[0] : raw_dims.d[1];
    const int output_rows = channel_major ? raw_dims.d[1] : raw_dims.d[0];
    const bool split_dfl_frontier =
        channel_major && feature_count == 84 && output_rows > 8400;
    // Large static profiles split one complete early-backbone tensor into
    // bounded linear BF16 device bindings. The parts are joined with same-stream
    // Device-to-Device copies in DDR, so stage 1 sees the original tensor shape
    // without an OpenRT Concat or any Host transfer.
    if (split_dfl_frontier) {
        constexpr std::size_t kSramSafetyBytes = 22U * 1024U * 1024U;
        constexpr std::size_t kMaxFrontierBindingBytes =
            10U * 1024U * 1024U - 1U;
        const uint32_t linear =
            1U << static_cast<uint32_t>(infer1::TensorFormat::kLINEAR);
        const char* boundary_tensor_name = "/model.3/act/Mul_output_0";
        infer1::ITensor* original = findTensorByName(*network, boundary_tensor_name);
        if (original == nullptr) {
            std::cerr << "Unable to locate YOLOv8 backbone frontier tensor: "
                      << boundary_tensor_name << std::endl;
            return false;
        }
        const infer1::Dims frontier_dims = original->getDimensions();
        if (frontier_dims.nbDims < 2 || frontier_dims.d[0] <= 0) return false;
        for (int axis = 0; axis < frontier_dims.nbDims; ++axis) {
            if (frontier_dims.d[axis] <= 0) return false;
        }
        const std::size_t total_bytes =
            static_cast<std::size_t>(samplesCommon::volume(frontier_dims)) * 2U;
        if (total_bytes > kSramSafetyBytes) {
            std::cerr << "YOLOv8 early-backbone frontier exceeds the 22 MiB "
                         "SRAM safety limit." << std::endl;
            return false;
        }
        const std::size_t bytes_per_channel =
            total_bytes / static_cast<std::size_t>(frontier_dims.d[0]);
        int part_count = static_cast<int>(
            (total_bytes + kMaxFrontierBindingBytes - 1U) /
            kMaxFrontierBindingBytes);
        part_count = std::max(part_count, 1);
        while (part_count < frontier_dims.d[0] &&
               frontier_dims.d[0] % part_count != 0) {
            ++part_count;
        }
        if (frontier_dims.d[0] % part_count != 0) return false;
        const int channels_per_part = frontier_dims.d[0] / part_count;

        stage_boundary_names_.clear();
        stage_boundary_offsets_.clear();
        stage_boundary_bytes_.clear();
        stage_combined_name_ = "yolov8_stage_backbone_combined_bf16";
        stage_combined_bytes_ = total_bytes;
        for (int part = 0; part < part_count; ++part) {
            stage_boundary_names_.push_back(
                "yolov8_stage_backbone_part_" + std::to_string(part) + "_bf16");
            stage_boundary_offsets_.push_back(
                static_cast<std::size_t>(part * channels_per_part) *
                bytes_per_channel);
            stage_boundary_bytes_.push_back(
                static_cast<std::size_t>(channels_per_part) *
                bytes_per_channel);
        }

        std::unique_ptr<infer1::IBuilder> backbone_builder {
            infer1::createInferBuilder(sample::gLogger.getLogger())};
        std::unique_ptr<infer1::INetworkDefinition> backbone_network {
            backbone_builder == nullptr ? nullptr : backbone_builder->createNetwork()};
        std::unique_ptr<infer1::IBuilderConfig> backbone_config {
            backbone_builder == nullptr ? nullptr : backbone_builder->createBuilderConfig()};
        std::unique_ptr<onnxparser::IParser> backbone_parser {
            backbone_network == nullptr ? nullptr :
            onnxparser::createParser(*backbone_network, sample::gLogger.getLogger())};
        if (backbone_builder == nullptr || backbone_network == nullptr ||
            backbone_config == nullptr || backbone_parser == nullptr ||
            onnx_parser(onnx_model_path_, backbone_builder.get(),
                        backbone_network.get(), backbone_parser.get()) != 0 ||
            backbone_network->getNbOutputs() != 1) {
            std::cerr << "Unable to create the YOLOv8 backbone stage." << std::endl;
            return false;
        }
        backbone_network->unmarkOutput(*backbone_network->getOutput(0));
        infer1::ITensor* backbone_frontier = findTensorByName(
            *backbone_network, boundary_tensor_name);
        if (backbone_frontier == nullptr) return false;
        for (std::size_t index = 0; index < stage_boundary_names_.size(); ++index) {
            infer1::Dims start{};
            infer1::Dims size = frontier_dims;
            infer1::Dims stride{};
            start.nbDims = frontier_dims.nbDims;
            stride.nbDims = frontier_dims.nbDims;
            for (int axis = 0; axis < frontier_dims.nbDims; ++axis) {
                start.d[axis] = 0;
                stride.d[axis] = 1;
            }
            start.d[0] = static_cast<int>(index) * channels_per_part;
            size.d[0] = channels_per_part;
            infer1::ISliceLayer* output = backbone_network->addSlice(
                *backbone_frontier, start, size, stride);
            if (output == nullptr) return false;
            output->setPrecision(infer1::DataType::kBF);
            output->setOutputType(0, infer1::DataType::kBF);
            output->getOutput(0)->setType(infer1::DataType::kBF);
            output->getOutput(0)->setAllowedFormats(linear);
            output->getOutput(0)->setName(stage_boundary_names_[index].c_str());
            backbone_network->markOutput(*output->getOutput(0));
        }
        backbone_builder->setMaxBatchSize(1);
        backbone_config->setMaxWorkspaceSize((size_t)1_GiB);
        backbone_config->setFlag(BuilderFlag::kBF16);
        backbone_engine_ptr_ = std::shared_ptr<infer1::IEngine>(
            backbone_builder->buildEngineWithConfig(
                *backbone_network, *backbone_config));
        if (backbone_engine_ptr_ == nullptr) {
            std::cerr << "Unable to build the YOLOv8 backbone stage." << std::endl;
            return false;
        }

        infer1::ITensor* stage_input = network->addInput(
            stage_combined_name_.c_str(), infer1::DataType::kBF, frontier_dims);
        if (stage_input == nullptr) return false;
        stage_input->setAllowedFormats(linear);
        infer1::IIdentityLayer* materialize = network->addIdentity(*stage_input);
        if (materialize == nullptr) return false;
        materialize->setPrecision(infer1::DataType::kFLOAT);
        materialize->setOutputType(0, infer1::DataType::kFLOAT);
        materialize->getOutput(0)->setType(infer1::DataType::kFLOAT);
        materialize->getOutput(0)->setName(
            "yolov8_stage_backbone_materialized_fp32");
        infer1::IIdentityLayer* restore_bf16 = network->addIdentity(
            *materialize->getOutput(0));
        if (restore_bf16 == nullptr) return false;
        restore_bf16->setPrecision(infer1::DataType::kBF);
        restore_bf16->setOutputType(0, infer1::DataType::kBF);
        restore_bf16->getOutput(0)->setType(infer1::DataType::kBF);
        restore_bf16->getOutput(0)->setName(
            "yolov8_stage_backbone_materialized_bf16");
        for (int layer_index = 0; layer_index < network->getNbLayers(); ++layer_index) {
            infer1::ILayer* layer = network->getLayer(layer_index);
            for (int input_index = 0; input_index < layer->getNbInputs(); ++input_index) {
                if (layer->getInput(input_index) == original) {
                    layer->setInput(input_index, *restore_bf16->getOutput(0));
                }
            }
        }
        staged_backbone_ = true;
        std::cout << "[ENGINE  ] SRAM-safe early-backbone frontier: "
                  << stage_boundary_names_.size()
                  << " BF16 parts joined in device DDR; largest="
                  << (static_cast<double>(stage_boundary_bytes_.front()) /
                      static_cast<double>(1024U * 1024U))
                  << " MiB" << std::endl;
    }

    network->unmarkOutput(*raw_output);
    if (split_dfl_frontier) {
        const std::string first_regression_suffix = "/Reshape_output_0";
        infer1::ITensor* first_regression = findTensorBySuffixAndShape(
            *network, first_regression_suffix, 64);
        const std::string first_regression_name =
            first_regression == nullptr || first_regression->getName() == nullptr
                ? std::string() : first_regression->getName();
        const std::string head_prefix = first_regression_name.size() >
            first_regression_suffix.size()
                ? first_regression_name.substr(
                      0, first_regression_name.size() - first_regression_suffix.size())
                : std::string();
        if (head_prefix.empty() || first_regression == nullptr) {
            std::cerr << "Unable to derive the YOLOv8 detection-head prefix." << std::endl;
            return false;
        }
        const int strides[] = {8, 16, 32};
        std::size_t total_rows = 0U;
        for (int scale = 0; scale < 3; ++scale) {
            const std::string regression_name = head_prefix +
                (scale == 0 ? "/Reshape_output_0" :
                 "/Reshape_" + std::to_string(scale) + "_output_0");
            const std::string class_name = head_prefix +
                "/Reshape_" + std::to_string(scale + 3) + "_output_0";
            infer1::ITensor* regression = scale == 0
                ? first_regression : findTensorByName(*network, regression_name);
            infer1::ITensor* class_logits = findTensorByName(*network, class_name);
            if (regression == nullptr || class_logits == nullptr) {
                std::cerr << "Unable to locate YOLOv8 per-scale tensors for stride "
                          << strides[scale] << '.' << std::endl;
                return false;
            }
            const infer1::Dims regression_dims = regression->getDimensions();
            const infer1::Dims class_dims = class_logits->getDimensions();
            if (regression_dims.nbDims != 2 || class_dims.nbDims != 2 ||
                regression_dims.d[0] != 64 || regression_dims.d[1] <= 0 ||
                class_dims.d[0] <= 0 ||
                class_dims.d[1] != regression_dims.d[1]) {
                std::cerr << "Invalid YOLOv8 DFL frontier tensors." << std::endl;
                return false;
            }
            if (class_dims.d[0] != feature_count - 4) {
                std::cerr << "Unexpected YOLOv8 class count at stride "
                          << strides[scale] << '.' << std::endl;
                return false;
            }
            total_rows += static_cast<std::size_t>(regression_dims.d[1]);

            // Export raw class logits at the same complete Detect frontier as
            // regression. The device-side row pack applies sigmoid explicitly;
            // this avoids relying on an appended activation surviving OpenRT's
            // external-output lowering for every supported model size.
            infer1::ITensor* tensors[] = {regression, class_logits};
            const char* roles[] = {"reg", "cls"};
            for (int role = 0; role < 2; ++role) {
                infer1::IIdentityLayer* output = network->addIdentity(*tensors[role]);
                if (output == nullptr) return false;
                const infer1::DataType boundary_type = infer1::DataType::kBF;
                output->setPrecision(boundary_type);
                output->setOutputType(0, boundary_type);
                output->getOutput(0)->setType(boundary_type);
                const std::string output_name =
                    "yolov8_dfl_" + std::string(roles[role]) + "_stride_" +
                    std::to_string(strides[scale]) + "_bf16";
                output->getOutput(0)->setName(output_name.c_str());
                network->markOutput(*output->getOutput(0));
            }
        }
        if (total_rows != static_cast<std::size_t>(output_rows)) {
            std::cerr << "YOLOv8 DFL scale rows do not match the native output."
                      << std::endl;
            return false;
        }
        output_is_planar_dfl_ = true;
        std::cout << "[ENGINE  ] SRAM-safe DFL output: BF16 regression/class "
                     "bindings across 3 scales; rows="
                  << total_rows << std::endl;
    }
    else {
        infer1::ITensor* rows = raw_output;
        if (channel_major) {
            infer1::IShuffleLayer* transpose = network->addShuffle(*raw_output);
            if (transpose == nullptr) {
                std::cerr << "Unable to add the YOLOv8 output transpose." << std::endl;
                return false;
            }
            infer1::Permutation permutation{};
            permutation.order[0] = 1;
            permutation.order[1] = 0;
            transpose->setFirstTranspose(permutation);
            rows = transpose->getOutput(0);
        }
        infer1::IIdentityLayer* normalized_output = network->addIdentity(*rows);
        if (normalized_output == nullptr) return false;
        normalized_output->setPrecision(infer1::DataType::kFLOAT);
        normalized_output->setOutputType(0, infer1::DataType::kFLOAT);
        normalized_output->getOutput(0)->setType(infer1::DataType::kFLOAT);
        normalized_output->getOutput(0)->setName("yolov8_rows_fp32");
        network->markOutput(*normalized_output->getOutput(0));
    }

    // Keep the complete augmented network in memory for this process. Persistent
    // engine serialization remains disabled because it is not reliable on this path.
    builder->setMaxBatchSize(1);
    config->setMaxWorkspaceSize((size_t)1_GiB);
    config->setFlag(BuilderFlag::kBF16);

    engine_ptr_ = std::shared_ptr<infer1::IEngine>(builder->buildEngineWithConfig(*network, *config));
    if (!engine_ptr_) {
        return false;
    }

    if (config->getFlag(infer1::BuilderFlag::kINT8)) {
        sample::user_visible_log("Since the model includes quantization layers, inference is performed with int8 precision.");
    }

    std::cout << "[ENGINE  ] In-memory BF16 engine is ready." << std::endl;

    struct OutputBinding
    {
        std::string name;
        infer1::Dims dimensions;
        infer1::DataType data_type;
        std::size_t elements;
        int stride;
        int role;
    };
    std::vector<OutputBinding> outputs;

    // Record binding names, shapes, data types, and element counts for pipeline stages.
    for (int i = 0; i < engine_ptr_->getNbBindings(); i++) {
        if (engine_ptr_->bindingIsInput(i)) {
            if (staged_backbone_) continue;
            input_name_ = engine_ptr_->getBindingName(i);
            infer1::Dims input_dimensions = engine_ptr_->getBindingDimensions(i);
            input_data_type_ = engine_ptr_->getBindingDataType(i);

            if (!parseInputSpatialDims(input_dimensions, input_width_, input_height_)) {
                std::cerr << "Invalid model input dimensions." << std::endl;
                return false;
            }
        }
        else {
            OutputBinding output{};
            output.name = engine_ptr_->getBindingName(i);
            output.dimensions = engine_ptr_->getBindingDimensions(i);
            output.data_type = engine_ptr_->getBindingDataType(i);
            output.elements = samplesCommon::volume(output.dimensions);
            if (output.name.find("stride_8_") != std::string::npos) output.stride = 8;
            if (output.name.find("stride_16_") != std::string::npos) output.stride = 16;
            if (output.name.find("stride_32_") != std::string::npos) output.stride = 32;
            if (output.name.find("_reg_") != std::string::npos) output.role = 1;
            if (output.name.find("_cls_") != std::string::npos) output.role = 2;
            outputs.push_back(output);
        }
    }
    if (outputs.empty()) return false;
    if (outputs.size() == 1U) {
        output_name_ = outputs.front().name;
        output_names_ = {output_name_};
        output_dimensions_ = outputs.front().dimensions;
        output_data_type_ = outputs.front().data_type;
        output_tensor_size_ = outputs.front().elements;
    }
    else if (outputs.size() == 6U) {
        std::sort(outputs.begin(), outputs.end(), [](const OutputBinding& left,
                                                     const OutputBinding& right) {
            if (left.stride != right.stride) return left.stride < right.stride;
            return left.role < right.role;
        });
        std::size_t total_rows = 0U;
        std::size_t total_elements = 0U;
        output_data_type_ = outputs.front().data_type;
        for (std::size_t index = 0; index < outputs.size(); ++index) {
            const OutputBinding& output = outputs[index];
            const int expected_role = index % 2U == 0U ? 1 : 2;
            const int expected_channels = expected_role == 1 ? 64 : 80;
            const infer1::DataType expected_type = infer1::DataType::kBF;
            if (output.stride == 0 || output.role != expected_role ||
                output.dimensions.nbDims != 2 ||
                output.dimensions.d[0] != expected_channels ||
                output.dimensions.d[1] <= 0 ||
                output.data_type != expected_type) {
                std::cerr << "Invalid YOLOv8 planar output: " << output.name << std::endl;
                return false;
            }
            if (index % 2U == 0U) total_rows += output.dimensions.d[1];
            else if (output.dimensions.d[1] != outputs[index - 1U].dimensions.d[1]) {
                return false;
            }
            total_elements += output.elements;
            output_names_.push_back(output.name);
        }
        output_dimensions_ = infer1::Dims{};
        output_dimensions_.nbDims = 2;
        output_dimensions_.d[0] = static_cast<int>(total_rows);
        output_dimensions_.d[1] = 144;
        output_tensor_size_ = total_elements;
        output_name_.clear();
    }
    else {
        std::cerr << "YOLOv8 engine must expose one normalized output or six DFL bindings."
                  << std::endl;
        return false;
    }

    // Allocate host and device buffers for every engine binding.
    buffer_ptr_ = std::make_shared<samplesCommon::RppBufferManager>(engine_ptr_);
    if (buffer_ptr_ == nullptr) {
        return false;
    }

    // Create the execution context used by enqueue().
    context_ptr_.reset(engine_ptr_->createExecutionContext());
    if (context_ptr_ == nullptr) return false;

    if (staged_backbone_) {
        backbone_buffer_ptr_ =
            std::make_shared<samplesCommon::RppBufferManager>(backbone_engine_ptr_);
        if (backbone_buffer_ptr_ == nullptr) return false;
        backbone_context_ptr_.reset(backbone_engine_ptr_->createExecutionContext());
        if (backbone_context_ptr_ == nullptr) return false;

        for (int index = 0; index < backbone_engine_ptr_->getNbBindings(); ++index) {
            if (!backbone_engine_ptr_->bindingIsInput(index)) continue;
            input_name_ = backbone_engine_ptr_->getBindingName(index);
            const infer1::Dims dimensions =
                backbone_engine_ptr_->getBindingDimensions(index);
            input_data_type_ = backbone_engine_ptr_->getBindingDataType(index);
            if (!parseInputSpatialDims(dimensions, input_width_, input_height_)) {
                return false;
            }
        }
        constexpr std::size_t kBoundaryAllocationUnit = 1U * 1024U * 1024U;
        stage_boundary_buffers_.reserve(stage_boundary_names_.size());
        for (std::size_t boundary_index = 0;
             boundary_index < stage_boundary_names_.size(); ++boundary_index) {
            const std::string& boundary_name =
                stage_boundary_names_[boundary_index];
            const int backbone_output_index =
                backbone_engine_ptr_->getBindingIndex(boundary_name.c_str());
            const std::size_t logical_bytes =
                backbone_buffer_ptr_->size(boundary_name);
            if (backbone_output_index < 0 ||
                logical_bytes == samplesCommon::RppBufferManager::kINVALID_SIZE_VALUE) {
                return false;
            }
            if (boundary_index >= stage_boundary_bytes_.size() ||
                logical_bytes != stage_boundary_bytes_[boundary_index]) {
                return false;
            }

            // SDK 1.6.12.1 may emit one final tiled CDMA write beyond the
            // logical size of an external Slice output. Keep one rounded DDR
            // guard unit while exposing only the original tensor dimensions
            // to both engines. This is device memory padding, not model data.
            const std::size_t padded_bytes =
                ((logical_bytes + kBoundaryAllocationUnit - 1U) /
                 kBoundaryAllocationUnit + 1U) * kBoundaryAllocationUnit;
            void* boundary = nullptr;
            if (rtMalloc(&boundary, padded_bytes) != rtError_t::rtSuccess ||
                boundary == nullptr) {
                std::cerr << "Unable to allocate padded YOLOv8 stage boundary ("
                          << padded_bytes << " bytes)." << std::endl;
                return false;
            }
            stage_boundary_buffers_.push_back(boundary);
            backbone_buffer_ptr_->getDeviceBindings()[
                static_cast<std::size_t>(backbone_output_index)] = boundary;
        }
        const int stage_input_index =
            engine_ptr_->getBindingIndex(stage_combined_name_.c_str());
        if (stage_input_index < 0 || stage_combined_bytes_ == 0U) {
            std::cerr << "Unable to allocate the combined YOLOv8 stage boundary."
                      << std::endl;
            return false;
        }
        stage_direct_boundary_binding_ =
            stage_boundary_buffers_.size() == 1U &&
            stage_boundary_offsets_.size() == 1U &&
            stage_boundary_bytes_.size() == 1U &&
            stage_boundary_offsets_[0] == 0U &&
            stage_boundary_bytes_[0] == stage_combined_bytes_;
        if (stage_direct_boundary_binding_) {
            stage_combined_buffer_ = stage_boundary_buffers_[0];
            std::cout << "[ENGINE  ] Direct single-frontier device binding; "
                         "DDR join copy omitted."
                      << std::endl;
        } else if (rtMalloc(&stage_combined_buffer_, stage_combined_bytes_) !=
                       rtError_t::rtSuccess ||
                   stage_combined_buffer_ == nullptr) {
            std::cerr << "Unable to allocate the combined YOLOv8 stage boundary."
                      << std::endl;
            return false;
        }
        buffer_ptr_->getDeviceBindings()[static_cast<std::size_t>(stage_input_index)] =
            stage_combined_buffer_;
    }
    return !input_name_.empty();
}

/**
 * @brief Return the device buffer associated with the model input binding.
 */
void* RppInferEngine::getInputDeviceBuffer() const
{
    const auto& buffers = staged_backbone_ ? backbone_buffer_ptr_ : buffer_ptr_;
    return buffers == nullptr ? nullptr : buffers->getDeviceBuffer(input_name_);
}

/**
 * @brief Return the device buffer associated with the model output binding.
 */
void* RppInferEngine::getOutputDeviceBuffer() const
{
    if (output_is_planar_dfl_) return nullptr;
    return buffer_ptr_ == nullptr ? nullptr : buffer_ptr_->getDeviceBuffer(output_name_);
}

std::vector<const void*> RppInferEngine::getPlanarDflOutputDeviceBuffers() const
{
    std::vector<const void*> outputs;
    if (!output_is_planar_dfl_ || buffer_ptr_ == nullptr) return outputs;
    if (output_names_.size() != 6U) return outputs;
    outputs.reserve(output_names_.size());
    for (const std::string& output_name : output_names_) {
        const void* output = buffer_ptr_->getDeviceBuffer(output_name);
        if (output == nullptr) return {};
        outputs.push_back(output);
    }
    return outputs;
}

bool RppInferEngine::ensureExecutionContext()
{
    if (context_ptr_ != nullptr &&
        (!staged_backbone_ || backbone_context_ptr_ != nullptr)) return true;
    if (engine_ptr_ == nullptr) return false;
    if (context_ptr_ == nullptr) {
        context_ptr_.reset(engine_ptr_->createExecutionContext());
    }
    if (staged_backbone_ && backbone_context_ptr_ == nullptr) {
        if (backbone_engine_ptr_ == nullptr) return false;
        backbone_context_ptr_.reset(backbone_engine_ptr_->createExecutionContext());
    }
    return context_ptr_ != nullptr &&
        (!staged_backbone_ || backbone_context_ptr_ != nullptr);
}

/**
 * @brief Queue one model inference using current device bindings.
 */
bool RppInferEngine::enqueueContext(rtStream_t stream)
{
    if (buffer_ptr_ == nullptr || stream == nullptr || !ensureExecutionContext()) {
        sample::LOG_ERROR() << "RPP inference engine has not been initialized." << std::endl;
        return false;
    }

    if (staged_backbone_ &&
        !backbone_context_ptr_->enqueue(
            1, backbone_buffer_ptr_->getDeviceBindings().data(), stream, nullptr)) {
        sample::LOG_ERROR() << "YOLOv8 backbone stage inference failed." << std::endl;
        return false;
    }
    if (staged_backbone_ && !stage_direct_boundary_binding_) {
        if (stage_combined_buffer_ == nullptr ||
            stage_boundary_buffers_.size() != stage_boundary_offsets_.size() ||
            stage_boundary_buffers_.size() != stage_boundary_bytes_.size()) {
            return false;
        }
        for (std::size_t index = 0; index < stage_boundary_buffers_.size(); ++index) {
            void* destination = static_cast<void*>(
                static_cast<char*>(stage_combined_buffer_) +
                stage_boundary_offsets_[index]);
            if (rtMemcpyAsync(destination, stage_boundary_buffers_[index],
                              stage_boundary_bytes_[index],
                              rtMemcpyDeviceToDevice, stream) != rtSuccess) {
                sample::LOG_ERROR() << "YOLOv8 device frontier join failed."
                                    << std::endl;
                return false;
            }
        }
    }
    const bool ok = context_ptr_->enqueue(
        1, buffer_ptr_->getDeviceBindings().data(), stream, nullptr);
    if (!ok) {
        sample::LOG_ERROR() << "do inference failed." << std::endl;
        return false;
    }
    return true;
}

/**
 * @brief Public asynchronous inference entry point used by the YOLO pipeline.
 */
bool RppInferEngine::enqueue(rtStream_t stream)
{
    return enqueueContext(stream);
}

bool RppInferEngine::dumpOutputBindings(const std::string& output_prefix,
                                        rtStream_t stream) const
{
    if (output_prefix.empty() || stream == nullptr || engine_ptr_ == nullptr ||
        buffer_ptr_ == nullptr || output_names_.empty()) {
        return false;
    }
    const std::filesystem::path prefix(output_prefix);
    if (prefix.has_parent_path()) {
        std::error_code error;
        std::filesystem::create_directories(prefix.parent_path(), error);
        if (error) return false;
    }
    std::ofstream manifest(output_prefix + ".manifest.json",
                           std::ios::out | std::ios::trunc);
    if (!manifest) return false;
    manifest << "{\n  \"debug_only\": true,\n  \"bindings\": [\n";
    for (std::size_t output_index = 0; output_index < output_names_.size();
         ++output_index) {
        const std::string& name = output_names_[output_index];
        const int binding_index = engine_ptr_->getBindingIndex(name.c_str());
        if (binding_index < 0 || engine_ptr_->bindingIsInput(binding_index)) {
            return false;
        }
        const infer1::Dims dimensions =
            engine_ptr_->getBindingDimensions(binding_index);
        const infer1::DataType data_type =
            engine_ptr_->getBindingDataType(binding_index);
        const std::size_t elements = samplesCommon::volume(dimensions);
        const std::size_t bytes = elements * samplesCommon::getElementSize(data_type);
        const void* device = buffer_ptr_->getDeviceBuffer(name);
        if (device == nullptr || bytes == 0U) return false;

        std::string safe_name = name;
        for (char& character : safe_name) {
            const bool valid = (character >= 'a' && character <= 'z') ||
                (character >= 'A' && character <= 'Z') ||
                (character >= '0' && character <= '9') ||
                character == '_' || character == '-';
            if (!valid) character = '_';
        }
        const std::string type_name = samplesCommon::data_type_to_string(data_type);
        const std::string file_path = output_prefix + "." + safe_name +
            (data_type == infer1::DataType::kBF ? ".bf16.bin" : ".fp32.bin");
        void* host = nullptr;
        if (rtHostAlloc(&host, bytes, 0U) != rtSuccess || host == nullptr) {
            return false;
        }
        const bool copied =
            rtMemcpyAsync(host, device, bytes, rtMemcpyDeviceToHost, stream) == rtSuccess &&
            rtStreamSynchronize(stream) == rtSuccess;
        if (!copied) {
            rtFreeHost(host);
            return false;
        }
        std::ofstream output(file_path, std::ios::binary | std::ios::trunc);
        if (!output.write(static_cast<const char*>(host),
                          static_cast<std::streamsize>(bytes))) {
            rtFreeHost(host);
            return false;
        }
        output.close();
        rtFreeHost(host);

        manifest << "    {\"name\": \"" << name << "\", \"dtype\": \""
                 << type_name << "\", \"shape\": [";
        for (int axis = 0; axis < dimensions.nbDims; ++axis) {
            if (axis != 0) manifest << ", ";
            manifest << dimensions.d[axis];
        }
        manifest << "], \"elements\": " << elements
                 << ", \"bytes\": " << bytes
                 << ", \"file\": \""
                 << std::filesystem::path(file_path).filename().string() << "\"}"
                 << (output_index + 1U == output_names_.size() ? "\n" : ",\n");
        std::cout << "[DEBUG   ] Dumped inference binding " << name
                  << " -> " << file_path << " (" << bytes << " bytes)\n";
    }
    manifest << "  ]\n}\n";
    return static_cast<bool>(manifest);
}

bool RppInferEngine::dumpInputBinding(const std::string& output_prefix,
                                      rtStream_t stream) const
{
    const auto& input_engine = staged_backbone_ ? backbone_engine_ptr_ : engine_ptr_;
    const auto& input_buffers = staged_backbone_ ? backbone_buffer_ptr_ : buffer_ptr_;
    if (output_prefix.empty() || stream == nullptr || input_engine == nullptr ||
        input_buffers == nullptr || input_name_.empty()) {
        return false;
    }
    const int binding_index = input_engine->getBindingIndex(input_name_.c_str());
    if (binding_index < 0 || !input_engine->bindingIsInput(binding_index)) return false;
    const infer1::Dims dimensions = input_engine->getBindingDimensions(binding_index);
    const infer1::DataType data_type = input_engine->getBindingDataType(binding_index);
    const std::size_t elements = samplesCommon::volume(dimensions);
    const std::size_t bytes = elements * samplesCommon::getElementSize(data_type);
    const void* device = input_buffers->getDeviceBuffer(input_name_);
    if (device == nullptr || bytes == 0U) return false;

    void* host = nullptr;
    if (rtHostAlloc(&host, bytes, 0U) != rtSuccess || host == nullptr) return false;
    const bool copied =
        rtMemcpyAsync(host, device, bytes, rtMemcpyDeviceToHost, stream) == rtSuccess &&
        rtStreamSynchronize(stream) == rtSuccess;
    if (!copied) {
        rtFreeHost(host);
        return false;
    }
    const std::string file_path = output_prefix + ".model_input.fp32.bin";
    std::ofstream output(file_path, std::ios::binary | std::ios::trunc);
    const bool written = static_cast<bool>(
        output.write(static_cast<const char*>(host),
                     static_cast<std::streamsize>(bytes)));
    output.close();
    rtFreeHost(host);
    if (!written) return false;
    std::cout << "[DEBUG   ] Dumped model input " << input_name_
              << " -> " << file_path << " (" << bytes << " bytes)\n";
    return true;
}
