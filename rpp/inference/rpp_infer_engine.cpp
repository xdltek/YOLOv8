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
    const auto configure_input = [this](infer1::INetworkDefinition& definition) {
        if (!use_bf16_input_) return true;
        if (definition.getNbInputs() != 1 ||
            definition.getInput(0)->getType() != infer1::DataType::kFLOAT) {
            std::cerr << "BF16 input mode requires one FP32 image input in the ONNX model."
                      << std::endl;
            return false;
        }
        auto* input = definition.getInput(0);
        input->setType(infer1::DataType::kBF);
        input->setAllowedFormats(1U << static_cast<unsigned>(infer1::TensorFormat::kLINEAR));
        return true;
    };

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
    const bool planar_dfl_output =
        channel_major && feature_count == 84 && output_rows > 8400;
    // Prefer one complete backbone engine when its externally visible BF16
    // frontier plus the six planar DFL bindings fit the validated 22 MiB SRAM
    // planning budget. Wider or larger combinations retain the accepted
    // SRAM-safe backbone cut.
    // This is derived from tensor shapes, not a model-name or resolution list.
    constexpr std::size_t kSramSafetyBytes = 22U * 1024U * 1024U;
    std::vector<std::string> boundary_tensor_names {
        "/model.3/act/Mul_output_0"};
    bool stage_early_backbone = false;
    if (planar_dfl_output) {
        infer1::ITensor* frontier = findTensorByName(
            *network, boundary_tensor_names.front());
        if (frontier == nullptr) {
            std::cerr << "Unable to locate YOLOv8 backbone frontier tensor: "
                      << boundary_tensor_names.front() << std::endl;
            return false;
        }
        infer1::Dims frontier_dims = frontier->getDimensions();
        if (frontier_dims.nbDims < 2) return false;
        for (int axis = 0; axis < frontier_dims.nbDims; ++axis) {
            if (frontier_dims.d[axis] <= 0) return false;
        }
        std::size_t frontier_bytes =
            static_cast<std::size_t>(samplesCommon::volume(frontier_dims)) * 2U;
        // When the first cut tensor itself exceeds the usable SRAM budget, move
        // the cut past the following C2f block. Its output is the complete DAG
        // frontier for both the downsample path and the later neck skip edge.
        // It is still channel-split into bounded BF16 DDR bindings below.
        if (frontier_bytes > kSramSafetyBytes) {
            boundary_tensor_names.front() = "/model.4/cv2/act/Mul_output_0";
            frontier = findTensorByName(*network, boundary_tensor_names.front());
            if (frontier == nullptr) {
                std::cerr << "Unable to locate extended YOLOv8 backbone frontier tensor: "
                          << boundary_tensor_names.front() << std::endl;
                return false;
            }
            frontier_dims = frontier->getDimensions();
            if (frontier_dims.nbDims < 2) return false;
            for (int axis = 0; axis < frontier_dims.nbDims; ++axis) {
                if (frontier_dims.d[axis] <= 0) return false;
            }
            frontier_bytes =
                static_cast<std::size_t>(samplesCommon::volume(frontier_dims)) * 2U;

            // A frontier above 32 MiB needs one more stage-local C2f block to
            // move out of the downstream engine. Preserve the model.4 skip and
            // add model.6 as the main-path tensor: together they form the
            // complete DAG frontier consumed by the remaining neck.
            constexpr std::size_t kExtendedFrontierTriggerBytes =
                32U * 1024U * 1024U;
            if (frontier_bytes > kExtendedFrontierTriggerBytes) {
                boundary_tensor_names.push_back(
                    "/model.6/cv2/act/Mul_output_0");
                boundary_tensor_names.push_back(
                    "/model.9/cv2/act/Mul_output_0");
            }
        }
        std::size_t total_frontier_bytes = 0U;
        for (const std::string& tensor_name : boundary_tensor_names) {
            infer1::ITensor* tensor = findTensorByName(*network, tensor_name);
            if (tensor == nullptr) return false;
            const infer1::Dims dims = tensor->getDimensions();
            if (dims.nbDims < 2) return false;
            for (int axis = 0; axis < dims.nbDims; ++axis) {
                if (dims.d[axis] <= 0) return false;
            }
            total_frontier_bytes +=
                static_cast<std::size_t>(samplesCommon::volume(dims)) * 2U;
        }
        constexpr std::size_t kPlanarDflChannels = 64U + 80U;
        const std::size_t planar_output_bytes =
            static_cast<std::size_t>(output_rows) * kPlanarDflChannels * 2U;
        const std::size_t planned_bytes =
            total_frontier_bytes + planar_output_bytes;
        // SDK 1.6.12.1 validation also showed that wider YOLOv8 backbones can
        // select a different BF16 fusion path when the explicit frontier is
        // removed. Keep that accepted frontier for widths above 128 channels;
        // n/s profiles use one engine only after byte-identical output checks.
        const bool wide_frontier = frontier_dims.d[0] > 128;
        stage_early_backbone = planned_bytes > kSramSafetyBytes || wide_frontier;
        const char* engine_plan = !stage_early_backbone
            ? "single-engine"
            : (boundary_tensor_names.size() > 1U
                   ? "three-engine" : "two-engine");
        std::cout << "[ENGINE  ] Backbone SRAM plan: " << engine_plan
                  << ", frontier+planar-output="
                  << (static_cast<double>(planned_bytes) /
                      static_cast<double>(1024U * 1024U))
                  << " MiB, frontier-channels=" << frontier_dims.d[0]
                  << ", frontier-tensors=" << boundary_tensor_names.size()
                  << ", boundary=" << boundary_tensor_names.back()
                  << ", budget=22 MiB" << std::endl;
    }
    // On SDK 1.6.12.1, changing the input binding can change the compiled
    // execution of the extended, three-stage backbone. Keep its FP32 input.
    if (use_bf16_input_ && stage_early_backbone && boundary_tensor_names.size() > 1U) {
        use_bf16_input_ = false;
        std::cout << "[ENGINE  ] Using a linear FP32 input for the three-engine SRAM plan."
                  << std::endl;
    }

    // Large static profiles expose the complete DAG frontier as bounded linear
    // BF16 device bindings. The parts are joined with same-stream Device-to-Device
    // copies in DDR, so the downstream stage sees every original tensor shape
    // without an OpenRT Concat or any Host transfer.
    if (stage_early_backbone) {
        constexpr std::size_t kMaxFrontierBindingBytes =
            10U * 1024U * 1024U - 1U;
        const uint32_t linear =
            1U << static_cast<uint32_t>(infer1::TensorFormat::kLINEAR);
        struct FrontierSpec
        {
            std::string tensor_name;
            std::string input_name;
            infer1::Dims dimensions;
            std::size_t bytes;
            std::size_t combined_offset;
            std::size_t first_part;
            int part_count;
            int channels_per_part;
            std::size_t bytes_per_channel;
        };
        std::vector<FrontierSpec> frontier_specs;
        stage_boundary_names_.clear();
        stage_boundary_offsets_.clear();
        stage_boundary_bytes_.clear();
        stage_input_names_.clear();
        stage_input_offsets_.clear();
        stage_combined_bytes_ = 0U;
        for (std::size_t tensor_index = 0;
             tensor_index < boundary_tensor_names.size(); ++tensor_index) {
            infer1::ITensor* original = findTensorByName(
                *network, boundary_tensor_names[tensor_index]);
            if (original == nullptr) return false;
            const infer1::Dims dims = original->getDimensions();
            if (dims.nbDims < 2 || dims.d[0] <= 0) return false;
            for (int axis = 0; axis < dims.nbDims; ++axis) {
                if (dims.d[axis] <= 0) return false;
            }
            const std::size_t bytes =
                static_cast<std::size_t>(samplesCommon::volume(dims)) * 2U;
            const std::size_t bytes_per_channel =
                bytes / static_cast<std::size_t>(dims.d[0]);
            int part_count = static_cast<int>(
                (bytes + kMaxFrontierBindingBytes - 1U) /
                kMaxFrontierBindingBytes);
            part_count = std::max(part_count, 1);
            while (part_count < dims.d[0] && dims.d[0] % part_count != 0) {
                ++part_count;
            }
            if (dims.d[0] % part_count != 0) return false;
            const int channels_per_part = dims.d[0] / part_count;
            FrontierSpec spec {
                boundary_tensor_names[tensor_index],
                "yolov8_stage_frontier_" + std::to_string(tensor_index) + "_bf16",
                dims,
                bytes,
                stage_combined_bytes_,
                stage_boundary_names_.size(),
                part_count,
                channels_per_part,
                bytes_per_channel};
            stage_input_names_.push_back(spec.input_name);
            stage_input_offsets_.push_back(spec.combined_offset);
            for (int part = 0; part < part_count; ++part) {
                stage_boundary_names_.push_back(
                    "yolov8_stage_frontier_" + std::to_string(tensor_index) +
                    "_part_" + std::to_string(part) + "_bf16");
                stage_boundary_offsets_.push_back(
                    spec.combined_offset +
                    static_cast<std::size_t>(part * channels_per_part) *
                    bytes_per_channel);
                stage_boundary_bytes_.push_back(
                    static_cast<std::size_t>(channels_per_part) *
                    bytes_per_channel);
            }
            stage_combined_bytes_ += bytes;
            frontier_specs.push_back(spec);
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
        if (!configure_input(*backbone_network)) return false;
        backbone_network->unmarkOutput(*backbone_network->getOutput(0));
        // The first engine ends at the earliest complete frontier. A wider
        // profile may add a middle engine below; asking this engine to compute
        // both frontier tensors would recreate the SRAM peak that the cut is
        // intended to remove.
        for (const FrontierSpec& spec : {frontier_specs.front()}) {
            infer1::ITensor* backbone_frontier = findTensorByName(
                *backbone_network, spec.tensor_name);
            if (backbone_frontier == nullptr) return false;
            for (int part = 0; part < spec.part_count; ++part) {
                infer1::Dims start{};
                infer1::Dims size = spec.dimensions;
                infer1::Dims stride{};
                start.nbDims = spec.dimensions.nbDims;
                stride.nbDims = spec.dimensions.nbDims;
                for (int axis = 0; axis < spec.dimensions.nbDims; ++axis) {
                    start.d[axis] = 0;
                    stride.d[axis] = 1;
                }
                start.d[0] = part * spec.channels_per_part;
                size.d[0] = spec.channels_per_part;
                infer1::ISliceLayer* output = backbone_network->addSlice(
                    *backbone_frontier, start, size, stride);
                if (output == nullptr) return false;
                output->setPrecision(infer1::DataType::kBF);
                output->setOutputType(0, infer1::DataType::kBF);
                output->getOutput(0)->setType(infer1::DataType::kBF);
                output->getOutput(0)->setAllowedFormats(linear);
                const std::size_t boundary_index =
                    spec.first_part + static_cast<std::size_t>(part);
                output->getOutput(0)->setName(
                    stage_boundary_names_[boundary_index].c_str());
                backbone_network->markOutput(*output->getOutput(0));
            }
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

        // When the retained frontier contains a later main-path tensor plus an
        // earlier skip tensor, isolate the intervening block in a middle engine.
        // This preserves the complete DAG frontier in DDR without making the
        // first engine carry the model.4-to-model.6 activation peak.
        if (frontier_specs.size() > 1U) {
            const FrontierSpec& input_spec = frontier_specs.front();
            std::unique_ptr<infer1::IBuilder> middle_builder {
                infer1::createInferBuilder(sample::gLogger.getLogger())};
            std::unique_ptr<infer1::INetworkDefinition> middle_network {
                middle_builder == nullptr ? nullptr : middle_builder->createNetwork()};
            std::unique_ptr<infer1::IBuilderConfig> middle_config {
                middle_builder == nullptr ? nullptr :
                    middle_builder->createBuilderConfig()};
            std::unique_ptr<onnxparser::IParser> middle_parser {
                middle_network == nullptr ? nullptr :
                    onnxparser::createParser(
                        *middle_network, sample::gLogger.getLogger())};
            if (middle_builder == nullptr || middle_network == nullptr ||
                middle_config == nullptr || middle_parser == nullptr ||
                onnx_parser(onnx_model_path_, middle_builder.get(),
                            middle_network.get(), middle_parser.get()) != 0 ||
                middle_network->getNbOutputs() != 1) {
                std::cerr << "Unable to create the YOLOv8 middle stage."
                          << std::endl;
                return false;
            }
            middle_network->unmarkOutput(*middle_network->getOutput(0));
            infer1::ITensor* middle_original_input = findTensorByName(
                *middle_network, input_spec.tensor_name);
            if (middle_original_input == nullptr) return false;
            infer1::ITensor* middle_input = middle_network->addInput(
                input_spec.input_name.c_str(), infer1::DataType::kBF,
                input_spec.dimensions);
            if (middle_input == nullptr) return false;
            middle_input->setAllowedFormats(linear);
            infer1::IIdentityLayer* middle_materialize =
                middle_network->addIdentity(*middle_input);
            if (middle_materialize == nullptr) return false;
            middle_materialize->setPrecision(infer1::DataType::kFLOAT);
            middle_materialize->setOutputType(0, infer1::DataType::kFLOAT);
            middle_materialize->getOutput(0)->setType(infer1::DataType::kFLOAT);
            middle_materialize->getOutput(0)->setName(
                "yolov8_middle_input_materialized_fp32");
            infer1::IIdentityLayer* middle_restore =
                middle_network->addIdentity(*middle_materialize->getOutput(0));
            if (middle_restore == nullptr) return false;
            middle_restore->setPrecision(infer1::DataType::kBF);
            middle_restore->setOutputType(0, infer1::DataType::kBF);
            middle_restore->getOutput(0)->setType(infer1::DataType::kBF);
            middle_restore->getOutput(0)->setName(
                "yolov8_middle_input_materialized_bf16");
            for (int layer_index = 0;
                 layer_index < middle_network->getNbLayers(); ++layer_index) {
                infer1::ILayer* layer = middle_network->getLayer(layer_index);
                for (int input_index = 0;
                     input_index < layer->getNbInputs(); ++input_index) {
                    if (layer->getInput(input_index) == middle_original_input) {
                        layer->setInput(
                            input_index, *middle_restore->getOutput(0));
                    }
                }
            }
            for (std::size_t output_index = 1U;
                 output_index < frontier_specs.size(); ++output_index) {
                const FrontierSpec& output_spec = frontier_specs[output_index];
                infer1::ITensor* middle_original_output = findTensorByName(
                    *middle_network, output_spec.tensor_name);
                if (middle_original_output == nullptr) return false;
                for (int part = 0; part < output_spec.part_count; ++part) {
                    infer1::Dims start{};
                    infer1::Dims size = output_spec.dimensions;
                    infer1::Dims stride{};
                    start.nbDims = output_spec.dimensions.nbDims;
                    stride.nbDims = output_spec.dimensions.nbDims;
                    for (int axis = 0;
                         axis < output_spec.dimensions.nbDims; ++axis) {
                        start.d[axis] = 0;
                        stride.d[axis] = 1;
                    }
                    start.d[0] = part * output_spec.channels_per_part;
                    size.d[0] = output_spec.channels_per_part;
                    infer1::ISliceLayer* output = middle_network->addSlice(
                        *middle_original_output, start, size, stride);
                    if (output == nullptr) return false;
                    output->setPrecision(infer1::DataType::kBF);
                    output->setOutputType(0, infer1::DataType::kBF);
                    output->getOutput(0)->setType(infer1::DataType::kBF);
                    output->getOutput(0)->setAllowedFormats(linear);
                    const std::size_t boundary_index =
                        output_spec.first_part + static_cast<std::size_t>(part);
                    output->getOutput(0)->setName(
                        stage_boundary_names_[boundary_index].c_str());
                    middle_network->markOutput(*output->getOutput(0));
                }
            }
            middle_builder->setMaxBatchSize(1);
            middle_config->setMaxWorkspaceSize((size_t)1_GiB);
            middle_config->setFlag(BuilderFlag::kBF16);
            middle_engine_ptr_ = std::shared_ptr<infer1::IEngine>(
                middle_builder->buildEngineWithConfig(
                    *middle_network, *middle_config));
            if (middle_engine_ptr_ == nullptr) {
                std::cerr << "Unable to build the YOLOv8 middle stage."
                          << std::endl;
                return false;
            }
        }

        for (std::size_t tensor_index = 0;
             tensor_index < frontier_specs.size(); ++tensor_index) {
            const FrontierSpec& spec = frontier_specs[tensor_index];
            infer1::ITensor* original = findTensorByName(*network, spec.tensor_name);
            if (original == nullptr) return false;
            infer1::ITensor* stage_input = network->addInput(
                spec.input_name.c_str(), infer1::DataType::kBF, spec.dimensions);
            if (stage_input == nullptr) return false;
            stage_input->setAllowedFormats(linear);
            infer1::IIdentityLayer* materialize = network->addIdentity(*stage_input);
            if (materialize == nullptr) return false;
            materialize->setPrecision(infer1::DataType::kFLOAT);
            materialize->setOutputType(0, infer1::DataType::kFLOAT);
            materialize->getOutput(0)->setType(infer1::DataType::kFLOAT);
            const std::string materialized_name =
                "yolov8_stage_frontier_" + std::to_string(tensor_index) +
                "_materialized_fp32";
            materialize->getOutput(0)->setName(materialized_name.c_str());
            infer1::IIdentityLayer* restore_bf16 = network->addIdentity(
                *materialize->getOutput(0));
            if (restore_bf16 == nullptr) return false;
            restore_bf16->setPrecision(infer1::DataType::kBF);
            restore_bf16->setOutputType(0, infer1::DataType::kBF);
            restore_bf16->getOutput(0)->setType(infer1::DataType::kBF);
            const std::string restored_name =
                "yolov8_stage_frontier_" + std::to_string(tensor_index) +
                "_materialized_bf16";
            restore_bf16->getOutput(0)->setName(restored_name.c_str());
            for (int layer_index = 0; layer_index < network->getNbLayers(); ++layer_index) {
                infer1::ILayer* layer = network->getLayer(layer_index);
                for (int input_index = 0; input_index < layer->getNbInputs();
                     ++input_index) {
                    if (layer->getInput(input_index) == original) {
                        layer->setInput(input_index, *restore_bf16->getOutput(0));
                    }
                }
            }
        }
        staged_backbone_ = true;
        std::cout << "[ENGINE  ] SRAM-safe early-backbone frontier: "
                  << stage_boundary_names_.size()
                  << " BF16 parts across " << frontier_specs.size()
                  << " tensors joined in device DDR; largest="
                  << (static_cast<double>(*std::max_element(
                          stage_boundary_bytes_.begin(),
                          stage_boundary_bytes_.end())) /
                      static_cast<double>(1024U * 1024U))
                  << " MiB" << std::endl;
    }

    network->unmarkOutput(*raw_output);
    if (planar_dfl_output) {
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
    if (!staged_backbone_ && !configure_input(*network)) return false;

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
        if (middle_engine_ptr_ != nullptr) {
            middle_buffer_ptr_ =
                std::make_shared<samplesCommon::RppBufferManager>(middle_engine_ptr_);
            if (middle_buffer_ptr_ == nullptr) return false;
            middle_context_ptr_.reset(middle_engine_ptr_->createExecutionContext());
            if (middle_context_ptr_ == nullptr) return false;
        }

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
        stage_boundary_from_middle_.reserve(stage_boundary_names_.size());
        for (std::size_t boundary_index = 0;
             boundary_index < stage_boundary_names_.size(); ++boundary_index) {
            const std::string& boundary_name =
                stage_boundary_names_[boundary_index];
            const int backbone_output_index =
                backbone_engine_ptr_->getBindingIndex(boundary_name.c_str());
            const int middle_output_index = middle_engine_ptr_ == nullptr
                ? -1 : middle_engine_ptr_->getBindingIndex(boundary_name.c_str());
            const bool from_middle = middle_output_index >= 0;
            if ((backbone_output_index >= 0) == from_middle) return false;
            const auto& producer_buffers = from_middle
                ? middle_buffer_ptr_ : backbone_buffer_ptr_;
            const std::size_t logical_bytes = producer_buffers->size(boundary_name);
            if (logical_bytes ==
                samplesCommon::RppBufferManager::kINVALID_SIZE_VALUE) {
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
            stage_boundary_from_middle_.push_back(from_middle);
            producer_buffers->getDeviceBindings()[static_cast<std::size_t>(
                from_middle ? middle_output_index : backbone_output_index)] = boundary;
        }
        if (stage_combined_bytes_ == 0U || stage_input_names_.empty() ||
            stage_input_names_.size() != stage_input_offsets_.size()) {
            std::cerr << "Unable to allocate the combined YOLOv8 stage boundary."
                      << std::endl;
            return false;
        }
        stage_direct_boundary_binding_ =
            stage_input_names_.size() == 1U &&
            stage_input_offsets_[0] == 0U &&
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
        for (std::size_t input_index = 0;
             input_index < stage_input_names_.size(); ++input_index) {
            const int binding_index = engine_ptr_->getBindingIndex(
                stage_input_names_[input_index].c_str());
            if (binding_index < 0 ||
                stage_input_offsets_[input_index] >= stage_combined_bytes_) {
                std::cerr << "Unable to bind YOLOv8 stage frontier input: "
                          << stage_input_names_[input_index] << std::endl;
                return false;
            }
            buffer_ptr_->getDeviceBindings()[
                static_cast<std::size_t>(binding_index)] =
                static_cast<void*>(
                    static_cast<char*>(stage_combined_buffer_) +
                    stage_input_offsets_[input_index]);
        }
        if (middle_engine_ptr_ != nullptr) {
            const int middle_input_index = middle_engine_ptr_->getBindingIndex(
                stage_input_names_.front().c_str());
            if (middle_input_index < 0 || stage_input_offsets_.front() != 0U) {
                std::cerr << "Unable to bind YOLOv8 middle-stage input."
                          << std::endl;
                return false;
            }
            middle_buffer_ptr_->getDeviceBindings()[
                static_cast<std::size_t>(middle_input_index)] =
                stage_combined_buffer_;
        }
    }
    if (use_bf16_input_) {
        const auto& input_engine = staged_backbone_ ? backbone_engine_ptr_ : engine_ptr_;
        const int binding = input_engine->getBindingIndex(input_name_.c_str());
        if (binding < 0 || input_data_type_ != infer1::DataType::kBF ||
            input_engine->getBindingFormat(binding) != infer1::TensorFormat::kLINEAR) {
            std::cerr << "OpenRT did not build the requested linear BF16 input binding."
                      << std::endl;
            return false;
        }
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
        (!staged_backbone_ ||
         (backbone_context_ptr_ != nullptr &&
          (middle_engine_ptr_ == nullptr || middle_context_ptr_ != nullptr)))) {
        return true;
    }
    if (engine_ptr_ == nullptr) return false;
    if (context_ptr_ == nullptr) {
        context_ptr_.reset(engine_ptr_->createExecutionContext());
    }
    if (staged_backbone_ && backbone_context_ptr_ == nullptr) {
        if (backbone_engine_ptr_ == nullptr) return false;
        backbone_context_ptr_.reset(backbone_engine_ptr_->createExecutionContext());
    }
    if (middle_engine_ptr_ != nullptr && middle_context_ptr_ == nullptr) {
        middle_context_ptr_.reset(middle_engine_ptr_->createExecutionContext());
    }
    return context_ptr_ != nullptr &&
        (!staged_backbone_ ||
         (backbone_context_ptr_ != nullptr &&
          (middle_engine_ptr_ == nullptr || middle_context_ptr_ != nullptr)));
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
    const auto join_stage_outputs = [&](bool from_middle) {
        if (stage_combined_buffer_ == nullptr ||
            stage_boundary_buffers_.size() != stage_boundary_offsets_.size() ||
            stage_boundary_buffers_.size() != stage_boundary_bytes_.size() ||
            stage_boundary_buffers_.size() != stage_boundary_from_middle_.size()) {
            return false;
        }
        for (std::size_t index = 0; index < stage_boundary_buffers_.size(); ++index) {
            if (stage_boundary_from_middle_[index] != from_middle) continue;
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
        return true;
    };
    if (staged_backbone_ && !stage_direct_boundary_binding_ &&
        !join_stage_outputs(false)) {
        return false;
    }
    if (middle_context_ptr_ != nullptr) {
        if (!middle_context_ptr_->enqueue(
                1, middle_buffer_ptr_->getDeviceBindings().data(),
                stream, nullptr)) {
            sample::LOG_ERROR() << "YOLOv8 middle stage inference failed."
                                << std::endl;
            return false;
        }
        if (!join_stage_outputs(true)) return false;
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
    const std::string file_path = output_prefix + ".model_input" +
        (data_type == infer1::DataType::kBF ? ".bf16.bin" : ".fp32.bin");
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
