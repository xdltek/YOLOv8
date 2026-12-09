/*
 * This file is part of the Azurengine OpenStream software.
 *
 * Copyright (c) 2024-present,  Azurengine, Inc.
 * All rights reserved.
 *
 * This source code is licensed under both the BSD-style license (found in the
 * LICENSE file in the root directory of this source tree) and the GPLv2 (found
 * in the COPYING file in the root directory of this source tree).
 * You may select, at your option, one of the above-listed licenses.
 */

#pragma once
#include <string>
#include "InferRuntimeCommon.h"

class YoloYUV2RGBPlugin : public infer1::IPluginV2,
                      public infer1::IPluginV2SplitExt,
                      public infer1::IPluginV2IODomain
{
public:
    /// Retain plugin parameters and initialize its shape/layout state.
    YoloYUV2RGBPlugin() = default;
    /// Retain plugin parameters and initialize its shape/layout state.
    YoloYUV2RGBPlugin(const void *serialData, size_t serialLength);

    /// Return the plugin identifier used by the SDK registry.
    const char *getPluginType() const ORTNOEXCEPT override;

    /// Return the plugin ABI version string.
    const char *getPluginVersion() const ORTNOEXCEPT override;

    /// Report the number of output tensors produced by this plugin.
    int getNbOutputs() const ORTNOEXCEPT override;

    /// Validate input ranks and derive the output tensor dimensions.
    infer1::Dims getOutputDimensions(int index, const infer1::Dims *inputs, int nbInputDims) ORTNOEXCEPT override;

    /// Accept only the element types and tensor layout implemented by the kernel.
    bool supportsFormat(infer1::DataType type, infer1::PluginFormat format) const ORTNOEXCEPT override;

    /// Validate and cache the tensor geometry used by subsequent enqueue calls.
    void configureWithFormat(const infer1::Dims *inputDims, int nbInputs, const infer1::Dims *outputDims, int nbOutputs,
                             infer1::DataType type, infer1::PluginFormat format, int maxBatchSize) ORTNOEXCEPT override;

    /// Initialize the plugin lifecycle and return zero on success.
    int initialize() ORTNOEXCEPT override;

    /// Finish the plugin lifecycle before object destruction.
    void terminate() ORTNOEXCEPT override;

    /// Report the temporary workspace bytes required by the SDK callback.
    size_t getWorkspaceSize(int maxBatchSize) const ORTNOEXCEPT override;

    /// Submit this plugin kernel on the caller-provided stream.
    int enqueue(int32_t batchSize, const void *const *inputs, void *const *outputs, void *workspace,
                rtStream_t stream) ORTNOEXCEPT override;

    /// Report the number of bytes in the plugin serialization payload.
    size_t getSerializationSize() const ORTNOEXCEPT override;

    /// Write the plugin configuration to the SDK-provided serialization buffer.
    void serialize(void *buffer) const ORTNOEXCEPT override;

    /// Delete this plugin object through the SDK lifecycle interface.
    void destroy() ORTNOEXCEPT override;

    /// Create an independent plugin instance with the same configuration.
    IPluginV2 *clone() const ORTNOEXCEPT override;

    /// Copy the SDK namespace string into storage owned by this plugin.
    void setPluginNamespace(const char *pluginNamespace) ORTNOEXCEPT override;

    /// Return the namespace string owned by this plugin.
    const char *getPluginNamespace() const ORTNOEXCEPT override;

    /// Report the tensor axes that can be partitioned safely.
    bool supportsSplitAxis(infer1::PluginSplitAxis axis) const ORTNOEXCEPT override;
    /// Map an output tile to the input rows required by the kernel.
    infer1::PluginInputSplitRule getInputSplitRule(int inputIndex) const ORTNOEXCEPT override;
    /// Return the tile boundary alignment required by the input layout.
    int getSplitAlignment(infer1::PluginSplitAxis axis) const ORTNOEXCEPT override;
    /// Reject tile partitions that violate chroma alignment or SRAM capacity.
    bool validateSplitFactor(
        infer1::PluginSplitAxis axis,
        int splitFactor,
        const infer1::Dims *inputDims,
        int nbInputs,
        const infer1::Dims *outputDims,
        int nbOutputs) const ORTNOEXCEPT override;
    /// Describe whether plugin pointers refer to absolute SRAM addresses.
    infer1::PluginIODomain getPluginIODomain() const ORTNOEXCEPT override;

public:
    /// Set the visible image height used by the color conversion plugin.
    void setHeight(int height);
    /// Set the visible image width used by the color conversion plugin.
    void setWidth(int width) ;
    /// Set the active RGB output size for the visible image.
    void setRgbSize(int width,int height) { output_width_=width; output_height_=height; }
    /// Select the BT.601 full-range or limited-range color transform.
    void setFullRange(bool value) { full_range_=value; }
    /// Return the configured visible image height.
    int getHeight();
    /// Return the configured visible image width.
    int getWidth();

private:
    static constexpr int kSerializationVersion = 2;
    static constexpr int kSerializationFieldCount = 8;
    static constexpr int SRAM_SIZE = 24 * 1024 * 1024;

    int height_ = 0;
    int width_ = 0;
    std::string namespace_;

    int rgb_width_ = 0;
    int rgb_height_ = 0;
    int output_width_ = 0, output_height_ = 0;
    bool full_range_ = false;
    bool configured_ = false;
    bool tile_fits_sram_ = false;
};

class YoloYUV2RGBPluginCreator : public infer1::IPluginCreator
{
public:
    /// Return the registered plugin creator name.
    const char *getPluginName() const ORTNOEXCEPT override;

    /// Return the plugin ABI version string.
    const char *getPluginVersion() const ORTNOEXCEPT override;

    /// Expose the plugin creator configuration fields to the SDK.
    const infer1::PluginFieldCollection *getFieldNames() ORTNOEXCEPT override;

    /// Construct a plugin instance from SDK-provided field values.
    infer1::IPluginV2 *createPlugin(const char *name, const infer1::PluginFieldCollection *fc) ORTNOEXCEPT override;

    /// Reconstruct supported plugin state from the serialized payload.
    infer1::IPluginV2 *deserializePlugin(const char *name, const void *serialData, size_t serialLength) ORTNOEXCEPT override;

    /// Copy the SDK namespace string into storage owned by this plugin.
    void setPluginNamespace(const char *pluginNamespace) ORTNOEXCEPT override;

    /// Return the namespace string owned by this plugin.
    const char *getPluginNamespace() const ORTNOEXCEPT override;

private:
    std::string namespace_;
    std::string plugin_name_ = "YoloYUV2RGBPlugin";
    infer1::PluginFieldCollection field_collection_{ 0, nullptr };
};
