#include "rpp_network_preprocessor.h"
#include "../graph/yolo_network_builder.h"
#include "rpp_network_layout.cuh"
#include "plugins/yuv2rgb_plugin.h"
#include "plugins/linear_resize_plugin.h"
#include "logger.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
/// Convert an interval or elapsed timestamp to milliseconds.
double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
/// Validate a runtime result or test assertion before using its outputs.
bool check(rtError_t status, const char* operation) {
    if (status == rtSuccess) return true;
    std::cerr << "[RPP preprocess] " << operation << " failed: " << int(status) << '\n';
    return false;
}
struct DeviceBuffer {
    void* data = nullptr;
    size_t capacity = 0;
    /// Release the resources owned by this DeviceBuffer object.
    ~DeviceBuffer() { if (data) rtFree(data); }
    /// Reuse an allocation when capacity is sufficient, otherwise replace it safely.
    bool reserve(size_t bytes) {
        if (data && capacity >= bytes) return true;
        if (data) rtFree(data);
        data = nullptr; capacity = 0;
        if (!check(rtMalloc(&data, bytes), "rtMalloc DDR")) return false;
        capacity = bytes; return true;
    }
};
struct SramBuffer {
    void* data = nullptr;
    /// Release the resources owned by this SramBuffer object.
    ~SramBuffer() { if (data) rtFreeSram(data); }
    /// Allocate temporary SRAM for one staging tile.
    bool allocate(size_t bytes) { return check(rtMallocSram(&data, bytes), "rtMallocSram layout"); }
};
}

struct RppNetworkPreprocessor::Impl {
    int model_width = 0, model_height = 0;
    int width = 0, height = 0, storage_width = 0, storage_height = 0;
    bool yuv = false;
    bool rgb_valid = false;
    NetworkPreprocessOptions options;
    DeviceBuffer input, planar, rgb;
    void* pinned = nullptr;
    size_t pinned_capacity = 0;
    rtStream_t owned_stream = nullptr;
    std::unique_ptr<infer1::IEngine> engine;
    std::unique_ptr<infer1::IExecutionContext> context;
    int input_index = -1, u_index = -1, v_index = -1, output_index = -1, rgb_index = -1;

    /// Synchronize and release the shape-specific preprocessing context before its buffers.
    void resetNetwork() {
        context.reset();
        engine.reset();
        if (owned_stream) { rtStreamDestroy(owned_stream); owned_stream = nullptr; }
        width = height = storage_width = storage_height = 0;
        rgb_valid = false;
    }
    /// Release the resources owned by this Impl object.
    ~Impl() {
        resetNetwork();
        if (pinned) rtFreeHost(pinned);
    }
    /// Build the source-layout/size-specific resize and normalization network.
    bool build(int w, int h, int sw, int sh, bool is_yuv) {
        resetNetwork();
        std::unique_ptr<infer1::IBuilder> builder{infer1::createInferBuilder(sample::gLogger.getLogger())};
        if (!builder) return false;
        std::unique_ptr<infer1::INetworkDefinition> network{builder->createNetwork()};
        std::unique_ptr<infer1::IBuilderConfig> config{builder->createBuilderConfig()};
        if (!network || !config) return false;
        // Build the conversion/resize/normalization graph for this source geometry and layout.
        auto tensors=yolograph::appendPreprocess(network.get(),w,h,sw,sh,is_yuv,model_width,model_height,options);
        if(!tensors.feature)return false;
        network->markOutput(*tensors.feature);
        if(tensors.rgb)network->markOutput(*tensors.rgb);
        builder->setMaxBatchSize(1);
        config->setMaxWorkspaceSize(size_t(1) << 30);
        // The standalone output and model input share the BF16 binding contract.
        config->setFlag(infer1::BuilderFlag::kBF16);
        std::cout << "[PREPROC ] Cold-building RPP network " << w << 'x' << h << " -> "
                  << model_width << 'x' << model_height << ", stretch, "
                  << (options.resize_mode == infer1::ResizeMode::kNEAREST ? "nearest" : "linear")
                  << ", " << (options.full_range ? "full" : "limited") << " range, SDK Identity + Scale BF16\n";
        engine.reset(builder->buildEngineWithConfig(*network, *config));
        if (!engine) return false;
        input_index = engine->getBindingIndex(is_yuv ? "preprocess_y" : "preprocess_input");
        u_index=is_yuv?engine->getBindingIndex("preprocess_u"):-1;
        v_index=is_yuv?engine->getBindingIndex("preprocess_v"):-1;
        output_index = engine->getBindingIndex("preprocess_output");
        rgb_index = options.export_rgb && is_yuv ? engine->getBindingIndex("preprocess_rgb") : -1;
        if (input_index < 0 || output_index < 0 || (is_yuv && (u_index<0 || v_index<0)) || (options.export_rgb && is_yuv && rgb_index < 0) ||
            engine->getBindingDataType(output_index) != infer1::DataType::kBF) return false;
        context.reset(engine->createExecutionContext());
        if (!context) return false;
        width = w; height = h; storage_width = sw; storage_height = sh; yuv = is_yuv;
        return true;
    }
};

/// Create empty owned runtime state for later configuration and execution.
RppNetworkPreprocessor::RppNetworkPreprocessor() : impl_(new Impl) {}
/// Release the resources owned by this RppNetworkPreprocessor object.
RppNetworkPreprocessor::~RppNetworkPreprocessor() = default;
/// Validate the destination image size and retain preprocessing options.
bool RppNetworkPreprocessor::init(int w, int h, const NetworkPreprocessOptions& options) {
    impl_.reset(new Impl);
    if (w <= 0 || h <= 0 || w > 8191 || h > 65535 ||
        (options.resize_mode != infer1::ResizeMode::kNEAREST && options.resize_mode != infer1::ResizeMode::kLINEAR)) return false;
    if ((options.resize_impl!=ResizeImplementation::Auto && options.resize_impl!=ResizeImplementation::Sdk &&
         options.resize_impl!=ResizeImplementation::Plugin) ||
        (options.resize_impl==ResizeImplementation::Sdk && options.resize_mode!=infer1::ResizeMode::kNEAREST)) return false;
    impl_->model_width = w; impl_->model_height = h; impl_->options = options;
    return true;
}

/// Stage the input, execute preprocessing and populate the source/model geometry.
bool RppNetworkPreprocessor::run(const PreprocessInput& source, void* destination, LetterboxInfo& geometry,
                                 rtStream_t stream, RppPreprocessProfile* profile) {
    if (profile) *profile = {};
    Impl& p = *impl_;
    p.rgb_valid = false;
    const bool yuv = source.format == PreprocessInputFormat::YUV_I420;
    const bool hwc = source.format == PreprocessInputFormat::RGB_HWC || source.format == PreprocessInputFormat::BGR_HWC;
    const int sw = source.storage_width ? source.storage_width : source.width;
    const int sh = source.storage_height ? source.storage_height : source.height;
    if (p.model_width <= 0 || !source.data || !destination || source.width <= 0 || source.width > 8191 ||
        source.height <= 0 || source.height > 65535 || sw < source.width || sh < source.height ||
        sw > 8191 || sh > 65535 || (!yuv && !hwc && source.format != PreprocessInputFormat::RGB_CHW) ||
        (source.memory_type != PreprocessMemoryType::Host && source.memory_type != PreprocessMemoryType::Device) ||
        (yuv && ((sw & 1) || (sh & 1))) || (!yuv && (sw != source.width || sh != source.height))) {
        std::cerr << "Invalid RPP network preprocessing input/layout.\n"; return false;
    }
    const size_t pixels = size_t(sw) * sh;
    const size_t bytes = yuv ? pixels * 3 / 2 : pixels * 3;
    // The split-capable plugin validates each tile against SRAM capacity.
    if (source.bytes < bytes) {
        std::cerr << "RPP network input is truncated.\n"; return false;
    }
    try {
        if (!p.context || p.width != source.width || p.height != source.height || p.storage_width != sw ||
            p.storage_height != sh || p.yuv != yuv) {
            if (!p.build(source.width, source.height, sw, sh, yuv)) { p.resetNetwork(); return false; }
        }
        if (!stream) {
            if (!p.owned_stream && !check(rtStreamCreate(&p.owned_stream), "rtStreamCreate preprocess")) return false;
            stream = p.owned_stream;
        }
        void* device_input = const_cast<void*>(source.data);
        const auto transfer = Clock::now();
        if (source.memory_type == PreprocessMemoryType::Host) {
            if (!p.input.reserve(bytes)) return false;
            if (p.pinned_capacity < bytes) {
                if (p.pinned) rtFreeHost(p.pinned);
                p.pinned = nullptr; p.pinned_capacity = 0;
                if (!check(rtHostAlloc(&p.pinned, bytes, 0), "rtHostAlloc preprocess")) return false;
                p.pinned_capacity = bytes;
            }
            std::memcpy(p.pinned, source.data, bytes);
            if (!check(rtMemcpyAsync(p.input.data, p.pinned, bytes, rtMemcpyHostToDevice, stream), "H2D preprocess") ||
                !check(rtStreamSynchronize(stream), "sync H2D preprocess")) return false;
            device_input = p.input.data;
            if (profile) { profile->host_to_device_ms = milliseconds(transfer); profile->host_to_device_bytes = bytes; }
        }
        const auto compute = Clock::now();
        if (hwc) {
            const int tile_height = bytes*2 <= (size_t(24)<<20) ? source.height :
                std::min(source.height,std::max(1,int((size_t(8)<<20)/(size_t(source.width)*3))));
            const size_t tile_bytes=size_t(source.width)*tile_height*3;
            SramBuffer raw, packed;
            if (!raw.allocate(tile_bytes) || !packed.allocate(tile_bytes) || !p.planar.reserve(bytes)) return false;
            for(int row=0;row<source.height;row+=tile_height) {
                const int rows=std::min(tile_height,source.height-row);
                const size_t plane=size_t(source.width)*rows;
                auto* src=static_cast<const unsigned char*>(device_input)+size_t(row)*source.width*3;
                if (!check(rtMemcpy(raw.data,src,plane*3,rtMemcpyDeviceToSram),"layout DDR to SRAM")) return false;
                launch_network_pack_rgb(stream,raw.data,packed.data,source.width,rows,
                    source.format==PreprocessInputFormat::BGR_HWC);
                if (!check(rtStreamSynchronize(stream),"sync RGB layout")) return false;
                if(rows==source.height) {
                    if(!check(rtMemcpy(p.planar.data,packed.data,plane*3,rtMemcpySramToDevice),"layout SRAM to DDR")) return false;
                } else for(int c=0;c<3;++c) {
                    auto* dst=static_cast<unsigned char*>(p.planar.data)+(size_t(c)*source.height+row)*source.width;
                    auto* src_plane=static_cast<unsigned char*>(packed.data)+size_t(c)*plane;
                    if (!check(rtMemcpy(dst,src_plane,plane,rtMemcpySramToDevice),"layout SRAM to DDR")) return false;
                }
            }
            device_input = p.planar.data;
        }
        std::vector<void*> bindings(p.engine->getNbBindings(), nullptr);
        bindings[p.input_index] = device_input;
        if(yuv) {
            auto* base=static_cast<unsigned char*>(device_input);
            bindings[p.u_index]=base+pixels;bindings[p.v_index]=base+pixels+pixels/4;
        }
        bindings[p.output_index] = destination;
        if (p.options.export_rgb) {
            if (!p.rgb.reserve(size_t(source.width) * source.height * 3)) return false;
            if (yuv) bindings[p.rgb_index] = p.rgb.data;
            else if (!check(rtMemcpy(p.rgb.data, device_input, size_t(source.width) * source.height * 3,
                                     rtMemcpyDeviceToDevice), "export RGB DDR")) return false;
        }
        // Submit preprocessing only after the source layout and all bindings are ready.
        if (!p.context->enqueue(1, bindings.data(), stream, nullptr) ||
            !check(rtStreamSynchronize(stream), "sync RPP preprocess network")) return false;
        p.rgb_valid = p.options.export_rgb;
        geometry = {};
        geometry.source_width = source.width; geometry.source_height = source.height;
        geometry.model_width = geometry.resized_width = p.model_width;
        geometry.model_height = geometry.resized_height = p.model_height;
        geometry.scale_x = float(p.model_width) / source.width;
        geometry.scale_y = float(p.model_height) / source.height;
        geometry.scale = geometry.scale_x; // Legacy metadata fallback; restoration uses both axes.
        if (profile) {
            // Fused network execution cannot be attributed to individual layer times here.
            profile->resize_normalize_ms = milliseconds(compute);
            profile->total_ms = milliseconds(compute);
        }
        return true;
    } catch (const std::exception& error) {
        std::cerr << "RPP preprocessing network failed: " << error.what() << '\n';
        p.resetNetwork(); return false;
    }
}
/// Borrow the device RGB output only after preprocessing completed successfully.
const void* RppNetworkPreprocessor::rgbDeviceBuffer() const {
    return impl_->rgb_valid ? impl_->rgb.data : nullptr;
}
/// Return the byte count of the currently valid device RGB output.
size_t RppNetworkPreprocessor::rgbBytes() const {
    return rgbDeviceBuffer() ? size_t(impl_->width) * impl_->height * 3 : 0;
}
