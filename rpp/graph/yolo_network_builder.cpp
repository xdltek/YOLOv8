#include "yolo_network_builder.h"
#ifdef YOLO_RPPRT_LEGACY_MASTER
#include "../postprocess/legacy_nms_copy_plugin.h"
#endif
#include "../preprocess/plugins/yuv2rgb_plugin.h"
#include "../preprocess/plugins/linear_resize_plugin.h"
#include <iostream>
#include <stdexcept>
#include "../preprocess/plugins/pack_rgb_plugin.h"
#include <algorithm>
#include <cstring>
#include <limits>
namespace {
/// Set matching layer precision and output tensor storage type.
void type(infer1::ILayer* l,infer1::DataType t){l->setPrecision(t);l->setOutputType(0,t);l->getOutput(0)->setType(t);}
/// Expand BF16 bits to an FP32 value without changing the represented value.
float bf16_to_float(uint16_t value){uint32_t bits=uint32_t(value)<<16;float result;std::memcpy(&result,&bits,4);return result;}
/// Map one selected model-space box through the recorded source-image geometry.
cv::Rect restore_box(const uint16_t* box, const LetterboxInfo& letterbox)
{
    const float cx = bf16_to_float(box[0]);
    const float cy = bf16_to_float(box[1]);
    const float width = bf16_to_float(box[2]);
    const float height = bf16_to_float(box[3]);
    if (width <= 0.0f || height <= 0.0f) {
        return {};
    }

    const float scale_x = letterbox.scale_x > 0.0f ? letterbox.scale_x : letterbox.scale;
    const float scale_y = letterbox.scale_y > 0.0f ? letterbox.scale_y : letterbox.scale;
    float left = ((cx - 0.5f * width) - letterbox.pad_x) / scale_x;
    float top = ((cy - 0.5f * height) - letterbox.pad_y) / scale_y;
    float right = ((cx + 0.5f * width) - letterbox.pad_x) / scale_x;
    float bottom = ((cy + 0.5f * height) - letterbox.pad_y) / scale_y;

    left = std::max(0.0f, std::min(left, static_cast<float>(letterbox.source_width - 1)));
    top = std::max(0.0f, std::min(top, static_cast<float>(letterbox.source_height - 1)));
    right = std::max(0.0f, std::min(right, static_cast<float>(letterbox.source_width - 1)));
    bottom = std::max(0.0f, std::min(bottom, static_cast<float>(letterbox.source_height - 1)));

    const int x0 = static_cast<int>(left);
    const int y0 = static_cast<int>(top);
    const int x1 = static_cast<int>(right);
    const int y1 = static_cast<int>(bottom);
    return {x0, y0, std::max(0, x1 - x0), std::max(0, y1 - y0)};
}
}
namespace yolograph {
/// Append layout/color conversion, resize and BF16 normalization to the supplied network.
PreprocessTensors appendPreprocess(infer1::INetworkDefinition* network,int w,int h,int sw,int sh,bool is_yuv,int model_width,int model_height,const NetworkPreprocessOptions& options,bool hwc,bool bgr,bool fused_graph) {
        infer1::ITensor* source = nullptr;
        infer1::ITensor* tensor = nullptr;
        // Normalize source layout to RGB CHW before resize and numeric normalization.
        if (is_yuv) {
            auto* y = network->addInput("preprocess_y", infer1::DataType::kUINT8, infer1::Dims{3,{1,sh,sw}});
            auto* u = network->addInput("preprocess_u", infer1::DataType::kUINT8, infer1::Dims{3,{1,sh/2,sw/2}});
            auto* v = network->addInput("preprocess_v", infer1::DataType::kUINT8, infer1::Dims{3,{1,sh/2,sw/2}});
            if (!y || !u || !v) return {};
            YoloYUV2RGBPlugin plugin;
            plugin.setRgbSize(sw, h);
            plugin.setFullRange(options.full_range);
            infer1::ITensor* planes[] = {y,u,v};
            auto* layer = network->addPluginV2(planes, 3, plugin);
            if (!layer) return {};
            type(layer, infer1::DataType::kUINT8);
            tensor = layer->getOutput(0);
            if (sw != w) {
                auto* crop = network->addSlice(*tensor, infer1::Dims{3,{0,0,0}},
                    infer1::Dims{3,{3,h,w}},infer1::Dims{3,{1,1,1}});
                if (!crop) return {};
                type(crop,infer1::DataType::kUINT8);tensor=crop->getOutput(0);
            }
        } else {
            source=network->addInput("preprocess_input",infer1::DataType::kUINT8,hwc ? infer1::Dims{3,{1,h,w*3}} : infer1::Dims{3,{3,h,w}});
            if (!source) return {};
            tensor=source;
            if(hwc) {
                YoloPackRGBPlugin pack(w,h,bgr);
                auto* layout=network->addPluginV2(&tensor,1,pack);
                if(!layout)return {};
                type(layout,infer1::DataType::kUINT8);tensor=layout->getOutput(0);
            }
        }
        if (options.export_rgb && is_yuv) {
            tensor->setName("preprocess_rgb");
            // Caller chooses whether RGB is an external output.
        }
        infer1::ILayer* resize = nullptr;
        const size_t budget=size_t(20)<<20;
        // Account for the producer's simultaneously live source/output tensors.
        // Standalone HWC conversion occurs before this CHW graph (hwc=false).
        const size_t working_set=is_yuv ? size_t(sw)*sh*3/2+size_t(sw)*h*3 :
            (hwc ? size_t(w)*h*6 : size_t(w)*h*3+size_t(model_width)*model_height*3);
        const bool nearest=options.resize_mode==infer1::ResizeMode::kNEAREST;
        const bool qualified_small=w<=1920 && h<=1080 && model_width<=640 && model_height<=640;
        bool sdk=false;
        switch(options.resize_impl) {
        case ResizeImplementation::Auto:
            sdk=nearest && working_set<=budget && (!fused_graph || qualified_small);break;
        case ResizeImplementation::Sdk:
            if(!nearest)throw std::runtime_error("SDK resize requires nearest");
            if(working_set>budget)throw std::runtime_error("SDK resize producer exceeds 20 MiB split budget; use auto/plugin");
            sdk=true;break;
        case ResizeImplementation::Plugin:break;
        default:throw std::runtime_error("unknown resize implementation");
        }
        const char* requested=options.resize_impl==ResizeImplementation::Auto?"auto":
            (options.resize_impl==ResizeImplementation::Sdk?"sdk":"plugin");
        std::cout<<"[RESIZE  ] requested="<<requested<<" selected="<<(sdk?"sdk":"plugin")
                 <<" mode="<<(nearest?"nearest":"linear")<<" source="<<w<<'x'<<h
                 <<" target="<<model_width<<'x'<<model_height<<" producer_bytes="<<working_set
                 <<" fused="<<fused_graph<<std::endl;
        if (sdk) {
            auto* sdk_resize = network->addResize(*tensor);
            if (!sdk_resize) return {};
            infer1::Dims target{3, {3, model_height, model_width}};
            sdk_resize->setOutputDimensions(target);
            sdk_resize->setResizeMode(infer1::ResizeMode::kNEAREST);
            sdk_resize->setCoordinateTransformation(infer1::ResizeCoordinateTransformation::kHALF_PIXEL);
            sdk_resize->setNearestRounding(infer1::ResizeRoundMode::kHALF_DOWN);
            resize = sdk_resize;
        } else {
            YoloLinearResizePlugin linear_plugin(model_width, model_height,w,h,options.resize_mode==infer1::ResizeMode::kNEAREST);
            resize = network->addPluginV2(&tensor, 1, linear_plugin);
        }
        if (!resize) return {};
        type(resize, infer1::DataType::kUINT8);
        // Match OpenStream: SDK Identity converts UINT8 to BF16, then SDK
        // Scale applies uniform normalization in the same graph.
        const auto dtype=infer1::DataType::kBF;
        auto* cast=network->addIdentity(*resize->getOutput(0));
        if(!cast)return {};
        type(cast,dtype);
        // FP32 weights preserve the coefficient; input/output tensors remain BF16.
        // The SDK reads weight storage during engine build.
        static const float divisor=1.0f/255.0f;
        const infer1::Weights empty{infer1::DataType::kFLOAT,nullptr,0};
        const infer1::Weights scale{infer1::DataType::kFLOAT,&divisor,1};
        auto* norm=network->addScale(*cast->getOutput(0),infer1::ScaleMode::kUNIFORM,empty,scale,empty);
        if(!norm)return {};
        norm->setMode(infer1::ScaleMode::kUNIFORM);
        norm->setPrecision(dtype);
        norm->setOutputType(0,dtype);
        norm->getOutput(0)->setType(dtype);
        norm->getOutput(0)->setName("preprocess_output");
        return {norm->getOutput(0),options.export_rgb&&is_yuv?tensor:nullptr};

}
/// Append YOLO output conversion, candidate filtering and device NMS to the network.
PostprocessTensors appendPostprocess(infer1::INetworkDefinition* network,infer1::ITensor* raw,const YoloV8Config& config) {
    std::vector<int> dims;auto shape=raw->getDimensions();
    for(int i=0;i<shape.nbDims;++i)if(!(shape.d[i]==1 && dims.empty()))dims.push_back(shape.d[i]);
    if(dims.size()!=2 || (dims[0]!=config.class_count+4 && dims[1]!=config.class_count+4))return {};
    bool channel_major=dims[0]==config.class_count+4;int anchors=dims[channel_major?1:0];
    if(anchors<=0)return {};
    if(shape.nbDims!=2) {
        auto* reshape=network->addShuffle(*raw);if(!reshape)return {};
        reshape->setReshapeDimensions(infer1::Dims{2,{dims[0],dims[1]}});raw=reshape->getOutput(0);
    }
    // Canonicalize the model head to anchor-major rows before extracting boxes and class scores.
    infer1::ITensor* rows = raw;
    if (channel_major) {
        infer1::IShuffleLayer* transpose = network->addShuffle(*raw);
        if (transpose == nullptr) {
            std::cerr << "Failed to add YOLOv8 output transpose." << std::endl;
            return {};
        }
        infer1::Permutation permutation{};
        permutation.order[0] = 1;
        permutation.order[1] = 0;
        transpose->setFirstTranspose(permutation);
        rows = transpose->getOutput(0);
    }

    // Use the BF16 storage format expected by the downstream device suppression path.
    infer1::IIdentityLayer* cast = network->addIdentity(*rows);
    if (cast == nullptr) {
        return {};
    }
    cast->setPrecision(infer1::DataType::kBF);
    cast->setOutputType(0, infer1::DataType::kBF);
    cast->getOutput(0)->setType(infer1::DataType::kBF);

    infer1::Dims start{};
    start.nbDims = 2;
    start.d[0] = 0;
    start.d[1] = 0;
    infer1::Dims stride{};
    stride.nbDims = 2;
    stride.d[0] = 1;
    stride.d[1] = 1;
    infer1::Dims box_size{};
    box_size.nbDims = 2;
    box_size.d[0] = anchors;
    box_size.d[1] = 4;
    infer1::ISliceLayer* boxes = network->addSlice(*cast->getOutput(0), start, box_size, stride);
    if (boxes == nullptr) {
        return {};
    }
    boxes->setPrecision(infer1::DataType::kBF);
    boxes->setOutputType(0, infer1::DataType::kBF);
    boxes->getOutput(0)->setType(infer1::DataType::kBF);
    boxes->getOutput(0)->setName("output_boxes");

    start.d[1] = 4;
    infer1::Dims score_size{};
    score_size.nbDims = 2;
    score_size.d[0] = anchors;
    score_size.d[1] = config.class_count;
    infer1::ISliceLayer* scores = network->addSlice(*cast->getOutput(0), start, score_size, stride);
    if (scores == nullptr) {
        return {};
    }
    scores->setPrecision(infer1::DataType::kBF);
    scores->setOutputType(0, infer1::DataType::kBF);
    scores->getOutput(0)->setType(infer1::DataType::kBF);
    scores->getOutput(0)->setName("output_scores");

    infer1::Dims scalar{};
    scalar.nbDims = 1;
    scalar.d[0] = 1;
    infer1::ITensor* max_output = network->addInput("max_output", infer1::DataType::kINT32, scalar);
    infer1::ITensor* iou = network->addInput("iou_threshold", infer1::DataType::kBF, scalar);
    infer1::ITensor* score = network->addInput("score_threshold", infer1::DataType::kBF, scalar);
    if (max_output == nullptr || iou == nullptr || score == nullptr) {
        return {};
    }

    // Class-agnostic NMS only needs the best class score for each anchor. Make
    // that reduction explicit so large taxonomies (for example OIV7's 601
    // classes) do not exceed the RPP NMS compiler's score-channel capacity.
    infer1::ITensor* nms_scores = scores->getOutput(0);
    if (config.agnostic) {
        infer1::IReduceLayer* best_score = network->addReduce(
            *nms_scores, infer1::ReduceOperation::kMAX, 1U << 1U, true);
        if (best_score == nullptr) {
            return {};
        }
        best_score->setPrecision(infer1::DataType::kBF);
        best_score->setOutputType(0, infer1::DataType::kBF);
        best_score->getOutput(0)->setType(infer1::DataType::kBF);
        nms_scores = best_score->getOutput(0);
    }

    auto* nms_boxes=boxes->getOutput(0);
#ifdef YOLO_RPPRT_LEGACY_MASTER
    // Old master ignores TopKBoxLimit and cannot reliably encode large indices.
    // Reject unsupported contracts before building or submitting a device graph.
    if(config.nms_topk_limit!=512 || anchors>32768 || anchors%2)
        throw std::runtime_error("RPPRT MASTER compatibility requires Top-K 512 and an even anchor count <=32768");
    auto isolate=[&](infer1::ITensor* tensor,int elements,const char* name) {
        if(elements<=0 || elements%2 || size_t(elements)*2>(size_t(20)<<20))
            throw std::runtime_error("legacy NMS input copy exceeds supported BF16 workspace");
        YoloLegacyNmsCopyPlugin plugin(elements);
        auto* layer=network->addPluginV2(&tensor,1,plugin);
        if(!layer)throw std::runtime_error("cannot isolate legacy NMS input");
        layer->setName(name);
        type(layer,infer1::DataType::kBF);
        return layer->getOutput(0);
    };
    // Collect retains the original tensors and their consumer/lifetime edges.
    nms_boxes=isolate(nms_boxes,anchors*4,"legacy_nms_boxes_copy");
    if(!config.agnostic) {
        if(size_t(anchors)*config.class_count>(size_t(10)<<20))
            throw std::runtime_error("legacy class-aware NMS score copy exceeds workspace");
        nms_scores=isolate(nms_scores,anchors*config.class_count,"legacy_nms_scores_copy");
    }
    std::cout<<"[RPPRT COMPAT] legacy master: isolated NMS inputs, fixed SDK candidate budget 512"<<std::endl;
#endif
    infer1::INMSLayer* nms = network->addNMS(*nms_boxes, *nms_scores, *max_output);
    if (nms == nullptr) {
        return {};
    }
    if(config.nms_topk_limit<1 || config.nms_topk_limit>4096)
        throw std::runtime_error("NMS candidate budget must be in [1, 4096]");
    nms->setTopKBoxLimit(config.nms_topk_limit);
    nms->setBoundingBoxFormat(infer1::BoundingBoxFormat::kCENTER_SIZES);
    nms->setInput(3, *iou);
    nms->setInput(4, *score);
    nms->setPrecision(infer1::DataType::kBF);
    nms->setOutputType(0, infer1::DataType::kINT32);
    nms->setOutputType(1, infer1::DataType::kINT32);
    nms->setHasBoxConfidence(false);
    nms->setIsAgnostic(false);
    nms->getOutput(0)->setName("output_indices");
    nms->getOutput(1)->setName("output_count");


return {boxes->getOutput(0),scores->getOutput(0),nms->getOutput(0),nms->getOutput(1)};
}
/// Validate compact selected records and restore source-image detection coordinates.
bool decodeSelected(const YoloV8SelectedDetection* selected,int selected_count,const YoloV8Config& config,
                                                  const LetterboxInfo& letterbox,
                                                  std::vector<Detection>& detections)
{
    detections.reserve(static_cast<size_t>(selected_count));
    for (int i = 0; i < selected_count; ++i) {
        const auto& record = selected[i];
        if (record.class_id < 0 || record.class_id >= config.class_count) {
            continue;
        }
        const float confidence = bf16_to_float(record.confidence);
        if (confidence < config.score_threshold) {
            continue;
        }
        const cv::Rect box = restore_box(record.box, letterbox);
        if (box.empty()) {
            continue;
        }
        detections.push_back({record.class_id, confidence, box});
    }
    return true;
}

}
