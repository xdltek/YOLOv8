#include "rpp_network_layout.cuh"
#include "../../../rpp/graph/yolo_network_builder.h"
#include "../../../demos/common/sdk_benchmark_config.h"
#include "logger.h"
#include "../../../rpp/inference/rpp_onnx_build_config.h"
#include <Infer.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>

namespace {
/// Validate a runtime result or test assertion before using its outputs.
void check(bool ok,const char* why) {if(!ok)throw std::runtime_error(why);}
/// Throw if an RPP runtime operation did not complete successfully.
void rt(rtError_t status,const char* operation="runtime") {if(status!=rtSuccess)throw std::runtime_error(std::string(operation)+" status "+std::to_string(int(status)));}
/// Compute the independent normalization or detection reference for this fixture.
uint16_t reference(unsigned char byte) {
    const float value=float(byte)*(1.0f/255.0f);uint32_t bits;
    std::memcpy(&bits,&value,4);return uint16_t(bits>>16);
}
/// Generate deterministic fixture values in the required tensor representation.
std::vector<unsigned char> input(int elements) {
    std::vector<unsigned char> values(elements);
    for(int i=0;i<elements;++i)values[i]=static_cast<unsigned char>(i*37+i/256);
    return values;
}
// Check packed copies and both guard regions before using the new node in a model.
void legacyCopy() {
    for(int elements:{2,64,66,1024,1026,33600,67200,672000}) {
        const size_t bytes=size_t(elements)*2;
        std::vector<unsigned char> source(bytes+128,0x3c),result(bytes+128,0xa5);
        for(size_t i=0;i<bytes;++i)source[i+64]=static_cast<unsigned char>(i*37+i/256);
        void *in=nullptr,*out=nullptr;rtStream_t stream=nullptr;
        try {
            rt(rtMallocSram(&in,source.size()),"allocate copy input");rt(rtMallocSram(&out,result.size()),"allocate copy output");rt(rtStreamCreate(&stream),"create copy stream");
            rt(rtMemcpy(in,source.data(),source.size(),rtMemcpyHostToSram),"upload copy input");
            rt(rtMemcpy(out,result.data(),result.size(),rtMemcpyHostToSram),"initialize copy output");
            rt(launch_network_copy_bf16(stream,static_cast<unsigned char*>(in)+64,static_cast<unsigned char*>(out)+64,elements),"launch copy");
            rt(rtStreamSynchronize(stream),"wait copy");rt(rtMemcpy(result.data(),out,result.size(),rtMemcpySramToHost),"read copy");
            check(std::equal(source.begin()+64,source.end()-64,result.begin()+64),"legacy BF16 copy payload mismatch");
            check(std::all_of(result.begin(),result.begin()+64,[](unsigned char b){return b==0xa5;})&&
                  std::all_of(result.end()-64,result.end(),[](unsigned char b){return b==0xa5;}),"legacy BF16 copy guard overwritten");
            check(launch_network_copy_bf16(stream,in,out,3)==rtErrorInvalidValue,"odd BF16 input must fail before launch");
        } catch(...) {
            if(stream){rtStreamSynchronize(stream);rtStreamDestroy(stream);}if(out)rtFreeSram(out);if(in)rtFreeSram(in);throw;
        }
        rt(rtStreamDestroy(stream),"destroy copy stream");rt(rtFreeSram(out),"free copy output");rt(rtFreeSram(in),"free copy input");
        std::cout<<"PASS legacy NMS BF16 copy elements="<<elements<<std::endl;
    }
}
/// Construct the test network for the selected compatibility/normalization case.
std::vector<uint16_t> graph(int width,int height) {
    const int elements=width*height*3;
    auto values=input(elements);std::vector<uint16_t> result(elements);
    std::unique_ptr<infer1::IBuilder> builder{infer1::createInferBuilder(sample::gLogger.getLogger())};check(bool(builder),"builder");
    std::unique_ptr<infer1::INetworkDefinition> network{builder->createNetwork()};
    std::unique_ptr<infer1::IBuilderConfig> config{builder->createBuilderConfig()};check(network&&config,"graph/config");
    NetworkPreprocessOptions options;
    auto pre=yolograph::appendPreprocess(network.get(),width,height,width,height,false,width,height,options,false,false,true);
    check(pre.feature,"append actual preprocessing graph");
    infer1::ITensor* output=pre.feature;
    output->setName("normalized");network->markOutput(*output);
    builder->setMaxBatchSize(1);config->setMaxWorkspaceSize(size_t(1)<<30);config->setFlag(infer1::BuilderFlag::kBF16);
    RppOnnxBuildConfig build_config(true,false);network->setConfigFile(build_config.path().c_str());
    std::unique_ptr<infer1::IEngine> engine{builder->buildEngineWithConfig(*network,*config)};check(bool(engine),"build normalize engine");
    check(engine->getBindingDataType(engine->getBindingIndex("preprocess_input"))==infer1::DataType::kUINT8,"input binding dtype changed");
    check(engine->getBindingDataType(engine->getBindingIndex("normalized"))==infer1::DataType::kBF,"output binding dtype changed");
    std::unique_ptr<infer1::IExecutionContext> context{engine->createExecutionContext()};check(bool(context),"normalize context");
    void *device_in=nullptr,*device_out=nullptr,*host_in=nullptr,*host_out=nullptr;rtStream_t stream=nullptr;
    try {
        rt(rtHostAlloc(&host_in,values.size(),0));rt(rtHostAlloc(&host_out,result.size()*2,0));
        std::memcpy(host_in,values.data(),values.size());
        rt(rtMalloc(&device_in,values.size()));rt(rtMalloc(&device_out,result.size()*2));rt(rtStreamCreate(&stream));
        std::vector<void*> bindings(engine->getNbBindings());bindings.at(engine->getBindingIndex("preprocess_input"))=device_in;bindings.at(engine->getBindingIndex("normalized"))=device_out;
        rt(rtMemcpyAsync(device_in,host_in,values.size(),rtMemcpyHostToDevice,stream));
        check(context->enqueue(1,bindings.data(),stream,nullptr),"normalize enqueue");
        rt(rtMemcpyAsync(host_out,device_out,result.size()*2,rtMemcpyDeviceToHost,stream));rt(rtStreamSynchronize(stream));
        std::memcpy(result.data(),host_out,result.size()*2);
        for(int i=0;i<elements;++i)if(result[i]!=reference(values[i]))throw std::runtime_error("SDK graph BF16 mismatch shape="+std::to_string(width)+"x"+std::to_string(height)+" at="+std::to_string(i)+" byte="+std::to_string(values[i])+" actual="+std::to_string(result[i])+" expected="+std::to_string(reference(values[i])));
    } catch(...) {context.reset();engine.reset();if(stream)rtStreamDestroy(stream);if(device_out)rtFree(device_out);if(device_in)rtFree(device_in);if(host_out)rtFreeHost(host_out);if(host_in)rtFreeHost(host_in);throw;}
    context.reset();engine.reset();rt(rtStreamDestroy(stream));rt(rtFree(device_out));rt(rtFree(device_in));rt(rtFreeHost(host_out));rt(rtFreeHost(host_in));
    return result;
}

}
/// Verify normalized output bits, shape propagation and protected memory spans.
int main(int argc,char** argv) {
    try {
        const std::string mode=argc==1?"all":argv[1];
        check(argc==1||((argc==2||argc==3)&&(mode=="--graph-only"||mode=="--model-graph-only"||mode=="--sdk-scale-only"||mode=="--legacy-copy-only")),
              "usage: verify [--graph-only|--model-graph-only|--legacy-copy-only|--sdk-scale-only [CSV]]");
        yolo_demo::SdkBenchmarkConfig config;sample::gLogger.setReportableSeverity(infer1::ILogger::Severity::kERROR);rt(rtSetDevice(0),"select device");
        if(mode=="--legacy-copy-only") {legacyCopy();return 0;}
        if(mode=="--sdk-scale-only") {
            const auto sdk=graph(640,640);
            const auto values=input(int(sdk.size()));
            std::vector<uint16_t> baseline(values.size());
            std::transform(values.begin(),values.end(),baseline.begin(),reference);
            std::array<uint16_t,256> baselineByValue{},sdkByValue{};
            std::array<bool,256> seen{};
            auto decode=[](uint16_t v) { uint32_t bits=uint32_t(v)<<16;float f;std::memcpy(&f,&bits,4);return f; };
            size_t differing=0;double maxDelta=0;
            for(size_t i=0;i<sdk.size();++i) {
                const auto value=values[i];
                const float f=decode(sdk[i]);
                check(std::isfinite(f)&&f>=0&&f<=1.02f,"SDK normalization out of range");
                if(seen[value])check(sdkByValue[value]==sdk[i],"SDK output depends on pixel position");
                seen[value]=true;baselineByValue[value]=baseline[i];sdkByValue[value]=sdk[i];
                differing+=baseline[i]!=sdk[i];
                maxDelta=std::max(maxDelta,double(std::abs(decode(baseline[i])-f)));
            }
            const std::string csv=argc==3?argv[2]:"/tmp/yolo-sdk-scale-normalize-values.csv";
            std::ofstream out(csv);out<<"input,cpu_reference,sdk_scale,abs_delta,cpu_bf16_bits,sdk_bf16_bits\n"<<std::setprecision(12);
            int differingLevels=0;
            for(int i=0;i<256;++i) {
                check(seen[i],"Input ramp does not cover all UINT8 levels");
                differingLevels+=baselineByValue[i]!=sdkByValue[i];
                out<<i<<','<<decode(baselineByValue[i])<<','<<decode(sdkByValue[i])<<','
                   <<std::abs(decode(baselineByValue[i])-decode(sdkByValue[i]))<<','<<baselineByValue[i]<<','<<sdkByValue[i]<<'\n';
            }
            check(bool(out),"Cannot save SDK normalization comparison");
            std::cout<<"SDK_SCALE_COMPARE elements="<<sdk.size()<<" differing_elements="<<differing
                     <<" differing_levels="<<differingLevels<<" max_abs_delta="<<maxDelta
                     <<" input255_cpu="<<decode(baselineByValue[255])<<" input255_sdk="<<decode(sdkByValue[255])
                     <<" csv="<<csv<<std::endl;
            return 0;
        }
        // Start with the real model shape. Other shapes exercise SDK tail handling.
        auto shapes=std::vector<std::pair<int,int>>{{640,640}};
        if(mode!="--model-graph-only")shapes.insert(shapes.end(),{{128,2},{66,2},{641,2},{1024,256}});
        for(const auto& shape:shapes) {
            graph(shape.first,shape.second);
            std::cout<<"PASS graph "<<shape.first<<'x'<<shape.second<<" SDK/CPU BF16 bit-exact"<<std::endl;
        }
        std::cout<<"ALL SDK NORMALIZATION CHECKS PASSED"<<std::endl;return 0;
    } catch(const std::exception& e) {std::cerr<<"FAIL "<<e.what()<<std::endl;return 1;}
}
