// Independent pixel reference for the network path, including padded I420 and RGB layouts.
#include "rpp_network_preprocessor.h"
#include "../../../demos/common/sdk_benchmark_config.h"
#include "rpp_yolov8_postprocessor.h"
#include "plugins/yuv2rgb_plugin.h"
#include <rpp_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

/// Reject an invalid precondition with the supplied diagnostic.
void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
/// Require success from an RPP runtime call used by this test.
void rtcheck(rtError_t e) { require(e == rtSuccess, "runtime operation failed"); }
struct Buffer {
    void* ptr = nullptr; bool host;
    /// Initialize the owned buffer and allocate the requested memory domain when needed.
    Buffer(size_t n, bool h=false) : host(h) { if (h) rtcheck(rtHostAlloc(&ptr,n,0)); else rtcheck(rtMalloc(&ptr,n)); }
    /// Release the resources owned by this Buffer object.
    ~Buffer() { if (host) rtFreeHost(ptr); else rtFree(ptr); }
};
/// Compute the expected normalized BF16 bits for one UINT8 sample.
uint16_t normalized_reference(unsigned char value) {
    const float scaled=float(value)*(1.0f/255.0f);
    uint32_t bits;std::memcpy(&bits,&scaled,sizeof(bits));return uint16_t(bits>>16);
}
/// Decode one BF16 result for independent pixel comparisons.
float decode_bf16(uint16_t value) {
    const uint32_t bits=uint32_t(value)<<16;
    float f;std::memcpy(&f,&bits,sizeof(f));return f;
}
/// Clamp a reference color channel to the UINT8 range.
int clip(int v) { return std::max(0,std::min(255,v)); }
/// Compute reference RGB pixels from the configured I420 color range.
std::vector<unsigned char> color(const std::vector<unsigned char>& src, int w,int h,int sw,int sh,bool full) {
    std::vector<unsigned char> rgb(size_t(w)*h*3);
    size_t plane=size_t(sw)*sh;
    for(int y=0;y<h;++y) for(int x=0;x<w;++x) {
        int Y=src[size_t(y)*sw+x], U=int(src[plane+size_t(y/2)*(sw/2)+x/2])-128;
        int V=int(src[plane+plane/4+size_t(y/2)*(sw/2)+x/2])-128;
        int c=298*(Y-16);
        int r=full? Y+((359*V+128)>>8) : (c+409*V+128)>>8;
        int g=full? Y-((88*U+183*V+128)>>8) : (c-100*U-208*V+128)>>8;
        int b=full? Y+((454*U+128)>>8) : (c+516*U+128)>>8;
        size_t i=size_t(y)*w+x; rgb[i]=clip(r);rgb[size_t(w)*h+i]=clip(g);rgb[size_t(w)*h*2+i]=clip(b);
    }
    return rgb;
}
/// Compare device pixels and geometry against the independent reference.
void compare(RppNetworkPreprocessor& p, const PreprocessInput& input,
             const std::vector<unsigned char>& rgb,int ow,int oh,rtStream_t stream=nullptr,bool exact=true) {
    size_t n=size_t(ow)*oh*3;
    Buffer output(n*2), host(std::max(n*2,rgb.size()),true);
    LetterboxInfo geo;
    for(int repeat=0;repeat<2;++repeat) {
        require(p.run(input,output.ptr,geo,stream),"preprocess run failed");
        require(std::abs(geo.scale_x-float(ow)/input.width)<1e-6f &&
                std::abs(geo.scale_y-float(oh)/input.height)<1e-6f && geo.pad_x==0 && geo.pad_y==0,"stretch geometry wrong");
        require(p.rgbBytes()==rgb.size(),"debug RGB size wrong");
        rtcheck(rtMemcpy(host.ptr,p.rgbDeviceBuffer(),rgb.size(),rtMemcpyDeviceToHost));
        require(std::memcmp(host.ptr,rgb.data(),rgb.size())==0,"original RGB mismatch");
        rtcheck(rtMemcpy(host.ptr,output.ptr,n*2,rtMemcpyDeviceToHost));
        const auto* actual_bits=static_cast<const uint16_t*>(host.ptr);
        std::vector<float> actual(n);
        std::transform(actual_bits,actual_bits+n,actual.begin(),decode_bf16);
        for(int c=0;c<3;++c) for(int y=0;y<oh;++y) for(int x=0;x<ow;++x) {
            size_t i=(size_t(c)*oh+y)*ow+x;
            require(std::isfinite(actual[i]) && actual[i]>=0 && actual[i]<=1.000001f,"invalid normalized pixel");
            if(exact) {
                int sx=std::max(0,std::min(input.width-1,int(std::ceil((x+0.5)*input.width/ow-1.0))));
                int sy=std::max(0,std::min(input.height-1,int(std::ceil((y+0.5)*input.height/oh-1.0))));
                float expected=decode_bf16(normalized_reference(rgb[(size_t(c)*input.height+sy)*input.width+sx]));
                if(std::abs(actual[i]-expected)>1e-6f) {
                    std::cerr<<"pixel mismatch c="<<c<<" x="<<x<<" y="<<y<<" actual="<<actual[i]<<" expected="<<expected<<'\n';
                    throw std::runtime_error("normalized tensor mismatch");
                }
            } else {
                double fx=(x+0.5)*input.width/ow-0.5, fy=(y+0.5)*input.height/oh-0.5;
                int x0=int(std::floor(fx)),y0=int(std::floor(fy));
                double dx=fx-x0,dy=fy-y0;
                auto pixel=[&](int xx,int yy) { return rgb[(size_t(c)*input.height+std::max(0,std::min(input.height-1,yy)))*input.width+
                                                           std::max(0,std::min(input.width-1,xx))]; };
                double expected=((1-dx)*(1-dy)*pixel(x0,y0)+dx*(1-dy)*pixel(x0+1,y0)+
                                 (1-dx)*dy*pixel(x0,y0+1)+dx*dy*pixel(x0+1,y0+1))/255.0;
                // Check BF16 normalization after the independent UINT8 interpolation
                // rounding interval; do not compare quantized BF16 against FP32 tolerance.
                const int lo=std::max(0,int(std::ceil(expected*255.0-0.501)));
                const int hi=std::min(255,int(std::floor(expected*255.0+0.501)));
                bool matches=false;
                for(int value=lo;value<=hi;++value)
                    matches |= actual_bits[i]==normalized_reference(static_cast<unsigned char>(value));
                require(matches,"linear interpolation/BF16 output differs from CPU reference");
            }
        }
    }
}
/// Verify one I420 source/storage geometry against a CPU pixel reference.
void yuv_case(int w,int h,int sw,int sh,bool full,const char* mode,int ow=64,int oh=12,bool linear=false) {
    setenv("YUV2RGB_MODE",mode,1);
    std::vector<unsigned char> source(size_t(sw)*sh*3/2);
    for(size_t i=0;i<source.size();++i) source[i]=(i*37+i/71+17)%256;
    auto reference=color(source,w,h,sw,sh,full);
    RppNetworkPreprocessor p; NetworkPreprocessOptions options;
    options.resize_mode=linear?infer1::ResizeMode::kLINEAR:infer1::ResizeMode::kNEAREST;
    options.full_range=full;options.export_rgb=true;
    require(p.init(ow,oh,options),"init failed");
    PreprocessInput input;input.data=source.data();input.bytes=source.size();input.width=w;input.height=h;
    input.storage_width=sw;input.storage_height=sh;input.format=PreprocessInputFormat::YUV_I420;
    compare(p,input,reference,ow,oh,nullptr,!linear);
    for(auto& v:source) v ^= 0x55;
    compare(p,input,color(source,w,h,sw,sh,full),ow,oh,nullptr,!linear);
    // Same object must rebuild when its input dimensions change.
    input.width=w-2;
    compare(p,input,color(source,w-2,h,sw,sh,full),ow,oh,nullptr,!linear);
    input.bytes=1; Buffer out(size_t(ow)*oh*3*2); LetterboxInfo geo;
    require(!p.run(input,out.ptr,geo),"truncated input accepted");
    require(!p.rgbDeviceBuffer() && p.rgbBytes()==0,"stale debug output after failure");
    std::cout<<"PASS I420 "<<w<<'x'<<h<<" stored "<<sw<<'x'<<sh<<" full="<<full<<" mode="<<mode<<'\n';
}
/// Verify one RGB/BGR source layout and memory-domain combination.
void rgb_case(PreprocessInputFormat format,bool device,bool linear,bool constant=false,int width=128,int height=10) {
    int w=width,h=height; size_t plane=size_t(w)*h;
    std::vector<unsigned char> rgb(plane*3),source(plane*3);
    for(size_t i=0;i<rgb.size();++i) rgb[i]=(i*19+i/7)%256;
    if(constant) std::fill(rgb.begin(),rgb.end(),128); // Linear must preserve a constant image exactly.
    for(int c=0;c<3;++c) for(size_t i=0;i<plane;++i) {
        if(format==PreprocessInputFormat::RGB_CHW) source[c*plane+i]=rgb[c*plane+i];
        else source[i*3+(format==PreprocessInputFormat::BGR_HWC?2-c:c)]=rgb[c*plane+i];
    }
    Buffer upload(source.size()),staging(source.size(),true);
    std::memcpy(staging.ptr,source.data(),source.size());
    if(device) rtcheck(rtMemcpy(upload.ptr,staging.ptr,source.size(),rtMemcpyHostToDevice));
    rtStream_t stream=nullptr;rtcheck(rtStreamCreate(&stream));
    {
        RppNetworkPreprocessor p; NetworkPreprocessOptions options;options.export_rgb=true;
        options.resize_mode=linear?infer1::ResizeMode::kLINEAR:infer1::ResizeMode::kNEAREST;
        require(p.init(64,12,options),"RGB init failed");
        PreprocessInput input;input.data=device?upload.ptr:source.data();input.bytes=source.size();input.width=w;input.height=h;
        input.format=format;input.memory_type=device?PreprocessMemoryType::Device:PreprocessMemoryType::Host;
        compare(p,input,rgb,64,12,stream,!linear);
        for(auto& v:source) v ^= 0x55;
        for(auto& v:rgb) v ^= 0x55;
        if(device) {
            std::memcpy(staging.ptr,source.data(),source.size());
            rtcheck(rtMemcpy(upload.ptr,staging.ptr,source.size(),rtMemcpyHostToDevice));
        }
        compare(p,input,rgb,64,12,stream,!linear);
        require(p.init(64,12,options),"reinit failed");
        compare(p,input,rgb,64,12,stream,!linear);
    }
    rtcheck(rtStreamDestroy(stream));
    std::cout<<"PASS RGB format="<<int(format)<<" device="<<device<<" linear="<<linear<<'\n';
}
/// Check rejection of unsupported input/storage geometry combinations.
void geometry_case() {
    YoloV8Config config; config.input_width=config.input_height=640;config.class_count=80;
    config.output_dimensions={3,{1,84,8400}};config.output_elements=84*8400;
    YoloV8Postprocessor post;require(post.init(config),"postprocess init failed");
    std::vector<float> values(config.output_elements,0);
    values[0]=320;values[8400]=320;values[2*8400]=100;values[3*8400]=200;values[4*8400]=0.9f;
    size_t bytes=values.size()*sizeof(float);
    Buffer device(bytes),host(bytes,true);
    std::memcpy(host.ptr,values.data(),bytes);rtcheck(rtMemcpy(device.ptr,host.ptr,bytes,rtMemcpyHostToDevice));
    LetterboxInfo geo;geo.source_width=1280;geo.source_height=720;geo.model_width=geo.model_height=640;
    geo.scale=geo.scale_x=0.5f;geo.scale_y=640.0f/720;
    std::vector<Detection> boxes;require(post.run(device.ptr,geo,boxes),"postprocess run failed");
    require(boxes.size()==1 && boxes[0].box==cv::Rect(540,247,200,225),"nonuniform box restoration failed");
    geo.scale_x=geo.scale_y=0;
    require(post.run(device.ptr,geo,boxes),"legacy postprocess run failed");
    require(boxes.size()==1 && boxes[0].box==cv::Rect(540,440,200,279),"legacy box restoration changed");
    std::cout<<"PASS stretch and legacy box restoration\n";
}
/// Verify tiled 4K color/resize behavior against independent source pixels.
void fused_4k_case(PreprocessInputFormat format,bool device) {
    int w=3840,h=2160,ow=640,oh=640;size_t plane=size_t(w)*h;
    std::vector<unsigned char> rgb(plane*3),source(plane*3);
    for(size_t i=0;i<rgb.size();++i)rgb[i]=(i*19+i/7)%256;
    for(int c=0;c<3;++c)for(size_t i=0;i<plane;++i)
        if(format==PreprocessInputFormat::RGB_CHW)source[c*plane+i]=rgb[c*plane+i];
        else source[i*3+(format==PreprocessInputFormat::BGR_HWC?2-c:c)]=rgb[c*plane+i];
    Buffer upload(source.size()),out(size_t(ow)*oh*12),host(size_t(ow)*oh*12,true);
    if(device)rtcheck(rtMemcpy(upload.ptr,source.data(),source.size(),rtMemcpyHostToDevice));
    RppYoloPreprocessor p;require(p.init(w,h,ow,oh),"fused 4K init");
    PreprocessInput input;input.width=w;input.height=h;input.bytes=source.size();input.format=format;
    input.memory_type=device?PreprocessMemoryType::Device:PreprocessMemoryType::Host;
    input.data=device?upload.ptr:source.data();
    for(int repeat=0;repeat<2;++repeat) {
        LetterboxInfo g;require(p.run(input,out.ptr,g),"fused 4K run");
        rtcheck(rtMemcpy(host.ptr,out.ptr,size_t(ow)*oh*12,rtMemcpyDeviceToHost));
        auto* actual=static_cast<float*>(host.ptr);
        for(int c=0;c<3;++c)for(int y=0;y<oh;++y)for(int x=0;x<ow;++x) {
            int rx=x-int(g.pad_x),ry=y-int(g.pad_y);float expected=0;
            if(rx>=0&&rx<g.resized_width&&ry>=0&&ry<g.resized_height) {
                int sx=std::min(w-1,int((rx+.5f)*(float(w)/g.resized_width)));
                int sy=std::min(h-1,int((ry+.5f)*(float(h)/g.resized_height)));
                expected=rgb[(size_t(c)*h+sy)*w+sx]/255.f;
            }
            if(!std::isfinite(actual[(size_t(c)*oh+y)*ow+x]) || std::abs(actual[(size_t(c)*oh+y)*ow+x]-expected)>=1e-6f) {
                std::cerr<<"fused mismatch c="<<c<<" x="<<x<<" y="<<y<<" actual="<<actual[(size_t(c)*oh+y)*ow+x]<<" expected="<<expected<<'\n';
                throw std::runtime_error("fused 4K pixel mismatch");
            }
        }
        for(auto& v:source)v^=0x55;for(auto& v:rgb)v^=0x55;
        if(device)rtcheck(rtMemcpy(upload.ptr,source.data(),source.size(),rtMemcpyHostToDevice));
        p.releaseSramBuffers();
    }
    std::cout<<"PASS fused 4K format="<<int(format)<<" device="<<device<<'\n';
}
/// Check plugin split-axis, chroma alignment and tile capacity contracts.
void split_contract_case() {
    YoloYUV2RGBPlugin plugin;plugin.setRgbSize(3840,2160);plugin.setFullRange(true);
    infer1::Dims dims[]={infer1::Dims{3,{1,2176,3840}},infer1::Dims{3,{1,1088,1920}},infer1::Dims{3,{1,1088,1920}}};
    auto output=plugin.getOutputDimensions(0,dims,3);
    require(output.d[1]==2160&&output.d[2]==3840,"visible dimensions");
    require(!plugin.validateSplitFactor(infer1::PluginSplitAxis::kWIDTH,1,dims,3,&output,1),"oversize factor accepted");
    require(plugin.validateSplitFactor(infer1::PluginSplitAxis::kWIDTH,2,dims,3,&output,1),"4K split rejected");
    require(!plugin.validateSplitFactor(infer1::PluginSplitAxis::kWIDTH,7,dims,3,&output,1),"unaligned split accepted");
    plugin.configureWithFormat(dims,3,&output,1,infer1::DataType::kUINT8,infer1::PluginFormat::kLINEAR,1);
    std::vector<unsigned char> bytes(plugin.getSerializationSize());plugin.serialize(bytes.data());
    YoloYUV2RGBPluginCreator creator;
    auto* restored=creator.deserializePlugin("test",bytes.data(),bytes.size());require(restored,"deserialize valid");
    auto* ext=dynamic_cast<infer1::IPluginV2SplitExt*>(restored);require(ext&&ext->getSplitAlignment(infer1::PluginSplitAxis::kWIDTH)==128,"split roundtrip");
    std::vector<unsigned char> roundtrip(bytes.size());restored->serialize(roundtrip.data());require(bytes==roundtrip,"serialized state differs");restored->destroy();
    bytes[0]^=1;require(!creator.deserializePlugin("bad",bytes.data(),bytes.size()),"bad payload accepted");
    std::cout<<"PASS split and serialization contract\n";
}
// Compare complete normalized model inputs from SDK and plugin against an
// independent HALF_PIXEL/HALF_DOWN CPU reference, including enlargement.
void resize_ab_case(int w,int h,int ow,int oh) {
    std::vector<unsigned char> input(size_t(w)*h*3);
    for(size_t i=0;i<input.size();++i)input[i]=(i*19+i/7+31)%256;
    PreprocessInput source;source.data=input.data();source.bytes=input.size();source.width=w;source.height=h;
    source.format=PreprocessInputFormat::RGB_CHW;
    const size_t n=size_t(ow)*oh*3;
    std::vector<uint16_t> previous;
    for(auto impl:{ResizeImplementation::Sdk,ResizeImplementation::Plugin}) {
        RppNetworkPreprocessor pre;NetworkPreprocessOptions options;options.resize_impl=impl;
        require(pre.init(ow,oh,options),"resize A/B init");
        Buffer device(n*2),host(n*2,true);LetterboxInfo geometry;
        require(pre.run(source,device.ptr,geometry),"resize A/B run");
        rtcheck(rtMemcpy(host.ptr,device.ptr,n*2,rtMemcpyDeviceToHost));
        const auto* actual=static_cast<const uint16_t*>(host.ptr);
        for(int c=0;c<3;++c)for(int y=0;y<oh;++y)for(int x=0;x<ow;++x) {
            const int sx=std::max(0,std::min(w-1,int(std::ceil((x+.5)*w/ow-1.))));
            const int sy=std::max(0,std::min(h-1,int(std::ceil((y+.5)*h/oh-1.))));
            const size_t i=(size_t(c)*oh+y)*ow+x;
            const auto expected=normalized_reference(input[(size_t(c)*h+sy)*w+sx]);
            if(actual[i]!=expected) {
                std::cerr<<"pixel="<<i<<" actual="<<actual[i]<<" expected="<<expected<<std::endl;
                throw std::runtime_error("resize A/B CPU pixel mismatch");
            }
        }
        if(!previous.empty())require(std::memcmp(previous.data(),actual,n*2)==0,"SDK/plugin model inputs not bit-identical");
        previous.assign(actual,actual+n);
    }
    std::cout<<"PASS SDK/plugin input pixels "<<w<<'x'<<h<<" -> "<<ow<<'x'<<oh<<" bit-identical\n";
}
/// Check independent pixel references, packed layouts and preprocessing geometry.
int main(int argc,char** argv) {
    try {
        yolo_demo::SdkBenchmarkConfig sdk_config;
        std::cout.setf(std::ios::unitbuf);
        split_contract_case();
        if(argc==2 && std::strcmp(argv[1],"--resize-ab")==0) {
            rtcheck(rtSetDevice(0));
            resize_ab_case(1023,687,640,640);
            resize_ab_case(1280,720,640,640);
            resize_ab_case(1920,1080,640,640);
            resize_ab_case(128,10,640,640);
            resize_ab_case(130,20,64,12);
            std::cout<<"ALL SDK/PLUGIN PIXEL COMPARISONS PASSED\n";return 0;
        }
        if(argc==2 && std::strcmp(argv[1],"--4k-fused")==0) { fused_4k_case(PreprocessInputFormat::RGB_CHW,false);return 0; }
        if(argc==2 && std::strcmp(argv[1],"--4k-linear")==0) { rgb_case(PreprocessInputFormat::RGB_CHW,false,true,false,3840,2160);return 0; }
        if(argc==2 && std::strcmp(argv[1],"--4k")==0) {
            yuv_case(3840,2160,3840,2160,false,"opt");
            yuv_case(3840,2160,3840,2176,false,"opt");
            yuv_case(3840,2160,3840,2176,true,"opt");
            yuv_case(3840,2160,3840,2176,false,"opt",640,640,false);
            yuv_case(3840,2160,3840,2176,false,"opt",640,640,true);
            rgb_case(PreprocessInputFormat::BGR_HWC,true,false,false,3840,2160);
            rgb_case(PreprocessInputFormat::RGB_CHW,false,true,false,3840,2160);
            for(auto format:{PreprocessInputFormat::RGB_CHW,PreprocessInputFormat::RGB_HWC,PreprocessInputFormat::BGR_HWC})
                for(bool device:{false,true})fused_4k_case(format,device);
            std::cout<<"ALL 4K PIXEL TESTS PASSED\n";return 0;
        }
        yuv_case(128,10,128,10,false,"opt");
        yuv_case(128,10,128,10,false,"legacy");
        yuv_case(130,19,130,20,false,"opt");
        yuv_case(65,7,66,8,true,"opt");
        yuv_case(1920,1080,1920,1088,false,"opt");
        for(auto format:{PreprocessInputFormat::RGB_CHW,PreprocessInputFormat::RGB_HWC,PreprocessInputFormat::BGR_HWC}) {
            rgb_case(format,false,false);rgb_case(format,true,false);
        }
        rgb_case(PreprocessInputFormat::RGB_CHW,false,true,true);
        rgb_case(PreprocessInputFormat::BGR_HWC,false,true);
        rgb_case(PreprocessInputFormat::BGR_HWC,true,false,false,65);
        geometry_case();
        std::cout<<"ALL NETWORK PREPROCESS TESTS PASSED\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
}
