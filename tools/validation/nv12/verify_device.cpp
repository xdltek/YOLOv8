#include "../../../rpp/preprocess/plugins/nv12_rgb_kernel.cuh"
#include "nv12_pipeline.h"
#include <opencv2/imgproc.hpp>
#include <rpp_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

/// Validate a runtime result or test assertion before using its outputs.
void check(rtError_t e){if(e!=rtSuccess)throw std::runtime_error("RPP device error "+std::to_string(int(e)));}
/// Initialize the owned buffer and allocate the requested memory domain when needed. Release the resources owned by this Sram object.
struct Sram {void* p=nullptr;explicit Sram(size_t n){check(rtMallocSram(&p,n));}~Sram(){if(p)rtFreeSram(p);}};
/// Initialize the runtime handles required by this fixture or captured graph. Release the resources owned by this Stream object.
struct Stream {rtStream_t s=nullptr;Stream(){check(rtStreamCreate(&s));}~Stream(){if(s){rtStreamSynchronize(s);rtStreamDestroy(s);}}};
/// Check NV12 Host contracts, NMS plans or device pixels for this verification executable.
int main(){try {
    check(rtSetDevice(0));
    for(auto shape:{std::pair<int,int>{64,6},{1024,768},{1280,1024},{1920,1080},{2560,1440}})for(bool full:{false,true}) {
        int w=shape.first,h=shape.second;size_t pixels=size_t(w)*h;
        std::vector<uint8_t> input(pixels*3/2),out(pixels*3),expected(pixels*3);
        for(size_t i=0;i<input.size();++i)input[i]=uint8_t((i*73+i/17)%256);
        for(int row=0;row<h;++row)for(int x=0;x<w;++x) {
            int i=row*w+x,uv=(row/2)*w+(x/2)*2,Y=input[i],U=int(input[pixels+uv])-128,V=int(input[pixels+uv+1])-128;
            int c=298*(Y-16);
            int r=full?Y+((359*V+128)>>8):(c+409*V+128)>>8;
            int g=full?Y-((88*U+183*V+128)>>8):(c-100*U-208*V+128)>>8;
            int b=full?Y+((454*U+128)>>8):(c+516*U+128)>>8;
            expected[i]=std::clamp(r,0,255);expected[pixels+i]=std::clamp(g,0,255);expected[2*pixels+i]=std::clamp(b,0,255);
        }
        Sram y(pixels),uv(pixels/2),rgb(pixels*3+64);Stream stream;
        std::vector<uint8_t> guard(pixels*3+64,0xa5);
        check(rtMemcpy(y.p,input.data(),pixels,rtMemcpyHostToSram));
        check(rtMemcpy(uv.p,input.data()+pixels,pixels/2,rtMemcpyHostToSram));
        check(rtMemcpy(rgb.p,guard.data(),guard.size(),rtMemcpyHostToSram));
        launch_yolov8_nv12_rgb(stream.s,y.p,uv.p,rgb.p,w,h,full);check(rtStreamSynchronize(stream.s));
        check(rtMemcpy(guard.data(),rgb.p,guard.size(),rtMemcpySramToHost));
        if(!std::equal(expected.begin(),expected.end(),guard.begin()) ||
           !std::all_of(guard.begin()+pixels*3,guard.end(),[](uint8_t v){return v==0xa5;}))throw std::runtime_error("RGB/guard mismatch");
        std::cout<<w<<'x'<<h<<" full="<<full<<" PASS RGB bytes/guard\n";
    }
    for(const auto shape:{std::array<int,4>{64,6,128,64},{128,64,128,96},{1920,1080,1920,1088}}) {
        const int w=shape[0],h=shape[1],ow=shape[2],oh=shape[3];
        const size_t pixels=size_t(w)*h,output_pixels=size_t(ow)*oh;
        auto g=yolov8_nv12::makeLetterboxGeometry(w,h,ow,oh);
        std::vector<uint8_t> input(pixels*3),expected(output_pixels*3),actual(output_pixels*3+64,0xa5);
        for(size_t i=0;i<input.size();++i)input[i]=uint8_t((i*31+i/17)%256);
        for(int c=0;c<3;++c) {
            cv::Mat channel(h,w,CV_8UC1,input.data()+pixels*c),resized,padded;
            cv::resize(channel,resized,cv::Size(g.resized_width,g.resized_height),0,0,cv::INTER_LINEAR);
            cv::copyMakeBorder(resized,padded,g.top,oh-g.resized_height-g.top,
                g.left,ow-g.resized_width-g.left,cv::BORDER_CONSTANT,cv::Scalar(114));
            std::copy(padded.data,padded.data+output_pixels,expected.begin()+output_pixels*c);
        }
        Sram source(input.size()),target(actual.size());Stream stream;
        check(rtMemcpy(source.p,input.data(),input.size(),rtMemcpyHostToSram));
        check(rtMemcpy(target.p,actual.data(),actual.size(),rtMemcpyHostToSram));
        launch_yolov8_nv12_letterbox(stream.s,source.p,target.p,w,h,ow,oh,g.resized_width,g.resized_height,g.left,g.top);
        check(rtStreamSynchronize(stream.s));check(rtMemcpy(actual.data(),target.p,actual.size(),rtMemcpySramToHost));
        for(size_t i=0;i<expected.size();++i) {
            const int tolerance=(w==g.resized_width&&h==g.resized_height)?0:1;
            if(std::abs(int(actual[i])-int(expected[i]))>tolerance)throw std::runtime_error("letterbox differs from OpenCV");
        }
        if(!std::all_of(actual.begin()+expected.size(),actual.end(),[](uint8_t v){return v==0xa5;}))throw std::runtime_error("letterbox guard overwritten");
        std::cout<<w<<'x'<<h<<" -> "<<ow<<'x'<<oh<<" PASS OpenCV letterbox/114 padding/guard\n";
    }
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
