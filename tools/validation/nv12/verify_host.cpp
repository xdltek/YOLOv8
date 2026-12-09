#include "nv12_pipeline.h"
#include <iostream>
#include <stdexcept>
#include <vector>
/// Check NV12 Host contracts, NMS plans or device pixels for this verification executable.
int main() {try {
    const auto hd=yolov8_nv12::makeLetterboxGeometry(1920,1080,1920,1088);
    if(hd.gain!=1.f || hd.resized_width!=1920 || hd.resized_height!=1080 || hd.left!=0 || hd.top!=4)
        throw std::runtime_error("1080p must be padded, not stretched");
    const auto scaled=yolov8_nv12::makeLetterboxGeometry(1024,768,1280,1024);
    if(scaled.gain!=1.25f || scaled.resized_height!=960 || scaled.top!=32)
        throw std::runtime_error("nonuniform letterbox scaling");
    // A source-space box mapped into the padded model must round-trip unchanged.
    const float model_y=100.f*scaled.gain+scaled.top;
    if((model_y-scaled.top)/scaled.gain!=100.f)throw std::runtime_error("box inverse mapping");
    for(const auto size:{std::pair<int,int>{1024,768},{1280,1024},{2560,1440}}) {
        auto g=yolov8_nv12::makeLetterboxGeometry(size.first,size.second,size.first,size.second);
        if(g.gain!=1.f || g.left || g.top)throw std::runtime_error("same-size frame should bypass");
    }
    // Independent planes, unequal strides, guard bytes and visible rows only.
    const int w=64,h=6;std::vector<uint8_t> y(80*h,0xcc),uv(96*h/2,0xdd),out(w*h*3/2+16,0xee);
    for(int r=0;r<h;++r)for(int x=0;x<w;++x)y[r*80+x]=uint8_t(r+x);
    for(int r=0;r<h/2;++r)for(int x=0;x<w;++x)uv[r*96+x]=uint8_t(90+r+x);
    yolov8_nv12::Nv12Frame f{y.data(),uv.data(),y.size(),uv.size(),w,h,80,96};
    yolov8_nv12::packNv12(f,out.data(),w*h*3/2);
    for(int r=0;r<h;++r)for(int x=0;x<w;++x)if(out[r*w+x]!=uint8_t(r+x))throw std::runtime_error("Y mismatch");
    for(int r=0;r<h/2;++r)for(int x=0;x<w;++x)if(out[w*h+r*w+x]!=uint8_t(90+r+x))throw std::runtime_error("UV mismatch");
    for(size_t i=w*h*3/2;i<out.size();++i)if(out[i]!=0xee)throw std::runtime_error("guard overwritten");
    for(int test=0;test<5;++test) {
        auto bad=f;size_t cap=w*h*3/2;
        if(test==0)bad.y_bytes=10;if(test==1)bad.uv_bytes=10;if(test==2)bad.width=63;
        if(test==3)bad.uv_stride=32;if(test==4)--cap;
        bool rejected=false;try{yolov8_nv12::packNv12(bad,out.data(),cap);}catch(const std::invalid_argument&){rejected=true;}
        if(!rejected)throw std::runtime_error("invalid layout accepted");
    }
    std::cout<<"PASS NV12 independent planes, strides, guards and invalid extents\n";
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
