#include "nv12_pipeline.h"
#include <cstring>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace yolov8_nv12 {
/// Compute aspect-preserving resize dimensions, centered padding and inverse-mapping gain.
LetterboxGeometry makeLetterboxGeometry(int w,int h,int mw,int mh) {
    if(w<=0 || h<=0 || mw<=0 || mh<=0 || w>8192 || h>8192 || mw>8192 || mh>8192)
        throw std::invalid_argument("invalid letterbox dimensions");
    const double gain=std::min(double(mw)/w,double(mh)/h);
    LetterboxGeometry g;
    g.source_width=w;g.source_height=h;g.model_width=mw;g.model_height=mh;
    // Nearbyint matches Python's round-to-even under the default rounding mode.
    g.resized_width=std::max(1,int(std::nearbyint(w*gain)));
    g.resized_height=std::max(1,int(std::nearbyint(h*gain)));
    g.left=(mw-g.resized_width)/2;g.top=(mh-g.resized_height)/2;g.gain=float(gain);
    return g;
}
/// Validate visible NV12 planes/strides/spans and return tightly packed byte size.
size_t nv12PackedBytes(const Nv12Frame& f) {
    // Limit arithmetic and enforce the kernel launch and chroma-pair contract.
    if (!f.y || !f.uv || f.width<64 || f.width>8190 || f.height<2 ||
        f.height>8192 || (f.width&1) || (f.height&1) ||
        f.y_stride<f.width || f.uv_stride<f.width) throw std::invalid_argument("invalid NV12 planes/dimensions/strides");
    const size_t pixels=size_t(f.width)*f.height;
    auto required=[](int stride,int rows,int width) {
        if(size_t(stride)>(std::numeric_limits<size_t>::max()-size_t(width))/size_t(rows))
            throw std::invalid_argument("NV12 extent overflow");
        return size_t(stride)*(rows-1)+width;
    };
    if(f.y_bytes<required(f.y_stride,f.height,f.width) ||
       f.uv_bytes<required(f.uv_stride,f.height/2,f.width))
        throw std::invalid_argument("truncated NV12 plane");
    return pixels*3/2;
}
/// Copy only visible Y/UV rows into a caller-owned tight buffer without color conversion.
void packNv12(const Nv12Frame& f,uint8_t* out,size_t capacity) {
    if(!out || capacity<nv12PackedBytes(f))throw std::invalid_argument("truncated NV12 destination");
    const size_t pixels=size_t(f.width)*f.height;
    for(int row=0;row<f.height;++row)std::memcpy(out+size_t(row)*f.width,f.y+size_t(row)*f.y_stride,f.width);
    for(int row=0;row<f.height/2;++row)std::memcpy(out+pixels+size_t(row)*f.width,f.uv+size_t(row)*f.uv_stride,f.width);
}
}
