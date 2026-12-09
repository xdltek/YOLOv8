#include "nv12_rgb_kernel.cuh"
#include <__clang_cuda_builtin_vars.h>
#include <rpp_drv_api.h>
#include <rpp_math.h>

// Exact-width rows, 64..8191 lanes. UV is interleaved U,V (not NV21).
__global__ void yolov8_nv12_rgb(const unsigned char* y,const unsigned char* uv,
                         unsigned char* rgb,int w,int h,int full) {
    const int x=threadIdx.x,row=blockIdx.x;
    // Each 2x2 luma block shares one interleaved U/V pair.
    const int offset=(row/2)*w+(x/2)*2;
    const int Y=y[row*w+x],U=int(uv[offset])-128,V=int(uv[offset+1])-128;
    int R,G,B;
    if(full) { // Uniform scalar parameter, not a lane predicate.
        R=Y+((359*V+128)>>8);
        G=Y-((88*U+183*V+128)>>8);
        B=Y+((454*U+128)>>8);
    } else {
        const int C=298*(Y-16);
        R=(C+409*V+128)>>8;
        G=(C-100*U-208*V+128)>>8;
        B=(C+516*U+128)>>8;
    }
    // Saturate the integer color transform and write three separate RGB planes.
    const int i=row*w+x;
    rgb[i]=static_cast<unsigned char>(rpp_min(rpp_max(R,0),255));
    rgb[w*h+i]=static_cast<unsigned char>(rpp_min(rpp_max(G,0),255));
    rgb[2*w*h+i]=static_cast<unsigned char>(rpp_min(rpp_max(B,0),255));
}
/// Convert tight NV12 SRAM planes to original-size RGB CHW using BT.601.
void launch_yolov8_nv12_rgb(rtStream_t s,const void* y,const void* uv,void* rgb,int w,int h,bool full) {
    yolov8_nv12_rgb<<<dim3(h),dim3(w),0,s>>>(static_cast<const unsigned char*>(y),
        static_cast<const unsigned char*>(uv),static_cast<unsigned char*>(rgb),w,h,full);
}

// UINT8 bilinear resize + centered 114 padding. All lanes read clamped addresses.
__global__ void yolov8_nv12_letterbox(const unsigned char* input,unsigned char* output,
    int iw,int ih,int ow,int oh,int rw,int rh,int left,int top) {
    const int x=threadIdx.x,y=blockIdx.y,c=blockIdx.z;
    const int rx=x-left,ry=y-top;
    const short inside=static_cast<short>((rx>=0)&(rx<rw)&(ry>=0)&(ry<rh));
    // Half-pixel sampling matches the reference bilinear resize; clamp even padding lanes before reads.
    float fx=(float(rx)+0.5f)*(float(iw)/rw)-0.5f;
    float fy=(float(ry)+0.5f)*(float(ih)/rh)-0.5f;
    fx=rpp_min(rpp_max(fx,0.f),float(iw-1));fy=rpp_min(rpp_max(fy,0.f),float(ih-1));
    const int x0=int(fx),y0=int(fy),x1=rpp_min(x0+1,iw-1),y1=rpp_min(y0+1,ih-1);
    const float dx=fx-x0,dy=fy-y0;
    const int base=c*iw*ih;
    const float a=input[base+y0*iw+x0],b=input[base+y0*iw+x1];
    const float d=input[base+y1*iw+x0],e=input[base+y1*iw+x1];
    const float value=((1.f-dx)*a+dx*b)*(1.f-dy)+((1.f-dx)*d+dx*e)*dy;
    const int rounded=rpp_min(rpp_max(int(value+0.5f),0),255);
    // Select padding after interpolation so lane-dependent control flow remains branch-free.
    output[c*ow*oh+y*ow+x]=static_cast<unsigned char>(rpp_select(114,rounded,inside));
}
/// Resize RGB CHW proportionally and fill centered model padding with 114.
void launch_yolov8_nv12_letterbox(rtStream_t s,const void* in,void* out,
    int w,int h,int ow,int oh,int rw,int rh,int left,int top) {
    yolov8_nv12_letterbox<<<dim3(1,oh,3),dim3(ow),0,s>>>(static_cast<const unsigned char*>(in),
        static_cast<unsigned char*>(out),w,h,ow,oh,rw,rh,left,top);
}
