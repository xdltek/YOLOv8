#include "rpp_network_layout.cuh"
#include <__clang_cuda_builtin_vars.h>
#include <rpp_drv_api.h>
#include <rpp_math.h>
// Convert tightly packed HWC to CHW before the network's resize input.
__global__ void network_pack_rgb(const unsigned char* source, unsigned char* target,
                                 int width, int height, int bgr)
{
    int x = threadIdx.x;
    int y = blockIdx.y;
    int c = blockIdx.z;
    int source_c = bgr ? 2 - c : c;
    target[c * width * height + y * width + x] = source[(y * width + x) * 3 + source_c];
}
/// Enqueue HWC-to-CHW channel packing, optionally swapping BGR to RGB.
void launch_network_pack_rgb(rtStream_t stream, const void* source, void* target,
                             int width, int height, bool bgr)
{
    dim3 block = {static_cast<unsigned>(width), 1, 1};
    dim3 grid = {1, static_cast<unsigned>(height), 3};
    network_pack_rgb<<<grid, block, 0, stream>>>(
        static_cast<const unsigned char*>(source), static_cast<unsigned char*>(target), width, height, bgr);
}

/// Multiply FP32 RGB elements by the normalization reciprocal.
__global__ void network_normalize(const float* source, float* target, int width, int height)
{
    int i = blockIdx.z * width * height + blockIdx.y * width + threadIdx.x;
    target[i] = source[i] * (1.0f / 255.0f);
}
/// Enqueue FP32 normalization for the supplied image plane geometry.
void launch_network_normalize(rtStream_t stream, const void* source, void* target, int width, int height)
{
    dim3 block = {static_cast<unsigned>(width), 1, 1};
    dim3 grid = {1, static_cast<unsigned>(height), 3};
    network_normalize<<<grid, block, 0, stream>>>(
        static_cast<const float*>(source), static_cast<float*>(target), width, height);
}

/// Resize a UINT8 RGB plane using half-pixel bilinear sampling and clamped edges.
__global__ void network_linear_resize(const unsigned char* source, unsigned char* target,
                                      int iw, int ih, int ow, int oh, float scale_x, float scale_y)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.z;
    float fx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
    float fy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
    // Clamp before converting to integers, including upsampling's negative edge coordinates.
    fx = rpp_select(fx, 0.0f, static_cast<short>(fx < 0.0f));
    fy = rpp_select(fy, 0.0f, static_cast<short>(fy < 0.0f));
    fx = rpp_select(fx, static_cast<float>(iw - 1), static_cast<short>(fx > iw - 1));
    fy = rpp_select(fy, static_cast<float>(ih - 1), static_cast<short>(fy > ih - 1));
    int x0 = static_cast<int>(fx), y0 = static_cast<int>(fy);
    int x1 = rpp_min(x0 + 1, iw - 1), y1 = rpp_min(y0 + 1, ih - 1);
    float dx=fx-x0,dy=fy-y0;
    int plane = c * iw * ih;
    float a = source[plane + y0 * iw + x0], b = source[plane + y0 * iw + x1];
    float d = source[plane + y1 * iw + x0], e = source[plane + y1 * iw + x1];
    float value = ((1.0f-dx)*a + dx*b)*(1.0f-dy) + ((1.0f-dx)*d + dx*e)*dy;
    target[c * ow * oh + y * ow + x] = static_cast<unsigned char>(rpp_min(rpp_max(static_cast<int>(value + 0.5f), 0), 255));
}
/// Resize UINT8 RGB using integer half-pixel fractions to stabilize boundary rounding.
__global__ void network_linear_resize_precise(const unsigned char* source, unsigned char* target,
                                      int iw, int ih, int ow, int oh, float scale_x, float scale_y)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.z;
    float fx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
    float fy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
    // Clamp before converting to integers, including upsampling's negative edge coordinates.
    fx = rpp_select(fx, 0.0f, static_cast<short>(fx < 0.0f));
    fy = rpp_select(fy, 0.0f, static_cast<short>(fy < 0.0f));
    fx = rpp_select(fx, static_cast<float>(iw - 1), static_cast<short>(fx > iw - 1));
    fy = rpp_select(fy, static_cast<float>(ih - 1), static_cast<short>(fy > ih - 1));
    int x0 = static_cast<int>(fx), y0 = static_cast<int>(fy);
    int x1 = rpp_min(x0 + 1, iw - 1), y1 = rpp_min(y0 + 1, ih - 1);
    // Use exact integer half-pixel numerators for fractions. Multiplying large
    // source coordinates in FP32 can move a high-contrast pixel across UINT8's
    // rounding boundary (notably cropped 4K widths such as 3838 -> 640).
    float dx=fx-x0,dy=fy-y0;
    {
    int nx=rpp_min(rpp_max((2*x+1)*iw-ow,0),2*ow*(iw-1));
    int ny=rpp_min(rpp_max((2*y+1)*ih-oh,0),2*oh*(ih-1));
    int rx=nx-x0*(2*ow),ry=ny-y0*(2*oh);
    short lowx=static_cast<short>(rx<0),lowy=static_cast<short>(ry<0);
    x0=rpp_select(x0,x0-1,lowx);rx=rpp_select(rx,rx+2*ow,lowx);
    y0=rpp_select(y0,y0-1,lowy);ry=rpp_select(ry,ry+2*oh,lowy);
    short highx=static_cast<short>(rx>=2*ow),highy=static_cast<short>(ry>=2*oh);
    x0=rpp_select(x0,x0+1,highx);rx=rpp_select(rx,rx-2*ow,highx);
    y0=rpp_select(y0,y0+1,highy);ry=rpp_select(ry,ry-2*oh,highy);
    x1=rpp_min(x0+1,iw-1);y1=rpp_min(y0+1,ih-1);
    dx=float(rx)/float(2*ow);dy=float(ry)/float(2*oh);
    }
    int plane = c * iw * ih;
    float a = source[plane + y0 * iw + x0], b = source[plane + y0 * iw + x1];
    float d = source[plane + y1 * iw + x0], e = source[plane + y1 * iw + x1];
    float value = ((1.0f-dx)*a + dx*b)*(1.0f-dy) + ((1.0f-dx)*d + dx*e)*dy;
    target[c * ow * oh + y * ow + x] = static_cast<unsigned char>(rpp_min(rpp_max(static_cast<int>(value + 0.5f), 0), 255));
}
/// Choose and launch the configured bilinear resize kernel.
void launch_network_linear_resize(rtStream_t stream, const void* source, void* target,
                                  int input_width, int input_height, int width, int height, bool precise)
{
    dim3 block = {static_cast<unsigned>(width), 1, 1};
    dim3 grid = {1, static_cast<unsigned>(height), 3};
    if(precise) network_linear_resize_precise<<<grid, block, 0, stream>>>(static_cast<const unsigned char*>(source),
        static_cast<unsigned char*>(target), input_width, input_height, width, height, static_cast<float>(input_width) / width, static_cast<float>(input_height) / height);
    else network_linear_resize<<<grid, block, 0, stream>>>(static_cast<const unsigned char*>(source),
        static_cast<unsigned char*>(target),input_width,input_height,width,height,
        static_cast<float>(input_width)/width,static_cast<float>(input_height)/height);
}


/// Select UINT8 source pixels using half-pixel, half-down nearest sampling.
__global__ void network_nearest_resize(const unsigned char* source,unsigned char* target,
 int iw,int ih,int ow,int oh,float scale_x,float scale_y) {
    int x=threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,c=blockIdx.z;
    // SDK HALF_PIXEL + HALF_DOWN: ceil((dst+.5)*scale-1).
    float fx=(float(x)+.5f)*scale_x-1.0f,fy=(float(y)+.5f)*scale_y-1.0f;
    fx=rpp_select(fx,0.0f,static_cast<short>(fx<0.0f));
    fy=rpp_select(fy,0.0f,static_cast<short>(fy<0.0f));
    int sx=static_cast<int>(fx),sy=static_cast<int>(fy);
    sx=rpp_select(sx,sx+1,static_cast<short>(float(sx)<fx));
    sy=rpp_select(sy,sy+1,static_cast<short>(float(sy)<fy));
    sx=rpp_min(rpp_max(sx,0),iw-1);sy=rpp_min(rpp_max(sy,0),ih-1);
    target[(c*oh+y)*ow+x]=source[(c*ih+sy)*iw+sx];
}
/// Enqueue the nearest-neighbor RGB resize kernel.
void launch_network_nearest_resize(rtStream_t stream,const void* source,void* target,
 int iw,int ih,int ow,int oh) {
    dim3 block={static_cast<unsigned>(ow),1,1},grid={1,static_cast<unsigned>(oh),3};
    network_nearest_resize<<<grid,block,0,stream>>>(static_cast<const unsigned char*>(source),
        static_cast<unsigned char*>(target),iw,ih,ow,oh,float(iw)/ow,float(ih)/oh);
}

// Packed stores avoid partial BF16 writes on the RPP vector memory path.
__global__ void network_bf16_truncate(const unsigned* input,unsigned* output){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 output[i]=(input[i*2]>>16)|(input[i*2+1]&0xffff0000U);
}
/// Convert a bounded final FP32 tile to BF16 without writing past its tail.
__global__ void network_bf16_truncate_tail(const unsigned* input,unsigned* output,int count){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 const int safe=rpp_min(i,count-1);
 const unsigned word=(input[safe*2]>>16)|(input[safe*2+1]&0xffff0000U);
 rpp_storemask(output+safe,word,static_cast<short>(i<count));
}
/// Validate packed BF16 alignment and enqueue FP32-to-BF16 truncation.
rtError_t launch_network_bf16_truncate(rtStream_t stream,const void* input,void* output,int elements){
 if(!input||!output||elements<=0||elements%2)return rtErrorInvalidValue;
 int count=elements/2,threads=count<512?count:512;while(count%threads)--threads;
 if(threads>=33){
  dim3 block={static_cast<unsigned>(threads),1,1},grid={static_cast<unsigned>(count/threads),1,1};
  network_bf16_truncate<<<grid,block,0,stream>>>(static_cast<const unsigned*>(input),static_cast<unsigned*>(output));
 }else{
  threads=count<33?33:(count<512?count:512);
  dim3 block={static_cast<unsigned>(threads),1,1},grid={static_cast<unsigned>((count+threads-1)/threads),1,1};
  network_bf16_truncate_tail<<<grid,block,0,stream>>>(static_cast<const unsigned*>(input),static_cast<unsigned*>(output),count);
 }
 return rtGetLastError();
}


/// Normalize UINT8 elements and store the truncated packed BF16 representation.
__global__ void network_normalize_bf16(const unsigned char* input,unsigned* output) {
    const int pair=blockIdx.x*blockDim.x+threadIdx.x;
    // Preserve the old FP32 multiplication before discarding the low 16 bits.
    const float first=static_cast<float>(input[pair*2])*(1.0f/255.0f);
    const float second=static_cast<float>(input[pair*2+1])*(1.0f/255.0f);
    const unsigned first_bits=*reinterpret_cast<const unsigned*>(&first);
    const unsigned second_bits=*reinterpret_cast<const unsigned*>(&second);
    // A full word store avoids partial BF16 writes on the RPP memory path.
    output[pair]=(first_bits>>16)|(second_bits&0xffff0000U);
}
// Padded blocks cover small tensors and non-divisible tails without launching
// a block below RPP's 33-thread minimum. The common 640x640 path stays exact.
__global__ void network_normalize_bf16_tail(const unsigned char* input,unsigned* output,int pairs) {
    const int pair=blockIdx.x*blockDim.x+threadIdx.x;
    const int safe=rpp_min(pair,pairs-1);
    const float first=static_cast<float>(input[safe*2])*(1.0f/255.0f);
    const float second=static_cast<float>(input[safe*2+1])*(1.0f/255.0f);
    const unsigned first_bits=*reinterpret_cast<const unsigned*>(&first);
    const unsigned second_bits=*reinterpret_cast<const unsigned*>(&second);
    // RPP vector lanes use an explicit store mask, not divergent early return.
    const unsigned word=(first_bits>>16)|(second_bits&0xffff0000U);
    rpp_storemask(output+safe,word,static_cast<short>(pair<pairs));
}
/// Enqueue UINT8-to-BF16 normalization with bounded tail handling.
rtError_t launch_network_normalize_bf16(rtStream_t stream,const void* input,void* output,int elements) {
    if (!input || !output || elements<=0 || elements%2) return rtErrorInvalidValue;
    const int pairs=elements/2;
    const int threads=pairs<33?33:(pairs<1024?pairs:1024);
    const dim3 block={static_cast<unsigned>(threads),1,1};
    const dim3 grid={static_cast<unsigned>((pairs+threads-1)/threads),1,1};
    if (pairs%threads==0)
        network_normalize_bf16<<<grid,block,0,stream>>>(static_cast<const unsigned char*>(input),static_cast<unsigned*>(output));
    else
        network_normalize_bf16_tail<<<grid,block,0,stream>>>(static_cast<const unsigned char*>(input),static_cast<unsigned*>(output),pairs);
    return rtGetLastError();
}


// Full-word copies preserve BF16 payloads and avoid partial SRAM writes.
__global__ void yolov8_copy_bf16_words(const uint32_t* input,uint32_t* output,int words) {
    const int index=blockIdx.x*blockDim.x+threadIdx.x;
    const int safe=rpp_min(index,words-1);
    const uint32_t value=input[safe];
    rpp_storemask(output+safe,value,static_cast<short>(index<words));
}
/// Copy BF16 values into a separate SRAM consumer buffer for legacy NMS isolation.
rtError_t launch_network_copy_bf16(rtStream_t stream,const void* input,void* output,int elements) {
    if(!input||!output||elements<=0||elements%2)return rtErrorInvalidValue;
    const int words=elements/2;
    const int threads=words<33?33:(words<512?words:512);
    const dim3 block={static_cast<unsigned>(threads),1,1};
    const dim3 grid={static_cast<unsigned>((words+threads-1)/threads),1,1};
    yolov8_copy_bf16_words<<<grid,block,0,stream>>>(static_cast<const uint32_t*>(input),static_cast<uint32_t*>(output),words);
    return rtGetLastError();
}
