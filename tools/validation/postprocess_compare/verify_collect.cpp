#include "rpp_selected_detections.cuh"
#include "rpp_yolov8_postprocessor.h"
#include <rpp_drv_api.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

/// Reject an invalid precondition with the supplied diagnostic.
static void require(bool ok, const char* s) { if (!ok) throw std::runtime_error(s); }
/// Throw if an RPP runtime operation did not complete successfully.
static void rt(rtError_t e) { require(e==rtSuccess,"runtime failure"); }
/// Encode a scalar FP32 value as truncated BF16 bits.
static uint16_t bf(float f) { uint32_t b;std::memcpy(&b,&f,4);return b>>16; }
/// Decode a BF16 bit pattern into an FP32 value.
static float fp(uint16_t b) { uint32_t u=uint32_t(b)<<16;float f;std::memcpy(&f,&u,4);return f; }
struct Buffer {
    void* p=nullptr;
    /// Initialize the owned buffer and allocate the requested memory domain when needed.
    explicit Buffer(size_t n) {rt(rtMallocSram(&p,n));}
    /// Release the resources owned by this Buffer object.
    ~Buffer() {if(p)rtFreeSram(p);}
};

/// Run one synthetic gather case and check output/guard bytes.
static void test(int classes,int count,int tuple,bool agnostic,rtStream_t stream,int chunk_rows=0,bool graph=false,int selected_count=-1) {
    const int anchors=7;
    std::vector<uint16_t> boxes(anchors*4),scores(anchors*classes+1);
    for(int row=0;row<anchors;++row) {
        for(int c=0;c<4;++c)boxes[row*4+c]=bf(float(row*13+c+1));
        for(int c=0;c<classes;++c)scores[row*classes+c]=bf(-float((c+row)%5));
        scores[row*classes+(row*13+1)%classes]=bf(.75f);
        // First-maximum selection, signed values and NaN behavior must remain
        // identical to the previous scalar Host comparison.
        if(row==1)std::fill(scores.begin()+row*classes,scores.begin()+(row+1)*classes,bf(.5f));
        if(row==2)scores[row*classes]=bf(std::numeric_limits<float>::quiet_NaN());
    }
    std::vector<int32_t> indices(std::max(1,count)*tuple);
    for(int i=0;i<count;++i) {
        indices[i*tuple+tuple-2]=i%9==0?-1:i%classes;
        indices[i*tuple+tuple-1]=i%11==0?anchors:i%13==0?-1:i%anchors;
    }
    Buffer b(boxes.size()*2),s(scores.size()*2),idx(indices.size()*4);
    std::vector<YoloV8SelectedDetection> actual(count+1);
    std::memset(actual.data(),0xa5,actual.size()*sizeof(actual[0]));
    Buffer output(actual.size()*sizeof(actual[0]));
    rt(rtMemcpy(b.p,boxes.data(),boxes.size()*2,rtMemcpyHostToSram));
    rt(rtMemcpy(s.p,scores.data(),scores.size()*2,rtMemcpyHostToSram));
    rt(rtMemcpy(idx.p,indices.data(),indices.size()*4,rtMemcpyHostToSram));
    rt(rtMemcpy(output.p,actual.data(),actual.size()*sizeof(actual[0]),rtMemcpyHostToSram));
    if(graph) {
        Buffer cnt(4);rt(rtMemcpy(cnt.p,&selected_count,4,rtMemcpyHostToSram));
        rt(launch_yolov8_collect_graph(stream,b.p,s.p,idx.p,cnt.p,output.p,count,anchors,classes,tuple,agnostic));
        rt(rtStreamSynchronize(stream));
    } else if(chunk_rows==0) {
        rt(launch_yolov8_collect_selected(stream,b.p,s.p,idx.p,output.p,count,anchors,classes,tuple,agnostic));
    } else {
        for(int start=0;start<anchors;start+=chunk_rows)
            rt(launch_yolov8_collect_selected(stream,b.p,static_cast<char*>(s.p)+start*classes*2,
                idx.p,output.p,count,anchors,classes,tuple,agnostic,start,std::min(chunk_rows,anchors-start)));
    }
    rt(rtStreamSynchronize(stream));
    rt(rtMemcpy(actual.data(),output.p,actual.size()*sizeof(actual[0]),rtMemcpySramToHost));
    for(int i=0;i<count;++i) {
        if(graph && i>=selected_count){require(actual[i].class_id==-1,"graph padding class");continue;}
        int row=indices[i*tuple+tuple-1],cls=indices[i*tuple+tuple-2];
        if(row<0||row>=anchors||(!agnostic&&(cls<0||cls>=classes))) {
            require(actual[i].class_id==-1,"invalid index accepted");continue;
        }
        if(agnostic) {
            cls=0;float best=fp(scores[row*classes]);
            for(int c=1;c<classes;++c)if(fp(scores[row*classes+c])>best) {
                best=fp(scores[row*classes+c]);cls=c;
            }
        }
        require(actual[i].class_id==cls,"class differs from Host argmax");
        require(actual[i].confidence==scores[row*classes+cls],"confidence bits differ");
        require(std::memcmp(actual[i].box,boxes.data()+row*4,8)==0,"box bits differ");
        require(actual[i].reserved==0,"wire padding not initialized");
    }
    unsigned char guard[16];std::memset(guard,0xa5,sizeof(guard));
    require(std::memcmp(&actual[count],guard,16)==0,"collect wrote past selected count");
    std::cout<<"PASS collect classes="<<classes<<" count="<<count<<" tuple="<<tuple<<" agnostic="<<agnostic<<" graph="<<graph<<" selected="<<selected_count<<" chunk="<<chunk_rows<<'\n';
}

/// Exercise the postprocessing pipeline with synthetic model output and validate its records.
static void pipeline_test(int classes,bool channel_major,bool agnostic) {
    const int n=8400,c=classes+4;
    std::vector<float> head(size_t(n)*c,0.f);
    auto set=[&](int anchor,int channel,float value) {
        head[channel_major?size_t(channel)*n+anchor:size_t(anchor)*c+channel]=value;
    };
    for(int anchor:{0,8300}) {
        float center=anchor==0?100.f:500.f;
        set(anchor,0,center);set(anchor,1,center);set(anchor,2,20);set(anchor,3,20);
        set(anchor,4+classes-1,.9f);
    }
    YoloV8Config config;config.class_count=classes;config.agnostic=agnostic;
    config.output_dimensions=channel_major?infer1::Dims{3,{1,c,n}}:infer1::Dims{2,{n,c}};
    config.output_elements=head.size();
    void* device=nullptr;rt(rtMalloc(&device,head.size()*4));
    rt(rtMemcpy(device,head.data(),head.size()*4,rtMemcpyHostToDevice));
    {
        YoloV8Postprocessor post;require(post.init(config),"pipeline init");
        LetterboxInfo geo;geo.source_width=geo.source_height=640;
        std::vector<Detection> detections;YoloV8PostprocessProfile profile;
        require(post.run(device,geo,detections,nullptr,&profile),"pipeline run");
        require(detections.size()==2,"pipeline selected count");
        require(profile.device_to_host_bytes==4+2*16,"pipeline copied noncompact data");
        for(auto& d:detections) {
            require(d.class_id==classes-1,"pipeline class");
            require(d.confidence==fp(bf(.9f)),"pipeline score bits");
            require(d.box==cv::Rect(90,90,20,20)||d.box==cv::Rect(490,490,20,20),"pipeline box");
        }
        std::fill(head.begin(),head.end(),0.f);
        rt(rtMemcpy(device,head.data(),head.size()*4,rtMemcpyHostToDevice));
        require(post.run(device,geo,detections,nullptr,&profile),"empty pipeline run");
        require(detections.empty(),"stale detections after zero count");
        require(profile.device_to_host_bytes==4,"zero count copied records");
    }
    rt(rtFree(device));
    std::cout<<"PASS pipeline classes="<<classes<<" channel_major="<<channel_major<<" agnostic="<<agnostic<<'\n';
}

/// Verify selected-record collection with synthetic boxes, scores and index tuples.
int main() {
    try {
        rt(rtSetDevice(0));rtStream_t stream=nullptr;rt(rtStreamCreate(&stream));
        for(int classes:{3,80,601})for(int tuple:{2,3})for(bool agnostic:{false,true})
            for(int count:{0,1,17,121,513,521})test(classes,count,tuple,agnostic,stream);
        for(int classes:{3,601})for(int tuple:{2,3})for(bool agnostic:{false,true})
            test(classes,521,tuple,agnostic,stream,2);
        for(int classes:{3,80,601})for(int tuple:{2,3})for(bool agnostic:{false,true})
            for(int selected:{0,1,17})test(classes,521,tuple,agnostic,stream,0,true,selected);
        for(bool channel_major:{false,true}) {
            for(bool agnostic:{false,true})pipeline_test(3,channel_major,agnostic);
            pipeline_test(601,channel_major,true);
        }
        rt(rtStreamDestroy(stream));return 0;
    }catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}
}
