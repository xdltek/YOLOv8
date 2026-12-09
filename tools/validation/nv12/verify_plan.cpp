#include <yolov8_rpp_nms.h>
#include <iostream>
#include <stdexcept>
/// Check NV12 Host contracts, NMS plans or device pixels for this verification executable.
int main(){try {
    using namespace yolov8_rpp_nms;
    for(auto n:{16128u,26880u,42840u,75600u}) {
        NmsArgs a;a.model.N=n;a.model.num_classes=80;a.model.has_box_confidence=false;
        a.hints.family=NmsModelFamily::YoloV8;a.data_type=NmsDataType::BFloat16;
        a.output_format=NmsOutputFormat::BoxScores;a.geometry.policy=NmsGeometryPolicy::Balanced;
        auto p=compileNmsPlan(a);
        if(p.row_stride!=84 || p.output_capacity<300 || p.sram_workspace_bytes>24*1024*1024 ||
           p.resolved_index_type!=(n>65535?NmsIndexType::U32:NmsIndexType::U16))throw std::runtime_error("invalid plan");
        std::cout<<n<<" PASS candidates="<<p.candidate_capacity<<" SRAM="<<p.sram_workspace_bytes<<'\n';
    }
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
