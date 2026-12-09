#pragma once
#include <rpp_drv_api.h>
#ifdef YOLO_IR_ENABLE_TRACE
#include <rpp_perf.h>
#endif
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

// Driver-only tracing: no RPPRT or Runtime dependency. Close while the device
// context is live, after all graph work and graph resources have been released.
class ReplayTrace {
public:
    /// Create a driver trace window for graph replay on the selected device.
    void start(const std::string& directory,int device) {
#ifdef YOLO_IR_ENABLE_TRACE
        device_=device;
        const auto path=std::filesystem::absolute(directory);
        std::filesystem::create_directories(path);
        rpp_perf_set_trace_dir(path.c_str());
        window_=rpp_perf_init("yolov8_ir");
        if(!window_)throw std::runtime_error("Cannot create replay trace window");
        if(const char* file=rpp_perf_win_path(window_))path_=file;
        if(!rpp_perf_enable(window_))throw std::runtime_error("Cannot enable replay trace");
        if(rppLogsDumpToTraceWindows(window_,device_)!=RPP_SUCCESS)
            throw std::runtime_error("Cannot attach replay driver trace");
        attached_=true;
        std::cout<<"[TRACE] enabled; file="<<path_<<std::endl;
#else
        (void)directory;(void)device;
        throw std::runtime_error("Trace requires a build with rpp_perf support");
#endif
    }
    /// Detach and finalize replay tracing while the driver context is still valid.
    void close() noexcept {
#ifdef YOLO_IR_ENABLE_TRACE
        if(!window_)return;
        if(attached_ && rppLogsDumpToTraceWindows(RPP_INVALID_WID,device_)!=RPP_SUCCESS)
            std::cerr<<"[TRACE] Replay driver detach failed\n";
        const bool closed=rpp_perf_deinit(window_);
        rpp_perf_release();window_=0;attached_=false;
        std::error_code error;
        const auto bytes=std::filesystem::file_size(path_,error);
        if(closed&&!error&&bytes>0)std::cout<<"[TRACE] saved="<<path_<<" bytes="<<bytes<<std::endl;
        else std::cerr<<"[TRACE] Cannot confirm replay trace file: "<<path_<<'\n';
#endif
    }
    /// Finalize the owned trace window before driver teardown.
    ~ReplayTrace(){close();}
    /// Create an inactive trace owner for driver graph replay.
    ReplayTrace()=default;
    /// Disallow copying this object because it owns runtime state or resource handles.
    ReplayTrace(const ReplayTrace&)=delete;
    /// Disallow copying this object because it owns runtime state or resource handles.
    ReplayTrace& operator=(const ReplayTrace&)=delete;
private:
#ifdef YOLO_IR_ENABLE_TRACE
    uint32_t window_=0;
    bool attached_=false;
    int device_=0;
    std::string path_;
#endif
};
