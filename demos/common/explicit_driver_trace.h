#pragma once

#include <rpp_drv_api.h>
#include <rpp_perf.h>
#include <rpp_runtime.h>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace yolo_demo {
// Declare after the SDK config, before the trace owner and all inference objects.
// Trace attachment installs an SDK atexit callback that closes the driver before
// fat-binary destructors. Unload Runtime modules while the driver is still live.
class TraceRuntimeCleanup {
public:
    /// Enable final Runtime shutdown after the process has initialized RPP.
    void arm() noexcept { armed_=true; }
    /// Shut down Runtime modules after all pipelines have been released.
    ~TraceRuntimeCleanup() {
        if(armed_) {
            const auto result=rtRuntimeShutdown();
            if(result!=rtSuccess)
                std::cerr<<"[TRACE] Runtime shutdown failed: "<<int(result)<<'\n';
        }
    }
private:
    bool armed_=false;
};

// Own one process-wide trace window. Join all workers and destroy their
// pipelines before detaching the trace and shutting down Runtime.
class ExplicitDriverTrace {
public:
    /// Attach one process-wide device trace window before workers begin submission.
    void start(const std::string& directory,const std::string& prefix,int device=0) {
        if(window_)throw std::runtime_error("Trace window is already active");
        const auto dir=std::filesystem::absolute(directory);
        std::filesystem::create_directories(dir);
        const auto status=rtSetDevice(device);
        if(status!=rtSuccess)throw std::runtime_error("Trace device initialization failed: "+std::to_string(int(status)));
        rpp_perf_set_trace_dir(dir.c_str());
        window_=rpp_perf_init(prefix.c_str());
        if(!window_)throw std::runtime_error("Cannot create trace window; check rpp_perf collector and trace directory");
        const char* file=rpp_perf_win_path(window_);
        if(file)path_=file;
        if(!rpp_perf_enable(window_))throw std::runtime_error("Cannot enable trace window");
        const auto result=rppLogsDumpToTraceWindows(window_,device);
        if(result!=RPP_SUCCESS)throw std::runtime_error("Cannot attach driver trace: "+std::to_string(int(result)));
        device_=device;attached_=true;
        std::cout<<"[TRACE] enabled; file="<<path_<<" (flushed on exit)"<<std::endl;
    }
    /// Finalize the owned trace window before driver teardown.
    ~ExplicitDriverTrace() {
        if(!window_)return;
        if(attached_) {
            const auto result=rppLogsDumpToTraceWindows(RPP_INVALID_WID,device_);
            if(result!=RPP_SUCCESS)std::cerr<<"[TRACE] Driver detach failed: "<<int(result)<<'\n';
        }
        const auto closed=rpp_perf_deinit(window_);
        rpp_perf_release();
        std::error_code error;
        const auto bytes=std::filesystem::file_size(path_,error);
        if(closed && !error && bytes>0)
            std::cout<<"[TRACE] saved="<<path_<<" bytes="<<bytes<<std::endl;
        else std::cerr<<"[TRACE] Could not confirm completed trace file: "<<path_<<'\n';
    }
    /// Create an inactive process-wide trace owner.
    ExplicitDriverTrace()=default;
    /// Disallow copying this object because it owns runtime state or resource handles.
    ExplicitDriverTrace(const ExplicitDriverTrace&)=delete;
    /// Disallow copying this object because it owns runtime state or resource handles.
    ExplicitDriverTrace& operator=(const ExplicitDriverTrace&)=delete;
private:
    int device_=0;
    uint32_t window_=0;
    bool attached_=false;
    std::string path_;
};
} // namespace yolo_demo
