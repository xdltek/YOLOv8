#pragma once

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace yolo_demo {
// The SDK reads this independently of YOLO_ENABLE_RPP_PERF. Throughput runs
// must disable its automatic trace before the first RPP call: trace shutdown
// in the affected SDK releases the driver before fat-binary static destructors.
inline std::string withoutAutomaticTrace(const std::string& source) {
    auto normalized=[](std::string value) {
        const auto begin=value.find_first_not_of(" \t\r");
        if (begin==std::string::npos) return std::string{};
        value=value.substr(begin,value.find_last_not_of(" \t\r")-begin+1);
        std::transform(value.begin(),value.end(),value.begin(),
                       [](unsigned char c){return static_cast<char>(std::tolower(c));});
        return value;
    };
    std::istringstream input(source);
    std::ostringstream output;
    std::string line;
    bool in_perf=false, found_perf=false;
    while (std::getline(input,line)) {
        const auto text=normalized(line);
        const auto end=text.find(']');
        if (!text.empty() && text.front()=='[' && end!=std::string::npos) {
            in_perf=normalized(text.substr(1,end-1))=="perf";
            output<<line<<'\n';
            if (in_perf) {
                found_perf=true;
                output<<"perf_to_file=0\n";
            }
        } else if (!(in_perf && normalized(text.substr(0,text.find('=')))=="perf_to_file")) {
            output<<line<<'\n';
        }
    }
    if (!found_perf) output<<"\n[perf]\nperf_to_file=0\n";
    return output.str();
}

// Own the private 0600 file until all workers have been joined. Other SDK
// settings and the calling process's environment remain unchanged.
class SdkBenchmarkConfig {
public:
    /// Install a private trace-disabled SDK configuration before any RPP calls.
    SdkBenchmarkConfig() {
        const char* config=std::getenv("RPP_CFG_FILE");
        had_config_=config!=nullptr;
        original_=config ? config : "";
        source_=had_config_ ? original_ : "/usr/local/rpp/etc/rpp_syscfg.ini";
        std::ifstream input(source_,std::ios::binary);
        if (!input) throw std::runtime_error("cannot read SDK config: "+source_);
        const std::string contents{std::istreambuf_iterator<char>(input),{}};
        if (input.bad()) throw std::runtime_error("cannot read SDK config: "+source_);
        const auto patched=withoutAutomaticTrace(contents);
        char name[]="/tmp/yolov8-multi-rpp-XXXXXX";
        const int fd=mkstemp(name);
        if (fd<0) throw std::runtime_error("cannot create private SDK benchmark config");
        // Retain ownership in the constructor's error paths as well.
        try { path_=name; }
        catch (...) { close(fd);std::remove(name);throw; }
        FILE* file=fdopen(fd,"wb");
        if (!file) {
            close(fd);std::remove(path_.c_str());
            throw std::runtime_error("cannot open private SDK benchmark config");
        }
        const bool written=std::fwrite(patched.data(),1,patched.size(),file)==patched.size();
        const int closed=std::fclose(file);
        if (!written || closed!=0 || setenv("RPP_CFG_FILE",path_.c_str(),1)!=0) {
            std::remove(path_.c_str());
            throw std::runtime_error("cannot install private SDK benchmark config");
        }
    }
    /// Release the resources owned by this SdkBenchmarkConfig object.
    ~SdkBenchmarkConfig() {
        if (had_config_) setenv("RPP_CFG_FILE",original_.c_str(),1);
        else unsetenv("RPP_CFG_FILE");
        std::remove(path_.c_str());
    }
    /// Disallow copying this object because it owns runtime state or resource handles.
    SdkBenchmarkConfig(const SdkBenchmarkConfig&)=delete;
    /// Disallow copying this object because it owns runtime state or resource handles.
    SdkBenchmarkConfig& operator=(const SdkBenchmarkConfig&)=delete;
    /// Return the SDK configuration file used as the source for the private copy.
    const std::string& source() const { return source_; }
private:
    bool had_config_=false;
    std::string original_,source_,path_;
};
} // namespace yolo_demo
