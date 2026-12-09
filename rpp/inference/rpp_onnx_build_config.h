#pragma once

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <cstdlib>

// Each cold build owns its config; concurrent channels never overwrite a shared
// yolov8_opt.json. The SDK requires the JSON root key to match its file basename.
class RppOnnxBuildConfig {
public:
    /// Create a build-local fusion configuration and keep it alive through engine construction.
    RppOnnxBuildConfig(bool fused,bool opt,const std::string& custom={}) {
        if (!custom.empty()) {
            if (opt) throw std::runtime_error("--onnx-opt on cannot be combined with --fusion-config; put infer_flag in the custom JSON and use --onnx-opt off");
            if (!std::filesystem::is_regular_file(custom))
                throw std::runtime_error("fusion config does not exist");
            path_=std::filesystem::absolute(custom).string();
            std::cout<<"[ONNX OPT] source=custom; infer_flag controlled by "<<path_<<std::endl;
            return;
        }
        std::cout<<"[ONNX OPT] enabled="<<(opt?"on":"off")
                 <<" flag="<<(opt?"YOLOV8M_CONV_SWISH_FUSE":"none")
                 <<" execution="<<(fused?"fused-network":"separate")<<std::endl;
        // Preserve standalone OFF behavior, including the SDK's normal defaults.
        if (!fused && !opt) return;
        std::string pattern=(std::filesystem::temp_directory_path()/"yolov8-build-XXXXXX").string();
        char* created=mkdtemp(pattern.data());
        if (!created) throw std::runtime_error("cannot create ONNX build config directory");
        try {
            dir_=created;
            const std::string basename=fused?"yolov8_fused_network.json":"yolov8_opt.json";
            path_=(dir_/basename).string();
            std::ofstream file(path_);
            file<<"{\""<<basename<<"\":[{\"use_dyn_freq\":false,";
            if (fused) file<<"\"enable_fusion_extensions\":true,\"weight_buffer\":2097152,";
            else file<<"\"dyn_freq_config\":false,";
            file<<"\"infer_flag\":[";
            if (fused) file<<"\"ASYNC_CONSUMED_OUTPUT\"";
            if (opt) file<<(fused?",":"")<<"\"YOLOV8M_CONV_SWISH_FUSE\"";
            file<<"]}]}\n";
            file.close();
            if (!file) throw std::runtime_error("cannot write ONNX build config");
        } catch (...) {
            std::error_code ignored;std::filesystem::remove_all(created,ignored);throw;
        }
    }
    /// Release the resources owned by this RppOnnxBuildConfig object.
    ~RppOnnxBuildConfig() {
        if (!dir_.empty()) {std::error_code ignored;std::filesystem::remove_all(dir_,ignored);}
    }
    /// Disallow copying this object because it owns runtime state or resource handles.
    RppOnnxBuildConfig(const RppOnnxBuildConfig&)=delete;
    /// Disallow copying this object because it owns runtime state or resource handles.
    RppOnnxBuildConfig& operator=(const RppOnnxBuildConfig&)=delete;
    /// Return the model configuration path that stays valid for this build.
    const std::string& path() const { return path_; }
private:
    std::filesystem::path dir_;
    std::string path_;
};
