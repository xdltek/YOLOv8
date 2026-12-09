#include "rpp_infer_engine.h"
#include "logger.h"
#include "../../../demos/common/sdk_benchmark_config.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
/// Reject an invalid precondition with the supplied diagnostic.
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
}

// Isolate model execution from preprocessing and NMS. Upload once, then check
// both input preservation and bitwise output stability across 31 executions.
int main(int argc, char** argv) {
    try {
        require(argc == 3, "usage: model.onnx on|off");
        const std::string opt = argv[2];
        require(opt == "on" || opt == "off", "invalid opt mode");
        yolo_demo::SdkBenchmarkConfig config;
        sample::gLogger.setReportableSeverity(infer1::ILogger::Severity::kERROR);
        require(rtSetDevice(0) == rtSuccess, "set device");
        RppInferEngine engine(argv[1]);
        require(engine.init(opt == "on", infer1::DataType::kBF), "model init");
        require(engine.getOutputDataType() == infer1::DataType::kFLOAT, "expected FLOAT output");
        std::vector<uint16_t> input(size_t(engine.getInputWidth()) * engine.getInputHeight() * 3);
        for (size_t i = 0; i < input.size(); ++i) {
            const float value = float(i % 256) / 255.0f;
            uint32_t bits;
            std::memcpy(&bits, &value, sizeof(bits));
            input[i] = uint16_t(bits >> 16);
        }
        require(rtMemcpy(engine.getInputDeviceBuffer(), input.data(), input.size() * 2,
                         rtMemcpyHostToDevice) == rtSuccess, "upload fixed input");
        std::vector<uint16_t> input_after(input.size());
        std::vector<float> reference(engine.getOutputSize()), output(reference.size());
        int changed = 0;
        for (int frame = 0; frame <= 30; ++frame) {
            require(engine.execute(), "model execution");
            require(rtMemcpy(output.data(), engine.getOutputDeviceBuffer(), output.size() * 4,
                             rtMemcpyDeviceToHost) == rtSuccess, "download raw output");
            require(rtMemcpy(input_after.data(), engine.getInputDeviceBuffer(), input_after.size() * 2,
                             rtMemcpyDeviceToHost) == rtSuccess, "download input guard");
            require(input_after == input, "model modified its input");
            if (frame == 0) reference = output;
            size_t different = 0;
            float max_delta = 0;
            for (size_t i = 0; i < output.size(); ++i) {
                require(std::isfinite(output[i]), "nonfinite model output");
                different += std::memcmp(&output[i], &reference[i], sizeof(float)) != 0;
                max_delta = std::max(max_delta, std::abs(output[i] - reference[i]));
            }
            changed += different != 0;
            std::cout << "FRAME " << frame << " differing=" << different
                      << " max_delta=" << max_delta << std::endl;
        }
        std::cout << "RAW_REPEAT changed=" << changed << "/30 input_unchanged=1\n";
        require(changed == 0, "fixed model input produced different raw outputs");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << std::endl;
        return 1;
    }
}
