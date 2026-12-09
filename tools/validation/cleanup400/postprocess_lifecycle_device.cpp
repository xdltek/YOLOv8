// Exercise real postprocessor reinit/failure/owned and borrowed stream lifetimes.
#include "rpp_yolov8_postprocessor.h"
#include <rpp_drv_api.h>
#include <cstdio>
#include <stdexcept>
#include <vector>
/// Validate a runtime result or test assertion before using its outputs.
static void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
/// Verify postprocessor ownership, borrowed streams and cleanup after initialization failures.
int main() {
    try {
        check(rtSetDevice(0) == rtSuccess, "rtSetDevice");
        YoloV8Config config;
        config.output_dimensions = infer1::Dims{3,{1,84,8400}};
        config.output_elements = 84 * 8400;
        void* input = nullptr;
        check(rtMalloc(&input, config.output_elements * sizeof(float)) == rtSuccess, "rtMalloc");
        std::vector<float> zeros(config.output_elements, 0.f);
        check(rtMemcpy(input, zeros.data(), zeros.size()*sizeof(float), rtMemcpyHostToDevice) == rtSuccess, "rtMemcpy");
        rtStream_t borrowed = nullptr;
        check(rtStreamCreate(&borrowed) == rtSuccess, "rtStreamCreate");
        LetterboxInfo letterbox;
        letterbox.source_width = letterbox.source_height = 640;
        std::vector<Detection> detections;
        {
            YoloV8Postprocessor post;
            for (int round = 0; round < 3; ++round) {
                check(post.init(config), "valid init/reinit");
                check(!post.run(nullptr, letterbox, detections), "invalid run accepted");
                for (int i = 0; i < 3; ++i) {
                    check(post.run(input, letterbox, detections), "owned stream run");
                    check(detections.empty(), "zero input detections");
                }
            }
            auto invalid = config;
            invalid.output_dimensions = infer1::Dims{3,{1,83,8400}};
            check(!post.init(invalid), "invalid shape init accepted");
            check(!post.run(input, letterbox, detections), "run after failed init accepted");
            check(post.init(config), "reinit after failed init");
            check(post.run(input, letterbox, detections, borrowed), "borrowed stream run");
            check(detections.empty(), "borrowed stream zero input detections");
            // Reset context while borrowed stream is still valid.
            check(post.init(config), "reinit after borrowed stream");
            check(post.run(input, letterbox, detections), "owned stream after borrowed stream");
        }
        check(rtStreamSynchronize(borrowed) == rtSuccess, "borrowed stream was destroyed by postprocessor");
        check(rtStreamDestroy(borrowed) == rtSuccess, "rtStreamDestroy");
        check(rtFree(input) == rtSuccess, "rtFree");
        std::puts("PASS postprocess repeated init/run, invalid run/init recovery, borrowed stream ownership, destructor");
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "FAIL %s\n", e.what()); return 1; }
}
