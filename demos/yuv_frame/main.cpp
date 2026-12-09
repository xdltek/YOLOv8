#include "../common/infer_main.h"

/// Run the shared CLI with I420 input selected by default.
int main(int argc, char** argv) {
    return runInferenceDemo(argc, argv, "yolov8_yuv_frame_demo", "i420");
}
