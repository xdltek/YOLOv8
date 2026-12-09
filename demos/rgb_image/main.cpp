#include "../common/infer_main.h"

/// Run the shared CLI with image input selected by default.
int main(int argc, char** argv) {
    return runInferenceDemo(argc, argv, "yolov8_rgb_image_demo", "image");
}
