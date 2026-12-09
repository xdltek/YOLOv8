#include "infer_main.h"

/// Run the shared CLI with automatic image/I420 format detection.
int main(int argc, char** argv) {
    return runInferenceDemo(argc, argv, "yolov8_demo", "auto");
}
