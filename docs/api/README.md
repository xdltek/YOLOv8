<a id="english"></a>

# API And Integration

[English](#english) | [中文](#chinese)

## Choose The Interface

| API | Target | Input / output |
|---|---|---|
| `YoloV8Pipeline` in `yolo_pipeline.h` | `yolov8_core` | BGR OpenCV image or packed I420 → `std::vector<Detection>` |
| `yolov8_nv12::Pipeline` in `nv12_pipeline.h` | `yolov8_nv12_pipeline` | Host Y/UV planes → owning `Result` |
| Graph IR replay | `yolov8_graph_ir_demo` | Complete exported generation directory → raw tensors |

Run the corresponding [input demo](../../README.md#quick-start) before integrating. Use the model, preprocessing and thresholds tested there.

## Build As A Source Dependency

Keep the repository source tree intact and create a separate `client/` directory with `CMakeLists.txt` and `main.cpp`. The existing CMake targets supply header/library dependencies; building the client target does not require building demo executables.

```cmake
cmake_minimum_required(VERSION 3.16.3)
project(yolo_client LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(YOLO_SOURCE_DIR "/path/to/YOLOv8" CACHE PATH "YOLOv8 source directory")
set(RppRT_DIR "/usr/local/rpp" CACHE PATH "Matching RPP SDK")
set(YOLO_BUILD_NV12 ON CACHE BOOL "Build NV12 pipeline" FORCE)
add_subdirectory("${YOLO_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/yolov8")

add_executable(yolo_client main.cpp)
target_include_directories(yolo_client PRIVATE "${YOLO_SOURCE_DIR}/demos/common")
target_link_directories(yolo_client PRIVATE "${RppRT_DIR}/lib")
target_link_libraries(yolo_client PRIVATE yolov8_core yolov8_nv12_pipeline)
set_target_properties(yolo_client PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    BUILD_RPATH "$ORIGIN/../lib;${RppRT_DIR}/lib"
    BUILD_RPATH_USE_ORIGIN TRUE)
```

The complete example below uses NV12; linking `yolov8_core` also makes the BGR/I420 API available. If using only BGR/I420, leave NV12 disabled and link only `yolov8_core`.

## Runnable NV12 Client

Save this as `main.cpp`. It reads one tight NV12 frame, creates the pipeline once, warms it, then returns original-image detections.

```cpp
#include "nv12_pipeline.h"
#include "sdk_benchmark_config.h"
#include "explicit_driver_trace.h"
#include <rpp_runtime.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) {
    try {
        if (argc != 5) throw std::runtime_error("usage: yolo_client MODEL FRAME.nv12 WIDTH HEIGHT");
        const int width = std::stoi(argv[3]), height = std::stoi(argv[4]);
        if (width < 64 || width > 8190 || height < 2 || height > 8192 || width % 2 || height % 2)
            throw std::runtime_error("invalid visible dimensions");
        const size_t pixels = size_t(width) * height;
        std::vector<uint8_t> bytes(pixels * 3 / 2);
        std::ifstream input(argv[2], std::ios::binary);
        if (!input.read(reinterpret_cast<char*>(bytes.data()), bytes.size()))
            throw std::runtime_error("cannot read one complete NV12 frame");

        yolo_demo::SdkBenchmarkConfig sdk_config;
        yolo_demo::TraceRuntimeCleanup runtime_cleanup;
        if (rtSetDevice(0) != rtSuccess) throw std::runtime_error("cannot select RPP device");
        runtime_cleanup.arm();
        yolov8_nv12::Options options;
        options.model = argv[1];
        options.return_rgb = false;
        yolov8_nv12::Pipeline pipeline(options);
        yolov8_nv12::Nv12Frame frame;
        frame.y = bytes.data();
        frame.uv = bytes.data() + pixels;
        frame.y_bytes = pixels;
        frame.uv_bytes = pixels / 2;
        frame.width = width;
        frame.height = height;
        frame.y_stride = width;
        frame.uv_stride = width;

        pipeline.run(frame); // Build and warm up once.
        auto result = pipeline.run(frame); // Reuse for subsequent camera frames.
        std::cout << "detections=" << result.detections.size()
                  << " width=" << result.width << " height=" << result.height << '\n';
        for (const auto& d : result.detections)
            std::cout << d.class_id << ',' << d.score << ','
                      << d.x1 << ',' << d.y1 << ',' << d.x2 << ',' << d.y2 << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
```

```bash
cmake -S /path/to/client -B /path/to/client-build \
  -DYOLO_SOURCE_DIR=/path/to/YOLOv8 -DCMAKE_BUILD_TYPE=Release
cmake --build /path/to/client-build --target yolo_client -j4
/path/to/client-build/bin/yolo_client /path/to/yolov8s_1024x768.onnx \
  /path/to/YOLOv8/assets/nv12/bus_1024x768.nv12 1024 768
```

For camera buffers, replace file loading with the actual Y/UV pointers, accessible byte lengths and strides. The two planes may be separate. Keep their contents valid and unchanged until `run()` returns. `width/height` are visible dimensions; do not pass storage dimensions as visible dimensions.

## BGR And I420 Integration

Use the same device/process initialization as above. The general API defaults differ from the CLI, so set both execution and preprocessing modes explicitly. `runRgb()` expects BGR data as produced by OpenCV `imread`; convert an RGB camera image to BGR before calling it. Place the includes at file scope and the remaining code in your initialized worker function; supply `model_path` and `image_path` strings.

```cpp
#include "yolo_pipeline.h"
#include "labels.h"
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>

// Initialize once, after selecting the device and process runtime setup.
YoloV8PipelineOptions options;
options.model_path = model_path;
options.execution_mode = ExecutionMode::FusedNetwork;
options.preprocess_backend = PreprocessBackend::RppNetwork;
YoloV8Pipeline pipeline;
if (!pipeline.init(options, coco80_class_labels()))
    throw std::runtime_error("pipeline init failed");

// Repeat this part for each OpenCV BGR frame.
cv::Mat bgr = cv::imread(image_path, cv::IMREAD_COLOR);
std::vector<Detection> detections;
YoloV8StageTimes timing;
if (!pipeline.runRgb(bgr, detections, &timing))
    throw std::runtime_error("inference failed");
// Detection::box is a source-image cv::Rect; confidence and class_id are available.
```

For I420, call `pipeline.runI420(data, bytes, width, height, detections, &timing, storage_width, storage_height)`. The buffer is packed Y, U, V with the storage dimensions determining plane offsets.

## Lifetime And Output Ownership

- Initialize a pipeline once and reuse it across frames. Source geometry changes may rebuild the fused graph.
- Each worker owns its pipeline and selects its RPP device on that thread. Serialize cold builds/warmup before concurrent workers run, as the demo does.
- NV12 `Result` owns its detection/RGB vectors; `return_rgb=false` skips original-RGB download.
- General I420 `rgbHostBuffer()` is borrowed until the next run, reinitialization or destruction; copy it before retaining it.
- Set process configuration before starting RPP workers. The two demo helper objects in the example implement trace-disabled process setup and final Runtime shutdown. In an existing RPP application, reuse its process-level policy; shutdown only after all pipelines, contexts and workers have been released.

## Parameters And Geometry

NV12 `Options` exposes `score=.25`, `iou=.45`, `max_detections=300`, `class_agnostic=false`, `nms_policy="balanced"`, `full_range=false`, `return_rgb=true`. Set these before constructing the pipeline. General thresholds and class handling use `config.score_threshold`, `config.nms_threshold` and `config.agnostic`; set labels with `init()`. The classic output cap is `kYoloMaxDetections` in `src/yolov8/detection_types.h` and requires rebuilding when changed.

NV12 detections are float original-image xyxy; general detections use integer original-image `cv::Rect`. Coordinates are already restored—do not apply letterbox restoration again. Original RGB is UINT8 CHW. Model and camera visible dimensions may differ, e.g.1920×1080→1920×1088.

## Deploy And Verify

| Item | Deploy with the application |
|---|---|
| Project libraries | The contents of the matching `build/lib/` directory; keep relative library locations |
| NV12 NMS module | `libyolov8_rpp_nms.so` and `yolov8_rpp_nms_kernel.o` in the same directory |
| External runtime | Matching installed RPP SDK/driver libraries, service and OpenCV |
| Model | The tested ONNX file and its external weight files, if any |
| Headers/source | Needed for compiling the business application; fixtures and CLI tools are not runtime inputs |

Use binaries built for the target CPU architecture and SDK. Place executables under `bin/` and project libraries/modules under `lib/`. Use an executable RPATH such as `$ORIGIN/../lib` or set `LD_LIBRARY_PATH` to that directory. Keep the installed SDK available. The project has no install/package export target; use the source CMake integration above or explicitly package the built dependencies.

Re-run the same sample on the target machine, then test actual frame layouts and workload. [Verification commands](../../tools/validation/regression/README.md). For a driver-only execution route, export and deploy the complete [Graph IR generation](../../demos/graph_ir/README.md).

---

<a id="chinese"></a>

# API与集成

[English](#english) | [中文](#chinese)

## 选择接口

| API | Target | 输入 / 输出 |
|---|---|---|
| `YoloV8Pipeline` in `yolo_pipeline.h` | `yolov8_core` | OpenCV BGR图片或连续I420 → `std::vector<Detection>` |
| `yolov8_nv12::Pipeline` in `nv12_pipeline.h` | `yolov8_nv12_pipeline` | Host Y/UV平面 → 自持有缓冲区的Result |
| Graph IR replay | `yolov8_graph_ir_demo` | 完整导出generation目录 → 原始tensor |

先用对应的[输入demo](../../README.md#快速开始)跑通，再使用同一模型、前处理和阈值集成。

## 作为源码依赖构建

保持源码树完整，在独立client目录创建CMakeLists.txt和main.cpp。已有CMake目标提供头文件和链接依赖；只构建client目标，无需构建demo可执行程序。

```cmake
cmake_minimum_required(VERSION 3.16.3)
project(yolo_client LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(YOLO_SOURCE_DIR "/path/to/YOLOv8" CACHE PATH "YOLOv8 source directory")
set(RppRT_DIR "/usr/local/rpp" CACHE PATH "Matching RPP SDK")
set(YOLO_BUILD_NV12 ON CACHE BOOL "Build NV12 pipeline" FORCE)
add_subdirectory("${YOLO_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/yolov8")

add_executable(yolo_client main.cpp)
target_include_directories(yolo_client PRIVATE "${YOLO_SOURCE_DIR}/demos/common")
target_link_directories(yolo_client PRIVATE "${RppRT_DIR}/lib")
target_link_libraries(yolo_client PRIVATE yolov8_core yolov8_nv12_pipeline)
set_target_properties(yolo_client PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    BUILD_RPATH "$ORIGIN/../lib;${RppRT_DIR}/lib"
    BUILD_RPATH_USE_ORIGIN TRUE)
```

以下完整示例使用NV12，链接yolov8_core同时提供BGR/I420接口。仅使用BGR/I420时可关闭NV12并只链接yolov8_core。

## 可运行的NV12调用程序

将下面代码保存为main.cpp。程序读取一张紧凑NV12图片，只创建一次Pipeline，预热后执行并返回原图坐标检测结果。

```cpp
#include "nv12_pipeline.h"
#include "sdk_benchmark_config.h"
#include "explicit_driver_trace.h"
#include <rpp_runtime.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) {
    try {
        if (argc != 5) throw std::runtime_error("usage: yolo_client MODEL FRAME.nv12 WIDTH HEIGHT");
        const int width = std::stoi(argv[3]), height = std::stoi(argv[4]);
        if (width < 64 || width > 8190 || height < 2 || height > 8192 || width % 2 || height % 2)
            throw std::runtime_error("invalid visible dimensions");
        const size_t pixels = size_t(width) * height;
        std::vector<uint8_t> bytes(pixels * 3 / 2);
        std::ifstream input(argv[2], std::ios::binary);
        if (!input.read(reinterpret_cast<char*>(bytes.data()), bytes.size()))
            throw std::runtime_error("cannot read one complete NV12 frame");

        yolo_demo::SdkBenchmarkConfig sdk_config;
        yolo_demo::TraceRuntimeCleanup runtime_cleanup;
        if (rtSetDevice(0) != rtSuccess) throw std::runtime_error("cannot select RPP device");
        runtime_cleanup.arm();
        yolov8_nv12::Options options;
        options.model = argv[1];
        options.return_rgb = false;
        yolov8_nv12::Pipeline pipeline(options);
        yolov8_nv12::Nv12Frame frame;
        frame.y = bytes.data();
        frame.uv = bytes.data() + pixels;
        frame.y_bytes = pixels;
        frame.uv_bytes = pixels / 2;
        frame.width = width;
        frame.height = height;
        frame.y_stride = width;
        frame.uv_stride = width;

        pipeline.run(frame); // Build and warm up once.
        auto result = pipeline.run(frame); // Reuse for subsequent camera frames.
        std::cout << "detections=" << result.detections.size()
                  << " width=" << result.width << " height=" << result.height << '\n';
        for (const auto& d : result.detections)
            std::cout << d.class_id << ',' << d.score << ','
                      << d.x1 << ',' << d.y1 << ',' << d.x2 << ',' << d.y2 << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
```

```bash
cmake -S /path/to/client -B /path/to/client-build \
  -DYOLO_SOURCE_DIR=/path/to/YOLOv8 -DCMAKE_BUILD_TYPE=Release
cmake --build /path/to/client-build --target yolo_client -j4
/path/to/client-build/bin/yolo_client /path/to/yolov8s_1024x768.onnx \
  /path/to/YOLOv8/assets/nv12/bus_1024x768.nv12 1024 768
```

接入相机时，将文件读取替换为真实Y/UV地址、可访问字节数和各自行stride，两平面可以独立存储。run()返回前保证数据有效且不被改写。width/height是有效图像尺寸，不能填写存储尺寸。

## BGR和I420调用

进程与设备初始化沿用上面的方式。通用C++ API默认值与CLI不同，示例显式设置执行和前处理模式。runRgb接收OpenCV imread产生的BGR数据；RGB相机数据先转换为BGR。头文件放在文件顶部，其余代码放入已完成初始化的worker函数，model_path与image_path由应用传入。

```cpp
#include "yolo_pipeline.h"
#include "labels.h"
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>

// Initialize once, after selecting the device and process runtime setup.
YoloV8PipelineOptions options;
options.model_path = model_path;
options.execution_mode = ExecutionMode::FusedNetwork;
options.preprocess_backend = PreprocessBackend::RppNetwork;
YoloV8Pipeline pipeline;
if (!pipeline.init(options, coco80_class_labels()))
    throw std::runtime_error("pipeline init failed");

// Repeat this part for each OpenCV BGR frame.
cv::Mat bgr = cv::imread(image_path, cv::IMREAD_COLOR);
std::vector<Detection> detections;
YoloV8StageTimes timing;
if (!pipeline.runRgb(bgr, detections, &timing))
    throw std::runtime_error("inference failed");
// Detection::box is a source-image cv::Rect; confidence and class_id are available.
```

I420调用 `pipeline.runI420(data, bytes, width, height, detections, &timing, storage_width, storage_height)`，连续布局为Y/U/V，平面偏移由存储尺寸决定。

## 生命周期和结果所有权

- 每个Pipeline初始化一次，逐帧复用；源图几何改变可能触发融合图重建。
- 每个worker独立持有Pipeline，并在线程内选择RPP设备；与demo一致，冷构建和预热串行完成后再启动并发。
- NV12的Result持有自己的检测/RGB vector；return_rgb=false关闭原尺寸RGB下载。
- 通用I420的rgbHostBuffer是借用指针，下一帧、重新初始化或销毁可覆盖/释放，跨帧保留需复制。
- 创建worker前完成进程级配置。示例中的两个demo辅助对象管理关闭自动trace的进程配置和最终Runtime退出；已有RPP应用复用自身进程管理策略，全部Pipeline、context和worker释放后才能关闭Runtime。

## 参数和几何

NV12 Options包括score=.25、iou=.45、max_detections=300、class_agnostic=false、nms_policy="balanced"、full_range=false、return_rgb=true，构造Pipeline前修改。通用阈值与类别策略使用config.score_threshold、config.nms_threshold和config.agnostic，类别名通过init传入。classic输出上限位于src/yolov8/detection_types.h的kYoloMaxDetections，修改后重新构建。

NV12检测框为浮点原图xyxy；通用检测框为整数原图cv::Rect。坐标已还原，不要再次减pad或除gain。原图RGB为UINT8 CHW。相机有效尺寸可以与模型不同，例如1920×1080→1920×1088。

## 部署和复测

| 项目 | 部署内容 |
|---|---|
| 工程动态库 | 对应构建的build/lib目录内容，保持各库的相对位置 |
| NV12 NMS模块 | libyolov8_rpp_nms.so与yolov8_rpp_nms_kernel.o必须同目录 |
| 外部运行环境 | 配套RPP SDK/驱动库、服务及OpenCV |
| 模型 | 已测试的ONNX及其external weights文件（如果有） |
| 头文件/源码 | 编译业务程序时需要；运行时不读取测试样本或CLI工具 |

使用面向目标CPU架构及配套SDK构建的二进制。应用可放bin/，工程库及模块放lib/；应用RPATH设置为$ORIGIN/../lib，或将LD_LIBRARY_PATH指向该目录。目标系统仍需安装配套SDK。当前没有install/package导出目标，直接使用上面的源码CMake集成，或显式打包构建依赖。

在目标机器先重跑相同样本，再验证真实帧布局和业务负载。见[验证命令](../../tools/validation/regression/README.md)。只依赖驱动的执行方式可采用完整[Graph IR generation](../../demos/graph_ir/README.md)。
