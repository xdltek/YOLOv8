cmake_minimum_required(VERSION 3.16.3)

project(yolov8_demo_workspace VERSION 1.0)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -O0 -Wno-write-strings -Wno-error=deprecated-declarations -Wno-deprecated-declarations -Werror")
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,-rpath -Wl,$ORIGIN")

set(CMAKE_CUDA_COMPILER_FORCED TRUE)
set(CMAKE_CUDA_COMPILER_ID_RUN 1)
set(CMAKE_CUDA_COMPILER /usr/local/bin/clang++)
set(CMAKE_CUDA_ARCHITECTURES RPP)
set(_CMAKE_CUDA_WHOLE_FLAG "-c")
enable_language(CUDA)
set(CMAKE_CUDA_FLAGS "-fPIC -gdwarf-4 -fno-unroll-loops -O3 -ffp-contract=off -nocudalib -nocudainc -save-temps -std=c++14")

option(YOLO_ENABLE_RPP_PERF "Enable rpp_perf trace integration" OFF)

set(ROOT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
set(RppRT_DIR /usr/local/rpp CACHE PATH "Matching RPPRT SDK/source root")
set(RppRT_LIBS ${RppRT_DIR}/lib)
set(RppRT_INCLUDE_DIRS "${RppRT_DIR}/include" /usr/local/rpp/include)
# Conservative fallback for SDKs predating the NMS consumer-lifetime repair.
# Fixed SDK releases without addYoloNms can explicitly select MODERN.
file(READ "${RppRT_DIR}/include/Infer.h" _infer_header)
set(YOLO_RPPRT_COMPAT "AUTO" CACHE STRING "RPPRT compatibility: AUTO, MASTER or MODERN")
set_property(CACHE YOLO_RPPRT_COMPAT PROPERTY STRINGS AUTO MASTER MODERN)
if(NOT YOLO_RPPRT_COMPAT MATCHES "^(AUTO|MASTER|MODERN)$")
    message(FATAL_ERROR "YOLO_RPPRT_COMPAT must be AUTO, MASTER or MODERN")
endif()
set(_legacy_master OFF)
if(YOLO_RPPRT_COMPAT STREQUAL "MASTER" OR
   (YOLO_RPPRT_COMPAT STREQUAL "AUTO" AND NOT _infer_header MATCHES "addYoloNms"))
    set(_legacy_master ON)
    add_compile_definitions(YOLO_RPPRT_LEGACY_MASTER=1)
endif()
message(STATUS "RPPRT compatibility: ${YOLO_RPPRT_COMPAT}; legacy NMS protection=${_legacy_master}")
option(YOLO_ENABLE_YOLO_NMS "Build the new addYoloNms integration (requires matching RPPRT)" OFF)
if(YOLO_ENABLE_YOLO_NMS)
    if(_legacy_master)
        message(FATAL_ERROR "New YOLO NMS cannot be combined with MASTER compatibility")
    endif()
    if(NOT _infer_header MATCHES "addYoloNms")
        message(FATAL_ERROR "YOLO NMS requires matching new RPPRT headers and libraries")
    endif()
    add_compile_definitions(YOLO_ENABLE_YOLO_NMS=1)
endif()
set(ThirdPartyLib_Include ${ROOT_DIRECTORY}/third_party)
set(YOLO_BUILD_BIN_DIR ${CMAKE_BINARY_DIR}/bin)
set(YOLO_BUILD_LIB_DIR ${CMAKE_BINARY_DIR}/lib)
set(YOLO_BUILD_ASSETS_DIR ${CMAKE_BINARY_DIR}/assets)
set(YOLO_BUILD_OUTPUT_DIR ${CMAKE_BINARY_DIR}/output)
set(YOLO_BUILD_TRACE_DIR ${CMAKE_BINARY_DIR}/trace)
set(YOLO_BUILD_LOGS_DIR ${CMAKE_BINARY_DIR}/logs)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${YOLO_BUILD_BIN_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${YOLO_BUILD_LIB_DIR})

message(STATUS "ROOT_DIRECTORY: ${ROOT_DIRECTORY}")

find_package(OpenCV REQUIRED COMPONENTS
    core
    imgproc
    imgcodecs
)

link_directories(${RppRT_LIBS} /usr/local/rpp/lib)
set(rpprt_libs RppRT nvonnxparser caffeparser urpp)

set(YOLOV8_INCLUDE_DIR ${ROOT_DIRECTORY}/src/yolov8)
set(YOLO_UTILS_INCLUDE_DIR ${ROOT_DIRECTORY}/src/utils)
set(YOLO_PERF_INCLUDE_DIR ${ROOT_DIRECTORY}/src/perf)
set(RPP_INFERENCE_INCLUDE_DIR ${ROOT_DIRECTORY}/rpp/inference)
set(RPP_PREPROCESS_INCLUDE_DIR ${ROOT_DIRECTORY}/rpp/preprocess)
set(RPP_POSTPROCESS_INCLUDE_DIR ${ROOT_DIRECTORY}/rpp/postprocess)

set(YOLOV8_NMS_PRE_INCLUDE_DIR ${ROOT_DIRECTORY}/rpp/postprocess/yolov8_nms_pre/includes)

add_library(yolov8_nms_pre SHARED
    ${ROOT_DIRECTORY}/rpp/postprocess/yolov8_nms_pre/src/yolov8_nmspre_plugin.cc
    ${ROOT_DIRECTORY}/rpp/postprocess/yolov8_nms_pre/src/yolov8_nmspre_kernel.cu
)
target_include_directories(yolov8_nms_pre PUBLIC
    ${YOLOV8_NMS_PRE_INCLUDE_DIR}
    ${RppRT_INCLUDE_DIRS}
)
target_link_libraries(yolov8_nms_pre PRIVATE ${rpprt_libs})
set_target_properties(yolov8_nms_pre PROPERTIES
    BUILD_RPATH "$ORIGIN;${RppRT_LIBS}"
)

add_library(yolov8_utils SHARED
    ${ROOT_DIRECTORY}/src/utils/logger.cpp
    ${ROOT_DIRECTORY}/src/utils/logging.cpp
)
target_include_directories(yolov8_utils PUBLIC
    ${YOLO_UTILS_INCLUDE_DIR}
    ${RppRT_INCLUDE_DIRS}
)
set_target_properties(yolov8_utils PROPERTIES
    BUILD_RPATH "$ORIGIN;${RppRT_LIBS}"
)

add_library(perf_trace SHARED
    ${ROOT_DIRECTORY}/src/perf/perf_trace_session.cpp
)
target_include_directories(perf_trace PUBLIC
    ${YOLO_PERF_INCLUDE_DIR}
)
target_include_directories(perf_trace PRIVATE
    ${RppRT_INCLUDE_DIRS}
)
target_link_libraries(perf_trace PRIVATE pthread)
if(YOLO_ENABLE_RPP_PERF)
    target_compile_definitions(perf_trace PUBLIC YOLO_ENABLE_RPP_PERF=1)
    target_compile_options(perf_trace PRIVATE -Wno-c99-designator)
    target_link_libraries(perf_trace PRIVATE rpp_perf urpp)
endif()

set_target_properties(perf_trace PROPERTIES
    BUILD_RPATH "$ORIGIN;${RppRT_LIBS}"
)

add_library(rpp_yolo_preprocess SHARED
    ${ROOT_DIRECTORY}/rpp/preprocess/rpp_yolo_preprocessor.cpp
    ${ROOT_DIRECTORY}/rpp/preprocess/rpp_network_preprocessor.cpp
    ${ROOT_DIRECTORY}/rpp/graph/yolo_network_builder.cpp
    ${ROOT_DIRECTORY}/rpp/preprocess/rpp_network_layout.cu
    ${ROOT_DIRECTORY}/rpp/preprocess/plugins/yuv2rgb_plugin.cpp
    ${ROOT_DIRECTORY}/rpp/preprocess/plugins/yuv2rgb_kernel.cu
    ${ROOT_DIRECTORY}/rpp/preprocess/rpp_preprocess_kernels.cu
)
target_include_directories(rpp_yolo_preprocess PUBLIC
    ${RPP_PREPROCESS_INCLUDE_DIR}
    ${YOLOV8_INCLUDE_DIR}
    ${RppRT_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
)
target_include_directories(rpp_yolo_preprocess PRIVATE
    ${YOLO_PERF_INCLUDE_DIR}
    ${YOLO_UTILS_INCLUDE_DIR}
)
target_link_libraries(rpp_yolo_preprocess PUBLIC perf_trace yolov8_utils ${rpprt_libs})
set_target_properties(rpp_yolo_preprocess PROPERTIES
    BUILD_RPATH "$ORIGIN;${RppRT_LIBS}"
)

add_library(rpp_inference SHARED
    ${ROOT_DIRECTORY}/rpp/inference/rpp_infer_engine.cpp
    ${ROOT_DIRECTORY}/rpp/inference/rpp_fused_engine.cpp
)
target_include_directories(rpp_inference PUBLIC
    ${RPP_INFERENCE_INCLUDE_DIR}
    ${YOLOV8_INCLUDE_DIR}
    ${RPP_PREPROCESS_INCLUDE_DIR}
    ${RPP_POSTPROCESS_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS}
    ${YOLO_UTILS_INCLUDE_DIR}
    ${RppRT_INCLUDE_DIRS}
)
target_link_libraries(rpp_inference PUBLIC yolov8_utils rpp_yolo_preprocess rpp_yolov8_postprocess ${rpprt_libs} ${OpenCV_LIBS})
set_target_properties(rpp_inference PROPERTIES
    BUILD_RPATH "$ORIGIN;${RppRT_LIBS}"
)

add_library(rpp_yolov8_postprocess SHARED
    ${ROOT_DIRECTORY}/rpp/postprocess/rpp_yolov8_postprocessor.cpp
    ${ROOT_DIRECTORY}/rpp/postprocess/rpp_selected_detections.cu
)
target_include_directories(rpp_yolov8_postprocess PUBLIC
    ${RPP_POSTPROCESS_INCLUDE_DIR}
    ${YOLOV8_INCLUDE_DIR}
    ${RppRT_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
)
target_include_directories(rpp_yolov8_postprocess PRIVATE
    ${YOLO_PERF_INCLUDE_DIR}
    ${YOLO_UTILS_INCLUDE_DIR}
)
target_link_libraries(rpp_yolov8_postprocess PUBLIC perf_trace yolov8_utils rpp_yolo_preprocess ${rpprt_libs} ${OpenCV_LIBS})
set_target_properties(rpp_yolov8_postprocess PROPERTIES
    BUILD_RPATH "$ORIGIN;${RppRT_LIBS}"
)

add_library(yolov8_core SHARED
    ${ROOT_DIRECTORY}/src/yolov8/labels.cpp
    ${ROOT_DIRECTORY}/src/yolov8/yolo_pipeline.cpp
)
target_include_directories(yolov8_core PUBLIC
    ${YOLOV8_INCLUDE_DIR}
    ${RPP_INFERENCE_INCLUDE_DIR}
    ${RPP_POSTPROCESS_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(yolov8_core PUBLIC
    perf_trace
    rpp_inference
    rpp_yolo_preprocess
    rpp_yolov8_postprocess
    yolov8_utils
    ${OpenCV_LIBS}
    ${rpprt_libs}
    pthread
)
set_target_properties(yolov8_core PROPERTIES
    BUILD_RPATH "$ORIGIN;${RppRT_LIBS}"
)

add_library(yolov8_visualization SHARED
    ${ROOT_DIRECTORY}/src/yolov8/visualization.cpp
)
target_include_directories(yolov8_visualization PUBLIC
    ${YOLOV8_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(yolov8_visualization PUBLIC yolov8_core ${OpenCV_LIBS})
set_target_properties(yolov8_visualization PROPERTIES
    BUILD_RPATH "$ORIGIN;${RppRT_LIBS}"
)

# Remove only obsolete generated application binaries when reconfiguring old builds.
foreach(_retired_demo yolov8_multi_channel_demo yolov8_yuv_rgb_output_demo yolov8_yolo_nms_demo
        yolov8_nms_operator_benchmark)
    file(REMOVE "${YOLO_BUILD_BIN_DIR}/${_retired_demo}")
endforeach()

add_library(yolov8_demo_entry STATIC demos/common/infer_main.cpp)
target_include_directories(yolov8_demo_entry PRIVATE ${ThirdPartyLib_Include})
# One process-wide explicit trace owner, independent of PERF_SCOPE instrumentation.
target_link_libraries(yolov8_demo_entry PUBLIC yolov8_core yolov8_visualization rpp_perf)
foreach(_demo IN ITEMS yolov8_demo yolov8_rgb_image_demo yolov8_yuv_frame_demo)
    if(_demo STREQUAL "yolov8_demo")
        set(_entry demos/common/main.cpp)
    elseif(_demo STREQUAL "yolov8_rgb_image_demo")
        set(_entry demos/rgb_image/main.cpp)
    else()
        set(_entry demos/yuv_frame/main.cpp)
    endif()
    add_executable(${_demo} ${_entry})
    target_link_libraries(${_demo} PRIVATE yolov8_demo_entry)
    set_target_properties(${_demo} PROPERTIES BUILD_RPATH "$ORIGIN/../lib;${RppRT_LIBS}")
endforeach()

add_subdirectory(demos/graph_ir)

option(YOLO_BUILD_NV12 "Build NV12 + fused YOLO + project-local RPP NMS pipeline" OFF)
if(YOLO_BUILD_NV12)
    add_subdirectory(demos/nv12)
endif()

file(MAKE_DIRECTORY ${YOLO_BUILD_ASSETS_DIR})
file(MAKE_DIRECTORY ${YOLO_BUILD_OUTPUT_DIR})
file(MAKE_DIRECTORY ${YOLO_BUILD_TRACE_DIR})
file(MAKE_DIRECTORY ${YOLO_BUILD_LOGS_DIR})
configure_file("${ROOT_DIRECTORY}/assets/test.jpg" "${YOLO_BUILD_ASSETS_DIR}/test.jpg" COPYONLY)
configure_file("${ROOT_DIRECTORY}/assets/test_0.yuv" "${YOLO_BUILD_ASSETS_DIR}/test_0.yuv" COPYONLY)

option(YOLO_BUILD_PREPROCESS_TESTS "Build device tests for the RPP network preprocessing backend" OFF)
if(YOLO_BUILD_PREPROCESS_TESTS)
    add_executable(yolov8_preprocess_benchmark tools/validation/network_preprocess/benchmark_device.cpp)
    target_link_libraries(yolov8_preprocess_benchmark PRIVATE yolov8_core)
    set_target_properties(yolov8_preprocess_benchmark PROPERTIES BUILD_RPATH "$ORIGIN/../lib;${RppRT_LIBS}")
    add_executable(yolov8_preprocess_verify tools/validation/network_preprocess/verify_device.cpp)
    target_link_libraries(yolov8_preprocess_verify PRIVATE rpp_yolo_preprocess rpp_yolov8_postprocess)
    set_target_properties(yolov8_preprocess_verify PROPERTIES BUILD_RPATH "$ORIGIN/../lib;${RppRT_LIBS}")
endif()

option(YOLO_BUILD_POSTPROCESS_TESTS "Build device tests for compact postprocessing" OFF)
if(YOLO_BUILD_POSTPROCESS_TESTS)
    add_executable(yolov8_large_anchors_verify tools/validation/large_anchors/verify_device.cpp)
    target_link_libraries(yolov8_large_anchors_verify PRIVATE yolov8_core)
    set_target_properties(yolov8_large_anchors_verify PROPERTIES BUILD_RPATH "$ORIGIN/../lib;${RppRT_LIBS}")
    add_executable(yolov8_collect_verify tools/validation/postprocess_compare/verify_collect.cpp)
    target_link_libraries(yolov8_collect_verify PRIVATE rpp_yolov8_postprocess)
    add_executable(yolov8_postprocess_lifecycle_verify tools/validation/cleanup400/postprocess_lifecycle_device.cpp)
    target_link_libraries(yolov8_postprocess_lifecycle_verify PRIVATE rpp_yolov8_postprocess)
endif()

option(YOLO_BUILD_FUSION_TESTS "Build fused network consistency tests" OFF)
if(YOLO_BUILD_FUSION_TESTS)
    add_executable(yolov8_master_compat_host_verify tools/validation/master_compat/verify_host.cpp)
    target_link_libraries(yolov8_master_compat_host_verify PRIVATE yolov8_core)
    set_target_properties(yolov8_master_compat_host_verify PROPERTIES BUILD_RPATH "$ORIGIN/../lib;${RppRT_LIBS}")
    add_executable(yolov8_early_rgb_verify tools/validation/early_rgb/verify_device.cpp)
    target_link_libraries(yolov8_early_rgb_verify PRIVATE yolov8_core)
    set_target_properties(yolov8_early_rgb_verify PROPERTIES BUILD_RPATH "$ORIGIN/../lib;${RppRT_LIBS}")
    add_executable(yolov8_normalize_verify tools/validation/normalize_fusion/verify_device.cpp)
    target_link_libraries(yolov8_normalize_verify PRIVATE yolov8_core)
    set_target_properties(yolov8_normalize_verify PROPERTIES BUILD_RPATH "$ORIGIN/../lib;${RppRT_LIBS}")
    add_executable(yolov8_onnx_opt_verify tools/validation/onnx_opt/verify_device.cpp)
    target_link_libraries(yolov8_onnx_opt_verify PRIVATE yolov8_core)
    set_target_properties(yolov8_onnx_opt_verify PROPERTIES BUILD_RPATH "$ORIGIN/../lib;${RppRT_LIBS}")
    add_executable(yolov8_model_repeat_verify tools/validation/onnx_opt/verify_repeat.cpp)
    target_link_libraries(yolov8_model_repeat_verify PRIVATE yolov8_core)
    set_target_properties(yolov8_model_repeat_verify PROPERTIES BUILD_RPATH "$ORIGIN/../lib;${RppRT_LIBS}")
 add_executable(yolov8_fusion_verify tools/validation/fusion/verify_fusion.cpp)
 target_link_libraries(yolov8_fusion_verify PRIVATE yolov8_core)
endif()

# Optional preload compatibility layer, derived from OpenStream aeos-plugin-utils.
# It is not linked into inference and is activated only by export_fused_ir.sh.
add_library(yolo_module_intercept SHARED
 rpp/graph/module_export/module_image_cache.cpp
 rpp/graph/module_export/module_load_interpose.cpp)
target_include_directories(yolo_module_intercept PRIVATE rpp/graph/module_export)
target_include_directories(yolo_module_intercept SYSTEM PRIVATE ${RppRT_INCLUDE_DIRS})
target_compile_definitions(yolo_module_intercept PRIVATE _GNU_SOURCE)
target_link_libraries(yolo_module_intercept PRIVATE ${CMAKE_DL_LIBS} pthread)
set_target_properties(yolo_module_intercept PROPERTIES
 CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
 LINK_FLAGS "-Wl,--no-undefined -Wl,--version-script=${ROOT_DIRECTORY}/rpp/graph/module_export/module_intercept.exports"
 LINK_DEPENDS "${ROOT_DIRECTORY}/rpp/graph/module_export/module_intercept.exports")

# Keep Graph IR export available when building only the unified application target.
add_dependencies(yolov8_demo yolo_module_intercept)
