# All migrated operator sources live in this repository; no reference checkout is required.
add_subdirectory("${PROJECT_SOURCE_DIR}/rpp/postprocess/yolov8_rpp_nms"
    "${CMAKE_CURRENT_BINARY_DIR}/yolov8_rpp_nms")
add_library(yolov8_nv12_pipeline SHARED
    ${PROJECT_SOURCE_DIR}/src/yolov8/nv12_frame.cpp
    ${PROJECT_SOURCE_DIR}/rpp/inference/nv12_pipeline.cpp
    ${PROJECT_SOURCE_DIR}/rpp/preprocess/plugins/nv12_rgb_kernel.cu)
target_include_directories(yolov8_nv12_pipeline PUBLIC ${YOLOV8_INCLUDE_DIR}
    PRIVATE "${PROJECT_SOURCE_DIR}/rpp/postprocess/yolov8_rpp_nms/include" ${YOLO_UTILS_INCLUDE_DIR} ${RPP_INFERENCE_INCLUDE_DIR}
    ${RPP_PREPROCESS_INCLUDE_DIR} ${RppRT_INCLUDE_DIRS})
target_link_libraries(yolov8_nv12_pipeline PRIVATE yolov8_rpp_nms rpp_yolo_preprocess yolov8_utils ${rpprt_libs})
add_dependencies(yolov8_nv12_pipeline yolov8_rpp_nms_bundle)
set_target_properties(yolov8_nv12_pipeline PROPERTIES BUILD_RPATH "$ORIGIN;${RppRT_LIBS}")
add_executable(yolov8_nv12_demo main.cpp)
target_include_directories(yolov8_nv12_demo PRIVATE ${ThirdPartyLib_Include} ${OpenCV_INCLUDE_DIRS} ${RppRT_INCLUDE_DIRS})
target_link_libraries(yolov8_nv12_demo PRIVATE yolov8_nv12_pipeline ${OpenCV_LIBS} ${rpprt_libs})
set_target_properties(yolov8_nv12_demo PROPERTIES BUILD_RPATH "$ORIGIN/../lib;${RppRT_LIBS}")
add_executable(nv12_host_verify ${PROJECT_SOURCE_DIR}/tools/validation/nv12/verify_host.cpp
    ${PROJECT_SOURCE_DIR}/src/yolov8/nv12_frame.cpp)
target_include_directories(nv12_host_verify PRIVATE ${YOLOV8_INCLUDE_DIR})
add_executable(nv12_nms_plan_verify ${PROJECT_SOURCE_DIR}/tools/validation/nv12/verify_plan.cpp)
target_include_directories(nv12_nms_plan_verify PRIVATE "${PROJECT_SOURCE_DIR}/rpp/postprocess/yolov8_rpp_nms/include" ${RppRT_INCLUDE_DIRS})
target_link_libraries(nv12_nms_plan_verify PRIVATE yolov8_rpp_nms)
set_target_properties(nv12_nms_plan_verify PROPERTIES BUILD_RPATH "$ORIGIN/../lib;${RppRT_LIBS}")
add_executable(nv12_device_verify ${PROJECT_SOURCE_DIR}/tools/validation/nv12/verify_device.cpp)
target_include_directories(nv12_device_verify PRIVATE ${RppRT_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(nv12_device_verify PRIVATE yolov8_nv12_pipeline ${rpprt_libs} ${OpenCV_LIBS})
set_target_properties(nv12_device_verify PROPERTIES BUILD_RPATH "$ORIGIN/../lib;${RppRT_LIBS}")
