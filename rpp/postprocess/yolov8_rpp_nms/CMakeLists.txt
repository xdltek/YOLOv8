# Project-owned NMS snapshot. Installed RPP driver/toolchain are linked directly.
find_program(YOLOV8_RPP_NMS_ASSEMBLER NAMES rpp_assembler HINTS "${RppRT_DIR}/bin")
if(NOT YOLOV8_RPP_NMS_ASSEMBLER)
    message(FATAL_ERROR "Cannot find the installed rpp_assembler")
endif()
set(_kernel_stage "${CMAKE_CURRENT_BINARY_DIR}/kernel")
file(MAKE_DIRECTORY "${_kernel_stage}")
file(GLOB_RECURSE _kernel_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernel/*.s")
set(_kernel_object "${_kernel_stage}/yolov8_rpp_nms_kernel.o")
set(_kernel_c "${_kernel_stage}/yolov8_rpp_nms_kernel.c")
add_custom_command(OUTPUT "${_kernel_object}" "${_kernel_c}"
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/kernel" "${_kernel_stage}"
    COMMAND "${YOLOV8_RPP_NMS_ASSEMBLER}" -c kernel_cfg.json -dbg
    COMMAND ${CMAKE_COMMAND} "-DKERNEL_C=${_kernel_c}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/verify_kernel_bundle.cmake"
    WORKING_DIRECTORY "${_kernel_stage}"
    DEPENDS ${_kernel_sources} "${CMAKE_CURRENT_SOURCE_DIR}/kernel/kernel_cfg.json" "${YOLOV8_RPP_NMS_ASSEMBLER}"
        "${CMAKE_CURRENT_SOURCE_DIR}/verify_kernel_bundle.cmake"
    VERBATIM)
add_custom_target(yolov8_rpp_nms_kernels DEPENDS "${_kernel_object}" "${_kernel_c}")
add_library(yolov8_rpp_nms SHARED
    src/geometry_compiler.cpp src/nms.cpp
    src/u16/backend.cpp src/u16/plan.cpp src/u16/workspace.cpp
    src/u16/kernel_launchers.cpp src/u16/graph.cpp
    src/u32/backend.cpp src/u32/plan.cpp src/u32/workspace.cpp
    src/u32/kernel_launchers.cpp src/u32/graph.cpp
    common/kernel_utils.cpp)
add_dependencies(yolov8_rpp_nms yolov8_rpp_nms_kernels)
target_include_directories(yolov8_rpp_nms PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include" ${RppRT_INCLUDE_DIRS}
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/common")
target_link_libraries(yolov8_rpp_nms PRIVATE urpp pthread dl)
target_compile_definitions(yolov8_rpp_nms PRIVATE RPP_BACKEND=1)
target_link_options(yolov8_rpp_nms PRIVATE "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/yolov8_rpp_nms.exports")
set_target_properties(yolov8_rpp_nms PROPERTIES CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES BUILD_RPATH "$ORIGIN;${RppRT_LIBS}")
set_property(TARGET yolov8_rpp_nms APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/yolov8_rpp_nms.exports")
# Re-copy even when only the module changes. Loader accepts only this project-specific filename.
add_custom_target(yolov8_rpp_nms_bundle
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_kernel_object}"
        "$<TARGET_FILE_DIR:yolov8_rpp_nms>/yolov8_rpp_nms_kernel.o"
    DEPENDS yolov8_rpp_nms yolov8_rpp_nms_kernels)
