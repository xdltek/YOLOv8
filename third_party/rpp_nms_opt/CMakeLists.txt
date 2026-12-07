cmake_minimum_required(VERSION 3.16)

if(NOT DEFINED RPP_ROOT)
  set(RPP_ROOT "/usr/local/rpp")
endif()

set(RPP_NMS_OPT_ROOT "${CMAKE_CURRENT_LIST_DIR}")
set(RPP_NMS_OPT_KERNEL_SOURCE_DIR "${RPP_NMS_OPT_ROOT}/kernel")
set(RPP_NMS_OPT_KERNEL_BUILD_DIR "${CMAKE_CURRENT_BINARY_DIR}/kernel")
set(RPP_NMS_OPT_KERNEL_OBJECT
    "${RPP_NMS_OPT_KERNEL_BUILD_DIR}/rpp_nms_opt_kernel.o")
set(RPP_NMS_OPT_KERNEL_C
    "${RPP_NMS_OPT_KERNEL_BUILD_DIR}/rpp_nms_opt_kernel.c")
set(RPP_ASSEMBLER "${RPP_ROOT}/bin/rpp_assembler" CACHE FILEPATH
    "RPP assembler from the standard SDK")

if(NOT EXISTS "${RPP_ASSEMBLER}")
  message(FATAL_ERROR "Standard SDK rpp_assembler not found: ${RPP_ASSEMBLER}")
endif()

file(GLOB_RECURSE RPP_NMS_OPT_KERNEL_SOURCES CONFIGURE_DEPENDS
  "${RPP_NMS_OPT_KERNEL_SOURCE_DIR}/*.s"
  "${RPP_NMS_OPT_KERNEL_SOURCE_DIR}/kernel_cfg.json")

add_custom_command(
  OUTPUT "${RPP_NMS_OPT_KERNEL_OBJECT}" "${RPP_NMS_OPT_KERNEL_C}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory
          "${RPP_NMS_OPT_KERNEL_BUILD_DIR}"
  COMMAND "${CMAKE_COMMAND}" -E copy_directory
          "${RPP_NMS_OPT_KERNEL_SOURCE_DIR}"
          "${RPP_NMS_OPT_KERNEL_BUILD_DIR}"
  COMMAND "${CMAKE_COMMAND}" -E chdir
          "${RPP_NMS_OPT_KERNEL_BUILD_DIR}"
          "${RPP_ASSEMBLER}" -c kernel_cfg.json -dbg
  COMMAND "${CMAKE_COMMAND}"
          "-DKERNEL_C=${RPP_NMS_OPT_KERNEL_C}"
          -P "${RPP_NMS_OPT_ROOT}/cmake/verify_kernel_bundle.cmake"
  DEPENDS ${RPP_NMS_OPT_KERNEL_SOURCES}
          "${RPP_NMS_OPT_ROOT}/cmake/verify_kernel_bundle.cmake"
  COMMENT "Assembling the application-local optimized NMS kernel bundle"
  VERBATIM)

add_custom_target(yolov8_rpp_nms_opt_kernel
  DEPENDS "${RPP_NMS_OPT_KERNEL_OBJECT}" "${RPP_NMS_OPT_KERNEL_C}")

set(RPP_NMS_OPT_SOURCES
  src/geometry_compiler.cpp
  src/nms.cpp
  src/u16/backend.cpp
  src/u16/graph.cpp
  src/u16/kernel_launchers.cpp
  src/u16/plan.cpp
  src/u16/workspace.cpp
  src/u32/backend.cpp
  src/u32/graph.cpp
  src/u32/kernel_launchers.cpp
  src/u32/plan.cpp
  src/u32/workspace.cpp
  src/common/kernel_utils.cpp)

# The OpenRT application links the implementation statically. The only runtime
# libraries come from the unmodified standard SDK; no prebuilt NMS .so is used.
add_library(yolov8_rpp_nms_opt STATIC ${RPP_NMS_OPT_SOURCES})
set_target_properties(yolov8_rpp_nms_opt PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_dependencies(yolov8_rpp_nms_opt yolov8_rpp_nms_opt_kernel)
target_compile_features(yolov8_rpp_nms_opt PUBLIC cxx_std_17)
target_compile_definitions(yolov8_rpp_nms_opt PRIVATE RPP_BACKEND=1)
target_include_directories(yolov8_rpp_nms_opt
  PUBLIC "${RPP_NMS_OPT_ROOT}/include"
  PRIVATE "${RPP_NMS_OPT_ROOT}/src/common")
target_include_directories(yolov8_rpp_nms_opt SYSTEM PRIVATE
  "${RPP_ROOT}/include")
target_link_libraries(yolov8_rpp_nms_opt PRIVATE
  "${RPP_ROOT}/lib/liburpp.so" Threads::Threads dl)
target_compile_options(yolov8_rpp_nms_opt PRIVATE
  -Wall -Wextra -Wpedantic)

# Export the generated kernel path to the parent application, which copies it
# beside the postprocess module where the statically linked backend resolves it
# with dladdr().
set(YOLOV8_RPP_NMS_OPT_KERNEL_OBJECT
    "${RPP_NMS_OPT_KERNEL_OBJECT}" PARENT_SCOPE)
