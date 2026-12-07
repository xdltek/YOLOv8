# Application-local optimized NMS source

This directory is a source dependency of the standalone OpenRT application. The application
build compiles it as a static library and assembles its RPP kernel bundle with
the standard SDK's `rpp_assembler`. It does not install or modify SDK files and
does not use a prebuilt `librpp_nms_opt.so`.

The complete C++ API, execution planner, and RPP assembly kernels are
version-controlled with the application so a customer build is reproducible
from this repository and the standard RPP SDK alone. The implementation is
linked statically into the YOLOv8 postprocess module; only the generated RPP
kernel object is copied beside that module at build time.

Only the minimal native runtime closure is vendored. Python bindings, build
artifacts, and copies of unrelated test frameworks are intentionally excluded.
