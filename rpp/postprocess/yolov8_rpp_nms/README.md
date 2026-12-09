# Project-local RPP NMS

This directory contains the build-required C++/headers and 26 existing kernel sources migrated from `rpp_tool_chain/rppnms`. `UPSTREAM.json` records the source revision, original file hashes and local hashes. No reference checkout is needed to configure, build or run this component.

The installed `/usr/local/rpp` driver, headers and assembler remain external SDK dependencies. CMake writes all generated modules into the build tree and never installs or modifies SDK files.

Naming isolation:

| Item | Project name |
|---|---|
| Namespace / target / header | `yolov8_rpp_nms` |
| Shared library | `libyolov8_rpp_nms.so` |
| Export version | `YOLOV8_RPP_NMS_1.0` |
| Runtime module | `yolov8_rpp_nms_kernel.o` |
| Kernel entry prefix | `yolov8_rpp_` |

The loader resolves only the module beside this library. It does not fall back to SDK or upstream module names. Non-API symbols are hidden with a version script. Header names and C++ namespaces differ from the upstream public ABI, so an SDK update adding the upstream library does not override this implementation.

`UPSTREAM.json` records the upstream revision and local file hashes, including all assembly instruction files.

Operator updates require provenance/hash verification, Host plan/ABI checks and serial four-size device acceptance. See [NV12 guide](../../../demos/nv12/README.md) for build and test commands.

`outputs(stream, completion)` records a caller-owned completion event after output copies and before stream synchronization. `outputs(stream)` retrieves outputs without a completion event. Both entry points use the same transfer and NMS implementation.
