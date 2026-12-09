#include "kernel_utils.h"

#include <cassert>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>

namespace
{
/// Log the submitted kernel name and launch geometry.
void logKernelLaunch(const std::string &kernelName,
                     const dim3 &gridDim,
                     const dim3 &blockDim,
                     const dim3 &tailBlockDim,
                     const std::vector<uint32_t> &params)
{
    std::ostringstream oss;

    oss << "Kernel function name: " << kernelName
        << "; Grid dimensions: x: " << gridDim.x
        << ", y: " << gridDim.y
        << ", z: " << gridDim.z
        << "; Block dimensions: x: " << blockDim.x
        << ", y: " << blockDim.y
        << ", z: " << blockDim.z
        << "; Tail block dimensions: x: " << tailBlockDim.x
        << ", y: " << tailBlockDim.y
        << ", z: " << tailBlockDim.z
        << ".\nParameters: ";

    for (std::size_t i = 0; i < params.size(); ++i) {
        oss << params[i];
        if (i + 1 < params.size()) {
            oss << ", ";
        }
    }
    oss << ".\n";

    std::cout << oss.str();
}

/// Resolve the kernel entry and submit its parameter array through the driver.
void launchKernelRaw(RPPfunction hfunc,
                     const std::string &kernName,
                     dim3 blocksPerGrid,
                     dim3 threadsPerBlock,
                     dim3 threadsPerBlockTail,
                     std::vector<uint32_t> &kparams,
                     RPPstream kernelStream)
{
    assert(kparams.size() <= 64);

    void *params[64] = {};
    for (std::size_t i = 0; i < kparams.size(); ++i) {
        params[i] = &kparams[i];
    }

    tRppGridDim gridDim;
    gridDim.X = blocksPerGrid.x;
    gridDim.Y = blocksPerGrid.y;
    gridDim.Z = blocksPerGrid.z;

    tRppTbDim tbDim;
    tbDim.X = threadsPerBlock.x;
    tbDim.Y = threadsPerBlock.y;
    tbDim.Z = threadsPerBlock.z;

    void *extraParams[3] = {
        &threadsPerBlockTail.x,
        &threadsPerBlockTail.y,
        &threadsPerBlockTail.z,
    };

    logKernelLaunch(kernName, blocksPerGrid, threadsPerBlock, threadsPerBlockTail, kparams);

    rppLaunchKernel(hfunc,
                    gridDim.X,
                    gridDim.Y,
                    gridDim.Z,
                    tbDim.X,
                    tbDim.Y,
                    tbDim.Z,
                    0,
                    kernelStream,
                    params,
                    extraParams);
}
}  // namespace

/// Log detailed kernel launch parameters when verbose diagnostics are enabled.
void logKernelLaunchVerbose(const std::string &kernelName,
                            const dim3 &gridDim,
                            const dim3 &blockDim,
                            const dim3 &tailBlockDim,
                            const std::vector<uint32_t> &params)
{
    const char *enabled = std::getenv("RPP_NMS_OPT_KERNEL_VERBOSE");
    if (enabled == nullptr || enabled[0] == '\0' || std::strcmp(enabled, "0") == 0) return;
    logKernelLaunch(kernelName, gridDim, blockDim, tailBlockDim, params);
}

/// Submit a configured kernel asynchronously on the caller-provided stream.
void launchWrapperAysnc(std::string kernName,
                        dim3 blocksPerGrid,
                        dim3 threadsPerBlock,
                        std::vector<uint32_t> &kparams,
                        RPPmodule cuMod,
                        RPPstream kernelStream)
{
    dim3 threadsPerBlockTail = threadsPerBlock;
    launchWrapperAysnc(kernName,
                       blocksPerGrid,
                       threadsPerBlock,
                       threadsPerBlockTail,
                       kparams,
                       cuMod,
                       kernelStream);
}

/// Submit a configured kernel asynchronously on the caller-provided stream.
void launchWrapperAysnc(std::string kernName,
                        dim3 blocksPerGrid,
                        dim3 threadsPerBlock,
                        dim3 threadsPerBlockTail,
                        std::vector<uint32_t> &kparams,
                        RPPmodule cuMod,
                        RPPstream kernelStream)
{
    RPPfunction hfunc;
    RPPresult res = rppModuleGetFunction(&hfunc, cuMod, kernName.c_str());
    assert(res == RPP_SUCCESS);

    launchKernelRaw(hfunc,
                    kernName,
                    blocksPerGrid,
                    threadsPerBlock,
                    threadsPerBlockTail,
                    kparams,
                    kernelStream);
}
