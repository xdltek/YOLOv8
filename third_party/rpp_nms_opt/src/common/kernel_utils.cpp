#include "kernel_utils.h"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace
{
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

void launchKernelRaw(const std::string &kernName,
                     dim3 blocksPerGrid,
                     dim3 threadsPerBlock,
                     dim3 threadsPerBlockTail,
                     std::vector<uint32_t> &kparams,
                     RPPmodule cuMod,
                     RPPstream kernelStream)
{
    RPPfunction hfunc{};
    RPPresult res = rppModuleGetFunction(&hfunc, cuMod, kernName.c_str());
    if (res != RPP_SUCCESS) {
        throw std::runtime_error("rppModuleGetFunction failed for " + kernName);
    }

    void *params[64]{};
    for (std::size_t i = 0; i < kparams.size(); ++i) {
        params[i] = &kparams[i];
    }

    void *extra_params[3] = {&threadsPerBlockTail.x, &threadsPerBlockTail.y, &threadsPerBlockTail.z};
    logKernelLaunch(kernName, blocksPerGrid, threadsPerBlock, threadsPerBlockTail, kparams);
    rppLaunchKernel(hfunc,
                    blocksPerGrid.x,
                    blocksPerGrid.y,
                    blocksPerGrid.z,
                    threadsPerBlock.x,
                    threadsPerBlock.y,
                    threadsPerBlock.z,
                    0,
                    kernelStream,
                    params,
                    extra_params);
}
}  // namespace

void logKernelLaunchVerbose(const std::string &kernelName,
                            const dim3 &gridDim,
                            const dim3 &blockDim,
                            const dim3 &tailBlockDim,
                            const std::vector<uint32_t> &params)
{
    const char *enabled = std::getenv("RPP_NMS_OPT_KERNEL_VERBOSE");
    if (enabled == nullptr || enabled[0] == '\0' || std::strcmp(enabled, "0") == 0) {
        return;
    }
    logKernelLaunch(kernelName, gridDim, blockDim, tailBlockDim, params);
}

void launchWrapperAysnc(std::string kernName,
                        dim3 blocksPerGrid,
                        dim3 threadsPerBlock,
                        std::vector<uint32_t> &kparams,
                        RPPmodule cuMod,
                        RPPstream kernelStream)
{
    launchKernelRaw(kernName, blocksPerGrid, threadsPerBlock, threadsPerBlock, kparams, cuMod, kernelStream);
}

void launchWrapperAysnc(std::string kernName,
                        dim3 blocksPerGrid,
                        dim3 threadsPerBlock,
                        dim3 threadsPerBlockTail,
                        std::vector<uint32_t> &kparams,
                        RPPmodule cuMod,
                        RPPstream kernelStream)
{
    launchKernelRaw(kernName, blocksPerGrid, threadsPerBlock, threadsPerBlockTail, kparams, cuMod, kernelStream);
}
