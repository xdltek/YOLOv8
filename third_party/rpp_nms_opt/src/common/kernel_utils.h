#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <rpp_runtime.h>
#include <rpp_drv_api.h>

void logKernelLaunchVerbose(const std::string &kernelName,
                            const dim3 &gridDim,
                            const dim3 &blockDim,
                            const dim3 &tailBlockDim,
                            const std::vector<uint32_t> &params);

void launchWrapperAysnc(std::string kernName,
                        dim3 blocksPerGrid,
                        dim3 threadsPerBlock,
                        std::vector<uint32_t> &kparams,
                        RPPmodule cuMod,
                        RPPstream kernelStream);

void launchWrapperAysnc(std::string kernName,
                        dim3 blocksPerGrid,
                        dim3 threadsPerBlock,
                        dim3 threadsPerBlockTail,
                        std::vector<uint32_t> &kparams,
                        RPPmodule cuMod,
                        RPPstream kernelStream);
