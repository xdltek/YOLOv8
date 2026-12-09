#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <rpp_drv_api.h>
#include <rpp_runtime.h>

/// Log detailed kernel launch parameters when verbose diagnostics are enabled.
void logKernelLaunchVerbose(const std::string &kernelName,
                            const dim3 &gridDim,
                            const dim3 &blockDim,
                            const dim3 &tailBlockDim,
                            const std::vector<uint32_t> &params);

/// Submit a configured kernel asynchronously on the caller-provided stream.
void launchWrapperAysnc(std::string kernName,
                        dim3 blocksPerGrid,
                        dim3 threadsPerBlock,
                        std::vector<uint32_t> &kparams,
                        RPPmodule cuMod,
                        RPPstream kernelStream);

/// Submit a configured kernel asynchronously on the caller-provided stream.
void launchWrapperAysnc(std::string kernName,
                        dim3 blocksPerGrid,
                        dim3 threadsPerBlock,
                        dim3 threadsPerBlockTail,
                        std::vector<uint32_t> &kparams,
                        RPPmodule cuMod,
                        RPPstream kernelStream);
