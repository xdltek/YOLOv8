#pragma once

#include <rpp_drv_api.h>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace aeosplugin {

// Matches the file-load limit of the supported driver master.
constexpr std::size_t kMaxModuleImageBytes = 512 * 1024;

class ModuleImageError : public std::runtime_error {
public:
    /// Construct a module validation error with its driver status and diagnostic.
    ModuleImageError(RPPresult result, const std::string& message)
        : std::runtime_error(message), result(result) {}
    RPPresult result;
};

/// Copy the requested module-image bytes from a validated readable process range.
void readModuleMemory(const void* source, void* destination, std::size_t bytes);
/// Validate the module image and create an owned bounded byte snapshot.
std::vector<unsigned char> snapshotModuleImage(const void* image, std::size_t declaredBytes);
/// Persist a validated module image under its deterministic cache filename.
std::string cacheModuleImage(const std::vector<unsigned char>& image);

} // namespace aeosplugin
