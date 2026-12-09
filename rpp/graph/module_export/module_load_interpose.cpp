#include "module_image_cache.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <link.h>
#include <limits.h>
#include <new>

#define AEOS_INTERCEPT_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

/// Read the startup-only module export interception policy.
bool enabled() {
    // Startup-only policy: changing environment variables after modules have
    // loaded cannot retroactively make those modules exportable.
    static const bool value = [] {
        const char* intercept = std::getenv("AEOS_MODULE_INTERCEPT");
        const char* exportIR = std::getenv("AEOS_FUSED_EXPORT_IR");
        return intercept && std::strcmp(intercept, "1") == 0 &&
               exportIR && std::strcmp(exportIR, "1") == 0;
    }();
    return value;
}

/// Return a driver failure after logging the interception diagnostic.
RPPresult failure(const char* api, RPPresult result, const char* message) {
    std::fprintf(stderr, "[aeos-module-intercept] api=%s ret=%d reason=%s\n", api, int(result), message);
    return result;
}

/// Resolve the next implementation of an intercepted driver API.
void* originalSymbol(const char* name) {
    if (void* symbol = ::dlsym(RTLD_NEXT, name)) return symbol;
    // Python/GStreamer may load liburpp in a local dlopen group. Such a group
    // is outside RTLD_NEXT's scope even though its calls reach this preload.
    // Reopen only an already loaded driver; never load a second SDK instance.
    struct DriverPath { char path[PATH_MAX]{}; int matches = 0; } driver;
    ::dl_iterate_phdr([](dl_phdr_info* info, std::size_t, void* data) {
        auto& found = *static_cast<DriverPath*>(data);
        const char* path = info->dlpi_name;
        const char* base = std::strrchr(path, '/');
        base = base ? base + 1 : path;
        if (std::strcmp(base, "liburpp.so") != 0 && std::strncmp(base, "liburpp.so.", 11) != 0) return 0;
        ++found.matches;
        if (std::strlen(path) < sizeof(found.path)) std::strcpy(found.path, path);
        return 0;
    }, &driver);
    if (driver.matches != 1 || !driver.path[0]) return nullptr;
    void* handle = ::dlopen(driver.path, RTLD_LAZY | RTLD_NOLOAD);
    if (!handle) return nullptr;
    void* symbol = ::dlsym(handle, name);
    ::dlclose(handle);
    return symbol;
}

/// Return the typed original driver function behind the interposer.
template<class Function> Function original(const char* name) {
    return reinterpret_cast<Function>(originalSymbol(name));
}

/// Validate and cache an in-memory module image before file-backed driver loading.
RPPresult loadFile(RPPmodule* module, const void* image, std::size_t declaredBytes, const char* api) {
    if (!module) return RPP_ERROR_INVALID_VALUE;
    *module = nullptr;
    if (!image) return RPP_ERROR_INVALID_VALUE;
    thread_local bool loading = false;
    if (loading) return failure(api, RPP_ERROR_NOT_SUPPORTED, "Recursive module loading is unsupported");
    struct Guard {
        explicit Guard(bool& flag) : flag(flag) { flag = true; }
        ~Guard() { flag = false; }
        bool& flag;
    } guard(loading);
    try {
        using Load = RPPresult (*)(RPPmodule*, const char*);
        auto load = original<Load>("rppModuleLoad");
        if (!load) return failure(api, RPP_ERROR_NOT_SUPPORTED, "Cannot resolve the real rppModuleLoad");
        const auto bytes = aeosplugin::snapshotModuleImage(image, declaredBytes);
        const auto path = aeosplugin::cacheModuleImage(bytes);
        const auto result = load(module, path.c_str());
        if (result != RPP_SUCCESS) {
            *module = nullptr;
            return failure(api, result, "File-backed module load failed");
        }
        std::fprintf(stderr, "[aeos-module-intercept] loaded bytes=%zu path=%s\n", bytes.size(), path.c_str());
        return result;
    } catch (const aeosplugin::ModuleImageError& e) {
        return failure(api, e.result, e.what());
    } catch (const std::bad_alloc&) {
        return failure(api, RPP_ERROR_OUT_OF_MEMORY, "Cannot allocate module image cache");
    } catch (...) {
        return failure(api, RPP_ERROR_UNKNOWN, "Unexpected module interception failure");
    }
}

} // namespace

/// Expose whether module interception was enabled at process startup.
AEOS_INTERCEPT_EXPORT int aeosModuleInterceptEnabled() { return enabled() ? 1 : 0; }

AEOS_INTERCEPT_EXPORT RPPresult rppModuleLoadData(RPPmodule* module, const void* image) {
    if (!enabled()) {
        using Load = RPPresult (*)(RPPmodule*, const void*);
        auto load = original<Load>("rppModuleLoadData");
        return load ? load(module, image) : failure(__func__, RPP_ERROR_NOT_SUPPORTED, "Cannot resolve original API");
    }
    return loadFile(module, image, 0, __func__);
}

AEOS_INTERCEPT_EXPORT RPPresult rppModuleLoadDataEx(RPPmodule* module, const void* image,
                                                  unsigned int numOptions, void* options, void** optionValues) {
    if (!enabled()) {
        using Load = RPPresult (*)(RPPmodule*, const void*, unsigned int, void*, void**);
        auto load = original<Load>("rppModuleLoadDataEx");
        return load ? load(module, image, numOptions, options, optionValues)
                    : failure(__func__, RPP_ERROR_NOT_SUPPORTED, "Cannot resolve original API");
    }
    if (!module) return RPP_ERROR_INVALID_VALUE;
    *module = nullptr;
    if (!image) return RPP_ERROR_INVALID_VALUE;
    // Current RPP runtime passes (0, &uint64_image_bytes, nullptr). Do not
    // reinterpret public JIT options or discard their requested semantics.
    if (numOptions != 0 || optionValues != nullptr)
        return failure(__func__, RPP_ERROR_NOT_SUPPORTED, "JIT options cannot be converted to a file load");
    unsigned long long declaredBytes = 0;
    try {
        if (options) {
            aeosplugin::readModuleMemory(options, &declaredBytes, sizeof(declaredBytes));
            if (!declaredBytes || declaredBytes > aeosplugin::kMaxModuleImageBytes)
                return failure(__func__, RPP_ERROR_NOT_SUPPORTED, "Invalid image length or module exceeds 512 KiB");
        }
    } catch (const aeosplugin::ModuleImageError& e) {
        return failure(__func__, e.result, e.what());
    } catch (const std::bad_alloc&) {
        return failure(__func__, RPP_ERROR_OUT_OF_MEMORY, "Cannot inspect module image length");
    } catch (...) {
        return failure(__func__, RPP_ERROR_UNKNOWN, "Cannot read module image length");
    }
    return loadFile(module, image, static_cast<std::size_t>(declaredBytes), __func__);
}
