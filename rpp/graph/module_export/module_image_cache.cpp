#include "module_image_cache.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <elf.h>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>

namespace aeosplugin {
namespace {

class FileDescriptor {
public:
    /// Initialize the owned descriptor or readable process-memory range.
    explicit FileDescriptor(int value) : value_(value) {}
    /// Release the resources owned by this FileDescriptor object.
    ~FileDescriptor() { if (value_ >= 0) ::close(value_); }
    /// Disallow copying this object because it owns runtime state or resource handles.
    FileDescriptor(const FileDescriptor&) = delete;
    /// Disallow copying this object because it owns runtime state or resource handles.
    FileDescriptor& operator=(const FileDescriptor&) = delete;
    /// Borrow the resource handle without transferring ownership.
    int get() const { return value_; }
private:
    int value_;
};

/// Report malformed or unsupported module-image metadata.
[[noreturn]] void invalid(const std::string& message) {
    throw ModuleImageError(RPP_ERROR_INVALID_SOURCE, message);
}

/// Report a module-cache filesystem operation failure.
[[noreturn]] void ioError(const std::string& operation) {
    throw ModuleImageError(RPP_ERROR_OPERATING_SYSTEM, operation + ": " + std::strerror(errno));
}

/// Compute a checked byte-range end within the module image.
std::size_t boundedEnd(std::uint64_t offset, std::uint64_t bytes, std::size_t limit) {
    if (offset > limit || bytes > limit - offset) invalid("ELF range exceeds the readable image limit");
    return static_cast<std::size_t>(offset + bytes);
}

class ReadableMemory {
public:
    /// Initialize the owned descriptor or readable process-memory range.
    ReadableMemory() {
        std::ifstream maps("/proc/self/maps");
        if (!maps) throw ModuleImageError(RPP_ERROR_OPERATING_SYSTEM, "Cannot read /proc/self/maps");
        std::string line;
        while (std::getline(maps, line)) {
            unsigned long long start = 0, end = 0;
            char permissions[5]{};
            if (std::sscanf(line.c_str(), "%llx-%llx %4s", &start, &end, permissions) == 3 && permissions[0] == 'r')
                ranges_.push_back({static_cast<std::uintptr_t>(start), static_cast<std::uintptr_t>(end)});
        }
        if (!maps.eof()) throw ModuleImageError(RPP_ERROR_OPERATING_SYSTEM, "Cannot finish reading /proc/self/maps");
    }
    /// Copy a validated readable memory span into the owned image snapshot.
    void read(const void* source, void* destination, std::size_t bytes) const {
        auto cursor = reinterpret_cast<std::uintptr_t>(source);
        if (!source || bytes > std::numeric_limits<std::uintptr_t>::max() - cursor)
            invalid("Invalid module memory range");
        const auto end = cursor + bytes;
        for (const auto& range : ranges_) {
            if (range.second <= cursor) continue;
            if (range.first > cursor) break;
            cursor = std::min(end, range.second);
            if (cursor == end) {
                // As with the original API, the caller must keep the supplied
                // memory mapped and stable until the load operation returns.
                std::memcpy(destination, source, bytes);
                return;
            }
        }
        invalid("Module memory range is not readable");
    }
private:
    std::vector<std::pair<std::uintptr_t, std::uintptr_t>> ranges_;
};

/// Read and validate an ELF section-table entry from the bounded image.
template<class T> T readEntry(const ReadableMemory& memory, const void* image, std::size_t offset) {
    const auto address = reinterpret_cast<std::uintptr_t>(image);
    if (offset > std::numeric_limits<std::uintptr_t>::max() - address) invalid("ELF address overflow");
    T entry{};
    memory.read(reinterpret_cast<const void*>(address + offset), &entry, sizeof(entry));
    return entry;
}

/// Require the device code/metadata sections needed for Graph IR module export.
void verifyDeviceSections(const std::vector<unsigned char>& image, const Elf64_Ehdr& header,
                          const std::vector<Elf64_Shdr>& sections) {
    if (header.e_shstrndx == SHN_UNDEF || header.e_shstrndx >= sections.size())
        invalid("ELF section names are missing or use unsupported extended indices");
    const auto& names = sections[header.e_shstrndx];
    if (names.sh_type != SHT_STRTAB) invalid("ELF section names are not a string table");
    boundedEnd(names.sh_offset, names.sh_size, image.size());
    std::vector<std::string> codeNames, infoNames;
    for (const auto& section : sections) {
        if (section.sh_name >= names.sh_size) invalid("ELF section name is outside its string table");
        const auto* name = reinterpret_cast<const char*>(image.data() + names.sh_offset + section.sh_name);
        if (!std::memchr(name, 0, names.sh_size - section.sh_name)) invalid("Unterminated ELF section name");
        if (section.sh_type == SHT_NOBITS || section.sh_size == 0) continue;
        if (std::strncmp(name, ".text.", 6) == 0) codeNames.emplace_back(name + 6);
        if (std::strncmp(name, ".rpp.info.", 10) == 0) infoNames.emplace_back(name + 10);
    }
    for (const auto& code : codeNames)
        if (std::find(infoNames.begin(), infoNames.end(), code) != infoNames.end()) return;
    invalid("ELF has no nonempty RPP kernel code with matching argument metadata; host objects are unsupported");
}

/// Check whether an existing cache file contains the expected module bytes.
bool matchesFile(int directory, const std::string& name, const std::vector<unsigned char>& image) {
    FileDescriptor file(::openat(directory, name.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    if (file.get() < 0) {
        if (errno == ENOENT) return false;
        ioError("Cannot open cached module");
    }
    struct stat status{};
    if (::fstat(file.get(), &status) != 0) ioError("Cannot stat cached module");
    if (!S_ISREG(status.st_mode) || status.st_uid != ::geteuid() ||
        status.st_size != static_cast<off_t>(image.size()))
        invalid("Cached module is not an owned regular file with the expected size");
    unsigned char buffer[8192];
    std::size_t offset = 0;
    while (offset < image.size()) {
        auto count = ::read(file.get(), buffer, std::min(sizeof(buffer), image.size() - offset));
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) ioError("Cannot read cached module");
        if (std::memcmp(buffer, image.data() + offset, static_cast<std::size_t>(count)) != 0)
            invalid("Cached module content mismatch (corruption or content-hash collision)");
        offset += static_cast<std::size_t>(count);
    }
    return true;
}

} // namespace

/// Copy the requested module-image bytes from a validated readable process range.
void readModuleMemory(const void* source, void* destination, std::size_t bytes) {
    ReadableMemory().read(source, destination, bytes);
}

/// Validate the module image and create an owned bounded byte snapshot.
std::vector<unsigned char> snapshotModuleImage(const void* image, std::size_t declaredBytes) {
    if (declaredBytes > kMaxModuleImageBytes)
        throw ModuleImageError(RPP_ERROR_NOT_SUPPORTED, "Module exceeds the driver's 512 KiB file-load limit");
    const std::size_t limit = declaredBytes ? declaredBytes : kMaxModuleImageBytes;
    if (limit < sizeof(Elf64_Ehdr)) invalid("Truncated ELF header");
    const ReadableMemory memory;
    const auto header = readEntry<Elf64_Ehdr>(memory, image, 0);
    if (std::memcmp(header.e_ident, ELFMAG, SELFMAG) || header.e_ident[EI_CLASS] != ELFCLASS64 ||
        header.e_ident[EI_DATA] != ELFDATA2LSB || header.e_ident[EI_VERSION] != EV_CURRENT ||
        header.e_version != EV_CURRENT || header.e_ehsize != sizeof(Elf64_Ehdr) ||
        header.e_shentsize != sizeof(Elf64_Shdr) || !header.e_shnum)
        invalid("Only complete little-endian ELF64 device modules with section tables are supported");
    auto end = boundedEnd(header.e_shoff, std::size_t(header.e_shnum) * sizeof(Elf64_Shdr), limit);
    end = std::max(end, sizeof(Elf64_Ehdr));
    std::vector<Elf64_Shdr> sections(header.e_shnum);
    for (std::size_t i = 0; i < sections.size(); ++i) {
        sections[i] = readEntry<Elf64_Shdr>(memory, image, header.e_shoff + i * sizeof(Elf64_Shdr));
        if (sections[i].sh_type != SHT_NOBITS)
            end = std::max(end, boundedEnd(sections[i].sh_offset, sections[i].sh_size, limit));
    }
    if (header.e_phnum) {
        if (header.e_phnum == PN_XNUM || header.e_phentsize != sizeof(Elf64_Phdr))
            invalid("Unsupported ELF program-header table");
        end = std::max(end, boundedEnd(header.e_phoff, std::size_t(header.e_phnum) * sizeof(Elf64_Phdr), limit));
        for (std::size_t i = 0; i < header.e_phnum; ++i) {
            const auto entry = readEntry<Elf64_Phdr>(memory, image, header.e_phoff + i * sizeof(Elf64_Phdr));
            end = std::max(end, boundedEnd(entry.p_offset, entry.p_filesz, limit));
        }
    }
    std::vector<unsigned char> result(declaredBytes ? declaredBytes : end);
    memory.read(image, result.data(), result.size());
    // The caller must keep its image stable throughout the load operation.
    if (std::memcmp(result.data(), &header, sizeof(header)) ||
        std::memcmp(result.data() + header.e_shoff, sections.data(), sections.size() * sizeof(Elf64_Shdr)))
        invalid("Module image changed while it was being copied");
    verifyDeviceSections(result, header, sections);
    return result;
}

/// Persist a validated module image under its deterministic cache filename.
std::string cacheModuleImage(const std::vector<unsigned char>& image) {
    const char* directoryName = std::getenv("AEOS_MODULE_CACHE_DIR");
    if (!directoryName || directoryName[0] != '/')
        throw ModuleImageError(RPP_ERROR_INVALID_VALUE, "AEOS_MODULE_CACHE_DIR must name an absolute private directory");
    FileDescriptor directory(::open(directoryName, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW));
    if (directory.get() < 0) ioError("Cannot open module cache directory");
    struct stat status{};
    if (::fstat(directory.get(), &status) != 0) ioError("Cannot stat module cache directory");
    if (status.st_uid != ::geteuid() || (status.st_mode & 0077))
        throw ModuleImageError(RPP_ERROR_INVALID_VALUE, "Module cache directory must be owned by this user with mode 0700");
    // The hash names files; full byte comparison prevents a collision from
    // selecting a different image. Module/context handles are never cached.
    std::uint64_t hash = 14695981039346656037ULL;
    for (auto byte : image) { hash ^= byte; hash *= 1099511628211ULL; }
    char name[64];
    // Driver master uses the basename as an IR module identifier. Keep it a
    // C-style identifier; hyphens load successfully but fail IR serialization.
    std::snprintf(name, sizeof(name), "module_%016llx_%zu.bin", static_cast<unsigned long long>(hash), image.size());
    const std::string path = std::string(directoryName) + "/" + name;
    if (matchesFile(directory.get(), name, image)) return path;

    std::string temporary = std::string(directoryName) + "/.module-XXXXXX";
    FileDescriptor file(::mkstemp(&temporary[0]));
    if (file.get() < 0) ioError("Cannot create module cache file");
    try {
        std::size_t done = 0;
        while (done < image.size()) {
            auto count = ::write(file.get(), image.data() + done, image.size() - done);
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) ioError("Cannot write module cache file");
            done += static_cast<std::size_t>(count);
        }
        if (::fchmod(file.get(), 0400) != 0 || ::fsync(file.get()) != 0) ioError("Cannot finalize module cache file");
        // Publish only complete files. Concurrent loads may publish the same
        // bytes, but must never overwrite another cache entry.
        if (::link(temporary.c_str(), path.c_str()) != 0 && errno != EEXIST)
            ioError("Cannot publish module cache file");
        if (!matchesFile(directory.get(), name, image)) invalid("Published module cache file is missing");
    } catch (...) {
        ::unlink(temporary.c_str());
        throw;
    }
    ::unlink(temporary.c_str());
    return path;
}

} // namespace aeosplugin
