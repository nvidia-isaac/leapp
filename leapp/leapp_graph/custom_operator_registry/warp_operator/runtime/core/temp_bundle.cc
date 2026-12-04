#include "temp_bundle.h"

#include "wrpb_archive.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace leapp::warp_runtime {
namespace {

constexpr const char* kBundleCopyName = "bundle.wrpb";
constexpr int kMaxCollisionSlots = 8;

std::uint64_t Fnv1a64(const std::uint8_t* data, std::size_t size) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (std::size_t i = 0; i < size; ++i) {
        hash ^= data[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

const char* NonEmptyEnv(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && value[0] != '\0' ? value : nullptr;
}

bool FileMatches(const std::filesystem::path& path, const std::uint8_t* data, std::size_t size) {
    std::error_code ec;
    const auto file_size = std::filesystem::file_size(path, ec);
    if (ec || file_size != size) {
        return false;
    }
    std::ifstream in(path, std::ios::binary);
    std::vector<char> buffer(1 << 20);
    for (std::size_t offset = 0; offset < size;) {
        const std::size_t count = std::min(buffer.size(), size - offset);
        if (!in.read(buffer.data(), static_cast<std::streamsize>(count)) ||
            std::memcmp(buffer.data(), data + offset, count) != 0) {
            return false;
        }
        offset += count;
    }
    return true;
}

std::string UniqueSuffix() {
    std::random_device rd;
    std::string suffix = std::to_string(rd()) + std::to_string(rd());
#ifndef _WIN32
    suffix += "-" + std::to_string(static_cast<long long>(getpid()));
#endif
    return suffix;
}

}  // namespace

std::filesystem::path PersistentCacheRoot() {
    namespace fs = std::filesystem;
    if (const char* dir = NonEmptyEnv("LEAPP_WARP_APIC_CACHE_DIR")) {
        return fs::path(dir);
    }
    if (const char* xdg = NonEmptyEnv("XDG_CACHE_HOME")) {
        return fs::path(xdg) / "leapp" / "warp-apic";
    }
    if (const char* home = NonEmptyEnv("HOME")) {
        return fs::path(home) / ".cache" / "leapp" / "warp-apic";
    }
    return {};
}

std::optional<std::filesystem::path> ExtractToPersistentCache(const std::uint8_t* data, std::size_t size) {
    namespace fs = std::filesystem;
    const fs::path root = PersistentCacheRoot();
    if (root.empty()) {
        return std::nullopt;
    }
    std::error_code ec;
    fs::create_directories(root, ec);
    if (ec) {
        return std::nullopt;
    }

    char hash_text[17];
    std::snprintf(hash_text, sizeof(hash_text), "%016llx", static_cast<unsigned long long>(Fnv1a64(data, size)));
    const std::string key = std::string(hash_text) + "-" + std::to_string(size);

    for (int slot = 0; slot < kMaxCollisionSlots; ++slot) {
        const fs::path dir = root / (slot == 0 ? key : key + "-" + std::to_string(slot));
        if (fs::exists(dir, ec)) {
            if (FileMatches(dir / kBundleCopyName, data, size)) {
                return dir;
            }
            continue;  // A different bundle with the same key, or a foreign entry.
        }

        // Stage, then publish atomically so concurrent loaders never observe a
        // partially extracted bundle.
        const fs::path staging = root / (key + ".staging-" + UniqueSuffix());
        try {
            ExtractWRPBToDirectory(data, size, staging);
            std::ofstream copy(staging / kBundleCopyName, std::ios::binary);
            copy.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
            copy.close();
            if (!copy) {
                throw std::runtime_error("failed to write bundle copy");
            }
        } catch (const std::exception&) {
            fs::remove_all(staging, ec);
            return std::nullopt;
        }
        fs::rename(staging, dir, ec);
        if (!ec) {
            return dir;
        }
        fs::remove_all(staging, ec);
        if (FileMatches(dir / kBundleCopyName, data, size)) {
            return dir;  // Another process published the same bundle first.
        }
        return std::nullopt;
    }
    return std::nullopt;
}

std::filesystem::path EphemeralExtractRoot() {
    namespace fs = std::filesystem;
    if (const char* override_dir = std::getenv("WARP_APIC_TMPDIR");
        override_dir != nullptr && override_dir[0] != '\0') {
        return fs::path(override_dir);
    }
#ifndef _WIN32
    if (fs::exists("/dev/shm") && fs::is_directory("/dev/shm")) {
        return "/dev/shm";
    }
    if (const char* tmpdir = std::getenv("TMPDIR"); tmpdir != nullptr && tmpdir[0] != '\0') {
        return fs::path(tmpdir);
    }
#endif
    return fs::temp_directory_path();
}

TempBundleDir::TempBundleDir() {
    namespace fs = std::filesystem;
    const fs::path root = EphemeralExtractRoot();
#ifdef _WIN32
    std::random_device rd;
    std::uniform_int_distribution<unsigned long long> dist;
    for (int attempt = 0; attempt < 64; ++attempt) {
        fs::path candidate = root / ("leapp_wrp_" + std::to_string(dist(rd)));
        std::error_code ec;
        if (fs::create_directory(candidate, ec) && !ec) {
            path_ = std::move(candidate);
            return;
        }
    }
    throw std::runtime_error("Failed to create Warp APIC temp directory");
#else
    std::string tmpl = (root / "leapp_wrp_XXXXXX").string();
    std::vector<char> buffer(tmpl.begin(), tmpl.end());
    buffer.push_back('\0');
    char* created = mkdtemp(buffer.data());
    if (created == nullptr) {
        throw std::runtime_error("mkdtemp failed while creating Warp APIC temp directory");
    }
    path_ = created;
#endif
}

TempBundleDir::~TempBundleDir() {
    if (!path_.empty()) {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
}

}  // namespace leapp::warp_runtime
