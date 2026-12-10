// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "temp_bundle.h"

#include "wrpb_archive.h"

#include <cstdlib>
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

const char* NonEmptyEnv(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && value[0] != '\0' ? value : nullptr;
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

std::optional<std::filesystem::path> ExtractToPersistentCache(const std::string& bundle_sha256,
                                                              const std::uint8_t* data,
                                                              std::size_t size) {
    namespace fs = std::filesystem;
    const fs::path root = PersistentCacheRoot();
    const bool valid_key = bundle_sha256.size() == 64 &&
                           bundle_sha256.find_first_not_of("0123456789abcdef") == std::string::npos;
    if (root.empty() || !valid_key) {
        return std::nullopt;
    }
    const fs::path dir = root / bundle_sha256;
    try {
        fs::create_directories(dir);
        // Stage under the cache root so each publishing rename stays on one filesystem.
        TempBundleDir staging(root);
        // Avoid recursive_directory_iterator: Torch 2.7 can interpose incompatible
        // libstdc++ filesystem symbols. The archive already lists every file.
        const auto files = ExtractWRPBToDirectory(data, size, staging.path());
        // Republish every entry on each load so deleted or corrupt files heal.
        // Per-file renames are atomic, and Warp's guest code is left in place.
        for (const fs::path& file : files) {
            const fs::path target = dir / file;
            fs::create_directories(target.parent_path());
            fs::rename(staging.path() / file, target);
        }
    } catch (const std::exception&) {
        return std::nullopt;
    }
    return dir;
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

TempBundleDir::TempBundleDir(const std::filesystem::path& root) {
    namespace fs = std::filesystem;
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
