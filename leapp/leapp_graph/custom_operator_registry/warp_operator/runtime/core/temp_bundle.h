// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace leapp::warp_runtime {

std::filesystem::path EphemeralExtractRoot();

class TempBundleDir {
 public:
    explicit TempBundleDir(const std::filesystem::path& root = EphemeralExtractRoot());
    ~TempBundleDir();

    TempBundleDir(const TempBundleDir&) = delete;
    TempBundleDir& operator=(const TempBundleDir&) = delete;

    const std::filesystem::path& path() const { return path_; }

 private:
    std::filesystem::path path_;
};

// Root of the persistent bundle cache: $LEAPP_WARP_APIC_CACHE_DIR, else
// $XDG_CACHE_HOME/leapp/warp-apic, else $HOME/.cache/leapp/warp-apic. Empty when
// none of these is set.
std::filesystem::path PersistentCacheRoot();

// Extract a WRPB bundle into PersistentCacheRoot()/<bundle_sha256> so Warp's
// guest-code cache beside the .wrp file is reused by later sessions. The key is
// the runtime metadata "sha256" field: the producer's SHA-256 of the bundle
// bytes, as 64 lowercase hex digits. Entries are re-extracted on every call.
// Returns std::nullopt when the key is absent or invalid (older artifacts) or
// the cache is unusable; the caller then extracts into a TempBundleDir.
std::optional<std::filesystem::path> ExtractToPersistentCache(const std::string& bundle_sha256,
                                                              const std::uint8_t* data,
                                                              std::size_t size);

}  // namespace leapp::warp_runtime
