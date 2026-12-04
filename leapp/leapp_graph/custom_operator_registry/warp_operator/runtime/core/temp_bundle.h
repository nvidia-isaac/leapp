#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>

namespace leapp::warp_runtime {

class TempBundleDir {
 public:
    TempBundleDir();
    ~TempBundleDir();

    TempBundleDir(const TempBundleDir&) = delete;
    TempBundleDir& operator=(const TempBundleDir&) = delete;

    const std::filesystem::path& path() const { return path_; }

 private:
    std::filesystem::path path_;
};

std::filesystem::path EphemeralExtractRoot();

// Root of the persistent bundle cache: $LEAPP_WARP_APIC_CACHE_DIR, else
// $XDG_CACHE_HOME/leapp/warp-apic, else $HOME/.cache/leapp/warp-apic. Empty when
// none of these is set.
std::filesystem::path PersistentCacheRoot();

// Extract a WRPB bundle into a content-addressed directory under
// PersistentCacheRoot() that outlives this process, so Warp's guest-code cache
// in the companion `_modules` directory is reused by later sessions. Reuse is
// gated on a byte-for-byte match of the stored bundle. Returns std::nullopt
// when the cache cannot be used (unset, unwritable, or extraction failed); the
// caller then extracts into a TempBundleDir and recovers without persistence.
std::optional<std::filesystem::path> ExtractToPersistentCache(const std::uint8_t* data, std::size_t size);

}  // namespace leapp::warp_runtime
