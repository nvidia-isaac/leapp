// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace leapp::warp_runtime {

// SDK code and callbacks must remain mapped through process shutdown.
inline void* OpenSdk(const std::vector<std::filesystem::path>& paths) {
    std::string errors;
    for (const auto& path : paths) {
        if (void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) return handle;
        errors += std::string("\n") + dlerror();
    }
    throw std::runtime_error("Warp replay requires the Warp SDK; set WARP_ROOT to a Warp installation containing bin/warp.so and native/:" + errors);
}

// An empty variable counts as unset, so it never selects a CWD-relative path.
inline const char* NonEmptyEnv(const char* name) {
    const char* value = std::getenv(name);
    return value && *value ? value : nullptr;
}

inline void* WarpLibrary() {
    static void* handle = [] {
        if (const char* root = NonEmptyEnv("WARP_ROOT"))
            return OpenSdk({std::filesystem::path(root) / "bin/warp.so"});
        // Prefer the SDK bundled with the prefix this code was installed in, so
        // selection does not depend on which environment is activated: the
        // library sits in PREFIX/lib, the Python extension in
        // PREFIX/lib/pythonX.Y/site-packages/lrt.
        std::vector<std::filesystem::path> paths;
        Dl_info info{};
        if (dladdr(reinterpret_cast<void*>(&NonEmptyEnv), &info) && info.dli_fname) {
            const auto lib = std::filesystem::path(info.dli_fname).parent_path();
            for (const auto& dir : {lib, lib.parent_path().parent_path().parent_path()}) {
                const auto path = dir / "leapp/vendor/warp.so";
                if (dir.is_absolute() && std::filesystem::exists(path)) paths.push_back(path);
            }
        }
        if (const char* prefix = NonEmptyEnv("CONDA_PREFIX"))
            paths.push_back(std::filesystem::path(prefix) / "lib/leapp/vendor/warp.so");
        paths.emplace_back("warp.so");
        return OpenSdk(paths);
    }();
    return handle;
}

template<class Function>
Function SdkSymbol(void* handle, const char* name) {
    auto ptr = dlsym(handle, name);
    if (!ptr) throw std::runtime_error(std::string("Warp replay requires ") + name + ": " + dlerror());
    return reinterpret_cast<Function>(ptr);
}

}  // namespace leapp::warp_runtime
