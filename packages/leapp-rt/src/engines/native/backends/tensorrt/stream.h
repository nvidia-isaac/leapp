// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <string>

#include "leapp/native/tensor.h"

namespace leapp_tensorrt {

inline void cuda(cudaError_t result, const char* what) {
  if (result != cudaSuccess) {
    throw lrt::native::BackendError(
        {lrt::ErrorCode::kInternal, "cuda",
         std::string(what) + ": " + cudaGetErrorString(result)});
  }
}

#if CUDART_VERSION >= 12040
// Resolve through cudart so the plugin still builds without a driver library
// and loads on drivers predating green contexts.
template <typename Function>
Function driver_entry(const char* name, unsigned version) {
  void* address = nullptr;
#if CUDART_VERSION >= 13000
  auto result = cudaGetDriverEntryPointByVersion(name, &address, version,
                                                 cudaEnableLegacyStream);
#else
  (void)version;
  auto result = cudaGetDriverEntryPoint(name, &address, cudaEnableLegacyStream);
#endif
  if (result == cudaErrorNotSupported) {
    return nullptr;
  }
  cuda(result, name);
  return reinterpret_cast<Function>(address);
}

inline void driver_check(CUresult result, const char* what) {
  if (result != CUDA_SUCCESS) {
    throw lrt::native::BackendError(
        {lrt::ErrorCode::kInternal, "cuda",
         std::string(what) + ": CUDA driver error " + std::to_string(result)});
  }
}

#endif

// Called under the engine's DeviceGuard. A graph inherits its capture
// stream's green context. When we cannot identify that context, return null
// to run eagerly on the caller's stream rather than guessing it is ordinary.
inline cudaStream_t private_stream(cudaStream_t caller) {
  cudaStream_t stream = nullptr;
  if (!caller || caller == cudaStreamLegacy) {
    cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
         "create TensorRT stream");
    return stream;
  }

  int priority = 0;
  cuda(cudaStreamGetPriority(caller, &priority),
       "get TensorRT stream priority");
  int driver = 0;
  cuda(cudaDriverGetVersion(&driver), "get CUDA driver version");
  if (driver >= 12040) {
#if CUDART_VERSION >= 12040
    // This two-argument query has a stable ABI since CUDA 12.4.
    auto query = driver_entry<decltype(&cuStreamGetGreenCtx)>(
        "cuStreamGetGreenCtx", 12040);
    if (!query) {
      return nullptr;
    }
    CUgreenCtx green = nullptr;
    driver_check(query(caller, &green), "query TensorRT stream green context");
    if (green) {
#if CUDART_VERSION >= 13000
      auto create = driver_entry<decltype(&cuGreenCtxStreamCreate)>(
          "cuGreenCtxStreamCreate", 12050);
      if (create) {
        driver_check(create(&stream, green, CU_STREAM_NON_BLOCKING, priority),
                     "create TensorRT green capture stream");
        return stream;
      }
#endif
      throw lrt::native::BackendError(
          {lrt::ErrorCode::kUnsupported, "cuda",
           "TensorRT green context replay requires CUDA 13 or newer and "
           "cuGreenCtxStreamCreate. Upgrade the plugin and driver or disable "
           "cuda_graph_replay for this node."});
    }
#else
    return nullptr;
#endif
  }
  cuda(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, priority),
       "create TensorRT stream");
  return stream;
}

}  // namespace leapp_tensorrt
