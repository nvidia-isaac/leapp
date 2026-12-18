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
  cuda(cudaGetDriverEntryPointByVersion(name, &address, version,
                                        cudaEnableDefault),
       name);
#else
  (void)version;
  cuda(cudaGetDriverEntryPoint(name, &address, cudaEnableDefault), name);
#endif
  if (!address) {
    throw lrt::native::BackendError(
        {lrt::ErrorCode::kUnsupported, "cuda",
         std::string("CUDA driver does not provide ") + name});
  }
  return reinterpret_cast<Function>(address);
}

inline void driver_check(CUresult result, const char* what) {
  if (result != CUDA_SUCCESS) {
    throw lrt::native::BackendError(
        {lrt::ErrorCode::kInternal, "cuda",
         std::string(what) + ": CUDA driver error " + std::to_string(result)});
  }
}

inline CUgreenCtx green_context(cudaStream_t caller) {
  int driver = 0;
  cuda(cudaDriverGetVersion(&driver), "get CUDA driver version");
  if (driver < 12040) {
    return nullptr;
  }
  CUgreenCtx green = nullptr;
  auto query = driver_entry<decltype(&cuStreamGetGreenCtx)>(
      "cuStreamGetGreenCtx", 12040);
  driver_check(query(caller, &green), "query TensorRT stream green context");
  return green;
}
#endif

// Called under the engine's DeviceGuard. A graph inherits its capture
// stream's green context, even when launched on a different stream.
inline cudaStream_t private_stream(cudaStream_t caller) {
  cudaStream_t stream = nullptr;
  int priority = 0;
  if (caller && caller != cudaStreamLegacy) {
    cuda(cudaStreamGetPriority(caller, &priority),
         "get TensorRT stream priority");
#if CUDART_VERSION >= 12040
    if (auto green = green_context(caller); green != nullptr) {
#if CUDART_VERSION >= 13000
      auto create = driver_entry<decltype(&cuGreenCtxStreamCreate)>(
          "cuGreenCtxStreamCreate", 12050);
      driver_check(create(&stream, green, CU_STREAM_NON_BLOCKING, priority),
                   "create TensorRT green capture stream");
      return stream;
#else
      throw lrt::native::BackendError(
          {lrt::ErrorCode::kUnsupported, "cuda",
           "TensorRT green context replay requires CUDA 13 or newer"});
#endif
    }
#endif
  }
  cuda(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, priority),
       "create TensorRT stream");
  return stream;
}

}  // namespace leapp_tensorrt
