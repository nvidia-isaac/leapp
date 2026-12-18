// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "tensorrt/stream.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string_view>

// Hide one optional driver symbol at a time without replacing the CUDA driver.
static std::string_view missing;

extern "C" decltype(cudaGetDriverEntryPointByVersion)
    __real_cudaGetDriverEntryPointByVersion;

extern "C" cudaError_t __wrap_cudaGetDriverEntryPointByVersion(
    const char* name, void** address, unsigned version,
    unsigned long long flags,  // NOLINT(runtime/int) CUDA ABI
    cudaDriverEntryPointQueryResult* status) {
  if (missing == name) {
    *address = nullptr;
    if (status) {
      *status = cudaDriverEntryPointSymbolNotFound;
    }
    return cudaSuccess;
  }
  return __real_cudaGetDriverEntryPointByVersion(name, address, version, flags,
                                                 status);
}

namespace {

void check_stream(cudaStream_t caller, CUgreenCtx expected, int priority) {
  const auto stream = leapp_tensorrt::private_stream(caller);
  CUcontext context = nullptr;
  CUgreenCtx green = nullptr;
  int actual = 0;
  unsigned flags = 0;
  leapp_tensorrt::driver_check(cuStreamGetCtx_v2(stream, &context, &green),
                               "query private stream");
  leapp_tensorrt::cuda(cudaStreamGetPriority(stream, &actual), "get priority");
  leapp_tensorrt::cuda(cudaStreamGetFlags(stream, &flags), "get flags");
  if (stream == caller || green != expected || actual != priority ||
      flags != cudaStreamNonBlocking) {
    throw std::runtime_error("incorrect TensorRT private stream");
  }
  leapp_tensorrt::cuda(cudaStreamDestroy(stream), "destroy private stream");
}

}  // namespace

int main() {
  using leapp_tensorrt::cuda;
  using leapp_tensorrt::driver_check;

  cuda(cudaSetDevice(0), "select GPU");
  int least = 0;
  int highest = 0;
  cuda(cudaDeviceGetStreamPriorityRange(&least, &highest), "get priorities");
  check_stream(nullptr, nullptr, 0);
  check_stream(cudaStreamLegacy, nullptr, 0);
  cudaStream_t caller = nullptr;
  cuda(cudaStreamCreateWithPriority(&caller, cudaStreamNonBlocking, highest),
       "create ordinary stream");
  check_stream(caller, nullptr, highest);
  cuda(cudaStreamDestroy(caller), "destroy ordinary stream");

  // Use all SMs: matching the SM count alone cannot distinguish these contexts.
  CUdevResource sms{};
  CUdevResourceDesc desc = nullptr;
  CUgreenCtx green = nullptr;
  driver_check(cuDeviceGetDevResource(0, &sms, CU_DEV_RESOURCE_TYPE_SM),
               "get SM resource");
  driver_check(cuDevResourceGenerateDesc(&desc, &sms, 1), "describe SMs");
  driver_check(cuGreenCtxCreate(&green, desc, 0, CU_GREEN_CTX_DEFAULT_STREAM),
               "create green context");
  driver_check(
      cuGreenCtxStreamCreate(&caller, green, CU_STREAM_NON_BLOCKING, highest),
      "create green stream");
  check_stream(caller, green, highest);
  missing = "cuStreamGetGreenCtx";
  if (leapp_tensorrt::private_stream(caller)) {
    throw std::runtime_error("capturing without knowing the green context");
  }
  check_stream(cudaStreamLegacy, nullptr, 0);
  missing = "cuGreenCtxStreamCreate";
  try {
    leapp_tensorrt::private_stream(caller);
    throw std::runtime_error("missing green stream creation was ignored");
  } catch (const lrt::native::BackendError& error) {
    if (error.status().code() != lrt::ErrorCode::kUnsupported) {
      throw;
    }
  }
  cuda(cudaStreamDestroy(caller), "destroy green stream");
  driver_check(cuGreenCtxDestroy(green), "destroy green context");
}
