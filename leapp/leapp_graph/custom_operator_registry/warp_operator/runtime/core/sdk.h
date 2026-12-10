// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The exporter builds against the selected SDK. The deployment runtime resolves
// Warp's C entry points on first use, so CPU-only consumers need no SDK.
#include <cstddef>
#ifdef LEAPP_WARP_BUILTIN
#include "sdk_library.h"
struct APICGraph;
struct CUevent_st;
struct CUstream_st;
#else
#include <cuda_runtime_api.h>
#include "apic.h"
#include "warp.h"
#endif

#ifdef LEAPP_WARP_BUILTIN
namespace leapp::warp_runtime {
using cudaError_t = int;
using cudaMemcpyKind = int;
using cudaStream_t = CUstream_st*;
using cudaEvent_t = CUevent_st*;
constexpr int cudaSuccess = 0, cudaEventDisableTiming = 2;
constexpr int cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3;
constexpr int APIC_DEVICE_CUDA = 0;

// Resolve an SDK entry point only when replay calls it.
#define LEAPP_SDK_CALL(library, result, name, params, args) \
    inline result name params { \
        static const auto call = SdkSymbol<decltype(&name)>(library(), #name); \
        return call args; \
    }
LEAPP_SDK_CALL(WarpLibrary, int, wp_init, (const char* version), (version))
LEAPP_SDK_CALL(WarpLibrary, int, wp_is_cuda_enabled, (), ())
LEAPP_SDK_CALL(WarpLibrary, const char*, wp_get_error_string, (), ())
LEAPP_SDK_CALL(WarpLibrary, int, wp_cuda_device_get_count, (), ())
LEAPP_SDK_CALL(WarpLibrary, void*, wp_cuda_device_get_primary_context, (int device), (device))
LEAPP_SDK_CALL(WarpLibrary, void*, wp_cuda_context_get_current, (), ())
LEAPP_SDK_CALL(WarpLibrary, void, wp_cuda_context_set_current, (void* context), (context))
LEAPP_SDK_CALL(WarpLibrary, APICGraph*, wp_apic_load_graph_ex, (void* ctx, const char* path, int device, const char* include), (ctx, path, device, include))
LEAPP_SDK_CALL(WarpLibrary, void, wp_apic_destroy_graph, (APICGraph* graph), (graph))
LEAPP_SDK_CALL(WarpLibrary, std::size_t, wp_apic_get_param_size, (APICGraph* graph, const char* name), (graph, name))
LEAPP_SDK_CALL(WarpLibrary, void*, wp_apic_get_param_ptr, (APICGraph* graph, const char* name), (graph, name))
LEAPP_SDK_CALL(WarpLibrary, bool, wp_apic_launch, (APICGraph* graph, void* stream), (graph, stream))
LEAPP_SDK_CALL(WarpLibrary, bool, wp_cuda_driver_is_initialized, (), ())
LEAPP_SDK_CALL(WarpLibrary, bool, wp_memcpy_h2d, (void* context, void* dst, void* src, std::size_t size, void* stream), (context, dst, src, size, stream))
LEAPP_SDK_CALL(WarpLibrary, bool, wp_memcpy_d2h, (void* context, void* dst, void* src, std::size_t size, void* stream), (context, dst, src, size, stream))
LEAPP_SDK_CALL(WarpLibrary, bool, wp_memcpy_d2d, (void* context, void* dst, void* src, std::size_t size, void* stream), (context, dst, src, size, stream))
LEAPP_SDK_CALL(WarpLibrary, bool, wp_memset_device, (void* context, void* dst, int value, std::size_t size, void* stream), (context, dst, value, size, stream))
LEAPP_SDK_CALL(WarpLibrary, void, wp_cuda_stream_wait_event, (void* stream, void* event, bool external), (stream, event, external))
LEAPP_SDK_CALL(WarpLibrary, bool, wp_cuda_stream_synchronize, (void* stream), (stream))
LEAPP_SDK_CALL(WarpLibrary, void*, wp_cuda_event_create, (void* context, unsigned flags), (context, flags))
LEAPP_SDK_CALL(WarpLibrary, void, wp_cuda_event_record, (void* event, void* stream, bool external), (event, stream, external))
LEAPP_SDK_CALL(WarpLibrary, bool, wp_cuda_event_synchronize, (void* event), (event))
LEAPP_SDK_CALL(WarpLibrary, void, wp_cuda_event_destroy, (void* event), (event))
#undef LEAPP_SDK_CALL

// CUDA work goes through Warp's driver-backed helpers in the current context, so
// replay needs no separate CUDA runtime library. Warp records failures in its error string.
inline cudaError_t WarpStatus(bool ok) { return ok ? cudaSuccess : 1; }
inline const char* cudaGetErrorString(cudaError_t) { return wp_get_error_string(); }
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, std::size_t size, cudaMemcpyKind kind, cudaStream_t stream) {
    auto* source = const_cast<void*>(src);
    if (kind == cudaMemcpyHostToDevice) return WarpStatus(wp_memcpy_h2d(nullptr, dst, source, size, stream));
    if (kind == cudaMemcpyDeviceToHost) return WarpStatus(wp_memcpy_d2h(nullptr, dst, source, size, stream));
    return WarpStatus(wp_memcpy_d2d(nullptr, dst, source, size, stream));
}
inline cudaError_t cudaMemsetAsync(void* dst, int value, std::size_t size, cudaStream_t stream) {
    return WarpStatus(wp_memset_device(nullptr, dst, value, size, stream));
}
inline cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned) {
    wp_cuda_stream_wait_event(stream, event, false);
    return cudaSuccess;
}
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned flags) {
    *event = static_cast<cudaEvent_t>(wp_cuda_event_create(nullptr, flags));
    return WarpStatus(*event != nullptr);
}
inline cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    wp_cuda_event_record(event, stream, false);
    return cudaSuccess;
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t event) { return WarpStatus(wp_cuda_event_synchronize(event)); }
inline cudaError_t cudaEventDestroy(cudaEvent_t event) {
    wp_cuda_event_destroy(event);
    return cudaSuccess;
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t stream) { return WarpStatus(wp_cuda_stream_synchronize(stream)); }
}  // namespace leapp::warp_runtime
#endif
