// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "runtime_metadata.h"
#include "temp_bundle.h"
#include "tensor_view.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

struct APICGraph;
struct CUevent_st;

namespace leapp::warp_runtime {

class WarpApicRunner {
 public:
    explicit WarpApicRunner(RuntimeMetadata metadata);
    ~WarpApicRunner();

    WarpApicRunner(const WarpApicRunner&) = delete;
    WarpApicRunner& operator=(const WarpApicRunner&) = delete;

    void LoadOnce(const std::uint8_t* bundle_data, std::size_t bundle_size);
    void Run(const RuntimeInvocation& invocation);

    const RuntimeMetadata& metadata() const { return metadata_; }
    // Initializes Warp's CUDA support once and returns device 0's primary context.
    static void* CudaContext();

 private:
    void ValidateTensor(const TensorView& tensor) const;
    void ValidateInput(const TensorView& tensor, const InputSpec& spec) const;
    void ValidateOutput(const TensorView& tensor, const OutputSpec& spec) const;

    RuntimeMetadata metadata_;
    std::unique_ptr<TempBundleDir> temp_dir_;
    std::once_flag load_once_;
    std::mutex run_mutex_;
    void* cuda_context_ = nullptr;
    APICGraph* graph_ = nullptr;
    CUevent_st* completed_ = nullptr;
};

}  // namespace leapp::warp_runtime
