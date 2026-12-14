// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../torch/model.h"

#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

#include <cstdio>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace leapp_torch::native {

namespace {

extern "C" int LEAPP_WARP_ReleaseUnusedRunners() noexcept;

// Destroy after the AOTI package loader, including on failed construction.
struct WarpCleanup {
  ~WarpCleanup() {
    if (LEAPP_WARP_ReleaseUnusedRunners() != 0) {
      std::fprintf(stderr, "LEAPP: failed to release unused Warp runners\n");
    }
  }
};

class AotiModel final : public Model {
 public:
  AotiModel(const std::string& path, at::Device device,
            std::span<const Port> inputs, std::span<const Port> outputs)
      : device_(device),
        num_inputs_(inputs.size()),
        num_outputs_(outputs.size()) {
    const c10::DeviceIndex dev_idx =
        device.is_cuda() ? device.index() : static_cast<c10::DeviceIndex>(-1);
    loader_ = std::make_unique<torch::inductor::AOTIModelPackageLoader>(
        path,
        /*model_name=*/"model",
        /*run_single_threaded=*/false,
        /*num_runners=*/1,
        /*device_index=*/dev_idx);
    const auto metadata = loader_->get_metadata();
    if (const auto it = metadata.find("AOTI_DEVICE_KEY");
        it != metadata.end()) {
      if (it->second == "cuda") {
        TORCH_CHECK(device.is_cuda(),
                    "AOTI package was compiled for CUDA and cannot run on CPU");
      } else if (it->second == "cpu") {
        TORCH_CHECK(!device.is_cuda(),
                    "AOTI package was compiled for CPU and cannot run on CUDA");
      }
    }
    // AOTInductor kernels and built-in custom ops execute on the active CUDA
    // stream guarded by Context::Execution and treat user inputs as read-only.
    plan = {std::vector<InputAccess>(inputs.size(), InputAccess::Borrow),
            /*background_work=*/false};
  }

  std::vector<at::Tensor> forward(
      const std::vector<c10::IValue>& args) override {
    c10::InferenceMode inference;
    TORCH_CHECK(args.size() == num_inputs_, "AOTI input count mismatch");
    std::vector<at::Tensor> tensors;
    tensors.reserve(args.size());
    for (const auto& iv : args) {
      TORCH_CHECK(iv.isTensor(), "AOTI inputs must be tensors");
      const auto& tensor = iv.toTensor();
      TORCH_CHECK(tensor.device() == device_, "AOTI input device mismatch");
      tensors.push_back(tensor);
    }
    void* stream_handle = nullptr;
    if (device_.is_cuda()) {
      stream_handle = c10::cuda::getCurrentCUDAStream(device_.index()).stream();
    }
    auto outputs = loader_->run(tensors, stream_handle);
    TORCH_CHECK(outputs.size() == num_outputs_, "AOTI output count mismatch");
    return outputs;
  }

 private:
  WarpCleanup warp_cleanup_;
  at::Device device_;
  size_t num_inputs_;
  size_t num_outputs_;
  std::unique_ptr<torch::inductor::AOTIModelPackageLoader> loader_;
};

}  // namespace

std::unique_ptr<Model> load_model(const std::string& path, at::Device device,
                                  std::span<const Port> inputs,
                                  std::span<const Port> outputs) {
  static std::mutex loading;
  std::lock_guard lock(loading);
  return std::make_unique<AotiModel>(path, device, inputs, outputs);
}

}  // namespace leapp_torch::native
