// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <iostream>
#include <memory>
#include <span>
#include <string_view>

#ifdef LEAPP_TEST_CUDA
#include <cuda_runtime_api.h>
#endif

#include "leapp/runtime.h"

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3 && argc != 5) {
    return 2;
  }
  lrt::Bundle bundle;
  auto status = lrt::Bundle::Open(argv[1], &bundle);
  if (!status.ok()) {
    std::cerr << status.message() << "\n";
    return 1;
  }
  const auto* ports = bundle.model_io("accumulator");
  if (ports == nullptr || ports->inputs.empty() || ports->outputs.empty()) {
    return 1;
  }
  lrt::SessionOptions options;
  if (argc >= 3) {
    const std::string_view engine(argv[2]);
    if (engine != "native" && engine != "triton") {
      return 2;
    }
    options.engine = engine == "triton" ? lrt::EngineKind::kTriton : lrt::EngineKind::kNative;
  }
  if (argc == 5) {
    if (std::string_view(argv[3]) != "--onnx-tensorrt") {
      return 2;
    }
#ifndef LEAPP_TEST_CUDA
    std::cerr << "Rebuild the consumer with -DLEAPP_TEST_CUDA=ON for --onnx-tensorrt\n";
    return 2;
#else
    options.device = lrt::ExecutionDevice::kCuda;
    options.output_location = lrt::MemoryLocation{lrt::MemoryType::kCpu, 0};
    options.node_options["accumulator"] = {
        {"ort.execution_provider", "tensorrt"},
        {"ort.tensorrt.trt_engine_cache_enable", "1"},
        {"ort.tensorrt.trt_engine_cache_path", argv[4]},
        {"ort.tensorrt.trt_builder_optimization_level", "0"}};
#endif
  }
  lrt::Session session;
  status = lrt::Session::Open(bundle, options, &session);
  if (!status.ok()) {
    std::cerr << status.message() << "\n";
    return 1;
  }
  std::array<float, 4> input = {1, 2, 3, 4};
  int64_t shape = 4;
  DLTensor descriptor{input.data(), {kDLCPU, 0}, 1,
                      {kDLFloat, 32, 1}, &shape, nullptr, 0};
#ifdef LEAPP_TEST_CUDA
  std::unique_ptr<void, decltype(&cudaFree)> device_input(nullptr, cudaFree);
  if (options.device == lrt::ExecutionDevice::kCuda) {
    void* data = nullptr;
    auto error = cudaMalloc(&data, sizeof(input));
    if (error == cudaSuccess) {
      device_input.reset(data);
      error = cudaMemcpy(data, input.data(), sizeof(input), cudaMemcpyHostToDevice);
    }
    if (error != cudaSuccess) {
      std::cerr << cudaGetErrorString(error) << "\n";
      return 1;
    }
    descriptor.data = device_input.get();
    descriptor.device = {kDLCUDA, 0};
  }
#endif
  lrt::RunResult result;
  status = session.Run(
      {{"accumulator/observation", &descriptor}},
      &result);
  if (!status.ok()) {
    std::cerr << status.message() << "\n";
    return 1;
  }
  lrt::ManagedTensor output;
  status = result.GetTensor("accumulator/next", &output);
  if (!status.ok()) {
    return 1;
  }
  const auto& tensor = output->dl_tensor;
  if (tensor.device.device_type != kDLCPU || tensor.ndim != 1 || tensor.shape[0] != shape) {
    return 1;
  }
  std::span<const float> values(static_cast<const float*>(tensor.data), input.size());
  if (!std::ranges::equal(values, input)) {
    return 1;
  }
  status = session.Close();
  if (!status.ok() || !std::ranges::equal(values, input)) {
    return 1;
  }
  std::cout << "Installed SDK consumer passed\n";
}
