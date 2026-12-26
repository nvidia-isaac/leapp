// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "leapp/runtime.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#ifdef LEAPP_TEST_CUDA
#include <cuda_runtime_api.h>
#endif

namespace {
void Check(bool condition, const char* expression, int line) {
  if (!condition) {
    std::cerr << "line " << line << ": " << expression << "\n";
    std::abort();
  }
}

#define CHECK(value) Check((value), #value, __LINE__)

void Ok(lrt::Status status) {
  if (!status.ok()) {
    std::cerr << status.phase() << ": " << status.message() << "\n";
    std::abort();
  }
}

lrt::EngineKind TestEngine() {
  const char* engine = std::getenv("LEAPP_TEST_ENGINE");
  return engine && std::string_view(engine) == "triton"
      ? lrt::EngineKind::kTriton : lrt::EngineKind::kNative;
}

// Keep these CUDA tests independent of TensorRT and its engine cache.
void UseCudaProvider(lrt::SessionOptions& options) {
  options.options["ort.execution_provider"] = "cuda";
}

lrt::Session Open(const std::filesystem::path& fixtures,
                    std::string_view name, bool cuda = false,
                    std::optional<lrt::MemoryLocation> output_location = std::nullopt) {
  lrt::Bundle bundle;
  Ok(lrt::Bundle::Open(fixtures / (std::string(name) + ".yaml"), &bundle));
  lrt::Session runtime;
  lrt::SessionOptions options;
  options.engine = TestEngine();
  options.output_location = output_location;
  options.device =
      cuda ? lrt::ExecutionDevice::kCuda : lrt::ExecutionDevice::kCpu;
  if (cuda) {
    UseCudaProvider(options);
  }
  Ok(lrt::Session::Open(bundle, options, &runtime));
  return runtime;
}

DLTensor Cpu(std::span<const float> data, int64_t* shape) {
  return {const_cast<float*>(data.data()), {kDLCPU, 0}, 1,
          {kDLFloat, 32, 1}, shape, nullptr, 0};
}

lrt::ManagedTensor Step(lrt::Session& session, float value = 1,
                        bool cuda = false) {
  const std::array<float, 4> input = {value, value, value, value};
  int64_t shape = 4;
  auto descriptor = Cpu(input, &shape);
#ifdef LEAPP_TEST_CUDA
  void* device = nullptr;
  if (cuda) {
    CHECK(cudaMalloc(&device, sizeof(input)) == cudaSuccess);
    CHECK(cudaMemcpy(device, input.data(), sizeof(input),
                     cudaMemcpyHostToDevice) == cudaSuccess);
    descriptor.data = device;
    descriptor.device = {kDLCUDA, 0};
  }
#else
  CHECK(!cuda && "CUDA tests were not enabled at build time");
#endif
  lrt::RunResult result;
  Ok(session.Run(
      {{"accumulator/observation", &descriptor}},
      &result));
#ifdef LEAPP_TEST_CUDA
  if (cuda) {
    CHECK(cudaFree(device) == cudaSuccess);
  }
#endif
  CHECK(result.names() == std::vector<std::string_view>{"accumulator/next"});
  lrt::ManagedTensor tensor;
  Ok(result.GetTensor("accumulator/next", &tensor));
  return tensor;
}

std::vector<float> Values(const lrt::ManagedTensor& tensor) {
  const auto& t = tensor->dl_tensor;
  CHECK(t.dtype.code == kDLFloat && t.dtype.bits == 32 && t.dtype.lanes == 1);
  size_t size = 1;
  for (int i = 0; i < t.ndim; ++i) size *= t.shape[i];
  std::vector<float> result(size);
  if (size != 0) {
    auto* data = static_cast<const std::byte*>(t.data) + t.byte_offset;
    if (t.device.device_type == kDLCUDA) {
#ifdef LEAPP_TEST_CUDA
      CHECK(cudaMemcpy(result.data(), data, size * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
#else
      CHECK(false && "CUDA tests were not enabled at build time");
#endif
    } else {
      std::memcpy(result.data(), data, size * sizeof(float));
    }
  }
  return result;
}

void Expect(const lrt::ManagedTensor& tensor, float value) {
  CHECK(Values(tensor) == std::vector<float>(4, value));
}

void StringPacking(const std::filesystem::path& fixtures) {
  auto session = Open(fixtures, "text");
  lrt::ManagedTensor packed;
  Ok(lrt::PackString(session.bundle(), "text/input", "é", &packed));
  lrt::RunResult result;
  Ok(session.Run({{"text/input", &packed->dl_tensor}}, &result));
  lrt::ManagedTensor output;
  Ok(result.GetTensor("text/output", &output));
  CHECK(std::memcmp(output->dl_tensor.data, packed->dl_tensor.data, 13) == 0);
}

void OutputBuffers(const std::filesystem::path& fixtures) {
  auto session = Open(fixtures, "feedback");
  auto first = Step(session);
  const std::array<float, 4> input = {1, 1, 1, 1};
  std::array<float, 6> output{};
  int64_t shape = 4;
  auto source = Cpu(input, &shape);
  auto target = Cpu(output, &shape);
  target.byte_offset = sizeof(float);
  lrt::RunResult result;
  Ok(session.Run({{"accumulator/observation", &source}}, &result,
                 {{"accumulator/next", &target}}));
  CHECK(result.names().empty());
  CHECK((output == std::array<float, 6>{0, 2, 2, 2, 2, 0}));
  output.fill(99);
  // A rejected submission must not update feedback or the output buffer.
  CHECK(!session.Run({{"accumulator/observation", &source}}, &result,
                     {{"accumulator/next", &target}}, {.synchronize = false}).ok());
  CHECK(output[1] == 99);
  Expect(Step(session), 3);
  Expect(first, 1);
  target.dtype.code = kDLInt;
  CHECK(session
            .Run({{"accumulator/observation", &source}}, &result,
                 {{"accumulator/next", &target}})
            .code() == lrt::ErrorCode::kInvalidArgument);
  CHECK(result.names().empty());
  lrt::Bundle bundle;
  Ok(lrt::Bundle::Open(fixtures / "feedback.yaml", &bundle));
  lrt::SessionOptions options;
  options.engine = static_cast<lrt::EngineKind>(-1);
  CHECK(lrt::Session::Open(bundle, options, &session).code() ==
        lrt::ErrorCode::kInvalidArgument);
  Expect(Step(session), 4);
}

void DefaultEngine(const std::filesystem::path& fixtures, bool cuda) {
  lrt::Bundle bundle;
  Ok(lrt::Bundle::Open(fixtures / "feedback.yaml", &bundle));
  lrt::SessionOptions options;
#ifdef LEAPP_TEST_CUDA
  cudaStream_t stream = nullptr;
#endif
  if (cuda) {
    options.device = lrt::ExecutionDevice::kCuda;
    UseCudaProvider(options);
#ifdef LEAPP_TEST_CUDA
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    options.cuda_streams[0] = stream;
#endif
  } else {
    // Native validation rejects the per-thread sentinel before loading CUDA,
    // even for CPU execution. This catches a dropped option in the C++ bridge.
    options.cuda_streams[0] = reinterpret_cast<CUstream_st*>(2);
    lrt::Session invalid;
    auto status = lrt::Session::Open(bundle, options, &invalid);
    CHECK(status.code() == lrt::ErrorCode::kInvalidArgument);
    CHECK(status.message().find("cudaStreamPerThread") != std::string::npos);
    options.cuda_streams.clear();
  }
  lrt::Session session;
  Ok(lrt::Session::Open(bundle, options, &session));
  Expect(Step(session, 1, cuda), 1);
  lrt::Session peer;
  Ok(session.NewSession(&peer));
  Ok(session.Close());
  Expect(Step(peer, 1, cuda), 1);
  Ok(peer.Close());
#ifdef LEAPP_TEST_CUDA
  if (cuda) {
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
    CHECK(cudaStreamDestroy(stream) == cudaSuccess);
  }
#endif
}

void FeedbackAndLifetimes(const std::filesystem::path& fixtures) {
  auto runtime = Open(fixtures, "feedback");
  lrt::Session session;
  Ok(runtime.NewSession(&session));
  CHECK(!runtime.NewSession(&session).ok());
  auto first = Step(session);
  std::span<const float> borrowed(static_cast<const float*>(first->dl_tensor.data), 4);
  CHECK(borrowed[0] == 1);
  static_cast<float*>(first->dl_tensor.data)[0] = 99;
  Expect(Step(session), 2);
  CHECK(Values(first)[0] == 99);
  // SetFeedback copies the value the next run reads.
  std::array<float, 4> state = {10, 10, 10, 10};
  int64_t shape = 4;
  Ok(session.SetFeedback("accumulator/state", Cpu(state, &shape)));
  state.fill(99);
  Expect(Step(session), 11);
  CHECK(session.SetFeedback("accumulator/observation", Cpu(state, &shape))
            .code() == lrt::ErrorCode::kNotFound);
  Ok(session.Reset());
  Ok(session.Warmup());
  Expect(Step(session), 1);
  Ok(runtime.Close());
  Ok(runtime.Close());
  CHECK(runtime.bundle().model_names().front() == "accumulator");
  Expect(Step(session), 2);
  lrt::Session fresh;
  Ok(session.NewSession(&fresh));
  Expect(Step(fresh), 1);
  Ok(session.Close());
  CHECK(!session.Reset().ok());
  CHECK(!session.SetFeedback("accumulator/state", Cpu(state, &shape)).ok());
  CHECK(!session.Warmup().ok());
  Expect(Step(fresh), 2);
  lrt::Session closed;
  CHECK(!runtime.NewSession(&closed).ok());
  auto shared = std::move(first);
  runtime = {};
  session = {};
  CHECK(Values(shared)[0] == 99);
  CHECK(borrowed[0] == 99);

  // Destruction alone leaves a retained session usable.
  auto other = Open(fixtures, "feedback");
  Ok(other.NewSession(&session));
  other = {};
  Expect(Step(session), 1);
}

void InvalidInputs(const std::filesystem::path& fixtures) {
  auto runtime = Open(fixtures, "dynamic");
  lrt::Session session;
  Ok(runtime.NewSession(&session));
  const std::array<float, 4> data = {1, 2, 3, 4};
  lrt::RunResult result;
  int64_t shape = 4;
  auto view = Cpu(data, &shape);
  Ok(session.Run({{"dynamic/input", &view}}, &result));
  lrt::ManagedTensor retained;
  Ok(result.GetTensor("dynamic/output", &retained));
  const auto original = retained->dl_tensor.data;

  for (int scenario = 0; scenario < 7; ++scenario) {
    auto invalid = view;
    int64_t bad_shape = -1;
    int64_t bad_stride = 2;
    std::string name = "dynamic/input";
    switch (scenario) {
      case 0:
        invalid.strides = &bad_stride;
        break;
      case 1:
        invalid.shape = &bad_shape;
        break;
      case 2:
        invalid.data = nullptr;
        break;
      case 3:
        invalid.dtype.code = 255;
        break;
      case 4:
        invalid.device.device_id = 1;
        break;
      case 5:
        name = "missing/input";
        break;
      case 6:
        name = std::string(1, '\xff');
        break;
    }
    auto status = session.Run({{name, &invalid}}, &result);
    CHECK(!status.ok());
    lrt::ManagedTensor preserved;
    Ok(result.GetTensor("dynamic/output", &preserved));
    CHECK(preserved->dl_tensor.data == original);
  }
  CHECK(
      !session
           .Run({{"dynamic/input", &view}, {"dynamic/input", &view}}, &result)
           .ok());
  CHECK(!session.Run({}, &result).ok());
  CHECK(!result.GetTensor("missing", &retained).ok());
  CHECK(retained->dl_tensor.data == original);
  lrt::SessionOptions options;
  options.engine = TestEngine();
  options.output_overrides.emplace("missing", lrt::MemoryLocation{});
  lrt::Session invalid_session;
  CHECK(!lrt::Session::Open(session.bundle(), options, &invalid_session).ok());
  Ok(session.Run({{"dynamic/input", &retained->dl_tensor}}, &result));
  lrt::ManagedTensor reused;
  Ok(result.GetTensor("dynamic/output", &reused));
  CHECK(Values(reused) == std::vector<float>(data.begin(), data.end()));
  const std::span<const float> empty;
  int64_t empty_shape = 0;
  auto empty_descriptor = Cpu(empty, &empty_shape);
  Ok(session.Run({{"dynamic/input", &empty_descriptor}},
                 &result));
  Ok(result.GetTensor("dynamic/output", &reused));
  CHECK(reused->dl_tensor.shape[0] == 0);
  CHECK(Values(reused).empty());
}

void ConcurrentSessions(const std::filesystem::path& fixtures) {
  auto runtime = Open(fixtures, "feedback");
  lrt::Session session;
  Ok(runtime.NewSession(&session));
  std::vector<float> values(12);
  std::vector<std::thread> threads;
  for (size_t i = 0; i < values.size(); ++i) {
    threads.emplace_back([&, i] { values[i] = Values(Step(session))[0]; });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  std::sort(values.begin(), values.end());
  for (size_t i = 0; i < values.size(); ++i) {
    CHECK(values[i] == i + 1);
  }
  threads.clear();
  for (int i = 0; i < 4; ++i) {
    threads.emplace_back([&] {
      lrt::Session independent;
      Ok(runtime.NewSession(&independent));
      Expect(Step(independent), 1);
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }

  std::atomic<bool> started = false;
  std::thread worker([&] {
    const std::array<float, 4> data = {1, 1, 1, 1};
    int64_t shape = 4;
    auto descriptor = Cpu(data, &shape);
    started = true;
    for (int i = 0; i < 50; ++i) {
      lrt::RunResult result;
      auto status = session.Run({{"accumulator/observation",
                                  &descriptor}},
                                &result);
      if (!status.ok()) {
        CHECK(status.code() == lrt::ErrorCode::kInvalidArgument);
        return;
      }
    }
  });
  while (!started) {
    std::this_thread::yield();
  }
  Ok(session.Close());
  worker.join();
  Expect(Step(runtime), 1);
}

#ifdef LEAPP_TEST_CUDA
// Optional native TensorRT fixture. Capture fails if either model waits.
void TensorRTCapture(const std::filesystem::path& fixtures) {
  cudaStream_t stream;
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
  lrt::Bundle bundle;
  Ok(lrt::Bundle::Open(fixtures / "policy.yaml", &bundle));
  lrt::SessionOptions options;
  options.device = lrt::ExecutionDevice::kCuda;
  options.cuda_streams[0] = stream;
  lrt::Session session;
  Ok(lrt::Session::Open(bundle, options, &session));

  int64_t shape = 4;
  constexpr size_t bytes = 4 * sizeof(float);
  auto allocate = [&] {
    DLTensor t{nullptr, {kDLCUDA, 0}, 1, {kDLFloat, 32, 1}, &shape, nullptr, 0};
    CHECK(cudaMalloc(&t.data, bytes) == cudaSuccess);
    CHECK(cudaMemsetAsync(t.data, 0, bytes, stream) == cudaSuccess);
    return t;
  };
  auto input = allocate(), bias = allocate(), output = allocate();
  const lrt::NamedTensor inputs[] = {{"preprocess/observation", &input},
                                    {"policy/bias", &bias}};
  const lrt::NamedTensor outputs[] = {{"policy/action", &output}};
  lrt::RunResult result;
  CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
  Ok(session.Run(inputs, &result, outputs));
  CHECK(cudaStreamQuery(stream) == cudaSuccess);

  cudaGraph_t graph;
  cudaGraphExec_t executable;
  CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
  const auto status = session.Run(inputs, &result, outputs, {.synchronize = false});
  CHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
  Ok(status);
  CHECK(cudaGraphInstantiate(&executable, graph, 0) == cudaSuccess);
  for (float value : {2.f, 7.f}) {
    std::array<float, 4> data{value, value, value, value};
    CHECK(cudaMemcpyAsync(input.data, data.data(), bytes, cudaMemcpyHostToDevice,
                          stream) == cudaSuccess);
    CHECK(cudaGraphLaunch(executable, stream) == cudaSuccess);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
    CHECK(cudaMemcpy(data.data(), output.data, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    for (size_t i = 0; i < data.size(); ++i) {
      CHECK(data[i] == (value + 1) * (i + 2));
    }
  }
  CHECK(cudaGraphExecDestroy(executable) == cudaSuccess);
  CHECK(cudaGraphDestroy(graph) == cudaSuccess);
  Ok(session.Close());
  for (auto t : {input, bias, output}) CHECK(cudaFree(t.data) == cudaSuccess);
  CHECK(cudaStreamDestroy(stream) == cudaSuccess);
}

void CudaBuffers(const std::filesystem::path& fixtures) {
  const std::array<float, 4> data = {1, 2, 3, 4};
  void* device = nullptr;
  void* pinned = nullptr;
  CHECK(cudaMalloc(&device, sizeof(data)) == cudaSuccess);
  CHECK(cudaMallocHost(&pinned, sizeof(data)) == cudaSuccess);
  std::memcpy(pinned, data.data(), sizeof(data));
  CHECK(cudaMemcpy(device, data.data(), sizeof(data), cudaMemcpyHostToDevice) ==
        cudaSuccess);
  CHECK(cudaDeviceSynchronize() == cudaSuccess);
  lrt::ManagedTensor retained;
  for (const auto& output_location :
       std::array<std::optional<lrt::MemoryLocation>, 4>{
           std::nullopt, lrt::MemoryLocation{lrt::MemoryType::kCpu, 0},
           lrt::MemoryLocation{lrt::MemoryType::kPinnedCpu, 0},
           lrt::MemoryLocation{lrt::MemoryType::kCuda, 0}}) {
    const auto output_type = output_location.value_or(
        lrt::MemoryLocation{lrt::MemoryType::kCuda, 0}).type;
    auto session = Open(fixtures, "dynamic", true, output_location);
    for (auto input_type :
         {lrt::MemoryType::kCpu, lrt::MemoryType::kPinnedCpu,
          lrt::MemoryType::kCuda}) {
      if (TestEngine() == lrt::EngineKind::kNative &&
          input_type != lrt::MemoryType::kCuda) {
        continue;
      }
      const void* input = input_type == lrt::MemoryType::kCpu ? data.data()
                          : input_type == lrt::MemoryType::kPinnedCpu ? pinned
                                                                        : device;
      int64_t shape = 4;
      const auto device_type = input_type == lrt::MemoryType::kCpu ? kDLCPU :
          input_type == lrt::MemoryType::kPinnedCpu ? kDLCUDAHost : kDLCUDA;
      DLTensor view{const_cast<void*>(input), {device_type, 0}, 1,
                    {kDLFloat, 32, 1}, &shape, nullptr, 0};
      lrt::RunResult result;
      Ok(session.Run({{"dynamic/input", &view}}, &result));
      Ok(result.GetTensor("dynamic/output", &retained));
      const auto expected_device = output_type == lrt::MemoryType::kCpu ? kDLCPU :
          output_type == lrt::MemoryType::kPinnedCpu ? kDLCUDAHost : kDLCUDA;
      CHECK(retained->dl_tensor.device.device_type == expected_device);
      CHECK(Values(retained) == std::vector<float>(data.begin(), data.end()));
    }
  }
  CHECK(cudaFree(device) == cudaSuccess);
  CHECK(cudaFreeHost(pinned) == cudaSuccess);
  CHECK(Values(retained) == std::vector<float>(data.begin(), data.end()));
}
#endif

}  // namespace

int main(int argc, char** argv) {
  static_assert(!std::is_copy_constructible_v<lrt::Session>);
  static_assert(!std::is_copy_constructible_v<lrt::ManagedTensor>);
  CHECK(argc == 3);
  const std::filesystem::path fixtures = argv[1];
  StringPacking(fixtures);
  DefaultEngine(fixtures, false);
  OutputBuffers(fixtures);
  FeedbackAndLifetimes(fixtures);
  InvalidInputs(fixtures);
  ConcurrentSessions(fixtures);
  if (std::string_view(argv[2]) == "ON") {
#ifdef LEAPP_TEST_CUDA
    DefaultEngine(fixtures, true);
    CudaBuffers(fixtures);
    if (const char* trt = std::getenv("LEAPP_TENSORRT_FIXTURES");
        trt && TestEngine() == lrt::EngineKind::kNative) {
      TensorRTCapture(trt);
    }
#else
    CHECK(false && "CUDA tests were not enabled at build time");
#endif
  }
  std::cout << "C++ binding integration checks passed\n";
}
