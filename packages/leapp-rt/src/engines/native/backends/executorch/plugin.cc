// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifdef LEAPP_EXECUTORCH_CUDA
#include <cuda_runtime_api.h>
#include <executorch/extension/cuda/caller_stream.h>
#include <executorch/extension/cuda/device_guard.h>
#endif
#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/extension/data_loader/mmap_data_loader.h>
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor_ptr.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "leapp/native/export.h"

namespace {
namespace native = lrt::native;
namespace et = executorch::runtime;
namespace ext = executorch::extension;
using Module = ext::Module;
using Tensor = executorch::aten::Tensor;
using ScalarType = executorch::aten::ScalarType;
using Device = executorch::aten::Device;

[[noreturn]] void fail(const std::string& message,
                       lrt::ErrorCode code = lrt::ErrorCode::kInvalidArgument) {
  throw native::BackendError({code, "executorch", message});
}

void check(et::Error error, const char* operation) {
  if (error != et::Error::Ok) {
    fail(std::string(operation) + " failed (ExecuTorch error " +
         std::to_string(static_cast<unsigned>(error)) + ")");
  }
}

#ifdef LEAPP_EXECUTORCH_CUDA
void check(cudaError_t error, const char* operation) {
  if (error != cudaSuccess) {
    fail(std::string(operation) + ": " + cudaGetErrorString(error),
         lrt::ErrorCode::kInternal);
  }
}
#endif

template <typename T>
T take(et::Result<T> result, const char* operation) {
  check(result.error(), operation);
  return std::move(*result);
}

ScalarType scalar_type(lrt::DataType type) {
  switch (type) {
    case lrt::DataType::kFloat16:
      return ScalarType::Half;
    case lrt::DataType::kFloat32:
      return ScalarType::Float;
    case lrt::DataType::kFloat64:
      return ScalarType::Double;
    case lrt::DataType::kBfloat16:
      return ScalarType::BFloat16;
    case lrt::DataType::kInt8:
      return ScalarType::Char;
    case lrt::DataType::kUint8:
      return ScalarType::Byte;
    case lrt::DataType::kInt16:
      return ScalarType::Short;
    case lrt::DataType::kInt32:
      return ScalarType::Int;
    case lrt::DataType::kInt64:
      return ScalarType::Long;
    case lrt::DataType::kBool:
      return ScalarType::Bool;
    case lrt::DataType::kUint16:
      return ScalarType::UInt16;
    case lrt::DataType::kUint32:
      return ScalarType::UInt32;
    case lrt::DataType::kUint64:
      return ScalarType::UInt64;
  }
  fail("unsupported tensor dtype");
}

// SDK calls may run on different threads. Restore the calling thread's
// device and stream, even if execution failed after enqueuing a copy.
#ifdef LEAPP_EXECUTORCH_CUDA
struct Execution {
  explicit Execution(cudaStream_t stream) : stream(stream) {
    if (stream) {
      guard.emplace(
          take(ext::cuda::CUDAGuard::create(0), "select CUDA device"));
      caller.emplace(stream);
    }
  }

  ~Execution() {
    if (stream) {
      cudaStreamSynchronize(stream);
    }
  }

  void finish() {
    if (stream) {
      check(cudaStreamSynchronize(stream), "wait for ExecuTorch");
    }
    stream = nullptr;
  }

  cudaStream_t stream;
  std::optional<ext::cuda::CUDAGuard> guard;
  std::optional<ext::cuda::CallerStreamGuard> caller;
};
#endif

struct Port {
  native::PortSpec spec;
  Device device;
  std::vector<int32_t> capacity;
  bool planned;
};

void validate(const Port& port, const Tensor& tensor) {
  if (tensor.scalar_type() != scalar_type(port.spec.dtype) ||
      static_cast<size_t>(tensor.dim()) != port.spec.shape.size() ||
      tensor.device() != port.device) {
    fail("tensor dtype, rank or device differs from bundle port " +
         port.spec.name);
  }
  for (size_t i = 0; i < port.spec.shape.size(); ++i) {
    if (port.spec.shape[i] >= 0 && tensor.size(i) != port.spec.shape[i]) {
      fail("tensor shape differs from bundle port " + port.spec.name);
    }
    if (tensor.dim_order()[i] != i) {
      fail("ExecuTorch tensor is not contiguous at port " + port.spec.name);
    }
  }
}

std::vector<Port> ports(std::span<const native::PortSpec> specs,
                        const et::MethodMeta& meta, bool inputs, int device) {
  const auto count = inputs ? meta.num_inputs() : meta.num_outputs();
  if (count != specs.size()) {
    fail("artifact tensor count differs from bundle");
  }
  std::vector<Port> result;
  for (size_t i = 0; i < count; ++i) {
    const auto info =
        take(inputs ? meta.input_tensor_meta(i) : meta.output_tensor_meta(i),
             "read tensor metadata");
    if (info.scalar_type() != scalar_type(specs[i].dtype) ||
        info.sizes().size() != specs[i].shape.size()) {
      fail("artifact dtype or rank differs from port " + specs[i].name);
    }
    for (size_t j = 0; j < specs[i].shape.size(); ++j) {
      if (specs[i].shape[j] >= 0 && specs[i].shape[j] != info.sizes()[j]) {
        fail("artifact shape differs from port " + specs[i].name);
      }
      if (info.dim_order()[j] != j) {
        fail("non-contiguous ExecuTorch ports are unsupported",
             lrt::ErrorCode::kUnsupported);
      }
    }
    if (!info.device().is_cpu() &&
        (device != 0 || info.device().index() != 0)) {
      fail("CUDA ExecuTorch artifacts require execution on cuda:0",
           lrt::ErrorCode::kUnsupported);
    }
    result.push_back({specs[i],
                      info.device(),
                      {info.sizes().begin(), info.sizes().end()},
                      info.is_memory_planned()});
  }
  return result;
}

ext::TensorPtr allocate(std::vector<int32_t> sizes, ScalarType type,
                        Device device) {
  size_t bytes = executorch::runtime::elementSize(type);
  for (const auto size : sizes) {
    if (size < 0 ||
        (size && bytes > std::numeric_limits<size_t>::max() / size)) {
      fail("invalid tensor capacity");
    }
    bytes *= size;
  }
  void* memory = nullptr;
  if (device.is_cpu()) {
    memory = std::malloc(std::max<size_t>(bytes, 1));
    if (!memory) {
      throw std::bad_alloc();
    }
  } else {
#ifdef LEAPP_EXECUTORCH_CUDA
    check(cudaMalloc(&memory, std::max<size_t>(bytes, 1)),
          "allocate tensor scratch");
#else
    fail("ExecuTorch plugin built without CUDA", lrt::ErrorCode::kUnsupported);
#endif
  }
  return ext::make_tensor_ptr(
      std::move(sizes), memory, type, device,
      executorch::aten::TensorShapeDynamism::DYNAMIC_BOUND,
      [device](void* pointer) {
        if (device.is_cpu()) {
          std::free(pointer);
        } else {
#ifdef LEAPP_EXECUTORCH_CUDA
          auto guard = ext::cuda::CUDAGuard::create(device.index());
          cudaFree(pointer);
#endif
        }
      });
}

et::FreeableBuffer map_file(std::string_view path) {
  using Loader = ext::MmapDataLoader;
  auto loader = take(
      Loader::from(std::string(path).c_str(), Loader::MlockConfig::NoMlock),
      "open artifact");
  return take(loader.load(0, take(loader.size(), "read artifact size"), {}),
              "map artifact");
}

// Keep program and optional weights alive across peers. Construct each Module
// from loaders: ExecuTorch 1.6 skips external named data with its
// shared-Program constructor.
struct Shared {
  explicit Shared(et::FreeableBuffer bytes) : program(std::move(bytes)) {}

  et::FreeableBuffer program;
  std::optional<et::FreeableBuffer> weights;
  std::vector<Port> inputs;
  std::vector<Port> outputs;
  int device;
  void* caller_stream;

  std::unique_ptr<Module> module() const {
    auto loader = [](const et::FreeableBuffer& buffer) {
      return std::make_unique<ext::BufferDataLoader>(buffer.data(),
                                                     buffer.size());
    };
    return std::make_unique<Module>(loader(program), nullptr, nullptr, nullptr,
                                    weights ? loader(*weights) : nullptr);
  }
};

class Plugin final : public native::BackendPlugin {
 public:
  explicit Plugin(std::shared_ptr<const Shared> shared)
      : shared_(std::move(shared)), module_(shared_->module()) {
#ifdef LEAPP_EXECUTORCH_CUDA
    if (shared_->device >= 0) {
      stream_ = shared_->caller_stream
                    ? static_cast<cudaStream_t>(shared_->caller_stream)
                    : cudaStreamPerThread;
    }
    Execution execution(stream_);
#endif
    check(module_->load_method("forward"), "load forward");
#ifdef LEAPP_EXECUTORCH_CUDA
    execution.finish();
#endif
    for (size_t i = 0; i < shared_->outputs.size(); ++i) {
      const auto& port = shared_->outputs[i];
      if (!port.planned) {
        auto tensor =
            allocate(port.capacity, scalar_type(port.spec.dtype), port.device);
        check(module_->set_output("forward", *tensor, i),
              "bind unplanned output");
        output_storage_.push_back(std::move(tensor));
      }
    }
  }

  ~Plugin() override {
#ifdef LEAPP_EXECUTORCH_CUDA
    if (stream_) {
      auto guard = ext::cuda::CUDAGuard::create(0);
      module_.reset();
    }
#endif
  }

  lrt::Status new_session(
      std::unique_ptr<native::BackendPlugin>* peer) const override {
    *peer = std::make_unique<Plugin>(shared_);
    return {};
  }

  bool can_prepare() const noexcept override { return true; }

  // All execution uses private input scratch. Accept unaligned invocation
  // buffers directly so the engine need not stage a second copy.
  size_t input_alignment() const noexcept override { return 1; }

  bool is_prepared() const noexcept override { return prepared_; }

  lrt::Status prepare(std::span<const native::BorrowedTensor> inputs,
                      std::span<const native::WritableTensor>) override {
    prepare_inputs(inputs);
    prepared_shapes_.reserve(inputs.size());
    for (const auto& input : inputs) {
      prepared_shapes_.emplace_back(input.shape().begin(), input.shape().end());
      auto descriptor = input.descriptor();
      descriptor.shape = prepared_shapes_.back().data();
      descriptor.strides = nullptr;
      prepared_inputs_.emplace_back(descriptor);
    }
    prepared_ = true;
    return {};
  }

  std::optional<DLDevice> output_location(
      size_t position) const noexcept override {
    const auto device = shared_->outputs[position].device;
    return DLDevice{device.is_cpu() ? kDLCPU : kDLCUDA, device.index()};
  }

  lrt::Status run(std::span<const native::NamedTensor> inputs,
                  std::span<const native::InputRoute> routes,
                  std::span<const native::OutputBinding> outputs) override {
    auto bound = prepared_inputs_;
    for (const auto& route : routes) {
      bound.at(route.position) = inputs[route.boundary].tensor;
    }
    execute(bound, outputs);
    return {};
  }

  std::optional<native::BorrowedTensor> forwarded_output(
      size_t position) const noexcept override {
    if (position >= descriptors_.size() || supplied_[position]) {
      return std::nullopt;
    }
    return native::BorrowedTensor(descriptors_[position]);
  }

  void release_outputs() noexcept override {
    descriptors_.clear();
    shapes_.clear();
    completed_.clear();
  }

  lrt::Status run_dynamic(std::span<const native::BorrowedTensor> inputs,
                          std::span<const native::OutputBinding> outputs,
                          native::Transfers&,
                          native::DynamicOutputs* result) override {
    prepare_inputs(inputs);
    execute(inputs, outputs);
    *result = native::DynamicOutputs(shared_->outputs.size());
    return {};
  }

 private:
  void prepare_inputs(std::span<const native::BorrowedTensor> inputs) {
    if (inputs.size() != shared_->inputs.size()) {
      fail("input count mismatch");
    }
#ifdef LEAPP_EXECUTORCH_CUDA
    std::optional<ext::cuda::CUDAGuard> guard;
    if (stream_) {
      guard.emplace(
          take(ext::cuda::CUDAGuard::create(0), "select CUDA device"));
    }
#endif
    args_.clear();
    scratch_.clear();
    for (size_t i = 0; i < inputs.size(); ++i) {
      const auto& input = inputs[i];
      const auto& port = shared_->inputs[i];
      std::vector<executorch::aten::SizesType> sizes;
      for (const auto dim : input.shape()) {
        if (dim < 0 || dim > port.capacity.at(sizes.size())) {
          fail("input dimension exceeds ExecuTorch capacity");
        }
        sizes.push_back(static_cast<int32_t>(dim));
      }
      auto tensor =
          allocate(std::move(sizes), scalar_type(port.spec.dtype), port.device);
      validate(port, *tensor);
      scratch_.push_back(std::move(tensor));
      args_.emplace_back(*scratch_.back());
    }
  }

  void copy(void* destination, bool destination_cpu, const void* source,
            bool source_cpu, size_t size) {
    if (size == 0) {
      return;
    }
    if (destination_cpu && source_cpu) {
      std::memcpy(destination, source, size);
    } else {
#ifdef LEAPP_EXECUTORCH_CUDA
      check(cudaMemcpyAsync(destination, source, size, cudaMemcpyDefault,
                            stream_),
            "copy tensor");
#else
      fail("ExecuTorch plugin built without CUDA",
           lrt::ErrorCode::kUnsupported);
#endif
    }
  }

  void execute(std::span<const native::BorrowedTensor> inputs,
               std::span<const native::OutputBinding> outputs) {
    release_outputs();
#ifdef LEAPP_EXECUTORCH_CUDA
    Execution execution(stream_);
#endif

    for (size_t i = 0; i < inputs.size(); ++i) {
      if (inputs[i].bytes() != scratch_[i]->nbytes()) {
        fail("input size changed after preparation");
      }
      const bool host = shared_->inputs[i].device.is_cpu();
      copy(scratch_[i]->mutable_data_ptr(), host, inputs[i].data(),
           inputs[i].descriptor().device.device_type != kDLCUDA,
           inputs[i].bytes());
    }
#ifdef LEAPP_EXECUTORCH_CUDA
    if (stream_ && std::ranges::any_of(shared_->inputs, [](const Port& p) {
          return p.device.is_cpu();
        })) {
      check(cudaStreamSynchronize(stream_), "wait for host inputs");
    }
#endif
    completed_ = take(module_->execute("forward", args_), "execute forward");
    if (completed_.size() != shared_->outputs.size()) {
      fail("output count mismatch");
    }
    supplied_.assign(completed_.size(), false);
    shapes_.resize(completed_.size());
    descriptors_.reserve(completed_.size());
    for (size_t i = 0; i < completed_.size(); ++i) {
      if (!completed_[i].isTensor()) {
        fail("ExecuTorch output is not a tensor");
      }
      const auto& tensor = completed_[i].toTensor();
      const auto& port = shared_->outputs[i];
      validate(port, tensor);
      shapes_[i].assign(tensor.sizes().begin(), tensor.sizes().end());
      descriptors_.push_back(DLTensor{
          const_cast<void*>(tensor.const_data_ptr()), *output_location(i),
          static_cast<int32_t>(tensor.dim()), native::dl_type(port.spec.dtype),
          shapes_[i].data(), nullptr, 0});
    }
    for (const auto& output : outputs) {
      const auto i = output.position;
      const auto source = native::BorrowedTensor(descriptors_.at(i));
      if (!std::ranges::equal(source.shape(), output.tensor.shape())) {
        fail("supplied output size mismatch");
      }
      copy(output.tensor.data(),
           output.tensor.descriptor().device.device_type != kDLCUDA,
           source.data(), source.descriptor().device.device_type != kDLCUDA,
           source.bytes());
      supplied_[i] = true;
    }
#ifdef LEAPP_EXECUTORCH_CUDA
    execution.finish();
#endif
  }

  std::shared_ptr<const Shared> shared_;
  std::unique_ptr<Module> module_;
#ifdef LEAPP_EXECUTORCH_CUDA
  cudaStream_t stream_ = nullptr;
#endif
  bool prepared_ = false;
  std::vector<ext::TensorPtr> scratch_;
  std::vector<ext::TensorPtr> output_storage_;
  std::vector<et::EValue> args_;
  std::vector<std::vector<int64_t>> prepared_shapes_;
  std::vector<native::BorrowedTensor> prepared_inputs_;
  std::vector<et::EValue> completed_;
  std::vector<std::vector<int64_t>> shapes_;
  std::vector<DLTensor> descriptors_;
  std::vector<bool> supplied_;
};

lrt::Status load_program(const native::LoadContext& context,
                         et::FreeableBuffer program,
                         std::unique_ptr<native::BackendPlugin>* output) {
#ifndef LEAPP_EXECUTORCH_CUDA
  if (context.device >= 0) {
    fail("ExecuTorch plugin built without CUDA", lrt::ErrorCode::kUnsupported);
  }
#endif
  if (context.device > 0) {
    fail("CUDA ExecuTorch requires cuda:0", lrt::ErrorCode::kUnsupported);
  }
  auto shared = std::make_shared<Shared>(std::move(program));
  shared->device = context.device;
  shared->caller_stream = context.cuda_stream;
  for (const auto& option : context.options) {
    if (option.key == "executorch.data_path") {
      shared->weights.emplace(map_file(option.value));
    }
  }
  auto owner = shared->module();
  const auto meta = take(owner->method_meta("forward"), "inspect forward");
  // A CUDA delegate can have entirely CPU-resident boundary tensors.
  for (size_t i = 0; i < meta.num_backends(); ++i) {
    const std::string backend =
        take(meta.get_backend_name(i), "inspect delegate");
    if (backend == "CudaBackend") {
      if (context.device != 0) {
        fail("CUDA ExecuTorch artifacts require execution on cuda:0",
             lrt::ErrorCode::kUnsupported);
      }
    } else if (backend != "XnnpackBackend") {
      fail("unsupported ExecuTorch delegate " + backend,
           lrt::ErrorCode::kUnsupported);
    }
  }
  shared->inputs = ports(context.inputs, meta, true, context.device);
  shared->outputs = ports(context.outputs, meta, false, context.device);
  *output = std::make_unique<Plugin>(shared);
  return {};
}

// External tensor data and older hosts use the path entry point.
lrt::Status load(const native::LoadContext& context,
                 std::unique_ptr<native::BackendPlugin>* output) {
  return load_program(context, map_file(context.model_path), output);
}

lrt::Status load_bytes(const native::LoadContext& context,
                       std::span<const uint8_t> bytes,
                       std::unique_ptr<native::BackendPlugin>* output) {
  // The host lends bytes until return. BufferDataLoader borrows them for the
  // lifetime of each Module, so keep one verified copy for all peers.
  auto data = std::make_unique_for_overwrite<uint8_t[]>(bytes.size());
  std::memcpy(data.get(), bytes.data(), bytes.size());
  et::FreeableBuffer program(
      data.release(), bytes.size(),
      [](void*, void* ptr, size_t) { delete[] static_cast<uint8_t*>(ptr); });
  return load_program(context, std::move(program), output);
}
}  // namespace

LEAPP_NATIVE_BACKEND(executorch, load)
LEAPP_NATIVE_BACKEND_BYTES(executorch, load_bytes)
