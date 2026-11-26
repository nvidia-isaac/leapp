// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Native TensorRT engine backend for bundle nodes with backend `trt`.
//
// Each node deserializes its engine once; peers share it and own an execution
// context, a stream (unless the session supplies one) and their buffers. The
// engine's I/O tensors must match the declared ports by name, direction, dtype
// and rank, which is checked when the session opens.
//
// - Execution uses optimization profile 0, like Triton's TensorRT adapter.
//   Shape inputs and outputs whose shape depends on input values are rejected.
// - Results not written to a supplied destination are lent through
//   forwarded_output() until release_outputs(), without copies.
// - Fixed bindings use the prepared path and bind the engine's buffers
//   directly; misaligned dynamic inputs are staged.
// - With LoadContext::cuda_graph_replay, the first run executes normally and
//   then captures enqueueV3 as a CUDA graph; later runs launch that graph. The
//   engine keeps binding addresses fixed and aligned.

#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "leapp/native/export.h"

namespace leapp_tensorrt {

namespace {

namespace native = lrt::native;
using lrt::DataType;
using lrt::ErrorCode;
using lrt::Status;
using nvinfer1::Dims;
using nvinfer1::TensorIOMode;

// setTensorAddress requires 256-byte aligned I/O addresses.
constexpr size_t kAlignment = 256;

[[noreturn]] void fail(ErrorCode code, const char* phase, std::string message) {
  throw native::BackendError({code, phase, std::move(message)});
}

void cuda(cudaError_t result, const char* what) {
  if (result != cudaSuccess) {
    fail(ErrorCode::kInternal, "cuda",
         std::string(what) + ": " + cudaGetErrorString(result));
  }
}

// TensorRT reports API failures through the logger on the calling thread. It
// keeps the first logger registered in the process, so one is never destroyed.
class Logger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity,
           nvinfer1::AsciiChar const* message) noexcept override {
    if (severity <= Severity::kERROR) {
      try {
        last() = message;
      } catch (...) {
      }
    } else if (severity == Severity::kWARNING) {
      std::fprintf(stderr, "[leapp-rt TensorRT] %s\n", message);
    }
  }

  static std::string take() { return std::exchange(last(), {}); }

  static Logger& instance() {
    static auto* logger = new Logger;
    return *logger;
  }

 private:
  static std::string& last() {
    thread_local std::string value;
    return value;
  }
};

[[noreturn]] void trt_fail(const char* phase, std::string what,
                           ErrorCode code = ErrorCode::kInternal) {
  auto detail = Logger::take();
  if (!detail.empty()) {
    what += ": " + detail;
  }
  fail(code, phase, std::move(what));
}

std::string format(std::span<const int64_t> dims) {
  std::string text = "[";
  for (size_t i = 0; i < dims.size(); ++i) {
    text += (i ? ", " : "") + std::to_string(dims[i]);
  }
  return text + "]";
}

std::span<const int64_t> span(const Dims& dims) {
  return {dims.d, static_cast<size_t>(std::max<int32_t>(dims.nbDims, 0))};
}

Dims dims(std::span<const int64_t> shape) {
  Dims result{};
  if (shape.size() > static_cast<size_t>(Dims::MAX_DIMS)) {
    fail(ErrorCode::kUnsupported, "execute",
         "TensorRT supports at most 8 dimensions");
  }
  result.nbDims = static_cast<int32_t>(shape.size());
  std::copy(shape.begin(), shape.end(), result.d);
  return result;
}

std::optional<DataType> data_type(nvinfer1::DataType type) {
  using T = nvinfer1::DataType;
  switch (type) {
    case T::kFLOAT:
      return DataType::kFloat32;
    case T::kHALF:
      return DataType::kFloat16;
    case T::kBF16:
      return DataType::kBfloat16;
    case T::kINT8:
      return DataType::kInt8;
    case T::kINT32:
      return DataType::kInt32;
    case T::kINT64:
      return DataType::kInt64;
    case T::kBOOL:
      return DataType::kBool;
    case T::kUINT8:
      return DataType::kUint8;
    default:
      return std::nullopt;
  }
}

class DeviceGuard {
 public:
  explicit DeviceGuard(int device) {
    cuda(cudaGetDevice(&previous_), "query CUDA device");
    if (previous_ != device) {
      cuda(cudaSetDevice(device), "select CUDA device");
    }
  }

  ~DeviceGuard() { cudaSetDevice(previous_); }

  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;

 private:
  int previous_ = 0;
};

// Growable device allocation reused across calls; cudaMalloc returns addresses
// aligned beyond kAlignment.
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  ~DeviceBuffer() {
    if (data_) {
      cudaFree(data_);
    }
  }

  void* reserve(size_t bytes) {
    bytes = std::max<size_t>(bytes, 1);
    if (bytes > capacity_) {
      if (data_) {
        cudaFree(data_);
        data_ = nullptr;
        capacity_ = 0;
      }
      cuda(cudaMalloc(&data_, bytes), "allocate TensorRT buffer");
      capacity_ = bytes;
    }
    return data_;
  }

 private:
  void* data_ = nullptr;
  size_t capacity_ = 0;
};

struct Port {
  std::string name;
  DataType dtype;
  std::vector<int64_t> declared;
};

// Immutable after loading and shared by peers.
struct Engine {
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  int device = 0;
  cudaStream_t stream = nullptr;
  std::vector<Port> inputs, outputs;
  // Peers inherit the node's CUDA graph replay selection.
  bool replay = false;

  ~Engine() {
    cudaSetDevice(device);
    engine.reset();
    runtime.reset();
  }
};

std::vector<Port> describe(const nvinfer1::ICudaEngine& engine,
                           std::span<const native::PortSpec> specs,
                           TensorIOMode mode) {
  const char* direction = mode == TensorIOMode::kINPUT ? "input" : "output";
  std::vector<Port> ports;
  for (const auto& spec : specs) {
    const char* name = spec.name.c_str();
    const auto fault = [&](ErrorCode code, const std::string& message) {
      fail(code, "load",
           std::string(direction) + " " + spec.name + ": " + message);
    };
    if (engine.getTensorIOMode(name) != mode) {
      fault(ErrorCode::kInvalidArgument,
            std::string("the TensorRT engine has no ") + direction +
                " with this name");
    }
    const auto type = data_type(engine.getTensorDataType(name));
    if (!type) {
      fault(ErrorCode::kUnsupported, "unsupported TensorRT dtype");
    }
    if (*type != spec.dtype) {
      fault(ErrorCode::kInvalidArgument,
            "the engine dtype differs from the declared dtype");
    }
    if (engine.getTensorFormat(name, 0) != nvinfer1::TensorFormat::kLINEAR) {
      fault(ErrorCode::kUnsupported,
            "vectorized TensorRT I/O formats are unsupported; build the "
            "engine with linear I/O formats");
    }
    const auto shape = engine.getTensorShape(name);
    const auto actual = span(shape);
    bool compatible = actual.size() == spec.shape.size();
    for (size_t i = 0; compatible && i < actual.size(); ++i) {
      compatible =
          actual[i] < 0 || spec.shape[i] < 0 || actual[i] == spec.shape[i];
    }
    if (!compatible) {
      fault(ErrorCode::kInvalidArgument,
            "engine shape " + format(actual) +
                " does not match the declared shape " + format(spec.shape));
    }
    if (mode == TensorIOMode::kINPUT && engine.isShapeInferenceIO(name)) {
      fault(ErrorCode::kUnsupported, "TensorRT shape inputs are unsupported");
    }
    if (engine.getTensorLocation(name) == nvinfer1::TensorLocation::kHOST) {
      fault(ErrorCode::kUnsupported,
            "host-resident engine tensors are unsupported");
    }
    ports.push_back({spec.name, spec.dtype, spec.shape});
  }
  return ports;
}

std::shared_ptr<const Engine> load_engine(const native::LoadContext& context) {
  if (context.device < 0) {
    fail(ErrorCode::kUnsupported, "load",
         "TensorRT engines require CUDA execution");
  }
  auto engine = std::make_shared<Engine>();
  engine->device = context.device;
  engine->stream = static_cast<cudaStream_t>(context.cuda_stream);
  engine->replay = context.cuda_graph_replay;
  DeviceGuard guard(context.device);
  const std::string path(context.model_path);
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    fail(ErrorCode::kNotFound, "load", "open TensorRT engine " + path);
  }
  const std::vector<char> blob((std::istreambuf_iterator<char>(file)), {});
  engine->runtime.reset(nvinfer1::createInferRuntime(Logger::instance()));
  if (!engine->runtime) {
    trt_fail("load", "create the TensorRT runtime");
  }
  engine->engine.reset(
      engine->runtime->deserializeCudaEngine(blob.data(), blob.size()));
  if (!engine->engine) {
    trt_fail("load",
             "deserialize TensorRT engine " + path +
                 "; build it with the loaded TensorRT version on this GPU",
             ErrorCode::kInvalidArgument);
  }
  const auto& trt = *engine->engine;
  const auto declared = context.inputs.size() + context.outputs.size();
  if (static_cast<size_t>(trt.getNbIOTensors()) != declared) {
    std::string names;
    for (int i = 0; i < trt.getNbIOTensors(); ++i) {
      names += std::string(i ? ", " : "") + trt.getIOTensorName(i);
    }
    fail(ErrorCode::kInvalidArgument, "load",
         "TensorRT engine I/O tensors (" + names +
             ") do not match the node's " + std::to_string(declared) +
             " declared ports");
  }
  engine->inputs = describe(trt, context.inputs, TensorIOMode::kINPUT);
  engine->outputs = describe(trt, context.outputs, TensorIOMode::kOUTPUT);
  return engine;
}

// A descriptor with owned shape metadata: a prepared binding, or a result lent
// until release_outputs().
struct Descriptor {
  std::vector<int64_t> shape;
  DLTensor tensor{};
};

size_t volume(std::span<const int64_t> shape) {
  size_t result = 1;
  for (auto dim : shape) {
    result *= static_cast<size_t>(dim);
  }
  return result;
}

class Plugin final : public native::BackendPlugin {
 public:
  explicit Plugin(std::shared_ptr<const Engine> engine)
      : engine_(std::move(engine)),
        staged_(engine_->inputs.size()),
        owned_(engine_->outputs.size()),
        lent_(engine_->outputs.size()) {
    DeviceGuard guard(engine_->device);
    context_.reset(engine_->engine->createExecutionContext());
    if (!context_) {
      trt_fail("load", "create a TensorRT execution context");
    }
    stream_ = engine_->stream;
    if (!stream_) {
      cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
           "create TensorRT stream");
      owned_stream_ = true;
    }
  }

  ~Plugin() override {
    cudaSetDevice(engine_->device);
    if (graph_) {
      cudaGraphExecDestroy(graph_);
    }
    context_.reset();
    if (owned_stream_) {
      cudaStreamDestroy(stream_);
    }
  }

  Status new_session(std::unique_ptr<BackendPlugin>* peer) const override {
    *peer = std::make_unique<Plugin>(engine_);
    return {};
  }

  // The engine is immutable; each peer owns its execution context.
  bool needs_guard() const noexcept override { return false; }

  bool can_prepare() const noexcept override { return true; }

  bool is_prepared() const noexcept override { return prepared_; }

  size_t input_alignment() const noexcept override { return kAlignment; }

  size_t output_alignment() const noexcept override { return kAlignment; }

  Status prepare(std::span<const native::BorrowedTensor> inputs,
                 std::span<const native::WritableTensor> outputs) override {
    fixed_inputs_ = keep(inputs);
    fixed_outputs_ = keep(outputs);
    prepared_ = true;
    return {};
  }

  Status run(std::span<const native::NamedTensor> inputs,
             std::span<const native::InputRoute> routes,
             std::span<const native::OutputBinding> outputs) override {
    std::vector<const DLTensor*> in;
    for (const auto& fixed : fixed_inputs_) {
      in.push_back(&fixed.tensor);
    }
    for (const auto& route : routes) {
      in.at(route.position) = &inputs[route.boundary].tensor.descriptor();
    }
    std::vector<const DLTensor*> targets;
    for (const auto& fixed : fixed_outputs_) {
      targets.push_back(&fixed.tensor);
    }
    for (const auto& binding : outputs) {
      targets.at(binding.position) = &binding.tensor.descriptor();
    }
    DeviceGuard guard(engine_->device);
    if (engine_->replay) {
      replay(in, targets);
    } else {
      execute(in, targets);
    }
    return {};
  }

  std::optional<native::BorrowedTensor> forwarded_output(
      size_t position) const noexcept override {
    if (position >= lent_.size() || !lent_[position]) {
      return std::nullopt;
    }
    return native::BorrowedTensor(lent_[position]->tensor);
  }

  void release_outputs() noexcept override {
    for (auto& value : lent_) {
      value.reset();
    }
  }

  Status run_dynamic(std::span<const native::BorrowedTensor> inputs,
                     std::span<const native::OutputBinding> outputs,
                     native::Transfers&,
                     native::DynamicOutputs* result) override {
    std::vector<const DLTensor*> in;
    for (const auto& input : inputs) {
      in.push_back(&input.descriptor());
    }
    std::vector<const DLTensor*> targets(engine_->outputs.size());
    for (const auto& binding : outputs) {
      targets.at(binding.position) = &binding.tensor.descriptor();
    }
    DeviceGuard guard(engine_->device);
    execute(in, targets);
    // Supplied outputs were written; the others are lent.
    *result = native::DynamicOutputs(engine_->outputs.size());
    return {};
  }

 private:
  template <typename Tensor>
  static std::vector<Descriptor> keep(std::span<const Tensor> tensors) {
    std::vector<Descriptor> result(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
      const auto shape = tensors[i].shape();
      result[i].shape.assign(shape.begin(), shape.end());
      result[i].tensor = tensors[i].descriptor();
      result[i].tensor.shape = result[i].shape.data();
    }
    return result;
  }

  void execute(std::span<const DLTensor* const> inputs,
               std::span<const DLTensor* const> targets) {
    release_outputs();
    bind_inputs(inputs);
    bind_outputs(targets);
    // The engine calls release_outputs() after failures, too.
    if (!context_->enqueueV3(stream_)) {
      trt_fail("execute", "enqueue the TensorRT engine");
    }
    cuda(cudaStreamSynchronize(stream_), "synchronize TensorRT execution");
  }

  // The engine checks before each run that binding addresses are unchanged,
  // so the captured graph reads the current values of the same buffers.
  void replay(std::span<const DLTensor* const> inputs,
              std::span<const DLTensor* const> targets) {
    if (graph_) {
      cuda(cudaGraphLaunch(graph_, stream_), "launch the TensorRT CUDA graph");
      cuda(cudaStreamSynchronize(stream_), "synchronize TensorRT execution");
      return;
    }
    // The first enqueue after binding applies TensorRT's deferred shape and
    // address updates. Run it outside the capture; its results are this call's.
    execute(inputs, targets);
    cuda(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal),
         "begin TensorRT CUDA graph capture");
    const bool enqueued = context_->enqueueV3(stream_);
    cudaGraph_t graph = nullptr;
    const auto ended = cudaStreamEndCapture(stream_, &graph);
    if (!enqueued) {
      if (graph) {
        cudaGraphDestroy(graph);
      }
      trt_fail("execute", "capture the TensorRT engine as a CUDA graph");
    }
    cuda(ended, "end TensorRT CUDA graph capture");
    const auto instantiated = cudaGraphInstantiate(&graph_, graph, 0);
    cudaGraphDestroy(graph);
    if (instantiated != cudaSuccess) {
      graph_ = nullptr;
      cuda(instantiated, "instantiate the TensorRT CUDA graph");
    }
  }

  void bind_inputs(std::span<const DLTensor* const> inputs) {
    const auto& ports = engine_->inputs;
    if (inputs.size() != ports.size()) {
      fail(ErrorCode::kInternal, "execute", "input count mismatch");
    }
    for (size_t i = 0; i < ports.size(); ++i) {
      const char* name = ports[i].name.c_str();
      const native::BorrowedTensor tensor(*inputs[i]);
      if (!context_->setInputShape(name, dims(tensor.shape()))) {
        trt_fail("execute",
                 "set input " + ports[i].name + " to shape " +
                     format(tensor.shape()),
                 ErrorCode::kInvalidArgument);
      }
      // Prepared inputs arrive aligned; dynamic inputs may not.
      const void* address = tensor.data();
      if (!address || reinterpret_cast<uintptr_t>(address) % kAlignment) {
        const auto bytes = tensor.bytes();
        auto* staged = staged_[i].reserve(bytes);
        if (bytes) {
          cuda(cudaMemcpyAsync(staged, address, bytes, cudaMemcpyDeviceToDevice,
                               stream_),
               "stage TensorRT input");
        }
        address = staged;
      }
      if (!context_->setInputTensorAddress(name, address)) {
        trt_fail("execute", "bind input " + ports[i].name);
      }
    }
  }

  // Binds each output to its destination or to an owned buffer that is lent
  // after execution.
  void bind_outputs(std::span<const DLTensor* const> targets) {
    for (size_t i = 0; i < engine_->outputs.size(); ++i) {
      const auto& port = engine_->outputs[i];
      const char* name = port.name.c_str();
      const auto inferred = context_->getTensorShape(name);
      if (inferred.nbDims < 0) {
        trt_fail("execute", "infer the shape of output " + port.name,
                 ErrorCode::kInvalidArgument);
      }
      const auto shape = span(inferred);
      if (std::any_of(shape.begin(), shape.end(),
                      [](int64_t dim) { return dim < 0; })) {
        fail(ErrorCode::kUnsupported, "execute",
             "output " + port.name +
                 " has a shape that depends on input values, which TensorRT "
                 "engine nodes don't support");
      }
      check_declared(port, shape);
      void* address = nullptr;
      if (targets[i]) {
        const native::WritableTensor target(*targets[i]);
        const auto expected = target.shape();
        if (!std::equal(shape.begin(), shape.end(), expected.begin(),
                        expected.end())) {
          fail(ErrorCode::kInvalidArgument, "execute",
               "output " + port.name + " has shape " + format(shape) +
                   ", but its destination has shape " + format(expected));
        }
        address = target.data();
      } else {
        const auto dtype = native::dl_type(port.dtype);
        address = owned_[i].reserve(volume(shape) * dtype.bits / 8);
        auto& lent = lent_[i].emplace();
        lent.shape.assign(shape.begin(), shape.end());
        lent.tensor.data = address;
        lent.tensor.device = {kDLCUDA, engine_->device};
        lent.tensor.ndim = static_cast<int32_t>(lent.shape.size());
        lent.tensor.dtype = dtype;
        lent.tensor.shape = lent.shape.data();
      }
      if (!context_->setTensorAddress(name, address)) {
        trt_fail("execute", "bind output " + port.name);
      }
    }
  }

  static void check_declared(const Port& port, std::span<const int64_t> shape) {
    const auto& declared = port.declared;
    bool matches = declared.size() == shape.size();
    for (size_t d = 0; matches && d < shape.size(); ++d) {
      matches = declared[d] < 0 || declared[d] == shape[d];
    }
    if (!matches) {
      fail(ErrorCode::kInvalidArgument, "execute",
           "output " + port.name + " has shape " + format(shape) +
               ", but the node declares " + format(declared));
    }
  }

  std::shared_ptr<const Engine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  cudaStream_t stream_ = nullptr;
  bool owned_stream_ = false;
  std::vector<DeviceBuffer> staged_;
  std::vector<DeviceBuffer> owned_;
  std::vector<std::optional<Descriptor>> lent_;
  std::vector<Descriptor> fixed_inputs_, fixed_outputs_;
  bool prepared_ = false;
  cudaGraphExec_t graph_ = nullptr;
};

Status load(const native::LoadContext& context,
            std::unique_ptr<native::BackendPlugin>* output) {
  *output = std::make_unique<Plugin>(load_engine(context));
  return {};
}

}  // namespace

}  // namespace leapp_tensorrt

LEAPP_NATIVE_BACKEND(tensorrt, leapp_tensorrt::load)
