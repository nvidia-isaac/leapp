// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "leapp/runtime.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "leapp-rt-cxx/src/bridge.rs.h"

namespace lrt {
namespace {
namespace wire = detail;

// Keep casts across the private bridge checked when either enum changes.
static_assert(static_cast<uint8_t>(DataType::kBool) ==
              static_cast<uint8_t>(wire::Dtype::Bool));
static_assert(static_cast<uint8_t>(DataType::kUint8) ==
              static_cast<uint8_t>(wire::Dtype::Uint8));
static_assert(static_cast<uint8_t>(DataType::kUint16) ==
              static_cast<uint8_t>(wire::Dtype::Uint16));
static_assert(static_cast<uint8_t>(DataType::kUint32) ==
              static_cast<uint8_t>(wire::Dtype::Uint32));
static_assert(static_cast<uint8_t>(DataType::kUint64) ==
              static_cast<uint8_t>(wire::Dtype::Uint64));
static_assert(static_cast<uint8_t>(DataType::kInt8) ==
              static_cast<uint8_t>(wire::Dtype::Int8));
static_assert(static_cast<uint8_t>(DataType::kInt16) ==
              static_cast<uint8_t>(wire::Dtype::Int16));
static_assert(static_cast<uint8_t>(DataType::kInt32) ==
              static_cast<uint8_t>(wire::Dtype::Int32));
static_assert(static_cast<uint8_t>(DataType::kInt64) ==
              static_cast<uint8_t>(wire::Dtype::Int64));
static_assert(static_cast<uint8_t>(DataType::kFloat16) ==
              static_cast<uint8_t>(wire::Dtype::Float16));
static_assert(static_cast<uint8_t>(DataType::kBfloat16) ==
              static_cast<uint8_t>(wire::Dtype::Bfloat16));
static_assert(static_cast<uint8_t>(DataType::kFloat32) ==
              static_cast<uint8_t>(wire::Dtype::Float32));
static_assert(static_cast<uint8_t>(DataType::kFloat64) ==
              static_cast<uint8_t>(wire::Dtype::Float64));
static_assert(static_cast<uint8_t>(MemoryType::kCpu) ==
              static_cast<uint8_t>(wire::Memory::Cpu));
static_assert(static_cast<uint8_t>(MemoryType::kPinnedCpu) ==
              static_cast<uint8_t>(wire::Memory::Pinned));
static_assert(static_cast<uint8_t>(MemoryType::kCuda) ==
              static_cast<uint8_t>(wire::Memory::Cuda));

std::string String(const rust::String& value) {
  return {value.data(), value.size()};
}

rust::Slice<const uint8_t> Bytes(std::string_view value) {
  return {reinterpret_cast<const uint8_t*>(value.data()), value.size()};
}

rust::Vec<uint8_t> OwnedBytes(std::string_view value) {
  rust::Vec<uint8_t> result;
  result.reserve(value.size());
  for (unsigned char c : value) {
    result.push_back(c);
  }
  return result;
}

Status Convert(const wire::StatusData& status) {
  return {static_cast<ErrorCode>(status.code), String(status.phase),
          String(status.message)};
}

Status Invalid(std::string message) {
  return {ErrorCode::kInvalidArgument, "binding", std::move(message)};
}

wire::Location Location(MemoryLocation location) {
  return {static_cast<wire::Memory>(location.type), location.device_id, true};
}

wire::Location Location(std::optional<MemoryLocation> location) {
  return location ? Location(*location) : wire::Location{};
}

const Metadata& EmptyMetadata() {
  static const Metadata empty;
  return empty;
}

// Decode the typed preorder traversal without reparsing YAML or serializing
// text.
Metadata ReadMetadata(const rust::Vec<wire::MetadataNode>& nodes,
                      size_t* index) {
  const auto& node = nodes[(*index)++];
  using Kind = wire::MetadataKind;
  switch (node.kind) {
    case Kind::Null:
      return {};
    case Kind::Bool:
      return {node.boolean};
    case Kind::Int:
      return {node.integer};
    case Kind::Uint:
      return {node.unsigned_integer};
    case Kind::Float:
      return {node.number};
    case Kind::String:
      return {String(node.text)};
    case Kind::Sequence: {
      Metadata::Sequence items;
      items.reserve(node.children);
      for (size_t i = 0; i < node.children; ++i) {
        items.push_back(ReadMetadata(nodes, index));
      }
      return {std::move(items)};
    }
    case Kind::Mapping: {
      Metadata::Mapping items;
      items.reserve(node.children);
      for (size_t i = 0; i < node.children; ++i) {
        auto key = ReadMetadata(nodes, index);
        auto value = ReadMetadata(nodes, index);
        items.push_back({std::move(key), std::move(value)});
      }
      return {std::move(items)};
    }
  }
  // An unknown kind violates the private generated bridge contract.
  std::abort();
}

Metadata ReadMetadata(const rust::Vec<wire::MetadataNode>& nodes) {
  size_t index = 0;
  return nodes.empty() ? Metadata{} : ReadMetadata(nodes, &index);
}

Metadata Field(const wire::BundleHandle& bundle, wire::MetadataField field,
               std::string_view name = {}) {
  return ReadMetadata(wire::bundle_metadata(bundle, field, Bytes(name)).nodes);
}

}  // namespace

EngineKind detail::DefaultEngine() noexcept {
  return wire::engine_default() == wire::EngineKind::Native
      ? lrt::EngineKind::kNative : lrt::EngineKind::kTriton;
}

const Metadata* Metadata::Find(std::string_view key) const {
  const auto* mapping = std::get_if<Mapping>(&value);
  if (mapping == nullptr) {
    return nullptr;
  }
  for (const auto& entry : *mapping) {
    const auto* name = std::get_if<std::string>(&entry.key.value);
    if (name != nullptr && *name == key) {
      return &entry.value;
    }
  }
  return nullptr;
}

struct Bundle::Data {
  explicit Data(rust::Box<wire::BundleHandle> value)
      : handle(std::move(value)) {
    const auto bytes = wire::bundle_path(*handle);
    path = std::string(bytes.begin(), bytes.end());
    for (const auto& name : wire::bundle_models(*handle)) {
      names.push_back(String(name));
    }
    metadata = Field(*handle, wire::MetadataField::Root);
    system = Field(*handle, wire::MetadataField::System);
    configs = Field(*handle, wire::MetadataField::Configs);
    pipeline = Field(*handle, wire::MetadataField::Pipeline);
    for (const auto& name : names) {
      parameters.emplace(name,
                         Field(*handle, wire::MetadataField::Parameters, name));
      models.emplace(name, Field(*handle, wire::MetadataField::Model, name));
      const auto io = wire::bundle_model_io(*handle, Bytes(name));
      if (io.present) {
        ModelIO ports;
        for (const auto& input : io.inputs) {
          ports.inputs.push_back(String(input));
        }
        for (const auto& output : io.outputs) {
          ports.outputs.push_back(String(output));
        }
        model_ports.emplace(name, std::move(ports));
      }
    }
    inputs = Ports(true);
    outputs = Ports(false);
  }

  const PortSpec* Port(std::string_view node, std::string_view port,
                       bool input) const {
    std::lock_guard lock(mutex);
    auto key = std::make_tuple(std::string(node), std::string(port), input);
    if (auto it = ports.find(key); it != ports.end()) {
      return it->second ? &*it->second : nullptr;
    }
    const auto value =
        wire::bundle_port(*handle, Bytes(node), Bytes(port), input);
    std::optional<PortSpec> spec;
    if (value.present) {
      spec = PortSpec{String(value.name),
                      static_cast<DataType>(value.dtype),
                      {value.shape.begin(), value.shape.end()},
                      String(value.tensor_type),
                      ReadMetadata(value.metadata)};
    }
    const auto it = ports.emplace(std::move(key), std::move(spec)).first;
    return it->second ? &*it->second : nullptr;
  }

  PortMap Ports(bool input) const {
    PortMap result;
    for (const auto& p : wire::bundle_ports(*handle, input)) {
      const auto node = String(p.node);
      const auto port = String(p.port);
      const auto name = node + "/" + port;
      if (std::any_of(result.begin(), result.end(),
                      [&](const auto& entry) { return entry.first == name; })) {
        continue;
      }
      const auto* info = Port(node, port, input);
      result.emplace_back(name, info == nullptr
                                    ? std::nullopt
                                    : std::optional<PortSpec>(*info));
    }
    return result;
  }

  rust::Box<wire::BundleHandle> handle;
  std::filesystem::path path;
  std::vector<std::string> names;
  PortMap inputs;
  PortMap outputs;
  Metadata metadata;
  Metadata system;
  Metadata configs;
  Metadata pipeline;
  std::map<std::string, Metadata, std::less<>> parameters;
  std::map<std::string, Metadata, std::less<>> models;
  std::map<std::string, ModelIO, std::less<>> model_ports;
  // Map nodes never move; returned descriptor addresses survive later lookups.
  mutable std::mutex mutex;
  mutable std::map<std::tuple<std::string, std::string, bool>,
                   std::optional<PortSpec>>
      ports;
};

Status Bundle::Open(const std::filesystem::path& path, Bundle* bundle) {
  if (bundle == nullptr || bundle->is_valid()) {
    return Invalid("bundle destination must be non-null and empty");
  }
  auto handle = wire::bundle_new();
  auto status = Convert(wire::bundle_open(Bytes(path.native()), *handle));
  if (!status.ok()) {
    return status;
  }
  bundle->data_ = std::make_shared<Data>(std::move(handle));
  return {};
}

const std::filesystem::path& Bundle::yaml_path() const {
  static const std::filesystem::path empty;
  return data_ ? data_->path : empty;
}

const std::vector<std::string>& Bundle::model_names() const {
  static const std::vector<std::string> empty;
  return data_ ? data_->names : empty;
}

const ModelIO* Bundle::model_io(std::string_view node) const {
  if (!data_) {
    return nullptr;
  }
  const auto it = data_->model_ports.find(node);
  return it == data_->model_ports.end() ? nullptr : &it->second;
}

const PortMap& Bundle::pipeline_inputs() const {
  static const PortMap empty;
  return data_ ? data_->inputs : empty;
}

const PortMap& Bundle::pipeline_outputs() const {
  static const PortMap empty;
  return data_ ? data_->outputs : empty;
}

const Metadata& Bundle::metadata() const {
  return data_ ? data_->metadata : EmptyMetadata();
}

const Metadata& Bundle::system_information() const {
  return data_ ? data_->system : EmptyMetadata();
}

const Metadata& Bundle::pipeline_configs() const {
  return data_ ? data_->configs : EmptyMetadata();
}

const Metadata& Bundle::pipeline_metadata() const {
  return data_ ? data_->pipeline : EmptyMetadata();
}

const Metadata* Bundle::model_parameters(std::string_view node) const {
  if (!data_) {
    return nullptr;
  }
  const auto it = data_->parameters.find(node);
  return it == data_->parameters.end() ? nullptr : &it->second;
}

const Metadata* Bundle::model_metadata(std::string_view node) const {
  if (!data_) {
    return nullptr;
  }
  const auto it = data_->models.find(node);
  return it == data_->models.end() ? nullptr : &it->second;
}

Status PackString(const Bundle& bundle, std::string_view port,
                  std::string_view text, ManagedTensor* tensor) {
  if (!bundle.data_ || tensor == nullptr) {
    return Invalid("expected an open bundle and a DLPack destination");
  }
  struct Storage {
    rust::Vec<uint8_t> bytes;
    int64_t shape[2];
    DLManagedTensorVersioned lease;
  };
  auto storage = std::make_unique<Storage>();
  auto status = Convert(wire::bundle_pack_string(
      *bundle.data_->handle, Bytes(port), Bytes(text), storage->bytes));
  if (!status.ok()) {
    return status;
  }
  storage->shape[0] = 1;
  storage->shape[1] = static_cast<int64_t>(storage->bytes.size());
  storage->lease = {
      {1, 0}, storage.get(),
      [](DLManagedTensorVersioned* lease) {
        delete static_cast<Storage*>(lease->manager_ctx);
      },
      0,
      {storage->bytes.data(), {kDLCPU, 0}, 2, {kDLUInt, 8, 1},
       storage->shape, nullptr, 0},
  };
  tensor->reset(&storage.release()->lease);
  return {};
}

const PortSpec* Bundle::input_info(std::string_view node,
                                   std::string_view port) const {
  return data_ ? data_->Port(node, port, true) : nullptr;
}

const PortSpec* Bundle::output_info(std::string_view node,
                                    std::string_view port) const {
  return data_ ? data_->Port(node, port, false) : nullptr;
}

struct Session::Data {
  rust::Box<wire::SessionHandle> handle = wire::session_new();
};

struct RunResult::Data {
  explicit Data(rust::Box<wire::ResultHandle> value)
      : handle(std::move(value)) {
    for (const auto& name : wire::result_names(*handle)) {
      names.push_back(String(name));
    }
  }

  rust::Box<wire::ResultHandle> handle;
  std::vector<std::string> names;
};

Session::Session() = default;

Session::~Session() = default;

Session::Session(Session&&) noexcept = default;

Session& Session::operator=(Session&&) noexcept = default;

Status Session::Open(const Bundle& bundle, const SessionOptions& options,
                     Session* session) {
  if (session == nullptr || session->data_ || !bundle.is_valid()) {
    return Invalid("expected a valid bundle and an empty session destination");
  }
  wire::EngineKind engine;
  switch (options.engine) {
    case EngineKind::kTriton:
      engine = wire::EngineKind::Triton;
      break;
    case EngineKind::kNative:
      engine = wire::EngineKind::Native;
      break;
    default:
      return Invalid("unsupported engine; expected EngineKind::kTriton or EngineKind::kNative");
  }
  MemoryLocation location;
  switch (options.device) {
    case ExecutionDevice::kCpu:
      location.type = MemoryType::kCpu;
      break;
    case ExecutionDevice::kCuda:
      location.type = MemoryType::kCuda;
      break;
    default:
      return Invalid("unknown execution device");
  }
  location.device_id = options.device_id;
  std::vector<wire::Placement> overrides;
  for (const auto& [name, location] : options.output_overrides) {
    overrides.push_back({OwnedBytes(name), Location(location)});
  }
  std::vector<wire::Parameter> defaults;
  for (const auto& [key, value] : options.options) {
    defaults.push_back({OwnedBytes(key), OwnedBytes(value)});
  }
  std::vector<wire::NodeOptions> node_options;
  for (const auto& [node, parameters] : options.node_options) {
    wire::NodeOptions entry{OwnedBytes(node), {}};
    for (const auto& [key, value] : parameters) {
      entry.parameters.push_back({OwnedBytes(key), OwnedBytes(value)});
    }
    node_options.push_back(std::move(entry));
  }
  std::vector<wire::ReplayNode> cuda_graph_replay;
  for (const auto& node : options.cuda_graph_replay) {
    cuda_graph_replay.push_back({OwnedBytes(node)});
  }
  std::vector<wire::DeviceStream> cuda_streams;
  for (const auto& [device, stream] : options.cuda_streams) {
    cuda_streams.push_back({device, reinterpret_cast<std::uintptr_t>(stream)});
  }
  auto data = std::make_unique<Data>();
  auto status = Convert(wire::session_open(
      *bundle.data_->handle, engine, Location(location),
      Location(options.output_location), {overrides.data(), overrides.size()},
      {defaults.data(), defaults.size()},
      {node_options.data(), node_options.size()},
      {cuda_graph_replay.data(), cuda_graph_replay.size()},
      {cuda_streams.data(), cuda_streams.size()}, *data->handle));
  if (!status.ok()) {
    return status;
  }
  session->bundle_ = bundle;
  session->data_ = std::move(data);
  return {};
}

Status Session::NewSession(Session* session) const {
  if (!data_ || session == nullptr || session->data_) {
    return Invalid("expected a session and an empty session destination");
  }
  auto data = std::make_unique<Session::Data>();
  auto status = Convert(wire::session_duplicate(*data_->handle, *data->handle));
  if (!status.ok()) {
    return status;
  }
  session->bundle_ = bundle_;
  session->data_ = std::move(data);
  return {};
}

Status Session::Close() {
  return data_ ? Convert(wire::session_close(*data_->handle)) : Status{};
}

Status Session::Reset() {
  return data_ ? Convert(wire::session_reset(*data_->handle))
               : Invalid("session is empty");
}

Status Session::SetFeedback(std::string_view name, const DLTensor& value) {
  return data_ ? Convert(wire::session_set_feedback(
                     *data_->handle, Bytes(name), reinterpret_cast<uintptr_t>(&value)))
               : Invalid("session is empty");
}

Status Session::Warmup() {
  return data_ ? Convert(wire::session_warmup(*data_->handle))
               : Invalid("session is empty");
}

Status Session::Run(std::span<const NamedTensor> inputs, RunResult* result,
                    std::span<const NamedTensor> outputs) {
  return Run(inputs, result, outputs, {});
}

Status Session::Run(std::span<const NamedTensor> inputs, RunResult* result,
                    std::span<const NamedTensor> outputs, RunOptions options) {
  if (!data_ || result == nullptr) {
    return Invalid("expected a session and result destination");
  }
  // Only descriptors cross the bridge; tensor data remains in caller-owned
  // storage.
  const auto encode = [](std::span<const NamedTensor> tensors) {
    std::vector<wire::Input> views;
    views.reserve(tensors.size());
    for (const auto& [name, tensor] : tensors) {
      views.push_back({OwnedBytes(name), reinterpret_cast<uintptr_t>(tensor)});
    }
    return views;
  };
  const auto views = encode(inputs);
  const auto buffers = encode(outputs);
  auto handle = wire::result_new();
  auto status =
      Convert(wire::session_run(*data_->handle, {views.data(), views.size()},
                                {buffers.data(), buffers.size()},
                                options.synchronize, *handle));
  if (!status.ok()) {
    return status;
  }
  result->data_ = std::make_shared<RunResult::Data>(std::move(handle));
  return {};
}

std::vector<std::string_view> RunResult::names() const {
  if (!data_) {
    return {};
  }
  return {data_->names.begin(), data_->names.end()};
}

Status RunResult::GetTensor(std::string_view name, ManagedTensor* tensor) const {
  if (!data_ || tensor == nullptr) {
    return Invalid("expected a result and DLPack destination");
  }
  size_t pointer = 0;
  auto status = Convert(wire::result_tensor(*data_->handle, Bytes(name), pointer));
  if (!status.ok()) {
    return status;
  }
  tensor->reset(reinterpret_cast<DLManagedTensorVersioned*>(pointer));
  return {};
}

}  // namespace lrt
