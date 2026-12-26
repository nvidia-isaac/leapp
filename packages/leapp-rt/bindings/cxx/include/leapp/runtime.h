// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef LEAPP_RUNTIME_H_
#define LEAPP_RUNTIME_H_

#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "leapp/bundle.h"
#include "leapp/status.h"
#include "leapp/dlpack.h"

struct CUstream_st;  // Opaque CUDA stream, also used by cudaStream_t and CUstream.

namespace lrt {

enum class EngineKind { kTriton, kNative };

namespace detail {
EngineKind DefaultEngine() noexcept;
}

enum class ExecutionDevice { kCpu, kCuda };

enum class MemoryType : uint8_t { kCpu, kPinnedCpu, kCuda };
struct MemoryLocation {
  MemoryType type = MemoryType::kCpu;
  uint32_t device_id = 0;
  bool operator==(const MemoryLocation&) const = default;
};

/// Per-invocation options for Session::Run.
struct RunOptions {
  /// Advanced native TensorRT use only. With false, the caller orders all
  /// work on a supplied stream and owns completion, including on failure.
  bool synchronize = true;
};

struct SessionOptions {
  // Native by default. Resolved by the linked runtime.
  EngineKind engine = detail::DefaultEngine();
  ExecutionDevice device = ExecutionDevice::kCpu;
  uint32_t device_id = 0;
  std::optional<MemoryLocation> output_location;
  std::unordered_map<std::string, std::optional<MemoryLocation>> output_overrides;
  // Defaults for every node: each node takes the keys its backend defines.
  std::unordered_map<std::string, std::string> options;
  // Node name -> options interpreted by that node's backend, replacing defaults
  // with the same key. See documentation for supported options.
  std::unordered_map<std::string, std::unordered_map<std::string, std::string>>
      node_options;
  // Node names whose backend replays a captured CUDA graph with fixed CUDA
  // buffers. See documentation for requirements.
  std::vector<std::string> cuda_graph_replay;
  // Borrowed native streams by CUDA device ID. Keep each stream, its primary
  // context and any green context alive until the session and all peers close.
  std::unordered_map<uint32_t, CUstream_st*> cuda_streams;
};

/// @brief Retained outputs; copies share allocations.
class RunResult {
 public:
  RunResult() = default;

  bool is_valid() const { return data_ != nullptr; }

  /// @brief Borrowed names survive while any copy retains this result.
  std::vector<std::string_view> names() const;

  /// @brief Return a fresh managed DLPack lease over shared output storage. Failure preserves
  /// *tensor.
  Status GetTensor(std::string_view name, ManagedTensor* tensor) const;

 private:
  friend class Session;
  struct Data;
  std::shared_ptr<const Data> data_;
};

/// @brief Independent feedback state. Run/Warmup/Reset/SetFeedback serialize
/// through the shared Rust layer. Moving or destroying a handle requires no
/// concurrent operations on that handle.
class Session {
 public:
  Session();

  ~Session();

  Session(Session&&) noexcept;

  Session& operator=(Session&&) noexcept;

  Session(const Session&) = delete;

  Session& operator=(const Session&) = delete;

  /// @brief Load models and capture initial state into an empty destination.
  static Status Open(const Bundle& bundle, const SessionOptions& options,
                     Session* session);
  /// @brief Create fresh state over the same engine and immutable configuration.
  Status NewSession(Session* session) const;
  /// @brief Wait for this session's active call and close it. Peers remain usable.
  Status Close();
  /// @brief Retained snapshot, also available after Close.
  const Bundle& bundle() const { return bundle_; }

  /// @brief Borrow every public input for synchronous inference.
  /// Failure preserves *result and explicit feedback state. Backend-internal
  /// state changes cannot be rolled back. Success replaces *result.
  /// Supplied outputs must be writable and disjoint from inputs/each other.
  /// Native binds them directly; Triton copies ensemble results into them.
  /// Supplied outputs are omitted from *result; other outputs allocate.
  /// On failure supplied buffer contents are unspecified.
  Status Run(std::span<const NamedTensor> inputs, RunResult* result,
             std::span<const NamedTensor> outputs = {});

  /// With synchronize=false, supply every output, fixed CUDA buffers and
  /// one caller stream for a prepared TensorRT pipeline without feedback.
  /// Keep the session, stream, context and buffers alive and exclusive until
  /// completion even on error. For external capture retain them through the
  /// final launch and graph destruction. See the runtime guide.
  Status Run(std::span<const NamedTensor> inputs, RunResult* result,
             std::span<const NamedTensor> outputs, RunOptions options);

  Status Run(std::initializer_list<NamedTensor> inputs, RunResult* result,
             std::initializer_list<NamedTensor> outputs = {},
             RunOptions options = {}) {
    return Run(std::span<const NamedTensor>(inputs.begin(), inputs.size()),
               result,
               std::span<const NamedTensor>(outputs.begin(), outputs.size()),
               options);
  }

  /// @brief Restore explicit feedback to its initial state.
  Status Reset();

  /// @brief Replace the value the next Run reads for a feedback input
  /// (node/port) with a copy of value, which must match its declared dtype and
  /// shape. Like a Run input, value must stay valid and ready until return.
  Status SetFeedback(std::string_view name, const DLTensor& value);

  /// @brief Run once on synthetic public inputs, discarding results and
  /// keeping the feedback held before the call.
  Status Warmup();

 private:
  Bundle bundle_;
  struct Data;
  std::unique_ptr<Data> data_;
};

}  // namespace lrt

#endif  // LEAPP_RUNTIME_H_
