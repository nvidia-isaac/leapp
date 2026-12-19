// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief C++ backend plugin interface for the native runtime.

#ifndef LEAPP_NATIVE_BACKEND_PLUGIN_H_
#define LEAPP_NATIVE_BACKEND_PLUGIN_H_

#include <memory>
#include <optional>

#include "leapp/native/transfers.h"

namespace lrt::native {

/// @brief One entry of a node's SessionOptions::node_options.
struct NodeOption {
  std::string_view key;
  std::string_view value;
};

/// @brief Initialization metadata borrowed for the loader call, matching the
/// Rust backend loader's arguments.
///
/// Copy retained values. No CUDA SDK is required to use this type.
struct LoadContext {
  std::string_view model_path;  ///< Model artifact path.
  int32_t device;               ///< CPU (-1) or a CUDA device ordinal.

  /// @brief Caller-owned CUDA stream, or nullptr to request internal streams.
  /// Peers inherit this selection. A caller-owned stream must outlive all peers
  /// and SDK handle destruction.
  void* cuda_stream;

  std::span<const PortSpec> inputs;   ///< Declared inputs in model order.
  std::span<const PortSpec> outputs;  ///< Declared outputs in model order.

  /// @brief This node's validated node options; empty when none are set. The
  /// runtime's node-option validation decides which keys each backend accepts.
  std::span<const NodeOption> options;

  /// @brief Whether SessionOptions::cuda_graph_replay selects this node; only
  /// backends registered as replay-capable receive true. Capture the first
  /// prepared run() as a CUDA graph and replay it, or fail loading. The engine
  /// supplies fixed bindings and checks before each run() that their addresses
  /// are unchanged. Peers inherit this selection.
  bool cuda_graph_replay;

  /// @brief This node's folder for runtime caches such as compiled engines,
  /// `leapp-cache/<node>` beside the bundle. It may not exist: keep each kind
  /// of cache in its own folder inside it, such as `tensorrt/`, or fail loading
  /// with a clear error.
  std::string_view cache_directory;
};

/// @brief One model node in one native workspace, matching Rust BackendPlugin.
///
/// Calls are exclusive but may run on different host threads (Send, not Sync).
/// Share loaded models/weights; own bindings and execution contexts per
/// instance. Inputs are read-only: isolate SDK mutation/retention inside the
/// implementation. Except for enqueue(), finish borrowed accesses before
/// returning, including errors and unwinding. Keep SDK libraries loaded through
/// their final handle's lifetime. Destroy bindings before workspace buffers;
/// failed preparation must be safe to destroy. The engine discards failed
/// workspaces and never retries execution.
class BackendPlugin {
 public:
  /// @brief Release bindings and SDK handles before workspace buffers expire.
  virtual ~BackendPlugin() = default;

  /// @brief Create an unprepared peer sharing loaded resources and model state.
  ///
  /// Do not reload artifacts or copy live bindings, intermediates, or context
  /// state. Construction may overlap another peer's execution: read immutable
  /// metadata or synchronize shared access.
  /// @param[out] peer Empty destination; publish the new instance on success.
  /// @return Success or a backend failure.
  virtual Status new_session(std::unique_ptr<BackendPlugin>* peer) const = 0;

  /// @brief Request the shared graph guard during execution and output copying.
  /// Stable across preparation and all peers. Peer construction must be safe
  /// independently of this guard.
  /// @return true by default; false only when shared-model execution is safe
  /// concurrently.
  virtual bool needs_guard() const noexcept { return true; }

  /// @brief Permit preparation when the engine also has concrete buffers.
  /// @return false by default, selecting dynamic execution even for concrete
  /// model shapes; true to allow a preparation attempt.
  virtual bool can_prepare() const noexcept { return false; }

  /// @brief Report whether this instance has prepared bindings.
  /// @return true only after successful preparation; false for new peers and
  /// by default.
  virtual bool is_prepared() const noexcept { return false; }

  /// @brief Query borrowed prepared-input alignment after initialization.
  /// The engine resolves placement and alignment before run().
  /// @return Address alignment in bytes, or zero to disable borrowing
  /// (default).
  virtual size_t input_alignment() const noexcept { return 0; }

  /// @brief Bind fixed storage and cache wrappers, metadata, and argument
  /// arrays.
  ///
  /// Contents change between calls; layouts and addresses remain fixed until
  /// this instance drops, including failure. Descriptor objects and spans are
  /// temporary: own retained shape/name metadata. Storage is exclusive during
  /// backend operations and available to the engine between completed calls.
  /// Finish work before returning; never mutate input storage.
  /// @param[in] inputs Read-only fixed inputs; allocations may alias.
  /// @param outputs Writable fixed outputs, disjoint from inputs and each
  /// other.
  /// @post is_prepared() is true on success.
  /// @return Success or a backend failure; ErrorCode::kUnsupported by default.
  virtual Status prepare(
      [[maybe_unused]] std::span<const BorrowedTensor> inputs,
      [[maybe_unused]] std::span<const WritableTensor> outputs) {
    return {ErrorCode::kUnsupported, "prepare",
            "backend does not support fixed bindings"};
  }

  /// @brief Query an output's natural placement before workspace allocation.
  /// Stable across preparation and all peers.
  /// @param position Declared output position.
  /// @return kDLCPU, kDLCUDAHost or kDLCUDA with its ordinal; nullopt (default)
  /// places the output on the execution device.
  virtual std::optional<DLDevice> output_location(
      [[maybe_unused]] size_t position) const noexcept {
    return std::nullopt;
  }

  /// @brief Query required output alignment, stable across invocations and
  /// peers.
  /// @return Address alignment in bytes; one by default.
  virtual size_t output_alignment() const noexcept { return 1; }

  /// @brief Execute prepared bindings with invocation-scoped inputs.
  ///
  /// Unrouted arguments keep fixed bindings. The engine establishes input
  /// compatibility and placement. Finish work and restore bindings before
  /// returning or unwinding. Only forwarded_output() may retain completed views
  /// until release_outputs(); no retries.
  /// @param[in] inputs Invocation inputs, including forwarded producer outputs.
  /// @param[in] routes Argument-position to invocation-input-index mappings;
  /// empty routes reuse all prepared inputs.
  /// @param outputs Writable, disjoint, compatible invocation output overrides,
  /// alive through graph completion and release_outputs().
  /// @return Success or a backend failure; ErrorCode::kUnsupported by default.
  virtual Status run([[maybe_unused]] std::span<const NamedTensor> inputs,
                     [[maybe_unused]] std::span<const InputRoute> routes,
                     [[maybe_unused]] std::span<const OutputBinding> outputs) {
    return {ErrorCode::kUnsupported, "execute",
            "backend has no prepared execution path"};
  }

  /// @brief Completed result lent for an unsupplied output of run() or
  /// run_dynamic().
  /// Retain storage and shape metadata until release_outputs(), including when
  /// the result aliases an input. The engine keeps invocation storage alive,
  /// consumes views read-only, and snapshots public results before releasing.
  /// Views must match the declared shape, dtype and device and be contiguous.
  /// @return nullopt when run() wrote the prepared output buffer instead.
  virtual std::optional<BorrowedTensor> forwarded_output(
      [[maybe_unused]] size_t position) const noexcept {
    return std::nullopt;
  }

  /// @brief Release completed views after the graph finishes, also on failure.
  virtual void release_outputs() noexcept {}

  /// @brief Execute without fixed bindings and lend or publish results.
  ///
  /// Return nullopt for supplied destinations and for results lent through
  /// forwarded_output(), and a populated OwnedTensor for every other output.
  /// Results must be ready, contiguous, retain their source device, and match
  /// declared count/order/dtype/rank/fixed dimensions. Establish SDK
  /// guarantees at load time and check unresolved values before returning.
  /// Transfers::copy isolates owned SDK storage from inputs and mutable state.
  /// Only forwarded_output() may retain completed views; publish only on
  /// success.
  /// @param[in] inputs Validated read-only inputs, borrowed for this call only.
  /// @param outputs Invocation destinations satisfying run()'s contract.
  /// @param[in,out] transfers Workspace copy helper, exclusively borrowed for
  /// this call only.
  /// @param[out] result Empty destination for one entry per declared output.
  /// @return Success or a backend failure.
  virtual Status run_dynamic(std::span<const BorrowedTensor> inputs,
                             std::span<const OutputBinding> outputs,
                             Transfers& transfers, DynamicOutputs* result) = 0;

  /// @brief Submit prepared work on the caller stream without a host wait.
  /// As for run(), but all accesses must be ordered on the stream, including
  /// on error. The caller retains the workspace and buffers until completion.
  /// Never retain invocation metadata or lend temporary outputs.
  virtual Status enqueue(std::span<const NamedTensor>,
                         std::span<const InputRoute>,
                         std::span<const OutputBinding>) {
    return {ErrorCode::kUnsupported, "execute",
            "backend requires synchronous execution"};
  }
};

/// @brief Load a model once; peers share resources via
/// BackendPlugin::new_session(). Build candidates with RAII and publish only on
/// success.
/// @param[in] context Initialization metadata borrowed for this call only.
/// @param[out] plugin Empty destination for the loaded instance.
/// @return Success or a backend failure.
using LoadBackend = Status (*)(const LoadContext& context,
                               std::unique_ptr<BackendPlugin>* plugin);

}  // namespace lrt::native

#endif  // LEAPP_NATIVE_BACKEND_PLUGIN_H_
