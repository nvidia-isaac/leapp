// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native backend registration and the per-workspace execution contract.
//!
//! See the runtime package's AGENTS.md for plugin build and validation recipes.
//! Rust backends implement BackendPlugin below; C++ plugins derive from the
//! public lrt::native::BackendPlugin header, define a LoadBackend factory, and
//! export it with LEAPP_NATIVE_BACKEND(name, Load). Register the same name in
//! the bridge loader: adding a name requires rebuilding the registration table.
//! Only new_session and run_dynamic are mandatory; the C++ header documents
//! defaults, ownership, and threading. The C++ BackendPlugin and LoadContext
//! mirror this trait and LoadBackend's arguments: change them together with
//! detail/abi.h, bridge/ffi.rs and the adapter. Check AGENTS.md before bumping
//! the plugin ABI version. Build plugins from the matching runtime revision and
//! with the model SDK's C++ ABI settings. Incompatible/incomplete plugins must
//! fail loading with rebuild instructions, never silently fall back.
//! TorchScript and NativeRT share torch/plugin.cc; adjacent executor files own
//! their SDK execution resources.

mod bridge;
pub(in crate::engines) mod onnx;

use super::Transfers;
use crate::{
    bundle::schema::NodeSpec,
    dlpack::{BorrowedTensor, DLTensor, SharedTensor},
    ErrorCode, MemoryLocation, RuntimeError,
};
use anyhow::{bail, ensure, Result};
use std::collections::HashMap;

/// A prepared argument replaced by an invocation-scoped input or producer output.
/// Keep this layout paired with the private C++ adapter ABI.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct InputRoute {
    pub position: usize,
    pub boundary: usize,
}

/// Backend plugin instance for one model node in one native workspace.
///
/// The workspace owns buffers/routing and calls this object exclusively, possibly
/// on different host threads (`Send`, not `Sync`). Peers share loaded models and
/// weights. Backends own their bindings, SDK handles and shared model lifetime.
/// Inputs are read-only: isolate SDK input mutation/retention inside the backend.
/// Complete all work accessing borrowed storage before returning, including
/// errors and unwinding. Drop bindings before buffers and retain libraries until
/// their final SDK handle is destroyed. Preparation failures must also be safe
/// to drop; the engine discards that workspace rather than silently falling back.
pub(super) trait BackendPlugin: Send {
    /// Create an unprepared peer sharing loaded models, weights and model-owned
    /// state. Execution-context state is private and starts fresh in each peer.
    /// Never reload artifacts or copy live bindings/intermediates.
    /// The engine allocates the peer's buffers and prepares its bindings later.
    /// Peer creation may overlap another peer's execution; read only immutable
    /// loaded metadata or synchronize shared access inside the backend.
    fn new_session(&self) -> Result<Box<dyn BackendPlugin>>;

    /// Whether peers need the engine's shared graph guard through output copying.
    /// This decision must remain stable across preparation and all related peers.
    /// Return false only when shared-model execution is safe across workspaces.
    /// The guard protects shared model state; execution-context state is private.
    fn needs_guard(&self) -> bool {
        true
    }

    /// Whether this loaded model permits fixed bindings. The engine additionally
    /// requires concrete input/output buffers. True permits an attempt, not a
    /// guarantee of success. False uses dynamic calls even for concrete shapes.
    fn can_prepare(&self) -> bool {
        false
    }

    /// Whether this plugin instance has successfully prepared valid bindings.
    /// New peers return false. The engine uses this to select the execution path.
    fn is_prepared(&self) -> bool {
        false
    }

    /// Required alignment for borrowed prepared inputs, queried at initialization.
    /// Zero disables borrowing. Placement/alignment are resolved before execution.
    fn input_alignment(&self) -> usize {
        0
    }

    /// Bind buffers and cache tensor wrappers, metadata and argument arrays once.
    /// On success `is_prepared()` must return true. Contents can change between
    /// runs; layouts remain fixed. Copy/own retained metadata;
    /// argument slices and descriptor objects themselves are temporary.
    ///
    /// # Safety
    /// The caller supplies valid, ready input storage and writable output storage
    /// with matching dtype, shape and device. Inputs may alias each other; outputs
    /// must be disjoint from inputs and each other. Keep storage alive at fixed
    /// addresses until this plugin instance drops, including failed preparation.
    /// During backend operations no other user may access that storage; between
    /// completed calls the engine may copy inputs/read outputs. The backend must
    /// finish all accesses before returning and may not mutate input storage.
    unsafe fn prepare(
        &mut self,
        _inputs: &[BorrowedTensor<'_>],
        _outputs: &[BorrowedTensor<'_>],
    ) -> Result<()> {
        Err(crate::error::Unsupported("backend does not support fixed bindings".into()).into())
    }

    /// Natural output placement, queried once before workspace allocation.
    fn output_location(&self, _position: usize) -> Option<MemoryLocation> {
        None
    }

    /// Required output address alignment, stable across all invocations.
    fn output_alignment(&self) -> usize {
        1
    }

    /// Execute once with prepared bindings and selected invocation inputs.
    /// Each route maps an argument position to its index in the supplied inputs.
    /// Unrouted arguments retain their prepared workspace bindings. The engine
    /// has already established input compatibility, placement and alignment.
    /// Complete all work and restore bindings before returning, including errors.
    /// Only forwarded_output may retain completed views until release_outputs.
    /// Opt-in replay may retain
    /// addresses, checked by the engine before each run. Errors propagate without retry.
    /// Empty routes reuse all prepared inputs. There is one prepared execution
    /// entry point, with no borrowing/staging selection during dispatch.
    /// # Safety
    /// Output bindings are writable, disjoint, compatible, and alive through graph
    /// completion and release_outputs.
    unsafe fn run(
        &mut self,
        _inputs: &[(&str, BorrowedTensor<'_>)],
        _routes: &[InputRoute],
        _outputs: &[(usize, DLTensor)],
    ) -> Result<()> {
        Err(crate::error::Unsupported("backend has no prepared execution path".into()).into())
    }

    /// Completed result lent for an unsupplied output of run or run_dynamic.
    /// Storage and shape metadata remain valid until release_outputs, even if the
    /// result aliases invocation inputs. Views must be contiguous and match the
    /// declared dtype, shape and device. The engine consumes them read-only and
    /// snapshots public results before release. For run, None means the prepared
    /// buffer was written.
    fn forwarded_output(&self, _position: usize) -> Option<DLTensor> {
        None
    }

    /// Release completed views after the whole graph, also on downstream failure.
    fn release_outputs(&mut self) {}

    /// Execute without fixed bindings, including concrete models that cannot be
    /// prepared. Inputs and the copy helper are borrowed only for this call.
    /// Return one entry per output: None for supplied targets or results lent
    /// through forwarded_output, Some for owned results.
    /// Owned results are valid, contiguous, ready and on the backend storage
    /// device, matching the declared output count, order, dtype, rank and fixed
    /// dimensions. SDK metadata establishes these guarantees at initialization or
    /// the backend checks unresolved values before return. Owned results must
    /// survive later runs/plugin destruction and must not alias inputs or mutable
    /// backend state. Use workspace transfers to isolate SDK-owned data.
    /// Inputs have already passed layout, device and consumer port validation.
    /// Bounded output dimensions are checked before downstream use.
    /// # Safety
    /// Supplied outputs satisfy the same contract as run and are not retained.
    unsafe fn run_dynamic(
        &mut self,
        inputs: &[BorrowedTensor<'_>],
        outputs: &[(usize, DLTensor)],
        transfers: &mut Transfers,
    ) -> Result<Vec<Option<SharedTensor>>>;

    #[cfg(test)]
    fn loaded_identity(&self) -> usize;

    #[cfg(test)]
    fn prepared_identity(&self) -> Option<Vec<usize>> {
        None
    }
}

/// Arguments for loading one node, borrowed for the load call. The C++
/// `LoadContext` mirrors this struct.
pub(super) struct LoadContext<'a> {
    pub spec: &'a NodeSpec,
    pub location: MemoryLocation,
    /// Caller-owned CUDA stream, or `None` for internal streams.
    pub stream: Option<crate::CudaStream>,
    /// This node's validated options: its `SessionOptions::node_options` entry
    /// over the `SessionOptions::options` keys its backend takes.
    pub options: Option<&'a HashMap<String, String>>,
    /// Whether `SessionOptions::cuda_graph_replay` selects this node. A selected
    /// backend captures its first prepared run as a CUDA graph and replays it,
    /// or fails loading.
    pub replay: bool,
    /// This node's folder for runtime caches, `leapp-cache/<node>` beside the
    /// bundle. It may not exist: keep each kind of cache in its own folder
    /// inside it, such as `tensorrt/`, or fail loading with a clear error.
    pub cache_directory: &'a std::path::Path,
}

type LoadBackend = fn(&LoadContext<'_>) -> Result<Box<dyn BackendPlugin>>;

/// The node options a backend accepts.
struct NodeOptions {
    /// Checks one node's non-empty options, or the backend's share of
    /// `SessionOptions::options`, before any model loads.
    validate: fn(&HashMap<String, String>, MemoryLocation) -> Result<()>,
    /// Whether a node with the given options of its own takes this key from
    /// `SessionOptions::options`. A node without options takes every key the
    /// backend defines.
    inherits: fn(&str, &HashMap<String, String>) -> bool,
}

struct Backend {
    name: &'static str,
    validate: fn(&NodeSpec, MemoryLocation) -> Result<()>,
    /// `None` registers a backend that accepts no node options and takes no
    /// `SessionOptions::options` keys.
    options: Option<NodeOptions>,
    /// Whether the backend accepts `SessionOptions::cuda_graph_replay`.
    replay: bool,
    load: LoadBackend,
}

// Bundle::open verified this digest against the model. Only the digest can
// select installed code, never a path or library name supplied by the bundle.
fn compiled_digest(spec: &NodeSpec) -> Result<&str> {
    let digest = spec.parameters.sha256sum.as_deref().unwrap_or_default();
    ensure!(
        digest.len() == 64 && digest.bytes().all(|c| c.is_ascii_hexdigit()),
        "compiled backend requires a 64-digit hexadecimal sha256sum"
    );
    Ok(digest)
}

fn load_compiled(context: &LoadContext<'_>) -> Result<Box<dyn BackendPlugin>> {
    let directory = crate::engines::native_backend_directory();
    ensure!(
        directory.is_absolute(),
        "compiled backend requires an absolute installation directory"
    );
    let digest = compiled_digest(context.spec)?.to_ascii_lowercase();
    let path = directory.join("compiled").join(format!("{digest}.so"));
    let model = bridge::load_path(context, "compiled", &path)?;
    // Both prepared slots and fresh results use the runtime allocator. Caller
    // buffers have their own alignment checks at invocation.
    let alignment = model.output_alignment();
    for (position, (_, shape)) in context.spec.output_ports().enumerate() {
        if shape.dims.contains(&0) || shape.max_shape().is_some_and(|dims| dims.contains(&0)) {
            continue;
        }
        let location = model.output_location(position).unwrap_or(context.location);
        let guaranteed = match location {
            MemoryLocation::Cuda { .. } => 256,
            MemoryLocation::Cpu | MemoryLocation::PinnedCpu => std::mem::align_of::<u64>(),
        };
        ensure!(
            alignment.is_power_of_two() && alignment <= guaranteed,
            "compiled output {position} requires alignment {alignment}, expected a power of two up to {guaranteed} bytes"
        );
    }
    Ok(model)
}

// One registration entry per canonical bundle backend. Lookup is load-time only.
const BACKENDS: &[Backend] = &[
    Backend {
        name: "compiled",
        validate: |spec, _| compiled_digest(spec).map(|_| ()),
        options: None,
        replay: false,
        load: load_compiled,
    },
    Backend {
        name: "onnx",
        validate: |_, _| Ok(()),
        options: Some(NodeOptions {
            validate: onnx::validate_options,
            inherits: onnx::inherits,
        }),
        replay: true,
        load: |context| Ok(Box::new(onnx::Model::load(context)?)),
    },
    Backend {
        name: "jit",
        validate: |_, _| Ok(()),
        options: None,
        replay: false,
        load: |context| bridge::load(context, "torchscript", "libleapp_torchscript.so"),
    },
    Backend {
        name: "pt2",
        validate: |_, _| Ok(()),
        options: None,
        replay: false,
        load: |context| bridge::load(context, "nativert", "libleapp_nativert_backend.so"),
    },
    Backend {
        name: "trt",
        validate: |_, location| {
            anyhow::ensure!(
                matches!(location, MemoryLocation::Cuda { .. }),
                crate::error::Unsupported("TensorRT engines require CUDA execution".into())
            );
            Ok(())
        },
        options: None,
        replay: true,
        load: |context| bridge::load(context, "tensorrt", "libleapp_tensorrt_backend.so"),
    },
];

fn backend(spec: &NodeSpec) -> Result<&'static Backend> {
    BACKENDS
        .iter()
        .find(|entry| entry.name == spec.parameters.backend)
        .ok_or_else(|| {
            crate::error::Unsupported(format!(
                "unsupported native backend {}; registered backends: {}",
                spec.parameters.backend,
                BACKENDS
                    .iter()
                    .map(|entry| entry.name)
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
            .into()
        })
}

pub(super) fn validate(spec: &NodeSpec, location: MemoryLocation) -> Result<()> {
    (backend(spec)?.validate)(spec, location)
}

/// Checks one node's non-empty options; backends without options reject them.
pub(in crate::engines) fn validate_options(
    spec: &NodeSpec,
    location: MemoryLocation,
    parameters: &HashMap<String, String>,
) -> Result<()> {
    let backend = backend(spec)?;
    match &backend.options {
        Some(options) => (options.validate)(parameters, location),
        None => bail!("{} nodes accept no node options", backend.name),
    }
}

/// One node's options: its `node_options` entry over the `SessionOptions::options`
/// keys its backend takes. Other backends, including ones not registered here,
/// take none.
pub(in crate::engines) fn node_options(
    spec: &NodeSpec,
    options: &crate::SessionOptions,
    node: &str,
) -> HashMap<String, String> {
    let own = options.node_options.get(node).cloned().unwrap_or_default();
    let Some(schema) = backend(spec)
        .ok()
        .and_then(|backend| backend.options.as_ref())
    else {
        return own;
    };
    let mut result: HashMap<_, _> = options
        .options
        .iter()
        .filter(|&(key, _)| !own.contains_key(key) && (schema.inherits)(key, &own))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    result.extend(own);
    result
}

/// Checks `SessionOptions::options` before any model loads, whatever backends the
/// bundle uses: some backend must define each key, and each backend checks the
/// keys it defines.
pub(in crate::engines) fn validate_defaults(
    defaults: &HashMap<String, String>,
    location: MemoryLocation,
) -> Result<()> {
    let none = HashMap::new();
    let schemas: Vec<_> = BACKENDS
        .iter()
        .filter_map(|backend| backend.options.as_ref())
        .collect();
    for key in defaults.keys() {
        ensure!(
            schemas.iter().any(|options| (options.inherits)(key, &none)),
            "unknown option {key}; no backend defines it"
        );
    }
    for options in schemas {
        let defined: HashMap<_, _> = defaults
            .iter()
            .filter(|&(key, _)| (options.inherits)(key, &none))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        if !defined.is_empty() {
            (options.validate)(&defined, location)?;
        }
    }
    Ok(())
}

pub(in crate::engines) fn validate_replay(spec: &NodeSpec, location: MemoryLocation) -> Result<()> {
    let backend = backend(spec)?;
    ensure!(
        backend.replay,
        "{} nodes do not support CUDA graph replay",
        backend.name
    );
    ensure!(
        matches!(location, MemoryLocation::Cuda { .. }),
        "CUDA graph replay requires CUDA execution"
    );
    Ok(())
}

/// Loads one node; `cache` is its folder from `engines::node_cache_directory`.
pub(super) fn load(
    spec: &NodeSpec,
    location: MemoryLocation,
    stream: Option<crate::CudaStream>,
    options: Option<&HashMap<String, String>>,
    replay: bool,
    cache: &std::path::Path,
) -> Result<Box<dyn BackendPlugin>> {
    let backend = backend(spec)?;
    (backend.validate)(spec, location)?;
    (backend.load)(&LoadContext {
        spec,
        location,
        stream,
        options,
        replay,
        cache_directory: cache,
    })
}

pub(super) fn error(phase: &'static str, source: anyhow::Error) -> RuntimeError {
    use crate::engines::error::{Error, ErrorKind};
    let code = if let Some(error) = source.downcast_ref::<Error>() {
        match error.kind() {
            ErrorKind::InvalidArgument => ErrorCode::InvalidArgument,
            ErrorKind::NotFound => ErrorCode::NotFound,
            ErrorKind::Unsupported => ErrorCode::Unsupported,
            ErrorKind::Io => ErrorCode::Io,
            ErrorKind::Internal => ErrorCode::Internal,
        }
    } else if let Some(error) = source.downcast_ref::<ort::Error>() {
        match error.code() {
            ort::ErrorCode::InvalidArgument
            | ort::ErrorCode::InvalidGraph
            | ort::ErrorCode::InvalidProtobuf => ErrorCode::InvalidArgument,
            ort::ErrorCode::NoSuchFile => ErrorCode::NotFound,
            ort::ErrorCode::NotImplemented => ErrorCode::Unsupported,
            _ => ErrorCode::Internal,
        }
    } else {
        return RuntimeError::new(phase, source);
    };
    RuntimeError::classified(code, phase, source)
}
