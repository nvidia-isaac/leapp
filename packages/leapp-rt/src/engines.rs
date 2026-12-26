// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime engine selection and the internal execution contract.
//!
//! Both engines ship in one core build without requiring their SDKs at build
//! time. Bundle inspection does not initialize them. Load the selected engine
//! and required model runtimes at session construction, with no engine/device
//! fallback and no Cargo feature rebuild when installing a supported backend.
//! Native peers share models/weights but own workspace and bindings. Torch and
//! optional custom operators need the shared execution guard; nodes within a
//! pipeline execute sequentially. Triton owns a temporary model repository and
//! embedded server, released when the last engine reference is dropped.
pub(crate) mod error;
pub(crate) mod memory;
mod native;
pub(crate) mod triton;

use crate::{
    dlpack::{BorrowedTensor, OutputBuffer, SharedTensor},
    OutputPlacement, RuntimeError,
};
use indexmap::IndexMap;
use std::path::PathBuf;
use std::sync::Arc;

const PREFIX_BACKENDS: &str = "lib/leapp/native-backends";

fn native_backend_directory() -> PathBuf {
    std::env::var_os("LEAPP_NATIVE_BACKENDS")
        .map(PathBuf::from)
        .or_else(|| {
            let path = PathBuf::from(std::env::var_os("CONDA_PREFIX")?).join(PREFIX_BACKENDS);
            path.is_dir().then_some(path)
        })
        .unwrap_or_else(|| "/opt/leapp-rt/backends".into())
}

/// Native SDK installed explicitly by leapp-install-onnx-tensorrt in a Pixi environment.
fn installed_ort_sdk() -> Option<PathBuf> {
    let prefix = PathBuf::from(std::env::var_os("CONDA_PREFIX")?);
    let root = prefix.join("share/leapp/onnx-tensorrt/current");
    if !root.is_dir() {
        return None;
    }
    // A packaged native stack supersedes automatic discovery of the old SDK.
    // An explicit ORT path can still select that SDK and its matching CUDA.
    if std::env::var_os("ORT_DYLIB_PATH").is_none()
        && prefix
            .join(PREFIX_BACKENDS)
            .join("onnxruntime/manifest.json")
            .is_file()
    {
        return None;
    }
    // A manual ORT can require a different CUDA major from the managed SDK.
    for (variable, default) in [
        ("LEAPP_NATIVE_BACKENDS", prefix.join(PREFIX_BACKENDS)),
        ("ORT_DYLIB_PATH", root.join("lib/libonnxruntime.so")),
    ] {
        if let Some(selected) = std::env::var_os(variable).map(PathBuf::from) {
            if selected != default
                && selected.canonicalize().ok()? != default.canonicalize().ok()?
            {
                return None;
            }
        }
    }
    Some(root)
}

/// Execution engine selected when opening a session.
/// Defaults to native.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EngineKind {
    Triton,
    #[default]
    Native,
}

/// Device used by model instances, independently of input and output storage.
#[derive(Debug, Clone, Copy, Default)]
pub enum ExecutionDevice {
    #[default]
    Cpu,
    Cuda {
        device_id: u32,
    },
}

/// Storage location, independent of a model's execution device.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MemoryLocation {
    #[default]
    Cpu,
    PinnedCpu,
    Cuda {
        device_id: u32,
    },
}

/// Session execution over shared loaded models. Only enqueue may return before completion.
/// Session output destinations are validated at construction; internal callers
/// using other placements validate those before execution. Native uses the input
/// order established by Session: public declarations, then private defaults and
/// feedback in model declaration order. Session checks names and completeness,
/// plus supplied output names, declared dtype/shape, and output/output overlap.
/// Engines validate input/output overlap before execution. Caller-owned tensor
/// handles are released before returning; opt-in replay retains binding addresses.
pub(crate) trait Engine: Send + Sync {
    fn new_session(self: Arc<Self>) -> Result<Arc<dyn Engine>, RuntimeError>;

    fn run(
        &self,
        inputs: &[(&str, BorrowedTensor<'_>)],
        placement: &OutputPlacement,
        outputs: &mut std::collections::HashMap<&str, OutputBuffer<'_>>,
    ) -> Result<IndexMap<String, SharedTensor>, RuntimeError>;
    /// # Safety
    /// The caller guarantees the stream and storage contract of Session::enqueue_into.
    unsafe fn enqueue(
        &self,
        _inputs: &[(&str, BorrowedTensor<'_>)],
        _outputs: &mut std::collections::HashMap<&str, OutputBuffer<'_>>,
    ) -> Result<(), RuntimeError> {
        Err(RuntimeError::new(
            "execute",
            crate::error::Unsupported(
                "this engine does not support unsynchronized execution".into(),
            )
            .into(),
        ))
    }
    /// Always produce independent, ready storage, even at the same location.
    fn copy(
        &self,
        input: BorrowedTensor<'_>,
        target: MemoryLocation,
    ) -> Result<SharedTensor, RuntimeError> {
        memory::dlpack::copy(input, Some(target)).map_err(Into::into)
    }
}

/// One node's folder for runtime caches such as TensorRT engines:
/// `leapp-cache/<node>` beside the bundle YAML. It may not exist; backends create
/// what they use. Node names that aren't plain file names get a sanitized name
/// plus a short hash, so every node keeps its own folder.
fn node_cache_directory(bundle: &crate::Bundle, node: &str) -> std::path::PathBuf {
    let plain = !matches!(node, "" | "." | "..")
        && node
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
    let folder = if plain {
        node.to_owned()
    } else {
        use sha2::{Digest, Sha256};
        let sanitized: String = node
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let hash = format!("{:x}", Sha256::digest(node.as_bytes()));
        format!("{sanitized}-{}", &hash[..8])
    };
    bundle
        .yaml_path()
        .parent()
        .unwrap_or(std::path::Path::new("/"))
        .join("leapp-cache")
        .join(folder)
}

/// Whether TensorRT options with filled defaults cache engines. ONNX Runtime
/// and Triton read `false` in any case.
fn tensorrt_cache_enabled(options: &std::collections::HashMap<String, String>) -> bool {
    options
        .get("trt_engine_cache_enable")
        .is_some_and(|value| value != "0" && !value.eq_ignore_ascii_case("false"))
}

/// README written at the top of the bundle's `leapp-cache` folder.
const CACHE_README: &str = "\
LEAPP runtime cache for the bundle beside this folder.

Sessions keep work that is slow to repeat here, such as TensorRT engines.
Deleting this folder, or any folder inside it, is safe: the next session
rebuilds what it needs.

<node>/tensorrt/  TensorRT engines for one ONNX node. MODEL.txt names the
                  model they were built from; when that model changes, the
                  runtime clears the folder before building new engines.
";

/// Fills the TensorRT engine cache defaults that a node's `ort.tensorrt.*`
/// options leave unset: caching on, in `tensorrt/` inside the node's folder
/// from `node_cache_directory`, which is prepared here. Both engines
/// hand these names to ONNX Runtime's TensorRT provider.
fn tensorrt_cache_defaults(
    options: &mut std::collections::HashMap<String, String>,
    node_cache: &std::path::Path,
    model: &std::path::Path,
) -> anyhow::Result<()> {
    use anyhow::Context;
    options
        .entry("trt_engine_cache_enable".into())
        .or_insert_with(|| "1".into());
    if !tensorrt_cache_enabled(options) || options.contains_key("trt_engine_cache_path") {
        return Ok(());
    }
    let folder = node_cache.join("tensorrt");
    let override_hint = "set ort.tensorrt.trt_engine_cache_path to a writable directory or ort.tensorrt.trt_engine_cache_enable to 0";
    let path = folder.to_str().with_context(|| {
        format!(
            "TensorRT engine cache {} is not UTF-8; {override_hint}",
            folder.display()
        )
    })?;
    let key = artifact_key(model)
        .with_context(|| format!("TensorRT engine cache key for {}", model.display()))?;
    prepare_engine_cache(&folder, model, &key).with_context(|| {
        format!(
            "create TensorRT engine cache {}; {override_hint}",
            folder.display()
        )
    })?;
    options.insert("trt_engine_cache_path".into(), path.into());
    Ok(())
}

/// Keeps a node's engine folder for `model`. ONNX Runtime names cached engines
/// after the model's file name and tensor names, not its weights, so engines
/// left by another version of the model would load without error. `MODEL.txt`
/// records the model's key; a different key clears the folder first. ONNX
/// Runtime creates only the last folder of a cache path, so this creates the
/// rest, plus the README at the top of `leapp-cache`.
fn prepare_engine_cache(
    folder: &std::path::Path,
    model: &std::path::Path,
    key: &str,
) -> std::io::Result<()> {
    let stamp = folder.join("MODEL.txt");
    let key_line = format!("key: {key}");
    match std::fs::read_to_string(&stamp) {
        // Engines for this model, possibly in a read-only bundle.
        Ok(text) if text.lines().any(|line| line == key_line) => return Ok(()),
        Ok(_) => std::fs::remove_dir_all(folder)?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    std::fs::create_dir_all(folder)?;
    if let Some(root) = folder.parent().and_then(std::path::Path::parent) {
        let readme = root.join("README.txt");
        if !readme.exists() {
            std::fs::write(readme, CACHE_README)?;
        }
    }
    std::fs::write(
        stamp,
        format!(
            "TensorRT engines in this folder were built from this model.\n\
             LEAPP clears them when the model changes.\n\
             model: {}\n{key_line}\n",
            model.display()
        ),
    )
}

/// Identifies a model's artifact for its engine folder. The key covers the
/// name, size and modification time of the model and of every file beside it,
/// where ONNX keeps external weights, so rewriting any of them changes it.
fn artifact_key(model: &std::path::Path) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    let mut files = Vec::new();
    for entry in std::fs::read_dir(model.parent().unwrap_or(std::path::Path::new("/")))? {
        let entry = entry?;
        // Follow links; skip folders, such as the cache, and dangling links.
        let Ok(metadata) = std::fs::metadata(entry.path()) else {
            continue;
        };
        if metadata.is_file() {
            let modified = metadata
                .modified()?
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            files.push((entry.file_name(), metadata.len(), modified));
        }
    }
    files.sort();
    let mut hash = Sha256::new();
    hash.update(model.file_name().unwrap_or_default().as_encoded_bytes());
    for (name, size, modified) in files {
        hash.update([0]);
        hash.update(name.as_encoded_bytes());
        hash.update([0]);
        hash.update(size.to_le_bytes());
        hash.update(modified.to_le_bytes());
    }
    Ok(format!("{:x}", hash.finalize())[..16].to_owned())
}

/// Checks `SessionOptions::options`, `node_options` and `cuda_graph_replay`
/// before any SDK loads. Both engines use the native backends' registrations.
fn validate_options(bundle: &crate::Bundle, options: &crate::SessionOptions) -> anyhow::Result<()> {
    use anyhow::Context;
    use native::backends;
    let location = match options.device {
        crate::ExecutionDevice::Cpu => MemoryLocation::Cpu,
        crate::ExecutionDevice::Cuda { device_id } => MemoryLocation::Cuda { device_id },
    };
    let models = &bundle.0.description.models;
    let model = |node: &str, option: &str| {
        models
            .get(node)
            .with_context(|| format!("{option} for unknown node {node}"))
    };
    backends::validate_defaults(&options.options, location).context("options")?;
    for node in options.node_options.keys() {
        model(node, "node options")?;
    }
    for (node, spec) in models {
        let parameters = backends::node_options(spec, options, node);
        if !parameters.is_empty() {
            if options.engine == EngineKind::Triton {
                triton::validate_node_options(node, spec)?;
            }
            backends::validate_options(spec, location, &parameters)
                .with_context(|| format!("node {node}"))?;
        }
    }
    if options.engine == EngineKind::Triton {
        triton::validate_session_options(options)?;
    }
    for node in &options.cuda_graph_replay {
        backends::validate_replay(model(node, "CUDA graph replay")?, location)
            .with_context(|| format!("node {node}"))?;
    }
    Ok(())
}

pub(crate) fn open(
    bundle: &crate::Bundle,
    graph: &crate::session::graph::Graph<'_>,
    options: &crate::SessionOptions,
) -> Result<Arc<dyn Engine>, RuntimeError> {
    validate_options(bundle, options).map_err(|error| RuntimeError::new("configure", error))?;
    if options.engine == EngineKind::Triton
        && bundle.0.description.models.values().any(|model| {
            model
                .input_shapes
                .iter()
                .chain(&model.output_shapes)
                .any(|shape| shape.is_bounded())
        })
    {
        return Err(RuntimeError::new(
            "configure",
            anyhow::anyhow!("variable-axis bounds are unsupported by Triton ensembles"),
        ));
    }
    match options.engine {
        EngineKind::Triton => triton::open(bundle, graph, options),
        EngineKind::Native => native::open(bundle, graph, options),
    }
}

/// DLPack producer handoff support for language bindings.
pub(crate) use memory::cuda::HandoffStream;

#[cfg(test)]
#[path = "../tests/functional_tests/session.rs"]
pub(crate) mod tests;
