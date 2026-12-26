// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! ONNX loading and cached CPU/CUDA bindings, refactored from the native prototype.

// ORT TensorRT shape-input workaround: see onnx/tensorrt_shape_inputs.rs.
mod operators;
mod tensorrt_shape_inputs;

use super::{BackendPlugin, InputRoute, LoadContext};
use crate::{
    bundle::shapes::ExecutionShape,
    dlpack::{BorrowedTensor, DLTensor, SharedTensor},
    engines::memory::{cuda, dlpack},
    DataType, MemoryLocation, PortSpec,
};
use anyhow::{bail, ensure, Context, Result};
use ort::{
    ep::ArbitrarilyConfigurableExecutionProvider,
    memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType},
    session::{builder::GraphOptimizationLevel, IoBinding, Session},
    value::{DynTensorValueType, DynValue, Outlet, TensorElementType, ValueType},
    AsPointer,
};
use std::{
    borrow::Cow,
    collections::HashMap,
    ffi::{c_char, CStr, CString},
    path::PathBuf,
    ptr::{self, NonNull},
    sync::{Arc, Mutex},
};

pub(in crate::engines) mod option_key {
    pub(in crate::engines) const EXECUTION_PROVIDER: &str = "ort.execution_provider";
    pub(super) const INTRA_THREADS: &str = "ort.intra_threads";
    pub(super) const GRAPH_OPTIMIZATION_LEVEL: &str = "ort.graph_optimization_level";
    pub(super) const DISABLE_CPU_FALLBACK: &str = "ort.disable_cpu_fallback";
}

use option_key::{
    DISABLE_CPU_FALLBACK, EXECUTION_PROVIDER, GRAPH_OPTIMIZATION_LEVEL, INTRA_THREADS,
};

// ORT's library/environment are process-wide; execution contexts are not.
// Keep the environment with the dynamically loaded library. In particular,
// ort's late ELF finalizer must not release it after CUDA's C++ globals exit.
static LIBRARY: Mutex<Option<(PathBuf, Arc<ort::environment::Environment>)>> = Mutex::new(None);

/// Native archives and pip wheels carry the same deployment contract. Keep
/// validation here so Cargo, C++ and Bazel consumers get the same safeguards.
pub(in crate::engines::native) fn validate_installation(
    path: &std::path::Path,
    jetson_release: &std::path::Path,
) -> Result<()> {
    let Some(directory) = path.parent() else {
        return Ok(());
    };
    let manifest = [Some(directory), directory.parent()]
        .into_iter()
        .flatten()
        .map(|root| root.join("manifest.json"))
        .find(|manifest| manifest.is_file());
    let Some(manifest) = manifest else {
        return Ok(());
    };
    let value: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest)?)
        .with_context(|| format!("read ORT deployment manifest {}", manifest.display()))?;
    if !value["package"]
        .as_str()
        .is_some_and(|name| name.starts_with("leapp-rt-onnx-"))
    {
        return Ok(());
    }
    #[derive(serde::Deserialize)]
    struct Installation {
        version: String,
        architecture: String,
        cuda: Option<String>,
        l4t_major: Option<u32>,
        l4t_min: Option<String>,
    }
    let installed: Installation = serde_json::from_value(value)?;
    ensure!(
        installed.version == env!("CARGO_PKG_VERSION"),
        "ORT backend requires leapp-rt {}, installed {}",
        installed.version,
        env!("CARGO_PKG_VERSION")
    );
    ensure!(
        installed.architecture == std::env::consts::ARCH,
        "ORT backend targets {}, not {}",
        installed.architecture,
        std::env::consts::ARCH
    );
    if installed.cuda.is_some() && installed.l4t_major.is_none() {
        ensure!(
            !jetson_release.is_file(),
            "Server CUDA ORT backends are not supported on Jetson; select the matching JetPack backend"
        );
    }
    if let Some(major) = installed.l4t_major {
        let release = std::fs::read_to_string(jetson_release)
            .with_context(|| format!("ORT backend requires Jetson Linux R{major}"))?;
        let (board, revision) = release
            .split_once("(release), REVISION:")
            .context("invalid Jetson Linux release")?;
        ensure!(
            board.trim().trim_start_matches('#').trim() == format!("R{major}"),
            "ORT backend requires Jetson Linux R{major}"
        );
        let revision = revision
            .trim()
            .split([',', ' '])
            .next()
            .context("missing Jetson revision")?;
        let have = format!("{major}.{revision}");
        let version = |value: &str| -> Result<Vec<u32>> {
            value
                .split('.')
                .map(|part| part.parse().context("invalid Jetson version"))
                .collect()
        };
        if let Some(minimum) = installed.l4t_min {
            ensure!(
                version(&have)? >= version(&minimum)?,
                "ORT backend requires Jetson Linux {minimum}, installed {have}"
            );
        }
    }
    Ok(())
}

fn initialize(directory: &std::path::Path) -> Result<()> {
    let path = std::env::var_os("ORT_DYLIB_PATH")
        .map(PathBuf::from)
        .or_else(|| {
            crate::engines::installed_ort_sdk().map(|sdk| sdk.join("lib/libonnxruntime.so"))
        })
        .unwrap_or_else(|| directory.join("onnxruntime/libonnxruntime.so"));
    let path = path
        .canonicalize()
        .with_context(|| format!("ONNX Runtime library {}", path.display()))?;
    validate_installation(&path, std::path::Path::new("/etc/nv_tegra_release")).context(
        crate::error::Unsupported("incompatible ORT backend installation".into()),
    )?;
    let mut loaded = LIBRARY
        .lock()
        .map_err(|_| anyhow::anyhow!("ORT initialization lock poisoned"))?;
    if let Some((previous, _environment)) = loaded.as_ref() {
        ensure!(
            *previous == path,
            "ONNX Runtime already loaded from {}; cannot load {}",
            previous.display(),
            path.display()
        );
    } else {
        ort::init_from(&path)
            // ORT's load error does not expose libloading's source chain, which
            // contains the missing dependency or invalid-library diagnostic.
            .map_err(|error| match error {
                ort::LoadDynamicError::Dlopen { error, .. } => anyhow::Error::new(error),
                error => error.into(),
            })
            .with_context(|| {
                crate::error::Unsupported(format!(
                    "load ONNX Runtime library {}; install a compatible ONNX Runtime and its dependencies, or set ORT_DYLIB_PATH",
                    path.display()
                ))
            })?
            .with_name("leapp")
            .commit();
        *loaded = Some((path, ort::environment::Environment::current()?));
    }
    Ok(())
}

// Bindings must drop before the SDK session and the workspace they reference.
pub(in crate::engines::native) struct Model {
    prepared: Option<Prepared>,
    // Dynamic results lent to the engine until release_outputs, by position.
    lent: Vec<Option<DynValue>>,
    // Drop session-backed values before the session and its custom-op domain.
    loaded: Arc<Loaded>,
}

struct Loaded {
    session: Session,
    builtins: operators::BuiltinOperators,
    // Workspace arguments/results follow bundle order, not ONNX graph order.
    input_names: Vec<String>,
    output_names: Vec<String>,
    output_shapes: Vec<ExecutionShape>,
    output_locations: Vec<MemoryLocation>,
    location: MemoryLocation,
    replay: bool,
    // ORT TensorRT shape-input workaround: see onnx/tensorrt_shape_inputs.rs.
    shape_inputs: tensorrt_shape_inputs::ShapeInputs,
    /// TensorRT engine cache in use, named in errors from cached engines.
    engine_cache: Option<PathBuf>,
}

impl Loaded {
    /// TensorRT reports an unreadable cached engine, such as one left by an
    /// earlier TensorRT or ONNX Runtime version, as a failed build on first run.
    fn engine_cache_hint<T>(&self, result: Result<T>) -> Result<T> {
        result.map_err(|error| match &self.engine_cache {
            Some(cache)
                if format!("{error:#}").contains("TensorRT EP Failed to Build Engine") =>
            {
                error.context(format!(
                    "TensorRT engine failed; if the engine cache {} is stale, for example after upgrading TensorRT or ONNX Runtime, delete it",
                    cache.display()
                ))
            }
            _ => error,
        })
    }
}

/// ONNX Runtime selections parsed from one ONNX node's options.
///
/// On CUDA, `ort.execution_provider` selects a provider and defaults to `cuda`.
/// `ort.tensorrt.*` and `ort.cuda.*` configure ONNX Runtime's
/// TensorRT and CUDA providers: keys are forwarded unchanged, without the
/// prefix, and override the runtime's defaults. `ort.intra_threads` and
/// `ort.graph_optimization_level` configure the ONNX Runtime session.
struct NodeOptions {
    disable_cpu_fallback: bool,
    intra_threads: Option<usize>,
    graph_optimization_level: GraphOptimizationLevel,
    /// Whether to register the TensorRT provider ahead of the CUDA provider.
    tensorrt: bool,
    /// TensorRT provider options using ORT's names.
    tensorrt_options: HashMap<String, String>,
    /// CUDA provider options, also applied when it is TensorRT's fallback.
    cuda_options: HashMap<String, String>,
}

impl NodeOptions {
    fn parse(parameters: &HashMap<String, String>) -> Result<Self> {
        let tensorrt = match parameters.get(EXECUTION_PROVIDER).map(String::as_str) {
            None | Some("cuda") => false,
            Some("tensorrt") => true,
            Some(other) => {
                bail!("{EXECUTION_PROVIDER} must be tensorrt or cuda (got {other:?})")
            }
        };
        let mut result = Self {
            disable_cpu_fallback: false,
            intra_threads: None,
            graph_optimization_level: GraphOptimizationLevel::Level1,
            tensorrt,
            tensorrt_options: HashMap::new(),
            cuda_options: HashMap::new(),
        };
        for (key, value) in parameters {
            ensure!(
                !key.contains('\0') && !value.contains('\0'),
                "options must not contain NUL"
            );
            match key.as_str() {
                EXECUTION_PROVIDER => {}
                INTRA_THREADS => result.intra_threads = Some(parse_intra_threads(value)?),
                DISABLE_CPU_FALLBACK => {
                    result.disable_cpu_fallback = match value.as_str() {
                        "0" => false,
                        "1" => true,
                        _ => bail!("{DISABLE_CPU_FALLBACK} must be 0 or 1"),
                    };
                }
                GRAPH_OPTIMIZATION_LEVEL => {
                    result.graph_optimization_level = parse_graph_optimization_level(value)?;
                }
                _ => result.set_provider_option(key, value)?,
            }
        }
        Ok(result)
    }

    fn set_provider_option(&mut self, key: &str, value: &str) -> Result<()> {
        let provider_option = key.strip_prefix("ort.").and_then(|key| key.split_once('.'));
        let (options, name) = match provider_option {
            Some(("tensorrt", name)) => {
                ensure!(
                    self.tensorrt,
                    "{key} requires {EXECUTION_PROVIDER}: tensorrt in node_options or options"
                );
                (&mut self.tensorrt_options, name)
            }
            Some(("cuda", name)) => (&mut self.cuda_options, name),
            _ => match key.rsplit_once('.') {
                Some((namespace, _)) => {
                    bail!("unknown ONNX node option {key}; unsupported namespace or setting in {namespace}")
                }
                None => bail!("unknown ONNX node option {key}"),
            },
        };
        ensure!(
            !matches!(
                name,
                "device_id" | "user_compute_stream" | "has_user_compute_stream"
            ),
            "{key} is controlled by SessionOptions"
        );
        ensure!(
            !matches!(name, "trt_cuda_graph_enable" | "enable_cuda_graph"),
            "{key} is controlled by SessionOptions::cuda_graph_replay"
        );
        options.insert(name.to_owned(), value.to_owned());
        Ok(())
    }
}

fn parse_intra_threads(value: &str) -> Result<usize> {
    // ORT passes this count to its C API as a signed 32-bit integer.
    value
        .parse::<i32>()
        .ok()
        .filter(|&threads| threads > 0)
        .map(|threads| threads as usize)
        .with_context(|| format!("{INTRA_THREADS} must be a positive 32-bit integer"))
}

fn parse_graph_optimization_level(value: &str) -> Result<GraphOptimizationLevel> {
    let level = match value {
        "0" => GraphOptimizationLevel::Disable,
        "1" => GraphOptimizationLevel::Level1,
        "2" => GraphOptimizationLevel::Level2,
        "3" => GraphOptimizationLevel::Level3,
        "99" => GraphOptimizationLevel::All,
        _ => {
            bail!("{GRAPH_OPTIMIZATION_LEVEL} must be one of 0, 1, 2, 3, or 99 (got {value:?})")
        }
    };
    Ok(level)
}

fn is_ort_session_option(key: &str) -> bool {
    matches!(
        key,
        INTRA_THREADS | GRAPH_OPTIMIZATION_LEVEL | DISABLE_CPU_FALLBACK
    )
}

/// Checks engine support after shared ONNX option validation.
pub(in crate::engines) fn validate_triton_option(key: &str) -> Result<()> {
    ensure!(
        !key.starts_with("ort.cuda."),
        "ort.cuda.* requires native execution"
    );
    ensure!(
        !is_ort_session_option(key),
        "{key} requires native execution"
    );
    Ok(())
}

/// Checks one node's options, or the ONNX keys of `SessionOptions::options`,
/// before any model loads.
pub(super) fn validate_options(
    parameters: &HashMap<String, String>,
    location: MemoryLocation,
) -> Result<()> {
    NodeOptions::parse(parameters)?;
    ensure!(
        matches!(location, MemoryLocation::Cuda { .. })
            || parameters.keys().all(|key| is_ort_session_option(key)),
        "ONNX execution provider options require CUDA execution"
    );
    Ok(())
}

/// Whether a node with options `own` takes `key` from `SessionOptions::options`:
/// every ONNX key, except TensorRT options for a node that selects the CUDA
/// provider itself.
pub(super) fn inherits(key: &str, own: &HashMap<String, String>) -> bool {
    if key.starts_with("ort.tensorrt.") {
        return own
            .get(EXECUTION_PROVIDER)
            .is_none_or(|provider| provider != "cuda");
    }
    key == EXECUTION_PROVIDER || is_ort_session_option(key) || key.starts_with("ort.cuda.")
}

impl Model {
    pub fn load(context: &LoadContext<'_>) -> Result<Self> {
        let LoadContext {
            spec: model,
            location,
            stream,
            options,
            replay,
            cache_directory,
            ..
        } = *context;
        let mut onnx = NodeOptions::parse(options.unwrap_or(&HashMap::new()))?;
        // The TensorRT provider applies only to CUDA execution.
        onnx.tensorrt &= matches!(location, MemoryLocation::Cuda { .. });
        if replay {
            ensure!(
                matches!(location, MemoryLocation::Cuda { .. }),
                "ONNX replay requires CUDA"
            );
            ensure!(
                model
                    .input_ports()
                    .chain(model.output_ports())
                    .all(|(_, shape)| shape.dims.iter().all(|&d| d > 0)),
                "ONNX replay requires fixed, nonempty input and output shapes"
            );
        }
        let directory = crate::engines::native_backend_directory();
        initialize(&directory)?;
        location.validate()?;
        let _device = select_device(location)?;
        let mut engine_cache = None;
        if onnx.tensorrt {
            let options = &mut onnx.tensorrt_options;
            crate::engines::tensorrt_cache_defaults(
                options,
                cache_directory,
                &model.parameters.model_path,
            )?;
            if crate::engines::tensorrt_cache_enabled(options) {
                engine_cache = options.get("trt_engine_cache_path").map(PathBuf::from);
            }
        }
        // ORT TensorRT shape-input workaround: see onnx/tensorrt_shape_inputs.rs.
        let shape_inputs = tensorrt_shape_inputs::ShapeInputs::select(model, onnx.tensorrt);
        let mut builder = Session::builder()?
            .with_no_environment_execution_providers()
            .map_err(ort::Error::<()>::from)?
            .with_optimization_level(onnx.graph_optimization_level)
            .map_err(ort::Error::<()>::from)?
            .with_parallel_execution(false)
            .map_err(ort::Error::<()>::from)?
            .with_independent_thread_pool()
            .map_err(ort::Error::<()>::from)?;
        if let Some(threads) = onnx.intra_threads {
            builder = builder
                .with_intra_threads(threads)
                .map_err(ort::Error::<()>::from)?;
        }
        if onnx.disable_cpu_fallback {
            builder = builder
                .with_config_entry("session.disable_cpu_ep_fallback", "1")
                .map_err(ort::Error::<()>::from)?;
        }
        if let MemoryLocation::Cuda { device_id } = location {
            let mut providers = Vec::new();
            let mut provider = ort::ep::CUDA::default()
                .with_device_id(i32::try_from(device_id)?)
                .with_tf32(false);
            // `ort.cuda.*` also configures the CUDA provider as TensorRT's fallback.
            for (key, value) in &onnx.cuda_options {
                provider = provider.with_arbitrary_config(key, value);
            }
            if onnx.tensorrt {
                let mut tensorrt = ort::ep::TensorRT::default()
                    .with_device_id(i32::try_from(device_id)?)
                    .with_arbitrary_config("trt_cuda_graph_enable", if replay { "1" } else { "0" });
                // ORT TensorRT shape-input workaround: see onnx/tensorrt_shape_inputs.rs.
                for (key, value) in shape_inputs.provider_options(onnx.tensorrt_options) {
                    tensorrt = tensorrt.with_arbitrary_config(key, value);
                }
                if let Some(stream) = stream {
                    // SAFETY: the caller retains the validated stream through every peer.
                    tensorrt = unsafe { tensorrt.with_compute_stream(stream.as_raw().cast()) };
                }
                providers.push(tensorrt.build().error_on_failure());
            }
            provider = provider.with_cuda_graph(replay && !onnx.tensorrt);
            if let Some(stream) = stream {
                // SAFETY: initialization validated this stream. CudaStream's
                // caller retains it through every peer sharing the ORT session.
                provider = unsafe { provider.with_compute_stream(stream.as_raw().cast()) };
            }
            providers.push(provider.build().error_on_failure());
            builder = builder
                .with_execution_providers(providers)
                .map_err(ort::Error::<()>::from)?;
        }
        let (mut builder, builtins) = operators::BuiltinOperators::attach(builder)?;
        // ORT TensorRT shape-input workaround: see onnx/tensorrt_shape_inputs.rs.
        let session = shape_inputs
            .commit(&mut builder, &model.parameters.model_path)
            .with_context(|| {
                format!("load ONNX model {}", model.parameters.model_path.display())
            })?;
        if replay {
            for port in session.inputs().iter().chain(session.outputs()) {
                let ValueType::Tensor { shape, .. } = port.dtype() else {
                    anyhow::bail!("ONNX replay supports only tensor ports");
                };
                ensure!(
                    shape.iter().all(|&d| d > 0),
                    "ONNX replay requires fixed ONNX dimensions for {}",
                    port.name()
                );
            }
        }
        let mut input_names =
            check_ports(model.input_ports(), session.inputs()).context("ONNX inputs")?;
        // ORT TensorRT shape-input workaround: see onnx/tensorrt_shape_inputs.rs.
        shape_inputs.rename(&mut input_names);
        let output_names =
            check_ports(model.output_ports(), session.outputs()).context("ONNX outputs")?;
        let output_locations = output_locations(&session, &output_names)?;
        Ok(Self {
            prepared: None,
            lent: Vec::new(),
            loaded: Arc::new(Loaded {
                session,
                builtins,
                input_names,
                output_names,
                output_locations,
                output_shapes: model.output_ports().map(|(_, s)| s.clone()).collect(),
                location,
                replay,
                shape_inputs,
                engine_cache,
            }),
        })
    }
}

impl BackendPlugin for Model {
    fn needs_guard(&self) -> bool {
        self.loaded.builtins.needs_guard()
    }

    fn new_session(&self) -> Result<Box<dyn BackendPlugin>> {
        ensure!(
            !self.loaded.replay,
            "new_session() is unavailable when ONNX CUDA replay is enabled; use Session::open()"
        );
        Ok(Box::new(Self {
            prepared: None,
            lent: Vec::new(),
            loaded: self.loaded.clone(),
        }))
    }

    fn forwarded_output(&self, position: usize) -> Option<DLTensor> {
        self.lent
            .get(position)?
            .as_ref()
            .and_then(|value| describe(value).ok())
    }

    fn release_outputs(&mut self) {
        self.lent.clear();
    }

    fn can_prepare(&self) -> bool {
        true
    }

    fn is_prepared(&self) -> bool {
        self.prepared.is_some()
    }

    fn input_alignment(&self) -> usize {
        if self.loaded.replay {
            256
        } else {
            usize::from(self.loaded.builtins.allows_borrowed_inputs())
        }
    }

    fn output_alignment(&self) -> usize {
        if self.loaded.replay {
            256
        } else {
            1
        }
    }

    fn output_location(&self, position: usize) -> Option<MemoryLocation> {
        Some(self.loaded.output_locations[position])
    }

    #[cfg(test)]
    fn loaded_identity(&self) -> usize {
        self.loaded.session.ptr() as usize
    }

    #[cfg(test)]
    fn prepared_identity(&self) -> Option<Vec<usize>> {
        let prepared = self.prepared.as_ref()?;
        Some(
            prepared
                .values
                .iter()
                .map(|value| value.ptr() as usize)
                .chain(prepared.name_ptrs.iter().map(|&name| name as usize))
                .chain(prepared.input_metadata.iter().flat_map(|metadata| {
                    [
                        metadata.info.ptr() as usize,
                        metadata.shape.as_ptr() as usize,
                    ]
                }))
                .chain([
                    prepared.inputs.as_ptr() as usize,
                    prepared.outputs.as_ptr() as usize,
                    prepared.run_options.ptr() as usize,
                ])
                .collect(),
        )
    }

    /// # Safety
    /// Storage must remain fixed and exclusively owned until this model is dropped.
    unsafe fn prepare(
        &mut self,
        inputs: &[BorrowedTensor<'_>],
        outputs: &[BorrowedTensor<'_>],
    ) -> Result<()> {
        let _device = select_device(self.loaded.location)?;
        let prepare = || -> Result<Prepared> {
            let session = &self.loaded.session;
            ensure!(
                inputs.len() == session.inputs().len() && outputs.len() == session.outputs().len(),
                "ONNX port count mismatch"
            );
            let names = self
                .loaded
                .input_names
                .iter()
                .chain(&self.loaded.output_names)
                .map(|name| CString::new(name.as_str()).map_err(Into::into))
                .collect::<Result<Vec<_>>>()?;
            let mut values = Vec::with_capacity(names.len());
            // ORT TensorRT shape-input workaround: see onnx/tensorrt_shape_inputs.rs.
            let shape_inputs = &self.loaded.shape_inputs;
            for (position, &input) in inputs.iter().enumerate() {
                // SAFETY: the workspace keeps this read-only region alive until
                // the prepared call is dropped, before releasing its allocations.
                let value = shape_inputs.with_input(position, input.descriptor(), |view| unsafe {
                    borrowed_value(view)
                });
                values.push(value?);
            }
            for &writable in outputs {
                // SAFETY: the caller retains exclusive fixed output storage.
                values.push(unsafe { borrowed_value(writable.descriptor())? });
            }
            let input_metadata = inputs
                .iter()
                .enumerate()
                .map(|(position, &input)| {
                    let mut metadata = InputMetadata::new(input)?;
                    if let Some(count) = shape_inputs.count(position) {
                        metadata.shape = vec![count];
                    }
                    Ok(metadata)
                })
                .collect::<Result<Vec<_>>>()?;
            let run_options = ort::session::RunOptions::new()?;
            let count = inputs.len();
            let output_count = outputs.len();
            let name_ptrs = names.iter().map(|n| n.as_ptr()).collect();
            let inputs: Vec<_> = values[..count].iter().map(|v| v.ptr()).collect();
            let outputs: Vec<_> = values[count..].iter_mut().map(|v| v.ptr_mut()).collect();
            Ok(Prepared {
                input_metadata,
                run_options,
                values,
                _names: names,
                name_ptrs,
                inputs,
                outputs,
                cached_inputs: (0..count).map(|_| None).collect(),
                cached_outputs: (0..output_count).map(|_| None).collect(),
                api: ort::api(),
            })
        };
        self.prepared = Some(prepare()?);
        Ok(())
    }

    unsafe fn run(
        &mut self,
        inputs: &[(&str, BorrowedTensor<'_>)],
        routes: &[InputRoute],
        outputs: &[(usize, DLTensor)],
        synchronize: bool,
    ) -> Result<()> {
        if !synchronize {
            return Err(
                crate::error::Unsupported("ONNX requires synchronous execution".into()).into(),
            );
        }
        let prepared = self.prepared.as_mut().context("unprepared ONNX model")?;
        let api = prepared.api;
        for (position, descriptor) in outputs {
            // SAFETY: the run contract supplies validated, contiguous output metadata.
            let (shape, bytes) = unsafe { dlpack::layout_unchecked(*descriptor) };
            let key = BindingKey::new(descriptor, shape, bytes);
            let cached = &mut prepared.cached_outputs[*position];
            if !cached.as_ref().is_some_and(|binding| binding.key == key) {
                let value = unsafe { borrowed_value_with_layout(descriptor, shape, bytes) }?;
                *cached = Some(CachedBinding {
                    key: key.into_owned(),
                    value,
                });
            }
        }
        let output_values_guard = OutputValues {
            pointers: &mut prepared.outputs,
            owners: &prepared.values[prepared.inputs.len()..],
            bindings: outputs,
        };
        for &(position, _) in outputs {
            let value = &prepared.cached_outputs[position].as_ref().unwrap().value;
            output_values_guard.pointers[position] = value.ptr().cast_mut();
        }
        // Reuse cached OrtValue wrappers when caller input addresses stay stable
        // (e.g. coalesced slabs or pre-allocated RT tensors).
        let values = InputValues {
            pointers: &mut prepared.inputs,
            owners: &prepared.values,
            routes,
        };
        // Drop this guard before restoring pointers, including on failure or unwind.
        let mut completion = Completion::new(self.loaded.location)?;
        for &InputRoute { position, boundary } in routes {
            let metadata = &prepared.input_metadata[position];
            let descriptor = inputs[boundary].1.descriptor();
            // Boundary validation checks the fixed input layout. The prepared
            // shape is the one ORT sees, including TensorRT's flat shape inputs.
            let key = BindingKey::new(descriptor, &metadata.shape, metadata.bytes);
            let cached = &mut prepared.cached_inputs[position];
            if let Some(binding) = cached.as_ref().filter(|binding| binding.key == key) {
                values.pointers[position] = binding.value.as_ptr();
                continue;
            }
            let mut raw = ptr::null_mut();
            // SAFETY: the validated input storage stays readable through completion.
            unsafe {
                ort::Error::result_from_status((api.CreateTensorWithDataAsOrtValue)(
                    metadata.info.ptr(),
                    descriptor
                        .data
                        .wrapping_byte_add(descriptor.byte_offset as usize),
                    metadata.bytes,
                    metadata.shape.as_ptr(),
                    metadata.shape.len(),
                    metadata.dtype,
                    &mut raw,
                ))?;
            }
            let value = NonNull::new(raw).context("ORT returned null borrowed tensor")?;
            if let Some(old) = cached.replace(CachedBinding {
                key: key.into_owned(),
                value,
            }) {
                // SAFETY: the previous call finished and this cache owns the wrapper.
                unsafe { (api.ReleaseValue)(old.value.as_ptr()) };
            }
            values.pointers[position] = value.as_ptr();
        }
        // Same entry point and lifetime handling for CPU and CUDA tensors.
        let result = unsafe {
            ort::Error::result_from_status((api.Run)(
                self.loaded.session.ptr().cast_mut(),
                prepared.run_options.ptr(),
                prepared.name_ptrs.as_ptr(),
                values.pointers.as_ptr(),
                values.pointers.len(),
                prepared.name_ptrs[values.pointers.len()..].as_ptr(),
                output_values_guard.pointers.len(),
                output_values_guard.pointers.as_mut_ptr(),
            ))
        };
        self.loaded.engine_cache_hint(completion.finish(result))?;
        Ok(())
    }

    unsafe fn run_dynamic(
        &mut self,
        inputs: &[BorrowedTensor<'_>],
        bindings: &[(usize, DLTensor)],
        _transfers: &mut crate::engines::native::Transfers,
    ) -> Result<Vec<Option<SharedTensor>>> {
        let session = &self.loaded.session;
        // The executor owns these already-routed inputs through completion.
        let values = inputs
            .iter()
            .enumerate()
            .map(|(position, &view)| {
                // ORT TensorRT shape-input workaround: see onnx/tensorrt_shape_inputs.rs.
                let shape_inputs = &self.loaded.shape_inputs;
                // SAFETY: the invocation retains each owner until the SDK binding drops.
                shape_inputs.with_input(position, view.descriptor(), |view| unsafe {
                    borrowed_value(view)
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut binding = session.create_binding()?;
        // This guard drops before bindings, wrappers and input allocations,
        // including when binding or inference fails or unwinds.
        let mut completion = Completion::new(self.loaded.location)?;
        for (name, value) in self.loaded.input_names.iter().zip(&values) {
            binding.bind_input(name.as_str(), value)?;
        }
        for (position, name) in self.loaded.output_names.iter().enumerate() {
            if let Some(output) = bindings.iter().find(|output| output.0 == position) {
                let value = unsafe { borrowed_value(&output.1) }?;
                binding.bind_output(name.as_str(), value)?;
            } else {
                binding.bind_output_to_device(
                    name.as_str(),
                    &memory(self.loaded.output_locations[position])?,
                )?;
            }
        }
        // SAFETY: each invocation owns its binding; shared ORT sessions support
        // concurrent RunWithBinding with distinct bindings and tensor storage.
        let result = unsafe {
            ort::Error::result_from_status((ort::api().RunWithBinding)(
                session.ptr().cast_mut(),
                ptr::null(),
                binding.ptr(),
            ))
        };
        self.loaded.engine_cache_hint(completion.finish(result))?;
        let outputs = bound_outputs(session, &binding)?;
        self.lent.clear();
        let mut results = Vec::with_capacity(outputs.len());
        for (position, value) in outputs.into_iter().enumerate() {
            let name = &self.loaded.output_names[position];
            let tensor = value.downcast_ref::<DynTensorValueType>()?;
            let ValueType::Tensor { shape, .. } = tensor.dtype() else {
                unreachable!()
            };
            // ORT can return newly allocated tensors whose dimensions differ
            // from the declared shape. Establish the producer guarantee here.
            ensure!(
                self.loaded.output_shapes[position].matches(shape),
                "ONNX output {name} does not match declared shape"
            );
            results.push(None);
            // Lend ORT's completed result instead of copying it. The engine
            // copies only what it publishes, before release_outputs.
            let lend = !bindings.iter().any(|output| output.0 == position);
            if lend {
                describe(&value)?;
            }
            self.lent.push(lend.then_some(value));
        }
        Ok(results)
    }
}

/// Describe a completed ORT tensor in place. The value owns its storage and
/// shape metadata, so the descriptor stays valid while the value is retained.
fn describe(value: &DynValue) -> Result<DLTensor> {
    let tensor = value.downcast_ref::<DynTensorValueType>()?;
    let ValueType::Tensor { ty, shape, .. } = tensor.dtype() else {
        unreachable!()
    };
    let info = tensor.memory_info();
    let location = if info.is_cpu_accessible() {
        MemoryLocation::Cpu
    } else {
        ensure!(
            info.allocation_device() == AllocationDevice::CUDA,
            "unsupported ORT output allocation"
        );
        MemoryLocation::Cuda {
            device_id: u32::try_from(info.device_id())?,
        }
    };
    Ok(DLTensor {
        data: tensor.data_ptr().cast_mut(),
        device: dlpack::device(location)?,
        ndim: i32::try_from(shape.len())?,
        dtype: dlpack::dl_type(native_type(*ty)?),
        shape: shape.as_ptr().cast_mut(),
        strides: ptr::null_mut(),
        byte_offset: 0,
    })
}

/// Query producer devices once, then reorder to LEAPP port order.
fn output_locations(session: &Session, names: &[String]) -> Result<Vec<MemoryLocation>> {
    let api = ort::api();
    let mut infos = vec![ptr::null(); session.outputs().len()];
    // SAFETY: the initialized session owns these borrowed metadata pointers.
    unsafe {
        ort::Error::result_from_status((api.SessionGetMemoryInfoForOutputs)(
            session.ptr(),
            infos.as_mut_ptr(),
            infos.len(),
        ))?;
    }
    names
        .iter()
        .map(|name| {
            let position = session
                .outputs()
                .iter()
                .position(|port| port.name() == name)
                .unwrap();
            let info = infos[position];
            ensure!(
                !info.is_null(),
                "ORT returned no memory info for output {name}"
            );
            let mut allocator = ptr::null();
            let mut id = 0;
            // SAFETY: info and its allocator name are owned by the loaded session.
            unsafe {
                ort::Error::result_from_status((api.MemoryInfoGetName)(info, &mut allocator))?;
                ort::Error::result_from_status((api.MemoryInfoGetId)(info, &mut id))?;
                ensure!(
                    !allocator.is_null(),
                    "ORT returned no output allocator name"
                );
                match CStr::from_ptr(allocator).to_bytes() {
                    b"Cpu" => Ok(MemoryLocation::Cpu),
                    b"CudaPinned" => Ok(MemoryLocation::PinnedCpu),
                    b"Cuda" => Ok(MemoryLocation::Cuda {
                        device_id: u32::try_from(id)?,
                    }),
                    _ => anyhow::bail!(
                        "unsupported ORT output allocator {:?}",
                        CStr::from_ptr(allocator)
                    ),
                }
            }
        })
        .collect()
}

fn bound_outputs(session: &Session, binding: &IoBinding) -> Result<Vec<DynValue>> {
    let mut values = ptr::null_mut();
    let mut count = 0;
    // SAFETY: a completed private binding returns owned OrtValues and an array
    // allocated by the supplied live allocator. Free the array after adoption.
    unsafe {
        ort::Error::result_from_status((ort::api().GetBoundOutputValues)(
            binding.ptr(),
            session.allocator().ptr().cast_mut(),
            &mut values,
            &mut count,
        ))?;
        let outputs = if count == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(values, count)
                .iter()
                .map(|&value| {
                    DynValue::from_ptr(
                        NonNull::new(value).expect("ORT returned null output"),
                        Some(session.inner()),
                    )
                })
                .collect()
        };
        session.allocator().free(values);
        Ok(outputs)
    }
}

fn check_ports<'a>(
    ports: impl ExactSizeIterator<Item = (&'a PortSpec, &'a ExecutionShape)>,
    outlets: &[Outlet],
) -> Result<Vec<String>> {
    ensure!(ports.len() == outlets.len(), "model tensor count mismatch");
    let mut remaining: HashMap<_, _> = outlets.iter().map(|port| (port.name(), port)).collect();
    let mut names = Vec::with_capacity(outlets.len());
    for (spec, expected) in ports {
        let outlet = remaining
            .remove(spec.name.as_str())
            .with_context(|| format!("unknown or duplicate model tensor {}", spec.name))?;
        let ValueType::Tensor { ty, shape, .. } = outlet.dtype() else {
            anyhow::bail!("only tensor ports are supported");
        };
        ensure!(
            *ty == ort_type(spec.dtype) && expected.compatible(shape),
            "ONNX port {} has incompatible dtype or shape",
            outlet.name()
        );
        names.push(spec.name.clone());
    }
    Ok(names)
}

struct Prepared {
    input_metadata: Vec<InputMetadata>,
    run_options: ort::session::RunOptions,
    values: Vec<DynValue>,
    _names: Vec<CString>,
    name_ptrs: Vec<*const c_char>,
    inputs: Vec<*const ort::sys::OrtValue>,
    outputs: Vec<*mut ort::sys::OrtValue>,
    cached_inputs: Vec<Option<CachedBinding<NonNull<ort::sys::OrtValue>>>>,
    cached_outputs: Vec<Option<CachedBinding<DynValue>>>,
    api: &'static ort::sys::OrtApi,
}

impl Drop for Prepared {
    fn drop(&mut self) {
        for binding in self.cached_inputs.drain(..).flatten() {
            // SAFETY: this workspace owns the wrappers. CreateTensorWithDataAsOrtValue
            // leaves storage ownership with the caller, and ReleaseValue drops metadata only.
            unsafe { (self.api.ReleaseValue)(binding.value.as_ptr()) };
        }
    }
}

struct CachedBinding<T> {
    key: BindingKey<'static>,
    value: T,
}

/// Metadata for one contiguous ORT binding. Allocation lifetime is a separate
/// requirement from key equality. Compare borrowed shapes and copy only on a miss.
#[derive(Debug, PartialEq, Eq)]
struct BindingKey<'a> {
    address: usize,
    device: (i32, i32),
    dtype: (u8, u8, u16),
    shape: Cow<'a, [i64]>,
    bytes: usize,
}

impl<'a> BindingKey<'a> {
    fn new(tensor: &DLTensor, shape: &'a [i64], bytes: usize) -> Self {
        Self {
            address: tensor.data.addr() + tensor.byte_offset as usize,
            device: (tensor.device.device_type, tensor.device.device_id),
            dtype: (tensor.dtype.code, tensor.dtype.bits, tensor.dtype.lanes),
            shape: Cow::Borrowed(shape),
            bytes,
        }
    }

    fn into_owned(self) -> BindingKey<'static> {
        BindingKey {
            shape: Cow::Owned(self.shape.into_owned()),
            ..self
        }
    }
}

struct InputMetadata {
    info: MemoryInfo<'static>,
    shape: Vec<i64>,
    bytes: usize,
    dtype: ort::sys::ONNXTensorElementDataType,
}

impl InputMetadata {
    fn new(view: BorrowedTensor<'_>) -> Result<Self> {
        let (shape, bytes) = dlpack::layout(view)?;
        Ok(Self {
            info: memory(dlpack::location(view.descriptor().device)?)?,
            shape: shape.to_vec(),
            bytes,
            dtype: ort_type(dlpack::data_type(view.descriptor().dtype)?).into(),
        })
    }
}

struct InputValues<'a> {
    pointers: &'a mut [*const ort::sys::OrtValue],
    owners: &'a [DynValue],
    routes: &'a [InputRoute],
}

impl Drop for InputValues<'_> {
    fn drop(&mut self) {
        for &InputRoute { position, .. } in self.routes {
            self.pointers[position] = self.owners[position].ptr();
        }
    }
}

struct OutputValues<'a> {
    pointers: &'a mut [*mut ort::sys::OrtValue],
    owners: &'a [DynValue],
    bindings: &'a [(usize, DLTensor)],
}
impl Drop for OutputValues<'_> {
    fn drop(&mut self) {
        for binding in self.bindings {
            self.pointers[binding.0] = self.owners[binding.0].ptr().cast_mut();
        }
    }
}

// SAFETY: the workspace mutex serializes access to these handles. Prepared
// storage is workspace-owned. Invocation pointers are used with validated buffers
// supplied for the current run.
unsafe impl Send for Prepared {}

fn synchronize(location: MemoryLocation) -> Result<()> {
    if let MemoryLocation::Cuda { device_id } = location {
        return Ok(cuda::synchronize(device_id)?);
    }
    Ok(location.validate()?)
}

fn select_device(location: MemoryLocation) -> Result<Option<cuda::Device>> {
    match location {
        MemoryLocation::Cuda { device_id } => Ok(Some(cuda::Device::select(device_id)?)),
        _ => Ok(None),
    }
}

struct Completion {
    _device: Option<cuda::Device>,
    location: MemoryLocation,
    finished: bool,
}

impl Completion {
    fn new(location: MemoryLocation) -> Result<Self> {
        Ok(Self {
            _device: select_device(location)?,
            location,
            finished: false,
        })
    }

    fn finish<T>(&mut self, result: ort::Result<T>) -> Result<T> {
        if result.is_err() {
            synchronize(self.location)?;
        }
        self.finished = true;
        Ok(result?)
    }
}

impl Drop for Completion {
    fn drop(&mut self) {
        if !self.finished {
            let _ = synchronize(self.location);
        }
    }
}

// The OrtValue owns a wrapper only. The caller must retain compatible readable
// input or writable output storage and validated metadata through completion.
unsafe fn borrowed_value(descriptor: &DLTensor) -> Result<DynValue> {
    // SAFETY: preparation and invocation boundaries validated this unchanged view.
    let (shape, bytes) = unsafe { dlpack::layout_unchecked(*descriptor) };
    unsafe { borrowed_value_with_layout(descriptor, shape, bytes) }
}

// The caller supplies the validated layout and keeps the storage alive through use.
unsafe fn borrowed_value_with_layout(
    descriptor: &DLTensor,
    shape: &[i64],
    bytes: usize,
) -> Result<DynValue> {
    let info = memory(dlpack::location(descriptor.device)?)?;
    let mut raw = ptr::null_mut();
    // SAFETY: caller supplies the storage lifetime, exclusivity for outputs, and completion.
    unsafe {
        ort::Error::result_from_status((ort::api().CreateTensorWithDataAsOrtValue)(
            info.ptr(),
            descriptor
                .data
                .cast::<u8>()
                .wrapping_add(descriptor.byte_offset as usize)
                .cast(),
            bytes,
            shape.as_ptr(),
            shape.len(),
            ort_type(dlpack::data_type(descriptor.dtype)?).into(),
            &mut raw,
        ))?;
        Ok(DynValue::from_ptr(
            NonNull::new(raw).context("ORT returned null tensor")?,
            None,
        ))
    }
}

fn memory(location: MemoryLocation) -> Result<MemoryInfo<'static>> {
    let (device, id) = match location {
        MemoryLocation::Cpu => (AllocationDevice::CPU, 0),
        MemoryLocation::PinnedCpu => (AllocationDevice::CUDA_PINNED, 0),
        MemoryLocation::Cuda { device_id } => (AllocationDevice::CUDA, i32::try_from(device_id)?),
    };
    Ok(MemoryInfo::new(
        device,
        id,
        AllocatorType::Device,
        MemoryType::Default,
    )?)
}

fn ort_type(dtype: DataType) -> TensorElementType {
    match dtype {
        DataType::Bool => TensorElementType::Bool,
        DataType::Uint8 => TensorElementType::Uint8,
        DataType::Uint16 => TensorElementType::Uint16,
        DataType::Uint32 => TensorElementType::Uint32,
        DataType::Uint64 => TensorElementType::Uint64,
        DataType::Int8 => TensorElementType::Int8,
        DataType::Int16 => TensorElementType::Int16,
        DataType::Int32 => TensorElementType::Int32,
        DataType::Int64 => TensorElementType::Int64,
        DataType::Float16 => TensorElementType::Float16,
        DataType::Bfloat16 => TensorElementType::Bfloat16,
        DataType::Float32 => TensorElementType::Float32,
        DataType::Float64 => TensorElementType::Float64,
    }
}

fn native_type(dtype: TensorElementType) -> Result<DataType> {
    Ok(match dtype {
        TensorElementType::Bool => DataType::Bool,
        TensorElementType::Uint8 => DataType::Uint8,
        TensorElementType::Uint16 => DataType::Uint16,
        TensorElementType::Uint32 => DataType::Uint32,
        TensorElementType::Uint64 => DataType::Uint64,
        TensorElementType::Int8 => DataType::Int8,
        TensorElementType::Int16 => DataType::Int16,
        TensorElementType::Int32 => DataType::Int32,
        TensorElementType::Int64 => DataType::Int64,
        TensorElementType::Float16 => DataType::Float16,
        TensorElementType::Bfloat16 => DataType::Bfloat16,
        TensorElementType::Float32 => DataType::Float32,
        TensorElementType::Float64 => DataType::Float64,
        _ => anyhow::bail!("unsupported ONNX tensor dtype {dtype}"),
    })
}

#[cfg(test)]
#[test]
fn binding_keys_use_effective_address_and_layout() {
    let mut storage = [0_f32; 5];
    let shape = [2, 2];
    let tensor = DLTensor {
        data: storage.as_mut_ptr().cast(),
        device: dlpack::device(MemoryLocation::Cuda { device_id: 0 }).unwrap(),
        dtype: dlpack::dl_type(DataType::Float32),
        ndim: 2,
        shape: ptr::null_mut(),
        strides: ptr::null_mut(),
        byte_offset: 4,
    };
    let key = BindingKey::new(&tensor, &shape, 16).into_owned();
    let rebased = DLTensor {
        data: tensor.data.wrapping_byte_add(4),
        byte_offset: 0,
        ..tensor
    };
    assert_eq!(key, BindingKey::new(&rebased, &[2, 2], 16));

    for changed in [
        DLTensor {
            byte_offset: 0,
            ..tensor
        },
        DLTensor {
            device: dlpack::device(MemoryLocation::Cpu).unwrap(),
            ..tensor
        },
        DLTensor {
            device: dlpack::device(MemoryLocation::Cuda { device_id: 1 }).unwrap(),
            ..tensor
        },
        DLTensor {
            dtype: dlpack::dl_type(DataType::Int32),
            ..tensor
        },
    ] {
        assert_ne!(key, BindingKey::new(&changed, &shape, 16));
    }
    assert_ne!(key, BindingKey::new(&tensor, &[1, 4], 16));
    assert_ne!(key, BindingKey::new(&tensor, &shape, 8));
}
