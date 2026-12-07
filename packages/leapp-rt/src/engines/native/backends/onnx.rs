// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! ONNX loading and cached CPU/CUDA bindings, refactored from the native prototype.

// ORT TensorRT shape-input workaround: see onnx/tensorrt_shape_inputs.rs.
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
    collections::HashMap,
    ffi::{c_char, CStr, CString},
    path::PathBuf,
    ptr::{self, NonNull},
    sync::{Arc, Mutex},
};

// ORT's library/environment are process-wide; execution contexts are not.
// Keep the environment with the dynamically loaded library. In particular,
// ort's late ELF finalizer must not release it after CUDA's C++ globals exit.
static LIBRARY: Mutex<Option<(PathBuf, Arc<ort::environment::Environment>)>> = Mutex::new(None);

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
    loaded: Arc<Loaded>,
    // Dynamic results lent to the engine until release_outputs, by position.
    lent: Vec<Option<DynValue>>,
}

struct Loaded {
    session: Session,
    custom_ops: bool,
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
/// The bare key `execution_provider` is interpreted here; on CUDA it defaults to
/// `tensorrt`. `ort.tensorrt.*` and `ort.cuda.*` configure ONNX Runtime's
/// TensorRT and CUDA providers: keys are forwarded unchanged, without the
/// prefix, and override the runtime's defaults.
struct NodeOptions {
    /// TensorRT with CUDA fallback unless `execution_provider: cuda` selects the
    /// CUDA provider alone.
    tensorrt: bool,
    /// TensorRT provider options using ORT's names.
    tensorrt_options: HashMap<String, String>,
    /// CUDA provider options, also applied when it is TensorRT's fallback.
    cuda_options: HashMap<String, String>,
}

impl NodeOptions {
    fn parse(parameters: &HashMap<String, String>) -> Result<Self> {
        let tensorrt = match parameters.get("execution_provider").map(String::as_str) {
            None | Some("tensorrt") => true,
            Some("cuda") => false,
            Some(other) => bail!("execution_provider must be tensorrt or cuda; got {other}"),
        };
        let mut result = Self {
            tensorrt,
            tensorrt_options: HashMap::new(),
            cuda_options: HashMap::new(),
        };
        for (key, value) in parameters {
            ensure!(
                !key.contains('\0') && !value.contains('\0'),
                "options must not contain NUL"
            );
            let (options, name, value) = if let Some(name) = key.strip_prefix("ort.tensorrt.") {
                ensure!(
                    tensorrt,
                    "{key} requires the tensorrt execution provider, but execution_provider \
                     is cuda in node_options or options"
                );
                (&mut result.tensorrt_options, name, value.as_str())
            } else if let Some(name) = key.strip_prefix("ort.cuda.") {
                (&mut result.cuda_options, name, value.as_str())
            } else if let Some((namespace, _)) = key.rsplit_once('.') {
                bail!("unknown ONNX node option namespace {namespace}; expected ort.tensorrt or ort.cuda")
            } else {
                ensure!(
                    key == "execution_provider",
                    "unknown ONNX node option {key}"
                );
                continue;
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
            ensure!(
                options.insert(name.to_owned(), value.to_owned()).is_none(),
                "duplicate provider option {key}"
            );
        }
        Ok(result)
    }
}

/// Checks one node's options, or the ONNX keys of `SessionOptions::options`,
/// before any model loads.
pub(super) fn validate_options(
    parameters: &HashMap<String, String>,
    location: MemoryLocation,
) -> Result<()> {
    NodeOptions::parse(parameters)?;
    ensure!(
        matches!(location, MemoryLocation::Cuda { .. }),
        "ONNX options require CUDA execution"
    );
    Ok(())
}

/// Whether a node with options `own` takes `key` from `SessionOptions::options`:
/// every ONNX key, except TensorRT options for a node that selects the CUDA
/// provider itself.
pub(super) fn inherits(key: &str, own: &HashMap<String, String>) -> bool {
    if key.starts_with("ort.tensorrt.") {
        return own
            .get("execution_provider")
            .is_none_or(|provider| provider != "cuda");
    }
    key == "execution_provider" || key.starts_with("ort.cuda.")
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
        } = *context;
        let mut onnx = NodeOptions::parse(options.unwrap_or(&HashMap::new()))?;
        // TensorRT, the default provider, applies only to CUDA execution.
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
            .with_optimization_level(GraphOptimizationLevel::Level1)
            .map_err(ort::Error::<()>::from)?
            .with_parallel_execution(false)
            .map_err(ort::Error::<()>::from)?
            .with_independent_thread_pool()
            .map_err(ort::Error::<()>::from)?;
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
        // Reuse the optional Warp custom-op adapter installed for ONNX Runtime.
        let custom = directory.join("onnxruntime/libleapp_wrp_onnx_custom_op.so");
        let custom_ops = match custom.symlink_metadata() {
            Ok(_) => true,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
            Err(error) => {
                return Err(error).with_context(|| {
                    format!("inspect ONNX custom operators {}", custom.display())
                });
            }
        };
        if custom_ops {
            builder = builder
                .with_operator_library(&custom)
                .map_err(ort::Error::<()>::from)
                .with_context(|| format!("register ONNX custom operators {}", custom.display()))?;
        }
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
                custom_ops,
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
        self.loaded.custom_ops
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
            usize::from(!self.loaded.custom_ops)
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
    ) -> Result<()> {
        let prepared = self.prepared.as_mut().context("unprepared ONNX model")?;
        let api = ort::api();
        let output_values = outputs
            .iter()
            .map(|output| unsafe { borrowed_value(&output.1) })
            .collect::<Result<Vec<_>>>()?;
        let output_values_guard = OutputValues {
            pointers: &mut prepared.outputs,
            owners: &prepared.values[prepared.inputs.len()..],
            bindings: outputs,
        };
        for (output, value) in outputs.iter().zip(&output_values) {
            output_values_guard.pointers[output.0] = value.ptr().cast_mut();
        }
        // Reuse the pointer array, but release all caller-backed handles on return.
        let mut values = InputValues {
            pointers: &mut prepared.inputs,
            owners: &prepared.values,
            routes,
            initialized: 0,
            api,
        };
        // Drop this guard before the wrappers, including on failure or unwind.
        let mut completion = Completion::new(self.loaded.location)?;
        for &InputRoute { position, boundary } in routes {
            let metadata = &prepared.input_metadata[position];
            let descriptor = inputs[boundary].1.descriptor();
            let mut raw = ptr::null_mut();
            // Boundary validation checked this run's shape, dtype, contiguous layout
            // and device. Only immutable model metadata survives between calls.
            unsafe {
                ort::Error::result_from_status((api.CreateTensorWithDataAsOrtValue)(
                    metadata.info.ptr(),
                    descriptor
                        .data
                        .cast::<u8>()
                        .wrapping_add(descriptor.byte_offset as usize)
                        .cast(),
                    metadata.bytes,
                    metadata.shape.as_ptr(),
                    metadata.shape.len(),
                    metadata.dtype,
                    &mut raw,
                ))?;
            }
            values.pointers[position] = NonNull::new(raw)
                .context("ORT returned null borrowed tensor")?
                .as_ptr();
            values.initialized += 1;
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
    initialized: usize,
    api: &'static ort::sys::OrtApi,
}

impl Drop for InputValues<'_> {
    fn drop(&mut self) {
        for &InputRoute { position, .. } in &self.routes[..self.initialized] {
            // SAFETY: only successfully created caller-backed wrappers are released;
            // completion drained all work. Forwarded inputs keep their prepared wrappers.
            unsafe { (self.api.ReleaseValue)(self.pointers[position].cast_mut()) };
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

// SAFETY: pointers refer to owned wrappers/names and fixed workspace storage.
// The workspace mutex exclusively owns these handles and all referenced buffers.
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
