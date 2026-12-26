// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Independent session state over a shared, backend-independent engine.
//!
//! Feedback/default inputs start from exported safetensors values or zeros at the
//! largest admitted shape. An unbounded feedback or default input needs a saved
//! value. Public inputs and forward routing supersede captured defaults.
//! Publish next-state tensors together only
//! after successful execution, preserving feedback on validation/inference errors.
//! Retain public results independently of reusable workspace, and detach feedback
//! outputs at their public placement before exposing them to writable consumers.
//! Reset and peer creation use captured initial values, never live feedback or
//! reread artifacts; mutable backend model state may remain shared and is not reset.
//! Warmup runs once on synthetic public inputs and keeps the feedback held before it.
pub(crate) mod graph;
mod initial_state;
#[cfg(test)]
#[path = "../tests/unit_tests/session.rs"]
mod tests;
mod warmup;

use crate::{
    bundle::shapes::ExecutionShape,
    dlpack::{BorrowedTensor, OutputBuffer, SharedTensor},
    engines::{self, Engine},
    Bundle, EngineKind, ErrorCode, ExecutionDevice, MemoryLocation, RuntimeError,
};
use anyhow::{ensure, Context};
use indexmap::{IndexMap, IndexSet};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

/// Output placement keyed by logical output names.
#[derive(Debug, Clone, Default)]
pub struct OutputPlacement {
    /// None preserves backend placement; Some requests an explicit location.
    pub default_location: Option<MemoryLocation>,
    pub overrides: HashMap<String, Option<MemoryLocation>>,
}

impl OutputPlacement {
    pub(crate) fn location(&self, name: &str) -> Option<MemoryLocation> {
        self.overrides
            .get(name)
            .copied()
            .unwrap_or(self.default_location)
    }
}

/// Immutable construction options, inherited by every new session.
#[derive(Debug, Clone, Default)]
pub struct SessionOptions {
    pub device: ExecutionDevice,
    pub output_placement: OutputPlacement,
    /// Select the engine once at initialization; new sessions inherit that selection.
    /// Defaults to native.
    pub engine: EngineKind,
    /// Defaults for every node's options. Each node inherits the applicable
    /// defaults for its backend and overrides them with its own `node_options`.
    /// Unknown keys are rejected.
    pub options: HashMap<String, String>,
    /// Options by bundle node name, interpreted by that node's backend. Keys are
    /// `name` or `namespace.name`. See the runtime guide for supported options.
    pub node_options: HashMap<String, HashMap<String, String>>,
    /// Node names whose backend captures their first run as a CUDA graph and
    /// replays it. Requires native CUDA execution, a backend that supports
    /// replay, fixed CUDA bindings and caller-owned public outputs via `run_into`.
    pub cuda_graph_replay: HashSet<String>,
    /// Caller-owned streams by CUDA device ID, used by native GPU execution and
    /// transfers. Missing devices use internal streams. Triton ignores this map.
    /// Peers inherit the same handles; keep them alive through every peer's close.
    pub cuda_streams: HashMap<u32, crate::CudaStream>,
}

/// Managed DLPack public outputs in bundle declaration order, independent of the session.
/// Repeated output declarations share one named entry. Cloning shares storage.
#[derive(Clone)]
pub struct RunResult {
    outputs: IndexMap<String, SharedTensor>,
}

impl RunResult {
    /// Look up an output by its qualified LEAPP `node/port` name.
    pub fn get(&self, name: &str) -> Option<&SharedTensor> {
        self.outputs.get(name)
    }

    /// Iterate through public names and tensors in declaration order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &SharedTensor)> {
        self.outputs
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
    }
}

/// Independent feedback state sharing loaded models with sessions from `new_session`.
/// Separate sessions may be called concurrently; an engine may serialize execution.
/// Model-internal state sharing depends on the backend.
pub struct Session {
    engine: Option<Arc<dyn Engine>>,
    bundle: Bundle,
    output_specs: IndexMap<String, (crate::dlpack::DLDataType, ExecutionShape)>,
    state_location: MemoryLocation,
    public_inputs: IndexSet<String>,
    initial_inputs: IndexMap<String, SharedTensor>,
    inputs: IndexMap<String, SharedTensor>,
    feedback: IndexMap<String, String>,
    feedback_sources: IndexSet<String>,
    placement: OutputPlacement,
    engine_placement: OutputPlacement,
    cuda_graph_replay: bool,
}

impl Session {
    /// Load models and capture initial values on the execution device.
    /// Dynamic state requires an exported initial value; other absent values use zeros.
    pub fn open(bundle: &Bundle, options: SessionOptions) -> Result<Self, RuntimeError> {
        let graph = graph::Graph::new(bundle).map_err(|e| RuntimeError::new("convert", e))?;
        for name in options.output_placement.overrides.keys() {
            if !bundle.pipeline_outputs().iter().any(|p| p.name() == *name) {
                return Err(RuntimeError::new(
                    "state",
                    anyhow::anyhow!("unknown public output {name}"),
                ));
            }
        }
        let engine = engines::open(bundle, &graph, &options)?;
        Self::initialize(bundle, options, &graph, engine)
    }

    fn initialize(
        bundle: &Bundle,
        options: SessionOptions,
        graph: &graph::Graph<'_>,
        engine: Arc<dyn Engine>,
    ) -> Result<Self, RuntimeError> {
        let state_location = match options.device {
            ExecutionDevice::Cpu => MemoryLocation::Cpu,
            ExecutionDevice::Cuda { device_id } => MemoryLocation::Cuda { device_id },
        };
        let initial_inputs =
            initial_state::initial_inputs(bundle, graph, state_location, engine.as_ref())?;
        let feedback: IndexMap<String, String> = bundle
            .0
            .description
            .pipeline
            .feedback_flow
            .iter()
            .flat_map(|(source, targets)| {
                targets
                    .iter()
                    .map(move |target| (target.name(), source.name()))
            })
            .collect();
        let feedback_sources: IndexSet<String> = feedback.values().cloned().collect();
        let output_specs: IndexMap<_, _> = bundle
            .pipeline_outputs()
            .iter()
            .map(|port| {
                let model = &bundle.0.description.models[&port.node];
                let (spec, shape) = model
                    .output_ports()
                    .find(|(spec, _)| spec.name == port.port)
                    .expect("graph validated public outputs");
                let dtype = engines::memory::dlpack::dl_type(spec.dtype);
                (port.name(), (dtype, shape.clone()))
            })
            .collect();
        // SessionOptions and graph routing are immutable after initialization.
        let mut engine_placement = OutputPlacement::default();
        for name in output_specs.keys() {
            engine_placement
                .overrides
                .insert(name.clone(), options.output_placement.location(name));
        }
        for source in &feedback_sources {
            if !output_specs.contains_key(source)
                || options.output_placement.location(source).is_some()
            {
                engine_placement
                    .overrides
                    .insert(source.clone(), Some(state_location));
            }
        }
        let cuda_graph_replay = !options.cuda_graph_replay.is_empty();
        Ok(Self {
            engine: Some(engine),
            bundle: bundle.clone(),
            output_specs,
            state_location,
            public_inputs: bundle.pipeline_inputs().iter().map(|p| p.name()).collect(),
            inputs: initial_inputs.clone(),
            initial_inputs,
            feedback,
            feedback_sources,
            placement: options.output_placement,
            engine_placement,
            cuda_graph_replay,
        })
    }

    /// Immutable bundle snapshot, also available after close.
    pub fn bundle(&self) -> &Bundle {
        &self.bundle
    }

    pub fn is_open(&self) -> bool {
        self.engine.is_some()
    }

    fn engine(&self) -> Result<&Arc<dyn Engine>, RuntimeError> {
        self.engine
            .as_ref()
            .ok_or_else(|| RuntimeError::new("execute", anyhow::anyhow!("session is closed")))
    }

    /// Create an independently initialized session without reloading models or files.
    /// Configuration and captured initial values are inherited; current feedback is not.
    /// ONNX CUDA graph replay does not support peers; use `Session::open` instead.
    pub fn new_session(&self) -> Result<Self, RuntimeError> {
        Ok(Self {
            engine: Some(self.engine()?.clone().new_session()?),
            bundle: self.bundle.clone(),
            output_specs: self.output_specs.clone(),
            state_location: self.state_location,
            public_inputs: self.public_inputs.clone(),
            initial_inputs: self.initial_inputs.clone(),
            inputs: self.initial_inputs.clone(),
            feedback: self.feedback.clone(),
            feedback_sources: self.feedback_sources.clone(),
            placement: self.placement.clone(),
            engine_placement: self.engine_placement.clone(),
            cuda_graph_replay: self.cuda_graph_replay,
        })
    }

    /// Release this session's state and engine reference. Other sessions and results survive.
    pub fn close(&mut self) {
        self.inputs.clear();
        self.initial_inputs.clear();
        self.engine.take();
    }

    /// Restore captured state without rereading files or resetting model-internal state.
    pub fn reset(&mut self) -> Result<(), RuntimeError> {
        self.engine()?;
        self.inputs.clone_from(&self.initial_inputs);
        Ok(())
    }

    /// Replace the value the next run reads for a feedback input, by its qualified
    /// `node/port`, with a copy of `value` on the execution device. The value must
    /// match the input's declared dtype and shape. Runs advance feedback from it as
    /// usual, and reset restores the captured initial value.
    pub fn set_feedback(
        &mut self,
        name: &str,
        value: BorrowedTensor<'_>,
    ) -> Result<(), RuntimeError> {
        let engine = self.engine()?;
        let flow = &self.bundle.0.description.pipeline.feedback_flow;
        let Some(port) = flow.values().flatten().find(|port| port.name() == name) else {
            let error = anyhow::anyhow!("unknown feedback input {name}");
            return Err(RuntimeError::classified(
                ErrorCode::NotFound,
                "state",
                error,
            ));
        };
        let spec = self
            .bundle
            .input_info(&port.node, &port.port)
            .expect("validated feedback input");
        let (shape, _) = engines::memory::dlpack::layout(value).map_err(RuntimeError::from)?;
        let dtype = engines::memory::dlpack::data_type(value.descriptor().dtype).ok();
        if dtype != Some(spec.dtype)
            || shape.len() != spec.shape.len()
            || shape
                .iter()
                .zip(&spec.shape)
                .any(|(&actual, &declared)| declared != -1 && actual != declared)
        {
            let error =
                anyhow::anyhow!("feedback value {name} does not match declared dtype/shape");
            return Err(RuntimeError::new("state", error));
        }
        let value = engine.copy(value, self.state_location)?;
        self.inputs.insert(name.to_owned(), value);
        Ok(())
    }

    /// Run once on synthetic public inputs and discard the results, keeping the
    /// feedback held before the call. Use it to trigger first-run work, such as
    /// Warp compilation, before real data. Each bounded axis uses its largest
    /// admitted size. Rejects unbounded public inputs and `cuda_graph_replay`
    /// sessions. Model-internal state is not restored.
    pub fn warmup(&mut self) -> Result<(), RuntimeError> {
        let engine = self.engine()?;
        if self.cuda_graph_replay {
            let message =
                "CUDA graph replay captures the first run_into() buffers; warmup is unavailable";
            return Err(RuntimeError::new(
                "execute",
                crate::error::Unsupported(message.into()).into(),
            ));
        }
        let inputs = warmup::inputs(&self.bundle, self.state_location, engine.as_ref())?;
        let views = inputs
            .iter()
            // SAFETY: private synthetic tensors stay alive and unpublished through the run.
            .map(|(name, tensor)| (name.as_str(), unsafe { tensor.borrow() }))
            .collect();
        // Runs publish new state tensors and never write held ones, as reset relies on.
        let state = self.inputs.clone();
        let result = self.run(&views);
        self.inputs = state;
        result.map(drop)
    }

    /// Borrow every public input exactly once until synchronous execution completes.
    /// Names and tensors are borrowed from the map; matching is by name, independent
    /// of iteration order. Missing or unknown inputs are errors. Inserting a duplicate
    /// key replaces its earlier value before the runtime receives the map.
    /// Feedback advances only after every output and isolation copy succeeds.
    ///
    /// ```
    /// use lrt::{dlpack::BorrowedTensor, RunResult, RuntimeError, Session};
    /// use std::collections::HashMap;
    ///
    /// fn step(session: &mut Session) -> Result<RunResult, RuntimeError> {
    ///     let values = [1_f32, 2., 3.];
    ///     let name = String::from("model/input");
    ///     let inputs = HashMap::from([
    ///         (name.as_str(), BorrowedTensor::cpu(&values, &[3]).unwrap()),
    ///     ]);
    ///     session.run(&inputs)
    /// }
    /// ```
    pub fn run(
        &mut self,
        inputs: &HashMap<&str, BorrowedTensor<'_>>,
    ) -> Result<RunResult, RuntimeError> {
        self.run_into(inputs, &mut HashMap::new())
    }

    /// Supplied outputs use caller storage; omitted outputs are allocated.
    /// Native backends bind supplied buffers directly; Triton copies ensemble results into them.
    /// The result contains only allocated outputs. Supplied buffers must have
    /// compatible dtype, shape, device and alignment and cannot overlap inputs
    /// or each other. On failure contents are unspecified; feedback is unchanged.
    pub fn run_into(
        &mut self,
        inputs: &HashMap<&str, BorrowedTensor<'_>>,
        buffers: &mut HashMap<&str, OutputBuffer<'_>>,
    ) -> Result<RunResult, RuntimeError> {
        self.execute(inputs, buffers, true).map_err(execution_error)
    }

    /// Submit prepared native TensorRT work without waiting for the GPU.
    ///
    /// # Safety
    /// Use a fixed, stateless TensorRT pipeline with all buffers on one GPU,
    /// one caller stream, and no staging. Order input writes on that stream.
    /// Keep the session, stream, context and allocations alive and exclusive
    /// through completion, including on error. Check stream errors before using
    /// outputs. For external capture, warm the same bindings first, disable
    /// per-model replay and retain everything through graph destruction and
    /// completion of all launches.
    pub unsafe fn enqueue_into(
        &mut self,
        inputs: &HashMap<&str, BorrowedTensor<'_>>,
        buffers: &mut HashMap<&str, OutputBuffer<'_>>,
    ) -> Result<RunResult, RuntimeError> {
        self.execute(inputs, buffers, false)
            .map_err(execution_error)
    }

    fn execute(
        &mut self,
        inputs: &HashMap<&str, BorrowedTensor<'_>>,
        buffers: &mut HashMap<&str, OutputBuffer<'_>>,
        synchronize: bool,
    ) -> anyhow::Result<RunResult> {
        let engine = self.engine()?;
        let mut remaining = buffers.iter();
        while let Some((&name, buffer)) = remaining.next() {
            let (dtype, expected) = self
                .output_specs
                .get(name)
                .with_context(|| format!("unknown public output {name}"))?;
            let descriptor = buffer.descriptor();
            let shape = buffer.shape();
            ensure!(
                (
                    descriptor.dtype.code,
                    descriptor.dtype.bits,
                    descriptor.dtype.lanes
                ) == (dtype.code, dtype.bits, dtype.lanes)
                    && expected.matches(shape),
                "output buffer {name} does not match declared dtype/shape"
            );
            let address = buffer.address();
            for (&other, next) in remaining.clone() {
                let next_descriptor = next.descriptor();
                ensure!(
                    !engines::memory::dlpack::ranges_overlap(
                        descriptor.device,
                        address,
                        buffer.bytes,
                        next_descriptor.device,
                        next.address(),
                        next.bytes
                    ),
                    "output buffers {name} and {other} overlap"
                );
            }
        }
        for name in inputs.keys() {
            ensure!(
                self.public_inputs.contains(*name),
                "unknown public input {name}"
            );
        }
        let mut values = self
            .public_inputs
            .iter()
            .map(|name| {
                Ok((
                    name.as_str(),
                    *inputs
                        .get(name.as_str())
                        .with_context(|| format!("missing public input {name}"))?,
                ))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        // SAFETY: private, ready state leases remain alive and are never exposed to writers.
        values.extend(
            self.inputs
                .iter()
                .map(|(name, tensor)| (name.as_str(), unsafe { tensor.borrow() })),
        );
        if !synchronize {
            // No temporary result allocations or feedback copies may outlive this call.
            ensure!(
                buffers.len() == self.output_specs.len() && self.feedback.is_empty(),
                "unsynchronized execution requires caller-provided outputs and no feedback"
            );
            // SAFETY: only enqueue_into selects this path and transfers completion to the caller.
            unsafe { engine.enqueue(&values, buffers)? };
            return Ok(RunResult {
                outputs: IndexMap::new(),
            });
        }
        let mut outputs = engine.run(&values, &self.engine_placement, buffers)?;
        if !buffers.is_empty() {
            for name in &self.feedback_sources {
                if let Some(buffer) = buffers.get(name.as_str()) {
                    // SAFETY: successful inference initialized this exclusive buffer.
                    outputs.insert(
                        name.clone(),
                        engine.copy(unsafe { buffer.borrow() }, self.state_location)?,
                    );
                }
            }
        }
        let output = |name: &str| -> anyhow::Result<SharedTensor> {
            outputs.get(name).cloned().ok_or_else(|| {
                crate::error::Internal(format!("missing engine output {name}")).into()
            })
        };
        let public_outputs = self
            .output_specs
            .keys()
            .filter(|name| !buffers.contains_key(name.as_str()))
            .map(|name| {
                let value = output(name)?;
                let value = if self.feedback_sources.contains(name) {
                    // SAFETY: completed output storage has not been published to a foreign writer.
                    engine.copy(
                        unsafe { value.borrow() },
                        self.placement
                            .location(name)
                            .unwrap_or_else(|| value.location()),
                    )?
                } else {
                    value
                };
                Ok((name.clone(), value))
            })
            .collect::<anyhow::Result<_>>()?;
        let feedback = self
            .feedback
            .iter()
            .map(|(input, source)| {
                let value = output(source)?;
                let value = if value.location() == self.state_location {
                    value
                } else {
                    // Move private feedback only; the public output keeps its location.
                    engine.copy(unsafe { value.borrow() }, self.state_location)?
                };
                Ok((input.clone(), value))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        self.inputs.extend(feedback);
        Ok(RunResult {
            outputs: public_outputs,
        })
    }
}

fn execution_error(error: anyhow::Error) -> RuntimeError {
    match error.downcast::<RuntimeError>() {
        Ok(error) => error,
        Err(error) => RuntimeError::new("execute", error),
    }
}

#[cfg(test)]
#[path = "../tests/functional_tests/session/state.rs"]
mod native_tests;
