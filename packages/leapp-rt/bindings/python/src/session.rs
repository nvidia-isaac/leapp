// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{
    bundle::PyBundle,
    dlpack::{import_items, Output},
};
use leapp_rt_bindings::{Error, SessionHandle};
use lrt::dlpack::{BorrowedTensor, OutputBuffer};
use lrt::{EngineKind, ExecutionDevice, RunResult, SessionOptions};
use pyo3::{
    class::gc::{PyTraverseError, PyVisit},
    exceptions::{PyKeyError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PyTuple},
};
use std::{collections::HashMap, sync::Mutex};

fn binding_error(py: Python<'_>, error: Error) -> PyErr {
    crate::runtime_error(py, &error, error.code(), error.phase())
}

// Snapshot the owners before invoking any Python stream methods.
fn import_cuda_streams(
    streams: &Bound<'_, PyAny>,
    options: &mut SessionOptions,
) -> PyResult<Option<Py<PyTuple>>> {
    let py = streams.py();
    let streams: HashMap<u32, Py<PyAny>> = streams.extract()?;
    if streams.is_empty() {
        return Ok(None);
    }
    for (&device, owner) in &streams {
        let protocol = owner
            .bind(py)
            .getattr_opt("__cuda_stream__")?
            .ok_or_else(|| {
                PyTypeError::new_err("cuda_streams values must implement __cuda_stream__()")
            })?;
        let (version, address): (u32, usize) = protocol.call0()?.extract()?;
        if version != 0 {
            return Err(PyValueError::new_err(format!(
                "unsupported CUDA stream protocol version {version}"
            )));
        }
        // SAFETY: the protocol supplies a live native handle. Every peer
        // retains the exporting object until its native session is closed.
        options.cuda_streams.insert(device, unsafe {
            lrt::CudaStream::from_raw(address as *mut _)
        });
    }
    Ok(Some(PyTuple::new(py, streams.into_values())?.unbind()))
}

#[pyclass(name = "Session", frozen, module = "lrt")]
pub struct PySession {
    inner: SessionHandle,
    // Drop the native session before its stream owners, including on implicit close.
    stream_owners: Mutex<Option<Py<PyTuple>>>,
}

#[pymethods]
impl PySession {
    #[staticmethod]
    #[pyo3(signature = (bundle, options=None))]
    /// Load a bundle using SessionOptions.
    fn open(
        py: Python<'_>,
        bundle: &Bound<'_, PyBundle>,
        options: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut opts = SessionOptions::default();
        let mut stream_owners = None;
        if let Some(options) = options {
            opts.options = options.getattr("options")?.extract()?;
            opts.node_options = options.getattr("node_options")?.extract()?;
            opts.cuda_graph_replay = options.getattr("cuda_graph_replay")?.extract()?;
            let engine: String = options.getattr("engine")?.extract()?;
            opts.engine = match engine.as_str() {
                "triton" => EngineKind::Triton,
                "native" => EngineKind::Native,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown engine '{engine}'; expected 'triton' or 'native'"
                    )))
                }
            };
            let device: String = options.getattr("device")?.extract()?;
            opts.device = match crate::location(&device)? {
                lrt::MemoryLocation::Cpu => ExecutionDevice::Cpu,
                lrt::MemoryLocation::Cuda { device_id } => ExecutionDevice::Cuda { device_id },
                _ => {
                    return Err(PyTypeError::new_err(
                        "execution device must be cpu or cuda:<device_id>",
                    ))
                }
            };
            let output_device: Option<String> = options.getattr("output_device")?.extract()?;
            opts.output_placement.default_location =
                output_device.as_deref().map(crate::location).transpose()?;
            let overrides: HashMap<String, Option<String>> =
                options.getattr("output_overrides")?.extract()?;
            for (name, device) in overrides {
                opts.output_placement
                    .overrides
                    .insert(name, device.as_deref().map(crate::location).transpose()?);
            }
            if opts.engine == EngineKind::Native {
                if let Some(streams) = options.getattr_opt("cuda_streams")? {
                    stream_owners = import_cuda_streams(&streams, &mut opts)?;
                }
            }
        }
        if opts.engine == EngineKind::Native {
            // Discovery reports only problems with the backends this bundle uses.
            let cuda = matches!(opts.device, ExecutionDevice::Cuda { .. });
            py.import("lrt._backends")?
                .call_method1("configure", (bundle, cuda))
                .map_err(|error| {
                    crate::runtime_error(py, error, lrt::ErrorCode::Unsupported, "load")
                })?;
        }
        let source = &bundle.get().inner;
        let inner = py
            .detach(|| SessionHandle::open(source, opts))
            .map_err(|e| binding_error(py, e))?;
        Ok(Self {
            inner,
            stream_owners: Mutex::new(stream_owners),
        })
    }

    /// Return the bundle snapshot retained at open.
    fn bundle(&self) -> PyBundle {
        PyBundle {
            inner: self.inner.bundle().clone(),
        }
    }

    /// Create an independent feedback state and execution session.
    fn new_session(&self, py: Python<'_>) -> PyResult<PySession> {
        // Retain owners before releasing the GIL: another thread can close
        // the parent immediately after the native peer has been created.
        let owners = self
            .stream_owners
            .lock()
            .unwrap()
            .as_ref()
            .map(|o| o.clone_ref(py));
        let inner = py
            .detach(|| self.inner.new_session())
            .map_err(|e| binding_error(py, e))?;
        Ok(PySession {
            inner,
            stream_owners: Mutex::new(owners),
        })
    }

    /// Wait for active calls and close this session.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let result = py.detach(|| self.inner.close());
        // Run Python finalizers outside the mutex, after native teardown.
        let owners = self.stream_owners.lock().unwrap().take();
        drop(owners);
        result.map_err(|e| binding_error(py, e))
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(self.stream_owners.lock().unwrap().as_ref())
    }

    fn __clear__(&self, py: Python<'_>) -> PyResult<()> {
        self.close(py)
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        let inner = &slf.inner;
        if !slf
            .py()
            .detach(|| inner.is_open())
            .map_err(|e| binding_error(slf.py(), e))?
        {
            return Err(crate::runtime_error(
                slf.py(),
                "session is closed",
                lrt::ErrorCode::InvalidArgument,
                "execute",
            ));
        }
        Ok(slf)
    }

    fn __exit__(
        &self,
        py: Python<'_>,
        _ty: &Bound<'_, PyAny>,
        _value: &Bound<'_, PyAny>,
        _traceback: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.close(py)
    }
    /// Run with all public inputs. By default, wait for completion.
    ///
    /// With synchronize=False, order work on the configured TensorRT stream.
    /// Keep the session and zero-copy CUDA buffers alive and exclusive until
    /// completion (even on error) and through destruction of any captured graph.
    #[pyo3(signature = (inputs, *, outputs=None, synchronize=true))]
    fn run(
        &self,
        py: Python<'_>,
        inputs: &Bound<'_, PyAny>,
        outputs: Option<&Bound<'_, PyAny>>,
        synchronize: bool,
    ) -> PyResult<PyRunResult> {
        let [owned, owned_outputs] = import_items(py, inputs, outputs, synchronize)?;
        let views = owned
            .iter()
            .map(|(name, value)| -> PyResult<_> {
                let descriptor = value
                    .descriptor()
                    .map_err(pyo3::exceptions::PyBufferError::new_err)?;
                // SAFETY: the lease covers the call. For enqueue, the caller
                // owns storage and orders all accesses on the execution stream.
                Ok((name.as_str(), unsafe { BorrowedTensor::new(descriptor) }))
            })
            .try_fold(HashMap::with_capacity(owned.len()), |mut views, item| {
                let (name, tensor) = item?;
                if views.insert(name, tensor).is_some() {
                    return Err(PyValueError::new_err("duplicate input name"));
                }
                Ok(views)
            })?;
        let mut buffers = HashMap::new();
        for (name, output) in &owned_outputs {
            let flags = output
                .flags()
                .map_err(pyo3::exceptions::PyBufferError::new_err)?;
            if flags
                & (lrt::dlpack::DLPACK_FLAG_BITMASK_READ_ONLY
                    | lrt::dlpack::DLPACK_FLAG_BITMASK_IS_COPIED)
                != 0
            {
                return Err(pyo3::exceptions::PyBufferError::new_err(
                    "output buffer must be writable and exported without copying",
                ));
            }
            // SAFETY: the lease covers the call and the caller retains exclusive
            // writable storage until completion. Execution rejects overlap.
            let buffer = unsafe {
                OutputBuffer::new(
                    output
                        .descriptor()
                        .map_err(pyo3::exceptions::PyBufferError::new_err)?,
                )
            }
            .map_err(|e| crate::execution_error(py, e))?;
            if buffers.insert(name.as_str(), buffer).is_some() {
                return Err(PyValueError::new_err("duplicate output name"));
            }
        }
        let result = py
            .detach(|| {
                if synchronize {
                    self.inner.run_into(&views, &mut buffers)
                } else {
                    // SAFETY: the caller accepts enqueue_into's lifetime and
                    // stream-ordering contract, including on partial failure.
                    self.inner.with_session(|session| unsafe {
                        session.enqueue_into(&views, &mut buffers)
                    })
                }
            })
            .map_err(|e| binding_error(py, e))?;
        Ok(PyRunResult { inner: result })
    }

    /// Run once on synthetic inputs, keeping the feedback held before the call.
    fn warmup(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.warmup())
            .map_err(|e| binding_error(py, e))
    }

    /// Restore this session's explicit feedback state to its initial values.
    fn reset(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.reset())
            .map_err(|e| binding_error(py, e))
    }

    /// Copy a DLPack tensor into the value the next run reads for a feedback input.
    fn set_feedback(&self, py: Python<'_>, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let items = PyDict::new(py);
        items.set_item(name, value)?;
        let [owned, _] = import_items(py, items.as_any(), None, true)?;
        let descriptor = owned[0]
            .1
            .descriptor()
            .map_err(pyo3::exceptions::PyBufferError::new_err)?;
        // SAFETY: the producer lease retains metadata/storage; import drained CUDA work.
        let value = unsafe { BorrowedTensor::new(descriptor) };
        py.detach(|| self.inner.set_feedback(name, value))
            .map_err(|e| binding_error(py, e))
    }
}

#[pyclass(name = "RunResult", frozen, module = "lrt")]
pub struct PyRunResult {
    inner: RunResult,
}

#[pymethods]
impl PyRunResult {
    fn __getitem__(&self, name: &str) -> PyResult<Output> {
        self.inner
            .get(name)
            .map(|t| Output { inner: t.clone() })
            .ok_or_else(|| PyKeyError::new_err(name.to_string()))
    }

    fn __len__(&self) -> usize {
        self.inner.iter().count()
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            self.inner.iter().map(|(name, _)| name).collect::<Vec<_>>(),
        )
    }
}
