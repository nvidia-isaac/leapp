// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python adapters over the Rust bundle/session APIs and shared lifecycle layer.
//!
//! Building/importing the extension must not require Triton or CUDA SDKs. NumPy
//! is the package dependency; PyTorch and CuPy are optional DLPack consumers and
//! producers. Keep array operations, conversions, and transfers in those libraries
//! rather than introducing a second tensor API here. Loading, execution, reset,
//! and close release the GIL while the shared handle serializes one session.

#![deny(unsafe_op_in_unsafe_fn)]

mod bundle;
mod dlpack;
mod session;

use lrt::{EngineKind, ErrorCode, MemoryLocation};
use pyo3::{
    create_exception,
    exceptions::{PyException, PyValueError},
    prelude::*,
};

create_exception!(lrt, BundleError, PyException);

create_exception!(lrt, RuntimeError, PyException);

fn diagnostic(py: Python<'_>, error: PyErr, code: ErrorCode, phase: &str) -> PyErr {
    let value = error.value(py);
    let result = (|| -> PyResult<()> {
        let code = py
            .import("lrt")?
            .getattr("ErrorCode")?
            .call1((code as i32,))?;
        value.setattr("code", code)?;
        value.setattr("phase", phase)?;
        value.setattr("message", value.str()?)?;
        Ok(())
    })();
    result.err().unwrap_or(error)
}

fn runtime_error(
    py: Python<'_>,
    error: impl std::fmt::Display,
    code: ErrorCode,
    phase: &str,
) -> PyErr {
    diagnostic(py, RuntimeError::new_err(error.to_string()), code, phase)
}

fn execution_error(py: Python<'_>, error: lrt::RuntimeError) -> PyErr {
    runtime_error(py, &error, error.code(), error.phase())
}

fn location(text: &str) -> PyResult<MemoryLocation> {
    match text {
        "cpu" => Ok(MemoryLocation::Cpu),
        "pinned" => Ok(MemoryLocation::PinnedCpu),
        _ => text
            .strip_prefix("cuda:")
            .and_then(|s| s.parse().ok())
            .map(|device_id| MemoryLocation::Cuda { device_id })
            .ok_or_else(|| PyValueError::new_err("expected cpu, pinned, or cuda:<device_id>")),
    }
}

#[pymodule(gil_used = true)]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(
        "_DEFAULT_ENGINE",
        match EngineKind::default() {
            EngineKind::Native => "native",
            EngineKind::Triton => "triton",
        },
    )?;
    m.add("BundleError", m.py().get_type::<BundleError>())?;
    m.add("RuntimeError", m.py().get_type::<RuntimeError>())?;
    m.add_class::<bundle::PyBundle>()?;
    let pack_string = wrap_pyfunction!(bundle::pack_string, m)?;
    pack_string.setattr("__module__", "lrt")?;
    m.add_function(pack_string)?;
    m.add_class::<bundle::PortRef>()?;
    m.add_class::<bundle::PortSpec>()?;
    m.add_class::<bundle::MetadataMapping>()?;
    m.add_class::<session::PySession>()?;
    m.add_class::<session::PyRunResult>()?;
    m.add_class::<dlpack::Output>()?;
    Ok(())
}
