// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{bundle::BundleHandle, ffi};
use lrt::{EngineKind, ExecutionDevice, MemoryLocation, RunResult, SessionOptions};

pub struct SessionHandle(Option<leapp_rt_bindings::SessionHandle>);

pub struct ResultHandle(Option<RunResult>);

pub fn engine_default() -> ffi::EngineKind {
    match EngineKind::default() {
        EngineKind::Native => ffi::EngineKind::Native,
        EngineKind::Triton => ffi::EngineKind::Triton,
    }
}

pub fn session_new() -> Box<SessionHandle> {
    Box::new(SessionHandle(None))
}

pub fn result_new() -> Box<ResultHandle> {
    Box::new(ResultHandle(None))
}

/// # Safety
/// The caller retains the CUDA streams, their primary contexts and any green
/// contexts through initialization and until all sessions and peers close.
#[allow(clippy::too_many_arguments)]
pub unsafe fn session_open(
    bundle: &BundleHandle,
    engine: ffi::EngineKind,
    device: ffi::Location,
    output_location: ffi::Location,
    overrides: &[ffi::Placement],
    defaults: &[ffi::Parameter],
    node_options: &[ffi::NodeOptions],
    cuda_graph_replay: &[ffi::ReplayNode],
    cuda_streams: &[ffi::DeviceStream],
    output: &mut SessionHandle,
) -> ffi::StatusData {
    if output.0.is_some() {
        return crate::invalid("session destination is not empty");
    }
    let Some(bundle) = &bundle.0 else {
        return crate::invalid("bundle is empty");
    };
    let device = match location(device) {
        Ok(MemoryLocation::Cpu) => ExecutionDevice::Cpu,
        Ok(MemoryLocation::Cuda { device_id }) => ExecutionDevice::Cuda { device_id },
        Ok(_) => return crate::invalid("pinned memory is not an execution device"),
        Err(e) => return e,
    };
    let mut options = SessionOptions {
        engine: match engine {
            ffi::EngineKind::Triton => EngineKind::Triton,
            ffi::EngineKind::Native => EngineKind::Native,
            _ => return crate::invalid("unsupported engine; expected Triton or Native"),
        },
        ..SessionOptions::default()
    };
    options.output_placement.default_location = match optional_location(output_location) {
        Ok(v) => v,
        Err(e) => return e,
    };
    for p in overrides {
        let location = match optional_location(ffi::Location {
            memory: p.location.memory,
            device: p.location.device,
            present: p.location.present,
        }) {
            Ok(v) => v,
            Err(e) => return e,
        };
        let name = match std::str::from_utf8(&p.name) {
            Ok(v) => v.to_owned(),
            Err(_) => return crate::invalid("output name is not UTF-8"),
        };
        options.output_placement.overrides.insert(name, location);
    }
    options.device = device;
    let parameters = |entries: &[ffi::Parameter]| {
        entries
            .iter()
            .map(|parameter| {
                match (
                    std::str::from_utf8(&parameter.key),
                    std::str::from_utf8(&parameter.value),
                ) {
                    (Ok(key), Ok(value)) => Ok((key.to_owned(), value.to_owned())),
                    _ => Err(crate::invalid("option key or value is not UTF-8")),
                }
            })
            .collect::<Result<_, _>>()
    };
    options.options = match parameters(defaults) {
        Ok(v) => v,
        Err(e) => return e,
    };
    for entry in node_options {
        let node = match std::str::from_utf8(&entry.node) {
            Ok(v) => v.to_owned(),
            Err(_) => return crate::invalid("node options name is not UTF-8"),
        };
        match parameters(&entry.parameters) {
            Ok(v) => options.node_options.insert(node, v),
            Err(e) => return e,
        };
    }
    for entry in cuda_graph_replay {
        let node = match std::str::from_utf8(&entry.name) {
            Ok(node) => node.to_owned(),
            Err(_) => return crate::invalid("CUDA graph replay node name is not UTF-8"),
        };
        options.cuda_graph_replay.insert(node);
    }
    for stream in cuda_streams {
        // SAFETY: the C++ SessionOptions contract borrows a live CUDA stream
        // from the caller through initialization and the lifetime of every peer.
        options.cuda_streams.insert(stream.device, unsafe {
            lrt::CudaStream::from_raw(stream.address as *mut _)
        });
    }
    crate::binding_status(
        leapp_rt_bindings::SessionHandle::open(bundle, options).map(|runtime| {
            output.0 = Some(runtime);
        }),
    )
}

pub fn session_close(session: &SessionHandle) -> ffi::StatusData {
    match &session.0 {
        Some(r) => crate::binding_status(r.close()),
        None => crate::success(),
    }
}

pub fn session_duplicate(session: &SessionHandle, output: &mut SessionHandle) -> ffi::StatusData {
    if output.0.is_some() {
        return crate::invalid("session destination is not empty");
    }
    let Some(session) = &session.0 else {
        return crate::invalid("session is empty");
    };
    crate::binding_status(session.new_session().map(|s| {
        output.0 = Some(s);
    }))
}

pub fn session_reset(session: &SessionHandle) -> ffi::StatusData {
    let Some(session) = &session.0 else {
        return crate::invalid("session is empty");
    };
    crate::binding_status(session.reset())
}

pub fn session_warmup(session: &SessionHandle) -> ffi::StatusData {
    let Some(session) = &session.0 else {
        return crate::invalid("session is empty");
    };
    crate::binding_status(session.warmup())
}

/// # Safety
/// The value must reference live, ready, immutable storage at its declared location.
pub unsafe fn session_set_feedback(
    session: &SessionHandle,
    name: &[u8],
    value: usize,
) -> ffi::StatusData {
    let Some(session) = &session.0 else {
        return crate::invalid("session is empty");
    };
    let Ok(name) = std::str::from_utf8(name) else {
        return crate::invalid("feedback name is not UTF-8");
    };
    // SAFETY: Session::SetFeedback requires a valid, ready descriptor until return.
    let value =
        unsafe { lrt::dlpack::BorrowedTensor::new(&*(value as *const lrt::dlpack::DLTensor)) };
    crate::binding_status(session.set_feedback(name, value))
}

/// # Safety
/// Inputs must reference live, ready, immutable storage at their declared locations.
/// Retain metadata until return and storage through GPU completion. For
/// synchronize=false the caller accepts Session::enqueue_into's safety contract.
pub unsafe fn session_run(
    session: &SessionHandle,
    inputs: &[ffi::Input],
    buffers: &[ffi::Input],
    synchronize: bool,
    output: &mut ResultHandle,
) -> ffi::StatusData {
    let Some(session) = &session.0 else {
        return crate::invalid("session is empty");
    };
    let views = inputs
        .iter()
        .map(|input| {
            let ptr = input.descriptor as *const lrt::dlpack::DLTensor;
            if ptr.is_null() {
                return Err(crate::invalid("null DLPack input"));
            }
            // SAFETY: Session::Run requires valid descriptors, metadata, and ready
            // storage through completion on the configured stream.
            let view = unsafe { lrt::dlpack::BorrowedTensor::new(&*ptr) };
            let name = std::str::from_utf8(&input.name)
                .map_err(|_| crate::invalid("input name is not UTF-8"))?;
            Ok((name, view))
        })
        .try_fold(
            std::collections::HashMap::with_capacity(inputs.len()),
            |mut map, item| {
                let (name, value) = item?;
                if map.insert(name, value).is_some() {
                    return Err(crate::invalid("duplicate input name"));
                }
                Ok(map)
            },
        );
    let views = match views {
        Ok(v) => v,
        Err(e) => return e,
    };
    let mut outputs = std::collections::HashMap::new();
    for buffer in buffers {
        let ptr = buffer.descriptor as *const lrt::dlpack::DLTensor;
        if ptr.is_null() {
            return crate::invalid("null output buffer");
        }
        let name = match std::str::from_utf8(&buffer.name) {
            Ok(name) => name,
            Err(_) => return crate::invalid("output name is not UTF-8"),
        };
        // SAFETY: C++ Run requires live exclusive output storage through completion.
        let value = match unsafe { lrt::dlpack::OutputBuffer::new(&*ptr) } {
            Ok(value) => value,
            Err(error) => {
                return crate::binding_status(Err(leapp_rt_bindings::Error::Runtime(error)))
            }
        };
        if outputs.insert(name, value).is_some() {
            return crate::invalid("duplicate output name");
        }
    }
    // SAFETY: C++ callers opting out retain the session and all buffers.
    let result = if synchronize {
        session.run_into(&views, &mut outputs)
    } else {
        session.with_session(|session| unsafe { session.enqueue_into(&views, &mut outputs) })
    };
    crate::binding_status(result.map(|r| {
        output.0 = Some(r);
    }))
}

pub fn result_names(result: &ResultHandle) -> Vec<String> {
    result
        .0
        .as_ref()
        .map(|r| r.iter().map(|(n, _)| n.into()).collect())
        .unwrap_or_default()
}

pub fn result_tensor(result: &ResultHandle, name: &[u8], output: &mut usize) -> ffi::StatusData {
    let Some(result) = &result.0 else {
        return crate::invalid("result is empty");
    };
    let name = match std::str::from_utf8(name) {
        Ok(v) => v,
        Err(_) => return crate::invalid("output name is not UTF-8"),
    };
    match result.get(name) {
        Some(t) => {
            *output = t.export(true).into_raw().0 as usize;
            crate::success()
        }
        None => crate::error(
            lrt::ErrorCode::NotFound,
            "execute",
            format!("output {name} not found"),
        ),
    }
}

fn optional_location(v: ffi::Location) -> Result<Option<MemoryLocation>, ffi::StatusData> {
    v.present.then(|| location(v)).transpose()
}

pub fn location(v: ffi::Location) -> Result<MemoryLocation, ffi::StatusData> {
    match v.memory {
        ffi::Memory::Cpu if v.device == 0 => Ok(MemoryLocation::Cpu),
        ffi::Memory::Pinned if v.device == 0 => Ok(MemoryLocation::PinnedCpu),
        ffi::Memory::Cuda => Ok(MemoryLocation::Cuda {
            device_id: v.device,
        }),
        _ => Err(crate::invalid("invalid memory location")),
    }
}
