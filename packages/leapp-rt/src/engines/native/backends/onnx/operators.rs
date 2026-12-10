// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use ort::{operator::OperatorDomain, session::builder::SessionBuilder, AsPointer};
use std::{ffi::c_void, ptr};

unsafe extern "C" {
    fn leapp_warp_attach(
        options: *mut ort::sys::OrtSessionOptions,
        api: *const ort::sys::OrtApi,
        domain: *mut *mut c_void,
    ) -> ort::sys::OrtStatusPtr;
    fn leapp_warp_used(domain: *const c_void) -> bool;
    fn leapp_warp_release(domain: *mut c_void);
}

struct WarpDomain(*mut c_void);

// SAFETY: ORT only reads the descriptors. Kernel creation sets an atomic flag.
unsafe impl Send for WarpDomain {}
unsafe impl Sync for WarpDomain {}

impl WarpDomain {
    fn used(&self) -> bool {
        // SAFETY: the adapter retains the domain until Drop.
        unsafe { leapp_warp_used(self.0) }
    }
}

impl Drop for WarpDomain {
    fn drop(&mut self) {
        // SAFETY: the owning backend drops the ORT session before this domain.
        unsafe { leapp_warp_release(self.0) }
    }
}

/// ORT retains the Rust text domain. Keep the C++ Warp domain alive until the session drops.
pub(super) struct BuiltinOperators {
    warp: WarpDomain,
}

impl BuiltinOperators {
    /// Attach built-in ONNX domains before loading the model. This must work on a CPU-only host.
    pub(super) fn attach(builder: SessionBuilder) -> ort::Result<(SessionBuilder, Self)> {
        let text = OperatorDomain::new("com.leapp.text")?
            .add(crate::tokenizer::engine::HfTokenizerUtf8)?;
        let mut builder = builder
            .with_operators(text)
            .map_err(ort::Error::<()>::from)?;
        let mut domain = ptr::null_mut();
        // SAFETY: on success the adapter returns ownership of one per-session domain.
        unsafe {
            ort::Error::result_from_status(leapp_warp_attach(
                builder.ptr_mut(),
                ort::api(),
                &mut domain,
            ))?;
        }
        Ok((
            builder,
            Self {
                warp: WarpDomain(domain),
            },
        ))
    }

    /// Peers share a guard when ORT instantiated a Warp kernel for this model.
    pub(super) fn needs_guard(&self) -> bool {
        self.warp.used()
    }

    /// Whether an ordinary prepared run may borrow caller input buffers. CUDA replay sets its own alignment.
    pub(super) fn allows_borrowed_inputs(&self) -> bool {
        !self.warp.used()
    }
}
