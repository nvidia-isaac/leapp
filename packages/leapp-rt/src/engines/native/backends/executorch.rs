// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pass the verified external tensor data to the plugin without exposing a
//! session option that could override the bundle's weights.
use super::{bridge, BackendPlugin, LoadContext};
use anyhow::{ensure, Context, Result};
use std::collections::HashMap;

pub(super) fn load(context: &LoadContext<'_>) -> Result<Box<dyn BackendPlugin>> {
    let params = &context.spec.original_parameters;
    let mut options = HashMap::new();
    match (params.get("data_path"), params.get("data_sha256sum")) {
        (None, None) => {}
        (Some(path), Some(checksum)) => {
            let path = path
                .as_str()
                .context("ExecuTorch data_path must be a string")?;
            ensure!(
                !path.is_empty() && !path.contains('\0'),
                "invalid ExecuTorch data_path"
            );
            let path = context.spec.parameters.model_path.with_file_name(path);
            let checksum = checksum
                .as_str()
                .context("ExecuTorch data_sha256sum must be a string")?;
            ensure!(
                path.metadata()
                    .with_context(|| format!("ExecuTorch tensor data {}", path.display()))?
                    .is_file(),
                "ExecuTorch tensor data {} is not a regular file",
                path.display()
            );
            crate::bundle::verify_file_sha256(&path, checksum)
                .with_context(|| format!("ExecuTorch tensor data {}", path.display()))?;
            options.insert(
                "executorch.data_path".into(),
                path.to_str()
                    .context("ExecuTorch data_path must be UTF-8")?
                    .into(),
            );
        }
        _ => anyhow::bail!("ExecuTorch data_path and data_sha256sum must be supplied together"),
    }
    bridge::load(
        &LoadContext {
            options: Some(&options),
            ..*context
        },
        "executorch",
        "libleapp_executorch_backend.so",
    )
}
