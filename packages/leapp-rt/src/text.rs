// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{dlpack::BorrowedTensor, Bundle, DataType, ErrorCode, MetadataValue, RuntimeError};
use anyhow::anyhow;

/// An owned CPU uint8 tensor containing a fixed-width UTF-8 string.
#[derive(Debug)]
pub struct PackedString {
    bytes: Vec<u8>,
    shape: [i64; 2],
}

impl PackedString {
    /// Borrow the packed bytes as a contiguous DLPack tensor.
    pub fn as_tensor(&self) -> BorrowedTensor<'_> {
        BorrowedTensor::cpu(&self.bytes, &self.shape).expect("packed string layout")
    }

    /// Borrow the length header, UTF-8 bytes, and padding.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Consume the tensor and return the packed bytes.
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

/// Pack text for a qualified public string port using the bundle's exported width.
pub fn pack_string(bundle: &Bundle, port: &str, text: &str) -> Result<PackedString, RuntimeError> {
    let invalid =
        |message: &str| RuntimeError::new("pack_string", anyhow!("input {port}: {message}"));
    let spec = bundle
        .pipeline_inputs()
        .iter()
        .find(|p| p.name() == port)
        .and_then(|p| bundle.input_info(&p.node, &p.port))
        .ok_or_else(|| {
            RuntimeError::classified(
                ErrorCode::NotFound,
                "pack_string",
                anyhow!("unknown public input {port}"),
            )
        })?;
    let &[1, width] = spec.shape.as_slice() else {
        return Err(invalid("expected a fixed uint8 string port"));
    };
    if width <= 8
        || spec.dtype != DataType::Uint8
        || spec.metadata.get("kind").and_then(MetadataValue::as_str) != Some("string")
    {
        return Err(invalid("expected a fixed uint8 string port"));
    }
    let size = usize::try_from(width).map_err(|_| invalid("string width is too large"))?;
    let capacity = size - 8;
    if text.len() > capacity {
        return Err(invalid(&format!(
            "{} UTF-8 bytes exceed the {capacity}-byte capacity",
            text.len()
        )));
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(size).map_err(|error| {
        RuntimeError::classified(
            ErrorCode::Internal,
            "pack_string",
            anyhow!(error).context(format!("input {port}: failed to allocate packed string")),
        )
    })?;
    bytes.extend_from_slice(&(text.len() as i64).to_le_bytes());
    bytes.extend_from_slice(text.as_bytes());
    bytes.resize(size, 0);
    Ok(PackedString {
        bytes,
        shape: [1, width],
    })
}
