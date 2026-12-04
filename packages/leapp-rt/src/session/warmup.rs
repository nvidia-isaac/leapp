// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Synthetic public inputs for `Session::warmup`. Floating-point elements are
//! uniform in [-1, 1) from a fixed seed, so warmups are reproducible; integer
//! and boolean elements stay zero because they often index or mask other data.

use super::initial_state::host_tensor;
use crate::{
    dlpack::SharedTensor, engines::Engine, error::Unsupported, Bundle, DataType, MemoryLocation,
    RuntimeError,
};

const SEED: u64 = 0x1EA9_5EED;

/// One tensor per public input at its largest admitted shape on `location`.
pub(super) fn inputs(
    bundle: &Bundle,
    location: MemoryLocation,
    engine: &dyn Engine,
) -> Result<Vec<(String, SharedTensor)>, RuntimeError> {
    let mut state = SEED;
    bundle
        .pipeline_inputs()
        .iter()
        .map(|port| {
            let (spec, contract) = bundle
                .input_port(&port.node, &port.port)
                .expect("graph validated public inputs");
            let Some(shape) = contract.max_shape() else {
                let message = format!("warmup cannot synthesize dynamic public input {port}");
                return Err(RuntimeError::new("execute", Unsupported(message).into()));
            };
            let tensor = host_tensor(spec.dtype, &shape, location, engine, |bytes| {
                fill(spec.dtype, bytes, &mut state)
            })
            .map_err(|e| RuntimeError::new("execute", e))?;
            Ok((port.name(), tensor))
        })
        .collect()
}

/// Writes native-endian floating-point elements; other dtypes keep their bytes.
pub(super) fn fill(dtype: DataType, bytes: &mut [u8], state: &mut u64) {
    let width = match dtype {
        DataType::Float64 => 8,
        DataType::Float32 => 4,
        DataType::Float16 | DataType::Bfloat16 => 2,
        _ => return,
    };
    for element in bytes.chunks_exact_mut(width) {
        let random = next(state);
        match dtype {
            DataType::Float64 => element.copy_from_slice(&unit_f64(random).to_ne_bytes()),
            DataType::Float32 => element.copy_from_slice(&unit_f32(random).to_ne_bytes()),
            DataType::Float16 => element.copy_from_slice(&f16_bits(unit_f32(random)).to_ne_bytes()),
            // bfloat16 is the upper half of a float32.
            _ => {
                element.copy_from_slice(&((unit_f32(random).to_bits() >> 16) as u16).to_ne_bytes())
            }
        }
    }
}

/// SplitMix64.
fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

// The top 24 or 53 bits scaled to [0, 2) are exact before the shift to [-1, 1).
fn unit_f32(random: u64) -> f32 {
    (random >> 40) as f32 * f32::powi(2., -23) - 1.
}

fn unit_f64(random: u64) -> f64 {
    (random >> 11) as f64 * f64::powi(2., -52) - 1.
}

/// Truncates a float32 with magnitude below 1 to float16, flushing subnormals.
fn f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    if exponent <= 0 {
        return sign;
    }
    sign | ((exponent as u16) << 10) | ((bits >> 13) & 0x3ff) as u16
}
