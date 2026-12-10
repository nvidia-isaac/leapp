// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Independent per-port size domains, compiled once when a bundle loads.

use super::{
    schema::{BundleDescription, NodeSpec},
    MetadataValue, PortSpec,
};
use anyhow::{ensure, Context, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Domain {
    min: i64,
    /// Last admitted size, which can be smaller than the declared maximum.
    max: i64,
    step: i64,
}

impl Domain {
    fn accepts(self, size: i64) -> bool {
        self.min <= size && size <= self.max && (size - self.min) % self.step == 0
    }

    fn contains(self, offered: Self) -> bool {
        self.accepts(offered.min)
            && offered.max <= self.max
            && (offered.min == offered.max || offered.step % self.step == 0)
    }

    fn parse(value: &MetadataValue) -> Result<Self> {
        let sizes = value.as_sequence().context("axis size must be a list")?;
        ensure!(
            (1..=3).contains(&sizes.len()),
            "axis size requires [max], [min, max], or [min, max, step]"
        );
        let sizes = sizes
            .iter()
            .map(|v| v.as_i64().context("axis size must contain integers"))
            .collect::<Result<Vec<_>>>()?;
        let (min, max) = if sizes.len() == 1 {
            (1, sizes[0])
        } else {
            (sizes[0], sizes[1])
        };
        let step = sizes.get(2).copied().unwrap_or(1);
        ensure!(
            0 <= min && min <= max && step > 0,
            "axis size requires 0 <= min <= max and step > 0"
        );
        Ok(Self {
            min,
            max: min + (max - min) / step * step,
            step,
        })
    }
}

/// Fixed dimensions and independent bounds for each variable axis. Legacy
/// bundles may have unbounded -1 dimensions; schema 1.5 requires size ranges.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ExecutionShape {
    pub dims: Vec<i64>,
    bounds: Vec<(usize, Domain)>,
}

impl From<Vec<i64>> for ExecutionShape {
    fn from(dims: Vec<i64>) -> Self {
        Self {
            dims,
            bounds: Vec::new(),
        }
    }
}

impl ExecutionShape {
    pub fn is_bounded(&self) -> bool {
        !self.bounds.is_empty()
    }

    /// Largest admitted shape, if each variable axis has a finite bound.
    pub fn max_shape(&self) -> Option<Vec<i64>> {
        let mut shape = self.dims.clone();
        for &(axis, domain) in &self.bounds {
            shape[axis] = domain.max;
        }
        shape.iter().all(|&dim| dim >= 0).then_some(shape)
    }

    pub fn matches(&self, actual: &[i64]) -> bool {
        actual.iter().all(|&size| size >= 0)
            && self.compatible(actual)
            && self
                .bounds
                .iter()
                .all(|&(axis, domain)| domain.accepts(actual[axis]))
    }

    /// Artifact compatibility: an unspecified model dimension is a wildcard.
    pub fn compatible(&self, other: &[i64]) -> bool {
        self.dims.len() == other.len()
            && self
                .dims
                .iter()
                .zip(other)
                .all(|(&a, &b)| a == -1 || b == -1 || a == b)
    }

    fn domain(&self, axis: usize) -> Option<Domain> {
        let size = self.dims[axis];
        if size >= 0 {
            Some(Domain {
                min: size,
                max: size,
                step: 1,
            })
        } else {
            self.bounds
                .iter()
                .find(|&&(i, _)| i == axis)
                .map(|&(_, domain)| domain)
        }
    }

    /// Prove domain containment where bounds are known. Unbounded legacy
    /// producers still need their actual sizes checked before a consumer runs.
    pub fn accepts_source(&self, source: &Self) -> bool {
        self.dims.len() == source.dims.len()
            && (0..self.dims.len()).all(|axis| match (source.domain(axis), self.domain(axis)) {
                (Some(offered), Some(accepted)) => accepted.contains(offered),
                _ => true,
            })
    }
}

/// Parse schema versions as components, rather than floating-point numbers.
fn requires_bounds(description: &BundleDescription) -> bool {
    // Bundle inspection historically preserves missing or nonnumeric versions.
    // Such versions cannot opt into bounded axis declarations.
    description
        .system_information
        .get("leapp config version")
        .and_then(MetadataValue::as_str)
        .and_then(|version| version.split_once('.'))
        .and_then(|(major, minor)| Some((major.parse::<u64>().ok()?, minor.parse::<u64>().ok()?)))
        .is_some_and(|version| version >= (1, 5))
}

pub(crate) fn compile(description: &mut BundleDescription) -> Result<()> {
    ensure!(
        !description
            .system_information
            .contains_key("shape contract version"),
        "legacy shape contracts are unsupported; re-export with LEAPP config version 1.5"
    );
    let bounded = requires_bounds(description);
    for (name, model) in &mut description.models {
        compile_model(name, model, bounded)?;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn compile_node(model: &mut NodeSpec) -> Result<()> {
    compile_model("test", model, false)
}

fn compile_model(name: &str, model: &mut NodeSpec, bounded: bool) -> Result<()> {
    let ports = |ports: &[PortSpec]| {
        ports
            .iter()
            .map(|port| {
                compile_port(port, bounded).with_context(|| format!("port {name}/{}", port.name))
            })
            .collect::<Result<Vec<_>>>()
    };
    model.input_shapes = ports(&model.inputs)?;
    model.output_shapes = ports(&model.outputs)?;
    Ok(())
}

fn compile_port(port: &PortSpec, bounded: bool) -> Result<ExecutionShape> {
    ensure!(
        !bounded || port.shape.iter().all(|&size| size >= -1),
        "shape must contain nonnegative integers or -1"
    );
    let mut shape = ExecutionShape::from(port.shape.clone());
    let axes = port
        .metadata
        .get("axes")
        .filter(|v| !v.is_null())
        .map(|v| v.as_sequence().context("axes must be a list"))
        .transpose()?;
    if let Some(axes) = axes {
        ensure!(axes.len() <= shape.dims.len(), "axes exceed tensor rank");
        ensure!(
            !bounded || axes.len() == shape.dims.len(),
            "axes must have one entry per tensor dimension"
        );
        for (axis, metadata) in axes.iter().enumerate() {
            if metadata.is_null() {
                continue;
            }
            ensure!(
                !bounded || metadata.is_mapping(),
                "axis metadata must be a mapping or null"
            );
            ensure!(
                metadata
                    .get("variable")
                    .is_none_or(|v| v.is_null() || v.as_bool() == Some(false)),
                "legacy variable axes are unsupported; re-export with LEAPP config version 1.5"
            );
            if let Some(size) = metadata.get("size").filter(|v| !v.is_null()) {
                ensure!(
                    bounded,
                    "axis size ranges require leapp config version 1.5 or newer"
                );
                ensure!(
                    shape.dims[axis] == -1,
                    "axis size range requires a -1 shape dimension"
                );
                let domain = Domain::parse(size)?;
                ensure!(
                    metadata.get("names").is_none_or(MetadataValue::is_null),
                    "variable axis cannot have fixed names"
                );
                shape.bounds.push((axis, domain));
            }
        }
    }
    if bounded {
        for (axis, &size) in shape.dims.iter().enumerate() {
            ensure!(
                size != -1 || shape.bounds.iter().any(|&(i, _)| i == axis),
                "variable dimension {axis} requires an axis size range"
            );
        }
    }
    Ok(shape)
}

#[cfg(test)]
#[path = "../../tests/unit_tests/bundle/shapes.rs"]
mod tests;
