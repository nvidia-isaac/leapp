// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use serde_json::{json, Value};

fn port(shape: Value, axes: Value) -> PortSpec {
    serde_json::from_value(json!({"name":"x", "dtype":"float32", "shape":shape, "axes":axes}))
        .unwrap()
}

#[test]
fn axis_sizes_check_rank_fixed_dimensions_and_steps_from_the_minimum() {
    for (size, accepted, rejected) in [
        (json!([8]), [1, 8], [0, 9]),
        (json!([0, 8]), [0, 8], [-1, 9]),
        (json!([3, 12, 2]), [3, 11], [4, 12]),
    ] {
        let spec = port(json!([2, -1]), json!([null, {"size": size}]));
        let shape = compile_port(&spec, true).unwrap();
        assert_eq!(shape.dims, [2, -1]);
        for length in accepted {
            assert!(shape.matches(&[2, length]), "{size}: {length}");
        }
        for length in rejected {
            assert!(!shape.matches(&[2, length]), "{size}: {length}");
        }
        assert!(!shape.matches(&[1, accepted[0]]));
        assert!(!shape.matches(&[accepted[0]]));
    }
}

#[test]
fn invalid_axis_size_declarations_are_rejected() {
    for axes in [
        json!(null),
        json!([{}]),
        json!([{"size":[1,8,2,4]}]),
        json!([{"size":[1.5,8]}]),
        json!([{"size":[-1,8]}]),
        json!([{"size":[8,1]}]),
        json!([{"size":[1,8,0]}]),
        json!([{"size":[8],"names":["x"]}]),
    ] {
        let spec = port(json!([-1]), axes.clone());
        assert!(compile_port(&spec, true).is_err(), "{axes}");
    }
    let fixed = port(json!([8]), json!([{"size":[8]}]));
    assert!(compile_port(&fixed, true).is_err());
    let partial_axes = port(json!([-1, 2]), json!([{"size":[8]}]));
    assert!(compile_port(&partial_axes, true).is_err());
}

#[test]
fn connection_domains_account_for_steps_and_singletons() {
    let variable = |size| compile_port(&port(json!([-1]), json!([{"size":size}])), true).unwrap();
    let producer = variable(json!([3, 12, 2]));
    for (size, valid) in [
        (json!([1, 11, 2]), true),
        (json!([2, 12, 2]), false),
        (json!([3, 15, 4]), false),
    ] {
        assert_eq!(
            variable(size.clone()).accepts_source(&producer),
            valid,
            "{size}"
        );
    }
    assert!(!ExecutionShape::from(vec![3]).accepts_source(&producer));
    assert!(ExecutionShape::from(vec![3]).accepts_source(&variable(json!([3, 4, 2]))));
}

#[test]
fn schema_version_controls_bounded_and_legacy_shapes() {
    let mut description: BundleDescription = serde_json::from_value(json!({
        "models":{"node":{"inputs":[], "outputs":[],
            "parameters":{"backend":"onnx", "model_path":"model.onnx"}}},
        "pipeline":{"inputs":{}, "outputs":{}}, "system information":{}
    }))
    .unwrap();
    let labels = json!([["hip", "knee", "ankle"]]);
    for (version, dimension, axes, valid) in [
        ("1.4", 3, labels.clone(), true),
        ("1.4", -1, json!(null), true),
        ("1.4", -1, json!([{"size":[8]}]), false),
        ("1.5", 3, labels, false),
        ("1.5", -1, json!(null), false),
        ("1.5", -1, json!([{"size":[8]}]), true),
        ("1.10", -1, json!([{"size":[8]}]), true),
    ] {
        description
            .system_information
            .insert("leapp config version".into(), version.into());
        description.models["node"].inputs = vec![port(json!([dimension]), axes)];
        assert_eq!(compile(&mut description).is_ok(), valid, "{version}");
    }
    description
        .system_information
        .insert("shape contract version".into(), 2.into());
    assert!(compile(&mut description)
        .unwrap_err()
        .to_string()
        .contains("re-export"));
}
