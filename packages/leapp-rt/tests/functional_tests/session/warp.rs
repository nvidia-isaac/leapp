// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::support::{engine, placed, TestTensor};
use crate::dlpack::SharedTensor;
use crate::{Bundle, ExecutionDevice, MemoryLocation, OutputPlacement, Session, SessionOptions};
use std::path::PathBuf;

#[test]
#[ignore = "requires the Warp SDK, CUDA, generated fixtures, and adapters for Triton"]
fn warp_plugins_execute_through_sessions() {
    let root = std::env::var_os("LEAPP_WARP_FIXTURES")
        .map(PathBuf::from)
        .expect("set LEAPP_WARP_FIXTURES after running generate_warp_models.py");
    let extract_root = std::env::var_os("WARP_APIC_TMPDIR")
        .expect("set WARP_APIC_TMPDIR to an empty directory for lifecycle checks");
    let graph_count = || std::fs::read_dir(&extract_root).unwrap().count();
    for (fixture, device) in [
        ("warp_onnx", ExecutionDevice::Cpu),
        ("warp_onnx", ExecutionDevice::Cuda { device_id: 0 }),
        ("warp_pt2_cpu", ExecutionDevice::Cpu),
        ("warp_pt2_cuda", ExecutionDevice::Cuda { device_id: 0 }),
    ] {
        let bundle = Bundle::open(root.join(format!("{fixture}.yaml"))).unwrap();
        for location in [
            MemoryLocation::Cpu,
            MemoryLocation::PinnedCpu,
            MemoryLocation::Cuda { device_id: 0 },
        ] {
            let graphs_before = graph_count();
            let open = || {
                super::support::open(
                    &bundle,
                    SessionOptions {
                        engine: engine(),
                        cuda_streams: Default::default(),
                        options: Default::default(),
                        node_options: Default::default(),
                        cuda_graph_replay: Default::default(),
                        device,
                        output_placement: OutputPlacement {
                            default_location: Some(location),
                            ..Default::default()
                        },
                    },
                )
                .unwrap()
            };
            let mut session = open();
            // Warmup runs the Warp node on synthetic inputs before the first real step.
            session.warmup().unwrap();
            let x = placed(
                &(0..12).map(|i| i as f32).collect::<Vec<_>>(),
                &[4, 3],
                location,
            )
            .unwrap();
            let gain = placed(&[1_i32, 2, 3, 4], &[4], location).unwrap();
            let run = |session: &mut Session, x: &SharedTensor, gain: &SharedTensor| {
                session
                    .run(&std::collections::HashMap::from([
                        ("model/x", x.view()),
                        ("model/gain", gain.view()),
                    ]))
                    .unwrap()
            };
            let expected: Vec<_> = (0..12)
                .map(|i| i as f32 * (i / 3 + 1) as f32 + 4.0)
                .collect();
            let retained = run(&mut session, &x, &gain);
            let changed_x = placed(&[2_f32; 12], &[4, 3], location).unwrap();
            let changed_gain = placed(&[4_i32, 3, 2, 1], &[4], location).unwrap();
            for _ in 0..3 {
                assert_eq!(
                    run(&mut session, &changed_x, &changed_gain)
                        .get("model/result")
                        .unwrap()
                        .to_cpu_vec::<f32>()
                        .unwrap(),
                    [12., 12., 12., 10., 10., 10., 8., 8., 8., 6., 6., 6.],
                    "{fixture} {device:?} {location:?}"
                );
            }
            assert_eq!(
                retained
                    .get("model/result")
                    .unwrap()
                    .to_cpu_vec::<f32>()
                    .unwrap(),
                expected,
                "later execution must not overwrite retained output"
            );
            drop(retained);
            assert_eq!(graph_count(), graphs_before + 1);
            let mut peer = session.new_session().unwrap();
            drop(session);
            assert_eq!(graph_count(), graphs_before + 1);
            // Native models share the adapter cache. Unloading one must not
            // evict another's runner. Triton uses process-wide server resources
            // that cannot safely overlap across independent Session::open calls.
            let independent = if engine() == crate::EngineKind::Native {
                let mut other = open();
                drop(run(&mut other, &x, &gain));
                assert_eq!(graph_count(), graphs_before + 2);
                Some(other)
            } else {
                None
            };
            let result = run(&mut peer, &x, &gain);
            drop(peer);
            let output = result.get("model/result").unwrap();
            assert_eq!(output.location(), location);
            assert_eq!(output.to_cpu_vec::<f32>().unwrap(), expected);
            drop(result);
            if let Some(mut independent) = independent {
                assert_eq!(graph_count(), graphs_before + 1);
                assert_eq!(
                    run(&mut independent, &x, &gain)
                        .get("model/result")
                        .unwrap()
                        .to_cpu_vec::<f32>()
                        .unwrap(),
                    expected
                );
                drop(independent);
            }
            assert_eq!(graph_count(), graphs_before);
        }
    }
}

#[test]
#[ignore = "requires built-in Warp and tokenizer fixtures and CUDA"]
fn native_tokenizer_and_warp_share_a_graph() {
    let root = PathBuf::from(std::env::var_os("LEAPP_WARP_FIXTURES").unwrap());
    for (fixture, device) in [
        ("tokenizer_warp_onnx", ExecutionDevice::Cpu),
        (
            "tokenizer_warp_onnx",
            ExecutionDevice::Cuda { device_id: 0 },
        ),
        ("tokenizer_warp_pt2_cpu", ExecutionDevice::Cpu),
        (
            "tokenizer_warp_pt2_cuda",
            ExecutionDevice::Cuda { device_id: 0 },
        ),
    ] {
        let bundle = Bundle::open(root.join(format!("{fixture}.yaml"))).unwrap();
        let mut session = Session::open(
            &bundle,
            SessionOptions {
                engine: crate::EngineKind::Native,
                device,
                ..Default::default()
            },
        )
        .unwrap();
        let location = match device {
            ExecutionDevice::Cpu => MemoryLocation::Cpu,
            ExecutionDevice::Cuda { device_id } => MemoryLocation::Cuda { device_id },
        };
        let x = placed(&[2f32; 12], &[4, 3], location).unwrap();
        for (prompt, expected) in [("hello", 8.), ("hello world", 14.), ("world", 10.)] {
            let packed = crate::pack_string(&bundle, "model/text", prompt).unwrap();
            let input = placed(packed.as_bytes(), &[1, 32], location).unwrap();
            let result = session
                .run(&std::collections::HashMap::from([
                    ("model/x", x.view()),
                    ("model/text", input.view()),
                ]))
                .unwrap();
            assert_eq!(
                result
                    .get("model/result")
                    .unwrap()
                    .to_cpu_vec::<f32>()
                    .unwrap(),
                [expected; 12],
                "{fixture} {device:?} {prompt}"
            );
        }
    }
}
