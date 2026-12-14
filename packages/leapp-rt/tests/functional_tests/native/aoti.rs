// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
#[ignore = "requires native aoti backend and LEAPP_AOTI_TEST_BUNDLE"]
fn aoti_session_run_peer_and_reset() {
    let bundle_path =
        std::env::var("LEAPP_AOTI_TEST_BUNDLE").expect("set LEAPP_AOTI_TEST_BUNDLE");
    let device = match std::env::var("LEAPP_AOTI_TEST_DEVICE")
        .as_deref()
        .unwrap_or("cpu")
    {
        "cuda" => ExecutionDevice::Cuda { device_id: 0 },
        "cpu" => ExecutionDevice::Cpu,
        other => panic!("unsupported LEAPP_AOTI_TEST_DEVICE: {other}"),
    };
    let location = match device {
        ExecutionDevice::Cpu => MemoryLocation::Cpu,
        ExecutionDevice::Cuda { device_id } => MemoryLocation::Cuda { device_id },
    };
    let bundle = Bundle::open(&bundle_path).unwrap();
    let options = SessionOptions {
        engine: crate::EngineKind::Native,
        device,
        ..Default::default()
    };
    let mut session = crate::Session::open(&bundle, options).unwrap();

    let first_in = placed(&[1.0_f32, 2.0, 3.0, 4.0], &[1, 4], location).unwrap();
    let first_map = HashMap::from([("policy/x", first_in.view())]);
    let first_out = session.run(&first_map).unwrap();
    assert_eq!(
        first_out
            .get("policy/y")
            .unwrap()
            .to_cpu_vec::<f32>()
            .unwrap(),
        [3.0_f32, 5.0, 7.0, 9.0]
    );

    let mut peer = session.new_session().unwrap();
    let peer_in = placed(&[-1.0_f32, 0.5, 2.5, 10.0], &[1, 4], location).unwrap();
    let peer_map = HashMap::from([("policy/x", peer_in.view())]);
    let peer_out = peer.run(&peer_map).unwrap();
    assert_eq!(
        peer_out
            .get("policy/y")
            .unwrap()
            .to_cpu_vec::<f32>()
            .unwrap(),
        [-1.0_f32, 2.0, 6.0, 21.0]
    );

    session.reset().unwrap();
    let after_reset = session.run(&first_map).unwrap();
    assert_eq!(
        after_reset
            .get("policy/y")
            .unwrap()
            .to_cpu_vec::<f32>()
            .unwrap(),
        [3.0_f32, 5.0, 7.0, 9.0]
    );

    // Mismatched device must fail cleanly at load time.
    let wrong_device = match device {
        ExecutionDevice::Cpu => ExecutionDevice::Cuda { device_id: 0 },
        ExecutionDevice::Cuda { .. } => ExecutionDevice::Cpu,
    };
    let wrong_result = crate::Session::open(
        &bundle,
        SessionOptions {
            engine: crate::EngineKind::Native,
            device: wrong_device,
            ..Default::default()
        },
    );
    assert!(
        wrong_result.is_err(),
        "loading an AOTI bundle on the wrong device must fail"
    );
}
