// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native TensorRT engine nodes. These need the plugin under
//! LEAPP_NATIVE_BACKENDS and engines from generate_tensorrt_models.py built on
//! this GPU. session/tensorrt.rs runs the shared cases on both engines.

use super::replay::{slot, values};
use super::*;

fn tensorrt_root() -> PathBuf {
    std::env::var_os("LEAPP_TENSORRT_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/tensorrt-fixtures")
        })
}

/// Bundle JSON with absolute engine paths, for editing in a temporary directory.
fn tensorrt_fixture(name: &str) -> Value {
    let root = tensorrt_root();
    let mut data: Value =
        serde_json::from_slice(&fs::read(root.join(format!("{name}.yaml"))).unwrap()).unwrap();
    for model in data["models"].as_object_mut().unwrap().values_mut() {
        model["parameters"]["model_path"] =
            json!(root.join(model["parameters"]["model_path"].as_str().unwrap()));
    }
    data
}

fn tensorrt_options() -> SessionOptions {
    SessionOptions {
        engine: crate::EngineKind::Native,
        device: ExecutionDevice::Cuda { device_id: 0 },
        ..Default::default()
    }
}

#[test]
#[ignore = "requires the native TensorRT backend, GPU, and generated engines"]
fn tensorrt_rechecks_later_plans_on_each_session_open() {
    use sha2::{Digest, Sha256};

    let directory = tempfile::tempdir().unwrap();
    let mut data = tensorrt_fixture("policy");
    for model in data["models"].as_object_mut().unwrap().values_mut() {
        let params = &mut model["parameters"];
        let bytes = fs::read(params["model_path"].as_str().unwrap()).unwrap();
        params["sha256sum"] = json!(format!("{:X}", Sha256::digest(bytes)));
    }
    let second = &mut data["models"]["preprocess"]["parameters"]["model_path"];
    let original = fs::read(second.as_str().unwrap()).unwrap();
    let plan = directory.path().join("preprocess.plan");
    fs::write(&plan, &original).unwrap();
    *second = json!(plan);
    let path = directory.path().join("policy.yaml");
    fs::write(&path, serde_json::to_vec(&data).unwrap()).unwrap();
    let bundle = Bundle::open(&path).unwrap();
    assert_eq!(bundle.model_names(), ["policy", "preprocess"]);
    let session = Session::open(&bundle, tensorrt_options()).unwrap();

    // The first engine has already loaded when verification of the second fails.
    for changed in [&original[..original.len() - 1], &vec![0; 5 * 1024 * 1024]] {
        fs::write(&plan, changed).unwrap();
        let error = Session::open(&bundle, tensorrt_options()).err().unwrap();
        assert!(error.to_string().contains("node preprocess"), "{error}");
        assert!(error.to_string().contains("SHA256 mismatch"), "{error}");
    }
    // Peers share the previously verified engines. Independent opens can retry.
    session.new_session().unwrap();
    fs::write(&plan, original).unwrap();
    Session::open(&bundle, tensorrt_options()).unwrap();
}

#[test]
#[ignore = "requires the native TensorRT backend, GPU, and generated engines"]
fn tensorrt_engines_run_prepared_peers_streams_and_replay() {
    let bundle = Bundle::open(tensorrt_root().join("policy.yaml")).unwrap();
    let owner = crate::engines::memory::cuda::HandoffStream::new(0).unwrap();
    let stream = unsafe { crate::CudaStream::from_raw(owner.address() as *mut _) };
    // Fixed shapes take the prepared path, binding CUDA inputs directly. Peers
    // own execution contexts, and with replay each captures its own graph.
    // The legacy stream is a valid caller stream but CUDA forbids capturing it.
    let legacy = unsafe { crate::CudaStream::from_raw(std::ptr::null_mut()) };
    for (stream, replay) in [
        (None, false),
        (Some(stream), false),
        (None, true),
        (Some(stream), true),
        (Some(legacy), true),
    ] {
        let options = SessionOptions {
            cuda_graph_replay: ["preprocess", "policy"]
                .into_iter()
                .filter(|_| replay)
                .map(Into::into)
                .collect(),
            cuda_streams: stream.map(|stream| (0, stream)).into_iter().collect(),
            ..tensorrt_options()
        };
        let session = Session::open(&bundle, options).unwrap();
        let peer = session.new_session().unwrap();
        let start = std::sync::Barrier::new(2);
        let prepare_peer = |mut session: Session, base: f32| {
            let mut transfers = Transfers::new(
                MemoryLocation::Cuda { device_id: 0 },
                &SessionOptions::default(),
            )
            .unwrap();
            let mut input = slot(&mut transfers, 0.);
            let bias = slot(&mut transfers, 1.);
            // Ordinary calls bind each destination per call; replay keeps one.
            let targets = [slot(&mut transfers, 99.), slot(&mut transfers, 99.)];
            let start = &start;
            let stream_owner = &owner;
            move || {
                start.wait();
                for step in 0..4 {
                    let value = base + step as f32;
                    unsafe {
                        input
                            .assign_validated(
                                BorrowedTensor::cpu(&[value; 4], &[4]).unwrap(),
                                16,
                                &mut transfers,
                            )
                            .unwrap()
                    };
                    let expected = [2., 3., 4., 5.].map(|scale| (value + 1.) * scale + 1.);
                    let inputs = HashMap::from([
                        ("preprocess/observation", input.view().unwrap()),
                        ("policy/bias", bias.view().unwrap()),
                    ]);
                    let target = &targets[if replay { 0 } else { step % 2 }];
                    let descriptor = *target.view().unwrap().descriptor();
                    let mut outputs = HashMap::from([("policy/action", unsafe {
                        OutputBuffer::new(&descriptor).unwrap()
                    })]);
                    if step == 1
                        && stream.is_some_and(|s| s.as_raw() as usize == stream_owner.address())
                    {
                        // SAFETY: keep both peers' workspaces and buffers alive
                        // and wait for this stream before reading or reusing them.
                        let result = unsafe { session.enqueue_into(&inputs, &mut outputs) };
                        stream_owner.synchronize().unwrap();
                        result.unwrap();
                    } else {
                        session.run_into(&inputs, &mut outputs).unwrap();
                    }
                    assert_eq!(values(target, &mut transfers), expected);
                    if !replay {
                        // Unsupplied outputs are lent without copies.
                        let result = session.run(&inputs).unwrap();
                        let action = result.get("policy/action").unwrap();
                        assert_eq!(action.to_cpu_vec::<f32>().unwrap(), expected);
                    }
                }
                if replay {
                    let inputs = HashMap::from([
                        ("preprocess/observation", input.view().unwrap()),
                        ("policy/bias", bias.view().unwrap()),
                    ]);
                    let error = session.run(&inputs).err().unwrap();
                    assert!(error.to_string().contains("run_into"), "{error}");
                    let changed = *targets[1].view().unwrap().descriptor();
                    let error = session
                        .run_into(
                            &inputs,
                            &mut HashMap::from([("policy/action", unsafe {
                                OutputBuffer::new(&changed).unwrap()
                            })]),
                        )
                        .err()
                        .unwrap();
                    assert!(error.to_string().contains("addresses changed"), "{error}");
                }
                session.close();
            }
        };
        let first = prepare_peer(session, 1.);
        let mut second = prepare_peer(peer, 3.);
        std::thread::scope(|scope| {
            scope.spawn(first);
            second();
        });
    }
}

#[test]
#[ignore = "requires the native TensorRT backend, GPU, and generated engines"]
fn empty_outputs_accept_workspace_and_caller_destinations() {
    let directory = tempfile::tempdir().unwrap();
    let mut data = tensorrt_fixture("dynamic");
    let input = placed::<f32>(&[], &[0], MemoryLocation::Cuda { device_id: 0 }).unwrap();
    let inputs = HashMap::from([("dynamic/input", input.view())]);
    for dim in [-1, 0] {
        // Reuse one engine to exercise both dynamic and prepared bindings.
        for ports in ["inputs", "outputs"] {
            data["models"]["dynamic"][ports][0]["shape"] = json!([dim]);
        }
        let bundle = write_bundle(&data, directory.path());
        let mut session = Session::open(&bundle, tensorrt_options()).unwrap();
        let result = session.run(&inputs).unwrap();
        assert_eq!(result.get("dynamic/output").unwrap().shape(), [0]);

        let mut empty = *input.view().descriptor();
        empty.data = std::ptr::null_mut();
        // A zero-byte destination has no writable storage to borrow.
        let target = unsafe { OutputBuffer::new(&empty).unwrap() };
        session
            .run_into(&inputs, &mut HashMap::from([("dynamic/output", target)]))
            .unwrap();
    }
}

#[test]
#[ignore = "requires the native TensorRT backend, GPU, and generated engines"]
fn tensorrt_engines_must_match_declared_ports() {
    let directory = tempfile::tempdir().unwrap();
    let mut renamed = tensorrt_fixture("policy");
    renamed["models"]["preprocess"]["inputs"][0]["name"] = json!("renamed");
    renamed["pipeline"]["inputs"]["preprocess"] = json!(["renamed"]);
    let mut retyped = tensorrt_fixture("policy");
    for input in retyped["models"]["policy"]["inputs"]
        .as_array_mut()
        .unwrap()
    {
        if input["name"] == "bias" {
            input["dtype"] = json!("float16");
        }
    }
    let mut corrupt = tensorrt_fixture("policy");
    let engine = directory.path().join("corrupt.plan");
    fs::write(&engine, b"not a TensorRT engine").unwrap();
    corrupt["models"]["policy"]["parameters"]["model_path"] = json!(engine);
    for (data, message) in [
        (renamed, "has no input"),
        (retyped, "dtype"),
        (corrupt, "deserialize TensorRT engine"),
    ] {
        let bundle = write_bundle(&data, directory.path());
        let error = Session::open(&bundle, tensorrt_options()).err().unwrap();
        assert_eq!(error.phase(), "load", "{error}");
        assert_eq!(error.code(), ErrorCode::InvalidArgument, "{error}");
        assert!(error.to_string().contains(message), "{error}");
    }
}
