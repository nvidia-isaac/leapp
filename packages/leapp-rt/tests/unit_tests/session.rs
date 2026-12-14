// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::dlpack::{DLManagedTensorVersioned, DLPackVersion, ManagedTensor};
use crate::DataType;
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Mutex,
};

// A CPU engine lets the test inject an output copy failure and records the
// public input of each run.
#[derive(Default)]
struct CpuEngine {
    fail_copy: AtomicBool,
    copy_batch_calls: AtomicUsize,
    copy_batch_items: AtomicUsize,
    observations: Mutex<Vec<Vec<f32>>>,
}

fn open_fixture(yaml: &str) -> (tempfile::TempDir, Bundle) {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("model.bin"), b"abc").unwrap();
    let path = directory.path().join("pipeline.yaml");
    std::fs::write(&path, yaml).unwrap();
    let bundle = Bundle::open(path).unwrap();
    (directory, bundle)
}

fn tensor(values: Vec<f32>) -> SharedTensor {
    let shape = [i64::try_from(values.len()).unwrap()];
    let owner = Box::new((values, shape));
    let dl_tensor = *BorrowedTensor::cpu(&owner.0, &owner.1)
        .unwrap()
        .descriptor();
    unsafe extern "C" fn delete(pointer: *mut DLManagedTensorVersioned) {
        // SAFETY: this deleter receives its unique managed tensor and boxed owner.
        unsafe {
            let tensor = Box::from_raw(pointer);
            drop(Box::from_raw(
                tensor.manager_ctx.cast::<(Vec<f32>, [i64; 1])>(),
            ));
        }
    }
    let pointer = Box::into_raw(Box::new(DLManagedTensorVersioned {
        version: DLPackVersion { major: 1, minor: 0 },
        manager_ctx: Box::into_raw(owner).cast(),
        deleter: Some(delete),
        flags: 0,
        dl_tensor,
    }));
    // SAFETY: the owner retains ready CPU storage and metadata, deletable on any thread.
    unsafe { SharedTensor::new(ManagedTensor::from_versioned(pointer).unwrap(), None).unwrap() }
}

impl Engine for CpuEngine {
    fn new_session(self: Arc<Self>) -> Result<Arc<dyn Engine>, RuntimeError> {
        Ok(self)
    }

    fn run(
        &self,
        inputs: &[(&str, BorrowedTensor<'_>)],
        _: &OutputPlacement,
        buffers: &mut HashMap<&str, OutputBuffer<'_>>,
    ) -> Result<IndexMap<String, SharedTensor>, RuntimeError> {
        let get = |name| {
            inputs
                .iter()
                .find(|(key, _)| *key == name)
                .unwrap()
                .1
                .as_cpu_slice::<f32>()
                .unwrap()
        };
        self.observations
            .lock()
            .unwrap()
            .push(get("z_observation/joint_pos").to_vec());
        let next = tensor(
            get("z_observation/joint_pos")
                .iter()
                .zip(get("a_policy/state"))
                .map(|(input, state)| input + state)
                .collect(),
        );
        let mut outputs: IndexMap<String, SharedTensor> = [
            "a_policy/next_state",
            "a_policy/actions",
            "z_observation/features",
        ]
        .map(|name| (name.into(), next.clone()))
        .into();
        for (&name, buffer) in buffers.iter() {
            if let Some(value) = outputs.shift_remove(name) {
                // SAFETY: this fixture's validated f32 buffers are disjoint and live.
                let source = unsafe { value.borrow() }.as_cpu_slice::<f32>().unwrap();
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        source.as_ptr(),
                        buffer.descriptor().data.cast::<f32>(),
                        source.len(),
                    )
                };
            }
        }
        Ok(outputs)
    }
    fn copy(
        &self,
        input: BorrowedTensor<'_>,
        target: MemoryLocation,
    ) -> Result<SharedTensor, RuntimeError> {
        assert_eq!(target, MemoryLocation::Cpu);
        if self.fail_copy.load(Ordering::SeqCst) {
            return Err(RuntimeError::new(
                "execute",
                anyhow::anyhow!("injected copy failure"),
            ));
        }
        Ok(tensor(input.as_cpu_slice::<f32>().unwrap().to_vec()))
    }
    fn copy_batch(
        &self,
        items: &[(BorrowedTensor<'_>, MemoryLocation)],
    ) -> Result<Vec<SharedTensor>, RuntimeError> {
        self.copy_batch_calls.fetch_add(1, Ordering::SeqCst);
        self.copy_batch_items
            .fetch_add(items.len(), Ordering::SeqCst);
        items
            .iter()
            .map(|&(input, target)| self.copy(input, target))
            .collect()
    }
}

#[test]
fn copy_failure_preserves_feedback() {
    let (_directory, bundle) = open_fixture(include_str!("../fixtures/pipeline.yaml"));
    let graph = graph::Graph::new(&bundle).unwrap();
    let engine = Arc::new(CpuEngine::default());
    let mut session =
        Session::initialize(&bundle, SessionOptions::default(), &graph, engine.clone()).unwrap();
    let step = |session: &mut Session| {
        session
            .run(&std::collections::HashMap::from([(
                "z_observation/joint_pos",
                BorrowedTensor::cpu(&[1_f32; 3], &[3]).unwrap(),
            )]))
            .map(|result| {
                result
                    .get("a_policy/next_state")
                    .unwrap()
                    .to_cpu_vec::<f32>()
                    .unwrap()
            })
    };
    assert_eq!(step(&mut session).unwrap(), [1.; 3]);
    engine.fail_copy.store(true, Ordering::SeqCst);
    assert!(step(&mut session)
        .unwrap_err()
        .to_string()
        .contains("injected copy failure"));
    engine.fail_copy.store(false, Ordering::SeqCst);
    // The failed run must not advance feedback: the next result is 2, not 3.
    assert_eq!(step(&mut session).unwrap(), [2.; 3]);
    let inputs = HashMap::from([(
        "z_observation/joint_pos",
        BorrowedTensor::cpu(&[1_f32; 3], &[3]).unwrap(),
    )]);
    let mut destination = [0_f32; 3];
    engine.fail_copy.store(true, Ordering::SeqCst);
    {
        let mut outputs = HashMap::from([(
            "a_policy/next_state",
            OutputBuffer::cpu(&mut destination, &[3]).unwrap(),
        )]);
        assert!(session.run_into(&inputs, &mut outputs).is_err());
    }
    assert_eq!(destination, [3.; 3]);
    engine.fail_copy.store(false, Ordering::SeqCst);
    assert_eq!(step(&mut session).unwrap(), [3.; 3]);
    {
        let mut outputs = HashMap::from([(
            "a_policy/next_state",
            OutputBuffer::cpu(&mut destination, &[3]).unwrap(),
        )]);
        let result = session.run_into(&inputs, &mut outputs).unwrap();
        assert!(result.get("a_policy/next_state").is_none());
    }
    assert_eq!(destination, [4.; 3]);
    destination.fill(99.);
    assert_eq!(step(&mut session).unwrap(), [5.; 3]);
}

#[test]
fn peers_inherit_placement_and_close_independently() {
    let (_directory, bundle) = open_fixture(include_str!("../fixtures/pipeline.yaml"));
    let graph = graph::Graph::new(&bundle).unwrap();
    let options = SessionOptions {
        output_placement: OutputPlacement {
            default_location: Some(MemoryLocation::PinnedCpu),
            overrides: HashMap::from([(
                "a_policy/next_state".into(),
                Some(MemoryLocation::Cuda { device_id: 0 }),
            )]),
        },
        ..Default::default()
    };
    let mut session =
        Session::initialize(&bundle, options, &graph, Arc::new(CpuEngine::default())).unwrap();
    let mut peer = session.new_session().unwrap();
    // Effective engine placement preserves private state independently of
    // public overrides, and peers inherit the immutable routing metadata.
    for current in [&session, &peer] {
        assert_eq!(
            current.engine_placement.location("a_policy/next_state"),
            Some(MemoryLocation::Cpu)
        );
        assert_eq!(
            current.engine_placement.location("a_policy/actions"),
            Some(MemoryLocation::PinnedCpu)
        );
        assert_eq!(
            current.placement.location("a_policy/next_state"),
            Some(MemoryLocation::Cuda { device_id: 0 })
        );
    }
    session.close();
    assert!(peer.is_open());
    peer.close();
}

#[test]
fn set_feedback_replaces_the_next_value() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("model.bin"), b"abc").unwrap();
    let path = directory.path().join("pipeline.yaml");
    std::fs::write(&path, include_str!("../fixtures/pipeline.yaml")).unwrap();
    let bundle = Bundle::open(path).unwrap();
    let graph = graph::Graph::new(&bundle).unwrap();
    let engine = Arc::new(CpuEngine::default());
    let mut session =
        Session::initialize(&bundle, SessionOptions::default(), &graph, engine).unwrap();
    let inputs = HashMap::from([(
        "z_observation/joint_pos",
        BorrowedTensor::cpu(&[1_f32; 3], &[3]).unwrap(),
    )]);
    let step = |session: &mut Session| {
        let result = session.run(&inputs).unwrap();
        result
            .get("a_policy/next_state")
            .unwrap()
            .to_cpu_vec::<f32>()
            .unwrap()
    };
    let state = "a_policy/state";

    // The session copies the value, so later caller writes do not reach it.
    let mut values = [10_f32; 3];
    let value = BorrowedTensor::cpu(&values, &[3]).unwrap();
    session.set_feedback(state, value).unwrap();
    values.fill(99.);
    assert_eq!(step(&mut session), [11.; 3]);

    // Rejected values and names keep the current feedback.
    let short = BorrowedTensor::cpu(&[1_f32; 2], &[2]).unwrap();
    let wide = BorrowedTensor::cpu(&[1_f64; 3], &[3]).unwrap();
    let valid = BorrowedTensor::cpu(&values, &[3]).unwrap();
    for (name, value, code) in [
        (state, short, ErrorCode::InvalidArgument),
        (state, wide, ErrorCode::InvalidArgument),
        ("z_observation/joint_pos", valid, ErrorCode::NotFound),
        ("missing", valid, ErrorCode::NotFound),
    ] {
        let error = session.set_feedback(name, value).unwrap_err();
        assert_eq!(error.code(), code, "{name}");
    }
    assert_eq!(step(&mut session), [12.; 3]);
    session.reset().unwrap();
    assert_eq!(step(&mut session), [1.; 3]);
}

#[test]
fn warmup_runs_synthetic_inputs_and_keeps_feedback() {
    let (_directory, bundle) = open_fixture(include_str!("../fixtures/pipeline.yaml"));
    let graph = graph::Graph::new(&bundle).unwrap();
    let engine = Arc::new(CpuEngine::default());
    let mut session =
        Session::initialize(&bundle, SessionOptions::default(), &graph, engine.clone()).unwrap();
    let ones = HashMap::from([(
        "z_observation/joint_pos",
        BorrowedTensor::cpu(&[1_f32; 3], &[3]).unwrap(),
    )]);
    session.run(&ones).unwrap();
    // SAFETY: the session retains its ready state tensor while the address is read.
    let state = |session: &Session| {
        unsafe { session.inputs["a_policy/state"].borrow() }
            .descriptor()
            .data
    };
    let held = state(&session);
    session.warmup().unwrap();
    let synthetic = engine.observations.lock().unwrap().last().unwrap().clone();
    assert!(synthetic.iter().all(|value| (-1. ..1.).contains(value)));
    // The seeded values are fixed and distinct, so a nonzero input would have
    // advanced the next state; warmup restores the held tensor itself.
    assert!(synthetic[0] != 0. && synthetic[0] != synthetic[1]);
    session.warmup().unwrap();
    assert_eq!(engine.observations.lock().unwrap().last(), Some(&synthetic));
    assert_eq!(state(&session), held);
    let next = session.run(&ones).unwrap();
    assert_eq!(
        next.get("a_policy/next_state")
            .unwrap()
            .to_cpu_vec::<f32>()
            .unwrap(),
        [2.; 3]
    );
    session.close();
    assert_eq!(
        session.warmup().unwrap_err().code(),
        crate::ErrorCode::InvalidArgument
    );

    let replay = SessionOptions {
        cuda_graph_replay: HashSet::from(["a_policy".into()]),
        ..Default::default()
    };
    let dynamic_yaml = include_str!("../fixtures/pipeline.yaml").replace(
        "      shape: [3]\n      type: tensor\n      kind: state/joint/position",
        "      shape: [-1]\n      type: tensor\n      kind: state/joint/position",
    );
    let (_dynamic_directory, dynamic) = open_fixture(&dynamic_yaml);
    let (_bounded_directory, bounded) = open_fixture(
        &dynamic_yaml
            .replace(
                "shape: [-1]",
                "shape: [-1]\n      axes: [{size: [3, 12, 2]}]",
            )
            .replace("leapp config version: '1.3'", "leapp config version: '1.5'"),
    );
    for (bundle, options, message) in [
        (&bundle, replay, Some("CUDA graph replay")),
        (
            &dynamic,
            SessionOptions::default(),
            Some("dynamic public input z_observation/joint_pos"),
        ),
        (&bounded, SessionOptions::default(), None),
    ] {
        let graph = graph::Graph::new(bundle).unwrap();
        let engine = Arc::new(CpuEngine::default());
        let mut session = Session::initialize(bundle, options, &graph, engine.clone()).unwrap();
        let result = session.warmup();
        let observations = engine.observations.lock().unwrap();
        if let Some(message) = message {
            let error = result.unwrap_err();
            assert_eq!(error.code(), crate::ErrorCode::Unsupported);
            assert!(error.to_string().contains(message), "{error}");
            assert!(observations.is_empty());
        } else {
            result.unwrap();
            assert_eq!(observations.last().unwrap().len(), 11);
        }
    }
}

#[test]
fn warmup_fill_writes_unit_range_floats_and_keeps_other_dtypes_zero() {
    // An IEEE magnitude is below 1.0 exactly when its bits, without the sign,
    // are below the encoding of 1.0.
    for (dtype, width, one) in [
        (DataType::Float64, 8, 0x3ff0_0000_0000_0000),
        (DataType::Float32, 4, 0x3f80_0000),
        (DataType::Float16, 2, 0x3c00),
        (DataType::Bfloat16, 2, 0x3f80),
    ] {
        let mut bytes = vec![0; width * 64];
        warmup::fill(dtype, &mut bytes, &mut 1);
        let elements: Vec<u64> = bytes
            .chunks_exact(width)
            .map(|e| match width {
                8 => u64::from_ne_bytes(e.try_into().unwrap()),
                4 => u32::from_ne_bytes(e.try_into().unwrap()).into(),
                _ => u16::from_ne_bytes(e.try_into().unwrap()).into(),
            })
            .collect();
        let sign = 1_u64 << (width * 8 - 1);
        assert!(elements.iter().all(|&e| e & !sign < one), "{dtype:?}");
        assert!(
            elements.iter().all(|&e| e != 0) && elements[0] != elements[1],
            "{dtype:?}"
        );
    }
    for dtype in [DataType::Bool, DataType::Int64, DataType::Uint8] {
        let mut bytes = vec![0; 64];
        warmup::fill(dtype, &mut bytes, &mut 1);
        assert!(bytes.iter().all(|&byte| byte == 0), "{dtype:?}");
    }
}

#[test]
fn feedback_isolation_uses_copy_batch_and_detaches_storage() {
    let (_directory, bundle) = open_fixture(include_str!("../fixtures/pipeline.yaml"));
    let graph = graph::Graph::new(&bundle).unwrap();
    let engine = Arc::new(CpuEngine::default());
    let mut session =
        Session::initialize(&bundle, SessionOptions::default(), &graph, engine.clone()).unwrap();
    let inputs = HashMap::from([(
        "z_observation/joint_pos",
        BorrowedTensor::cpu(&[1_f32; 3], &[3]).unwrap(),
    )]);

    // `a_policy/next_state` is both a public output and a feedback source.
    let result = session.run(&inputs).unwrap();
    assert_eq!(engine.copy_batch_calls.load(Ordering::SeqCst), 1);
    assert_eq!(engine.copy_batch_items.load(Ordering::SeqCst), 1);

    let public = result.get("a_policy/next_state").unwrap();
    // SAFETY: both tensors are ready and owned by `result` and `session`.
    let public_ptr = unsafe { public.borrow() }.descriptor().data;
    let state_ptr = unsafe { session.inputs["a_policy/state"].borrow() }
        .descriptor()
        .data;
    assert_ne!(
        public_ptr, state_ptr,
        "public output must be detached from private feedback storage"
    );
    assert_eq!(public.to_cpu_vec::<f32>().unwrap(), [1.0; 3]);

    // Caller-supplied output buffer for a feedback source also uses copy_batch.
    let mut destination = [0_f32; 3];
    {
        let mut buffers = HashMap::from([(
            "a_policy/next_state",
            OutputBuffer::cpu(&mut destination, &[3]).unwrap(),
        )]);
        let _ = session.run_into(&inputs, &mut buffers).unwrap();
    }
    assert_eq!(destination, [2.0; 3]);
    assert_eq!(engine.copy_batch_calls.load(Ordering::SeqCst), 2);
    assert_eq!(engine.copy_batch_items.load(Ordering::SeqCst), 2);
}
