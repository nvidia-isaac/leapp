// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::ErrorCode;
use serde_json::json;
use std::path::PathBuf;

fn plugins() -> Option<PathBuf> {
    let directory = std::env::var_os("LEAPP_NATIVE_TEST_PLUGINS").map(PathBuf::from)?;
    assert!(directory.is_dir(), "build the enabled C++ plugin fixture");
    Some(directory)
}

fn load(directory: &std::path::Path, mode: &str, outputs: usize) -> Result<Model> {
    let mut spec = serde_json::from_value(json!({
        "inputs": [{"name":"input", "dtype":"float32", "shape":[-1]}],
        "outputs": (0..outputs).map(|i| json!({
            "name":format!("output{i}"), "dtype":"float32", "shape":[-1]
        })).collect::<Vec<_>>(),
        "parameters": {"backend":"test", "model_path":mode}
    }))?;
    crate::bundle::shapes::compile_node(&mut spec)?;
    Model::load_library(
        &LoadContext {
            spec: &spec,
            location: MemoryLocation::Cpu,
            stream: None,
            options: None,
            replay: false,
            cache_directory: std::path::Path::new("leapp-cache"),
        },
        ffi::Library::open(&directory.join("libleapp_plugin_fixture.so"), "fixture")?,
    )
}

#[test]
fn cxx_dynamic_offsets_mixed_outputs_and_retained_owners() {
    let Some(directory) = plugins() else { return };
    let mut model = load(&directory, "dynamic", 2).unwrap();
    assert!(model.needs_guard());
    assert!(!model.can_prepare());
    let mut source = [99_f32, 2., 3.];
    let shape = [2_i64];
    let mut input = *BorrowedTensor::cpu(&source[..2], &shape)
        .unwrap()
        .descriptor();
    input.byte_offset = 4;
    let mut transfers = crate::engines::native::Transfers::default();
    // SAFETY: the offset selects two f32s alive until synchronous return.
    let first =
        unsafe { model.run_dynamic(&[BorrowedTensor::new(&input)], &[], &mut transfers) }.unwrap();
    let mut peer = model.new_session().unwrap();
    drop(model);
    source[1] = 8.;
    std::hint::black_box(&source);
    let mut target = [0_f32; 3];
    let mut output = *BorrowedTensor::cpu(&target[..2], &shape)
        .unwrap()
        .descriptor();
    output.byte_offset = 4;
    // SAFETY: source and writable destination are disjoint and retained.
    let second = unsafe {
        peer.run_dynamic(
            &[BorrowedTensor::new(&input)],
            &[(1, output)],
            &mut transfers,
        )
    }
    .unwrap();
    drop(peer);
    std::hint::black_box(&mut target);
    assert_eq!(target, [0., 8., 3.]);
    assert!(second[1].is_none());
    assert_eq!(
        first[0].as_ref().unwrap().to_cpu_vec::<f32>().unwrap(),
        [2., 3.]
    );
    assert_eq!(
        second[0].as_ref().unwrap().to_cpu_vec::<f32>().unwrap(),
        [8., 3.]
    );
}

#[test]
fn cxx_prepared_routes_and_peer_state_cross_the_bridge() {
    let Some(directory) = plugins() else { return };
    let mut model = load(&directory, "prepared", 1).unwrap();
    let source = [1_f32, 2.];
    let shape = [2_i64];
    let mut target = [0_f32; 2];
    let output = *BorrowedTensor::cpu(&target, &shape).unwrap().descriptor();
    // SAFETY: prepared storage and metadata remain valid until model destruction.
    unsafe {
        model.prepare(
            &[BorrowedTensor::cpu(&source, &shape).unwrap()],
            &[BorrowedTensor::new(&output)],
        )
    }
    .unwrap();
    assert!(model.is_prepared());
    assert!(!model.new_session().unwrap().is_prepared());
    let replacement = [7_f32, 9.];
    let mut overridden = [0_f32; 2];
    let binding = *BorrowedTensor::cpu(&overridden, &shape)
        .unwrap()
        .descriptor();
    // SAFETY: both calls complete before releasing their input/output owners.
    unsafe {
        model
            .run(
                &[("value", BorrowedTensor::cpu(&replacement, &shape).unwrap())],
                &[InputRoute {
                    position: 0,
                    boundary: 0,
                }],
                &[(0, binding)],
            )
            .unwrap();
        model.run(&[], &[], &[]).unwrap();
    }
    drop(model);
    std::hint::black_box(&mut target);
    std::hint::black_box(&mut overridden);
    assert_eq!(target, source);
    assert_eq!(overridden, replacement);
}

#[test]
fn cxx_errors_and_incompatible_libraries_are_rejected() {
    let Some(directory) = plugins() else { return };
    for (mode, expected) in [
        ("1", ErrorCode::InvalidArgument),
        ("2", ErrorCode::NotFound),
        ("3", ErrorCode::Unsupported),
        ("4", ErrorCode::Io),
        ("5", ErrorCode::Internal),
    ] {
        let error = load(&directory, mode, 1).err().unwrap();
        assert_eq!(super::super::error("load", error).code(), expected);
    }
    for (mode, expected) in [
        ("throw", ErrorCode::Internal),
        ("partial_error", ErrorCode::Internal),
        ("copy_error", ErrorCode::InvalidArgument),
    ] {
        let mut model = load(&directory, mode, 1).unwrap();
        let mut transfers = crate::engines::native::Transfers::default();
        // SAFETY: the fixture completes or cleans up before these owners drop.
        let error = unsafe {
            model.run_dynamic(
                &[BorrowedTensor::cpu(&[5_f32], &[1]).unwrap()],
                &[],
                &mut transfers,
            )
        }
        .err()
        .unwrap();
        assert_eq!(super::super::error("execute", error).code(), expected);
    }
    let path = directory.join("libleapp_plugin_fixture.so");
    for name in ["incompatible", "absent"] {
        let error = ffi::Library::open(&path, name).err().unwrap();
        assert_eq!(
            super::super::error("load", error).code(),
            ErrorCode::Unsupported
        );
    }
}

#[test]
fn compiled_backend_uses_verified_digest() {
    use crate::{Bundle, Session};
    use sha2::{Digest, Sha256};
    use std::{collections::HashMap, env, fs, process::Command};

    // Isolate the installation directory from other tests in this process.
    const CHILD: &str = "LEAPP_TEST_COMPILED_CHILD";
    if env::var_os(CHILD).is_none() {
        let root = tempfile::tempdir().unwrap();
        for directory in [root.path().join("installed"), PathBuf::from("relative")] {
            let status = Command::new(env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap()])
                .env(CHILD, "1")
                .env("LEAPP_NATIVE_BACKENDS", directory)
                .status()
                .unwrap();
            assert!(status.success());
        }
        return;
    }

    let bundle_dir = tempfile::tempdir().unwrap();
    let artifact = bundle_dir.path().join("identity.bin");
    let yaml = bundle_dir.path().join("bundle.yaml");
    let data = b"identity";
    fs::write(&artifact, data).unwrap();
    let hash = format!("{:x}", Sha256::digest(data));
    let mut config = json!({
        "system information": {"leapp config version": "1.3"},
        "models": {"model": {
            "inputs": [{"name":"x", "dtype":"float32", "shape":[2], "type":"tensor"}],
            "outputs": [{"name":"y", "dtype":"float32", "shape":[2], "type":"tensor"}],
            "parameters": {"backend":"compiled", "model_path":"identity.bin"}
        }},
        "pipeline": {"inputs":{"model":["x"]}, "outputs":{"model":["y"]},
                     "data_flow":{}, "feedback_flow":{}, "configs":{}}
    });
    let open = |config: &serde_json::Value| {
        fs::write(&yaml, serde_json::to_vec(config).unwrap()).unwrap();
        Bundle::open(&yaml)
    };
    let load = |bundle: &Bundle| Session::open(bundle, Default::default());
    let error = load(&open(&config).unwrap()).err().unwrap();
    assert!(error.to_string().contains("sha256sum"), "{error}");
    for invalid in ["../plugin.so", &"0".repeat(64)] {
        config["models"]["model"]["parameters"]["sha256sum"] = json!(invalid);
        assert_eq!(open(&config).err().unwrap().phase(), "artifact");
    }
    config["models"]["model"]["parameters"]["sha256sum"] = json!(hash.to_uppercase());
    let bundle = open(&config).unwrap();
    let root = PathBuf::from(env::var_os("LEAPP_NATIVE_BACKENDS").unwrap());
    if root.is_relative() {
        let error = load(&bundle).err().unwrap();
        assert!(
            error.to_string().contains("absolute installation"),
            "{error}"
        );
        return;
    }
    let library = PathBuf::from("compiled").join(format!("{hash}.so"));
    let installed = root.join(&library);
    // Even a working plugin next to the model must never be discovered.
    let local = bundle_dir.path().join(library);
    let fixture = plugins();
    if let Some(directory) = &fixture {
        fs::create_dir(local.parent().unwrap()).unwrap();
        fs::copy(directory.join("libleapp_plugin_fixture.so"), &local).unwrap();
    }
    let error = load(&bundle).err().unwrap();
    assert!(
        error.to_string().contains(installed.to_str().unwrap()),
        "{error}"
    );

    if fixture.is_none() {
        return;
    }
    fs::create_dir_all(installed.parent().unwrap()).unwrap();
    fs::copy(local, installed).unwrap();
    let mut session = load(&bundle).unwrap();
    let values = [3_f32, 7.];
    let inputs = HashMap::from([("model/x", BorrowedTensor::cpu(&values, &[2]).unwrap())]);
    let outputs = session.run(&inputs).unwrap();
    assert_eq!(
        outputs.get("model/y").unwrap().to_cpu_vec::<f32>().unwrap(),
        values
    );

    // A prepared plugin can require stronger alignment for borrowed inputs
    // than warmup or the caller provides. In that case keep its fixed slot.
    fs::copy(&artifact, bundle_dir.path().join("strict.bin")).unwrap();
    config["models"]["model"]["parameters"]["model_path"] = json!("strict.bin");
    let mut strict = load(&open(&config).unwrap()).unwrap();
    strict.warmup().unwrap();
    let data = [1_f32, 2., 3.];
    let offset = usize::from((data.as_ptr() as usize).is_multiple_of(64));
    let slice = &data[offset..offset + 2];
    let inputs = HashMap::from([("model/x", BorrowedTensor::cpu(slice, &[2]).unwrap())]);
    let outputs = strict.run(&inputs).unwrap();
    assert_eq!(
        outputs.get("model/y").unwrap().to_cpu_vec::<f32>().unwrap(),
        slice
    );

    fs::copy(artifact, bundle_dir.path().join("aligned.bin")).unwrap();
    config["models"]["model"]["parameters"]["model_path"] = json!("aligned.bin");
    let error = load(&open(&config).unwrap()).err().unwrap();
    assert!(error.to_string().contains("alignment 64"), "{error}");

    // An empty host output has no storage to align.
    config["models"]["model"]["inputs"][0]["shape"] = json!([0]);
    config["models"]["model"]["outputs"][0]["shape"] = json!([0]);
    load(&open(&config).unwrap()).unwrap();

    config["system information"]["leapp config version"] = json!("1.5");
    config["models"]["model"]["outputs"][0]["shape"] = json!([-1]);
    config["models"]["model"]["outputs"][0]["axes"] = json!([{"size":[0,0]}]);
    load(&open(&config).unwrap()).unwrap();
}

#[test]
fn compiled_factories_are_local_to_each_library() {
    let Some(directory) = plugins() else { return };
    let temp = tempfile::tempdir().unwrap();
    let original = directory.join("libleapp_plugin_fixture.so");
    let copy = temp.path().join("second.so");
    std::fs::copy(&original, &copy).unwrap();
    // Separate builds can use the same factory name and signature. Even two
    // identical files must dispatch through their own loaded code.
    let first = ffi::Library::open(&original, "compiled").unwrap();
    let second = ffi::Library::open(&copy, "compiled").unwrap();
    assert!(!std::ptr::fn_addr_eq(
        first.api.load.unwrap(),
        second.api.load.unwrap()
    ));
}

#[test]
fn compiled_library_rejects_unresolved_functions_at_open() {
    if plugins().is_none() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("broken.c");
    let library = temp.path().join("broken.so");
    std::fs::write(
        &source,
        "extern void missing_kernel(void); void run(void) { missing_kernel(); }",
    )
    .unwrap();
    assert!(std::process::Command::new("cc")
        .args(["-shared", "-fPIC", "-Wl,-z,lazy"])
        .arg(source)
        .arg("-o")
        .arg(&library)
        .status()
        .unwrap()
        .success());
    let error = ffi::Library::open(&library, "compiled").err().unwrap();
    assert!(error.to_string().contains("missing_kernel"), "{error}");
}
