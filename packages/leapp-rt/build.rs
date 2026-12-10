// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "src/engines/build.rs"]
mod engines;

use std::{env, path::PathBuf, process::Command};

fn ort_headers() -> PathBuf {
    println!("cargo:rerun-if-env-changed=ORT_INCLUDE_DIR");
    println!("cargo:rerun-if-env-changed=CMAKE");
    if let Some(dir) = env::var_os("ORT_INCLUDE_DIR").filter(|dir| !dir.is_empty()) {
        let dir = PathBuf::from(dir);
        println!(
            "cargo:rerun-if-changed={}",
            dir.join("onnxruntime_c_api.h").display()
        );
        return dir;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let recipe = "src/operators/ort_header.cmake";
    println!("cargo:rerun-if-changed={recipe}");
    assert!(
        Command::new(env::var_os("CMAKE").unwrap_or_else(|| "cmake".into()))
            .arg(format!("-DOUTPUT={}", out.display()))
            .args(["-P", recipe])
            .status()
            .expect("install CMake, or set ORT_INCLUDE_DIR to ONNX Runtime 1.18+ C API headers")
            .success(),
        "set ORT_INCLUDE_DIR to ONNX Runtime 1.18+ C API headers for an offline build"
    );
    out
}

fn main() {
    engines::build();
    // Bazel builds the same archive with its C++ toolchain. docs.rs has no network
    // for the header download, and rustdoc does not link the adapter.
    println!("cargo:rerun-if-env-changed=DOCS_RS");
    if env::var_os("LEAPP_BAZEL_WARP_ARCHIVE").is_none() && env::var_os("DOCS_RS").is_none() {
        println!("cargo:rerun-if-changed=src/operators/warp/core");
        println!("cargo:rerun-if-changed=src/operators/warp/onnx/ort_wrp_runner_op.cc");
        cc::Build::new()
            .cpp(true)
            .std("c++17")
            .flag_if_supported("-fvisibility=hidden")
            .define("LEAPP_WARP_BUILTIN", None)
            .include(ort_headers())
            .files([
                "src/operators/warp/core/runtime_metadata.cc",
                "src/operators/warp/core/temp_bundle.cc",
                "src/operators/warp/core/tensor_view.cc",
                "src/operators/warp/core/warp_apic_runner.cc",
                "src/operators/warp/core/wrpb_archive.cc",
                "src/operators/warp/onnx/ort_wrp_runner_op.cc",
            ])
            .compile("leapp_warp");
    }
}
