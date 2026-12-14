// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::engines::memory::Buffer;

#[test]
fn pixi_sdk_respects_manual_backend_and_ort_paths() {
    use crate::engines::{installed_ort_sdk, native_backend_directory};
    use std::process::Command;

    const CHILD: &str = "LEAPP_TEST_PREFIX_DISCOVERY";
    if let Some(expected) = std::env::var_os(CHILD) {
        let prefix = std::path::PathBuf::from(std::env::var_os("CONDA_PREFIX").unwrap());
        let backend = std::env::var_os("LEAPP_NATIVE_BACKENDS")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| prefix.join("lib/leapp/native-backends"));
        assert_eq!(native_backend_directory(), backend);
        assert_eq!(installed_ort_sdk().is_some(), expected == "managed");
        return;
    }
    let directory = tempfile::tempdir().unwrap();
    let prefix = directory.path();
    let default = prefix.join("lib/leapp/native-backends");
    let sdk = prefix.join("share/leapp/onnx-tensorrt/current");
    std::fs::create_dir_all(&default).unwrap();
    std::fs::create_dir_all(&sdk).unwrap();
    let manual = prefix.join("manual");
    std::fs::create_dir(&manual).unwrap();
    for (backend, ort, expected) in [
        (None, None, "managed"),
        (Some(&default), None, "managed"),
        (Some(&manual), None, "manual"),
        (None, Some(&manual), "manual"),
    ] {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                "engines::memory::cuda::tests::pixi_sdk_respects_manual_backend_and_ort_paths",
            ])
            .env_remove("LEAPP_NATIVE_BACKENDS")
            .env_remove("ORT_DYLIB_PATH")
            .env("CONDA_PREFIX", prefix)
            .env(CHILD, expected);
        if let Some(path) = backend {
            command.env("LEAPP_NATIVE_BACKENDS", path);
        }
        if let Some(path) = ort {
            command.env("ORT_DYLIB_PATH", path);
        }
        assert!(command.status().unwrap().success());
    }
}

#[test]
fn cpu_operations_survive_missing_cuda() {
    const CHILD: &str = "LEAPP_TEST_MISSING_CUDA_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let directory = tempfile::tempdir().unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "engines::memory::cuda::tests::cpu_operations_survive_missing_cuda",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("CUDA_ROOT", directory.path())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        return;
    }

    assert!(cuda_runtime_api::loaded().is_none());
    MemoryLocation::Cpu.validate().unwrap();
    let values = [1_u32, 2];
    let buffer = Buffer::allocate(8, MemoryLocation::Cpu).unwrap();
    // SAFETY: null selects the legacy default stream without owning resources.
    let stream = unsafe { CudaStream::from_raw(ptr::null_mut()) };
    assert_eq!(stream.as_raw() as usize, 1);
    assert!(cuda_runtime_api::loaded().is_none());

    for result in [
        validate(MemoryLocation::Cuda { device_id: 0 }),
        stream.validate(0),
        Buffer::allocate(8, MemoryLocation::PinnedCpu).map(|_| ()),
    ] {
        let error = result.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert!(error.to_string().contains("dlopen failed: "), "{error}");
        assert!(error.to_string().contains("CUDA_ROOT"));
        assert!(error.to_string().contains("libcudart.so"));
        assert!(error
            .to_string()
            .contains(&std::env::var("CUDA_ROOT").unwrap()));
    }
    assert!(cuda_runtime_api::loaded().is_none());
    let mut output = [0_u32; 2];
    // SAFETY: both arrays have exactly the buffer's length and remain live.
    unsafe {
        buffer.copy_from(values.as_ptr().cast()).unwrap();
        buffer.copy_to(output.as_mut_ptr().cast()).unwrap();
    }
    assert_eq!(output, values);
}

#[test]
fn borrowed_stream_validation_and_lifetime() {
    if std::env::var("LEAPP_TEST_CUDA").as_deref() != Ok("1") {
        return;
    }
    let api = cuda_runtime_api::load().unwrap();
    let owner = HandoffStream::new(0).unwrap();
    // SAFETY: owner retains this primary-context stream through all borrowed uses.
    let stream = unsafe { CudaStream::from_raw(owner.stream) };
    stream.validate(0).unwrap();
    let borrowed = HandoffStream::borrowed(0, stream);
    borrowed.synchronize().unwrap();
    drop(borrowed);
    owner.synchronize().unwrap();
    let mut count = 0;
    unsafe { api.check((api.cudaGetDeviceCount)(&mut count)).unwrap() };
    if count > 1 {
        assert_eq!(
            stream.validate(1).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
        owner.synchronize().unwrap();
    }
    assert!(stream.validate(count as u32).is_err());
    owner.synchronize().unwrap();
}

#[test]
fn handoff_producer_restores_device_on_return_error_and_panic() {
    if std::env::var("LEAPP_TEST_CUDA").as_deref() != Ok("1") {
        return;
    }
    let api = cuda_runtime_api::load().unwrap();
    let (mut original, mut count) = (0, 0);
    // SAFETY: both arguments are live output parameters.
    unsafe {
        api.check((api.cudaGetDevice)(&mut original)).unwrap();
        api.check((api.cudaGetDeviceCount)(&mut count)).unwrap();
    }
    let target = ((original + 1) % count) as u32;
    let stream = HandoffStream::new(target).unwrap();
    let current = || {
        let mut device = -1;
        // SAFETY: device is a live output parameter.
        unsafe { api.check((api.cudaGetDevice)(&mut device)).unwrap() };
        device
    };
    assert_eq!(stream.with_device(current).unwrap(), target as c_int);
    assert_eq!(current(), original);
    let error = stream
        .with_device(|| {
            assert_eq!(current(), target as c_int);
            Err::<(), _>("producer failed")
        })
        .unwrap();
    assert!(error.is_err());
    assert_eq!(current(), original);
    assert!(std::panic::catch_unwind(|| {
        let _ = stream.with_device(|| panic!("producer panicked"));
    })
    .is_err());
    assert_eq!(current(), original);
    // Also restore after a callback changes an initially matching device.
    let same = HandoffStream::new(original as u32).unwrap();
    same.with_device(|| {
        // SAFETY: target is an available CUDA device on this thread.
        unsafe { api.check((api.cudaSetDevice)(target as c_int)).unwrap() };
    })
    .unwrap();
    assert_eq!(current(), original);
}

#[test]
fn allocation_transfer_and_release_restore_the_calling_device() {
    if std::env::var("LEAPP_TEST_CUDA").as_deref() != Ok("1") {
        return;
    }
    let api = cuda_runtime_api::load().unwrap();
    let (mut original, mut count) = (0, 0);
    // SAFETY: both parameters are live integer outputs.
    unsafe {
        api.check((api.cudaGetDevice)(&mut original)).unwrap();
        api.check((api.cudaGetDeviceCount)(&mut count)).unwrap();
    }
    assert!(count > 0);
    let target = ((original + 1) % count) as u32;
    let tensor = Buffer::allocate(8, MemoryLocation::Cuda { device_id: target }).unwrap();
    let values = [1.0f32, 2.0];
    let mut output = [0.0f32; 2];
    unsafe {
        tensor.copy_from(values.as_ptr().cast()).unwrap();
        tensor.copy_to(output.as_mut_ptr().cast()).unwrap();
    }
    assert_eq!(output, values);
    // SAFETY: the completed copy initialized this eight-byte allocation of two f32s.
    let tensor = unsafe {
        crate::engines::memory::dlpack::from_buffer(
            crate::dlpack::DLDataType {
                code: 2,
                bits: 32,
                lanes: 1,
            },
            vec![2],
            std::sync::Arc::new(tensor),
        )
    }
    .unwrap();
    for location in [
        MemoryLocation::Cpu,
        MemoryLocation::PinnedCpu,
        MemoryLocation::Cuda { device_id: target },
        MemoryLocation::Cuda {
            device_id: original as u32,
        },
    ] {
        // SAFETY: tensor owns ready storage and has no writable exports.
        let copied =
            crate::engines::memory::dlpack::copy(unsafe { tensor.borrow() }, Some(location))
                .unwrap();
        assert_eq!(copied.to_cpu_vec::<f32>().unwrap(), values);
        assert_eq!(
            crate::engines::memory::dlpack::location(copied.descriptor().device).unwrap(),
            location
        );
    }
    assert_eq!(tensor.to_cpu_vec::<f32>().unwrap(), values);
    assert!(tensor.to_cpu_vec::<i32>().is_err());
    let mut current = -1;
    // SAFETY: current is a live output parameter.
    unsafe {
        api.check((api.cudaGetDevice)(&mut current)).unwrap();
    }
    assert_eq!(current, original);
    drop(tensor);
    // SAFETY: current is a live output parameter.
    unsafe {
        api.check((api.cudaGetDevice)(&mut current)).unwrap();
    }
    assert_eq!(current, original);
}

#[test]
fn mempool_allocation_zeroed_reuse_and_release_threshold() {
    if std::env::var("LEAPP_TEST_CUDA").as_deref() != Ok("1") {
        return;
    }
    let api = cuda_runtime_api::load().unwrap();
    let location = MemoryLocation::Cuda { device_id: 0 };
    let len = 1024 * 1024; // 1 MiB

    // Allocate a zeroed buffer and verify every byte is zero.
    let zeroed = Buffer::allocate(len, location).unwrap();
    let mut host = vec![0xAA_u8; len];
    // SAFETY: host has len writable bytes disjoint from zeroed.
    unsafe {
        zeroed.copy_to(host.as_mut_ptr().cast()).unwrap();
    }
    assert!(host.iter().all(|&b| b == 0));

    let Some(pool_api) = mempool_for_device(api, 0) else {
        // Older CUDA runtime or device without mempool support; fallback path still works.
        return;
    };

    // Verify the default mempool release threshold was raised above 0.
    let mut mem_pool = ptr::null_mut();
    let mut threshold: u64 = 0;
    // SAFETY: device 0 is valid and output parameters are live.
    unsafe {
        api.check((pool_api.cudaDeviceGetDefaultMemPool)(&mut mem_pool, 0))
            .unwrap();
        api.check((pool_api.cudaMemPoolGetAttribute)(
            mem_pool,
            MEM_POOL_ATTR_RELEASE_THRESHOLD,
            (&mut threshold as *mut u64).cast(),
        ))
        .unwrap();
    }
    assert!(
        threshold > 0,
        "expected raised release threshold, got {threshold}"
    );

    // Write non-zero data into a pooled buffer, drop it, synchronize a stream,
    // and verify the next allocation reuses pooled memory and zeroed allocation clears it.
    let stream = HandoffStream::new(0).unwrap();
    drop(zeroed);
    let dirty = Buffer::allocate_for_copy(len, location).unwrap();
    let dirty_addr = dirty.ptr.as_ptr() as usize;
    let pattern = vec![0x5A_u8; len];
    // SAFETY: pattern has len readable bytes disjoint from dirty.
    unsafe {
        dirty.copy_from(pattern.as_ptr().cast()).unwrap();
    }
    drop(dirty);
    stream.synchronize().unwrap();

    // Reallocating with zeroed=true must clear any reused pooled memory.
    let cleared = Buffer::allocate(len, location).unwrap();
    let cleared_addr = cleared.ptr.as_ptr() as usize;
    assert_eq!(
        cleared_addr, dirty_addr,
        "expected mempool to reuse freed block across cudaStreamSynchronize"
    );
    host.fill(0xFF);
    // SAFETY: host has len writable bytes disjoint from cleared.
    unsafe {
        cleared.copy_to(host.as_mut_ptr().cast()).unwrap();
    }
    assert!(host.iter().all(|&b| b == 0));
    drop(cleared);

    // Measure repeated alloc + free + stream synchronize latency.
    let iterations = 100;
    let start = std::time::Instant::now();
    for _ in 0..iterations {
        let buf = Buffer::allocate_for_copy(len, location).unwrap();
        drop(buf);
        stream.synchronize().unwrap();
    }
    let elapsed = start.elapsed();
    let per_iter_us = elapsed.as_secs_f64() * 1e6 / f64::from(iterations);
    eprintln!("mempool alloc+free+sync ({len} B x {iterations}): {per_iter_us:.2} us/iter");
}

#[test]
fn handoff_stream_batched_copy_async_and_copy_ready() {
    if std::env::var("LEAPP_TEST_CUDA").as_deref() != Ok("1") {
        return;
    }
    let location = MemoryLocation::Cuda { device_id: 0 };
    let stream = HandoffStream::new(0).unwrap();
    let src_a = [1.0_f32, 2.0, 3.0, 4.0];
    let src_b = [5.0_f32, 6.0, 7.0, 8.0];
    let bytes = std::mem::size_of_val(&src_a);

    let dev_a = Buffer::allocate_for_copy(bytes, location).unwrap();
    let dev_b = Buffer::allocate_for_copy(bytes, location).unwrap();
    let dev_c = Buffer::allocate_for_copy(bytes, location).unwrap();
    let mut dst_a = [0.0_f32; 4];
    let mut dst_b = [0.0_f32; 4];

    // SAFETY: all buffers are disjoint, live, and retained until stream.synchronize().
    unsafe {
        stream
            .copy_async(
                dev_a.ptr.as_ptr().cast(),
                location,
                src_a.as_ptr().cast(),
                MemoryLocation::Cpu,
                bytes,
            )
            .unwrap();
        stream
            .copy_async(
                dev_b.ptr.as_ptr().cast(),
                location,
                src_b.as_ptr().cast(),
                MemoryLocation::Cpu,
                bytes,
            )
            .unwrap();
        stream
            .copy_async(
                dev_c.ptr.as_ptr().cast(),
                location,
                dev_a.ptr.as_ptr().cast(),
                location,
                bytes,
            )
            .unwrap();
        stream
            .copy_async(
                dst_a.as_mut_ptr().cast(),
                MemoryLocation::Cpu,
                dev_c.ptr.as_ptr().cast(),
                location,
                bytes,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    assert_eq!(dst_a, src_a);

    // Verify copy_ready completes a single copy synchronously.
    // SAFETY: dst_b and dev_b are disjoint, live regions of `bytes` bytes.
    unsafe {
        stream
            .copy_ready(
                dst_b.as_mut_ptr().cast(),
                MemoryLocation::Cpu,
                dev_b.ptr.as_ptr().cast(),
                location,
                bytes,
            )
            .unwrap();
    }
    assert_eq!(dst_b, src_b);
}
