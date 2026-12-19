// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One owned artifact per synchronous native loader call.

use crate::{
    bundle::{check_sha256, schema::NodeParameters},
    engines::memory::Buffer,
    MemoryLocation,
};
use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, sync::mpsc, thread};

const CHUNK: usize = 1024 * 1024;

pub(super) fn read(model: &NodeParameters) -> Result<Buffer> {
    let path = &model.model_path;
    let read_file = || {
        let mut file = File::open(path)?;
        let metadata = file.metadata()?;
        ensure!(metadata.is_file(), "artifact is not a regular file");
        let size = usize::try_from(metadata.len())?;
        ensure!(size > 0, "empty model artifact");
        let buffer = Buffer::allocate(size, MemoryLocation::Cpu)?;
        // SAFETY: this fresh, zeroed CPU allocation is exclusively owned here.
        let bytes = unsafe { std::slice::from_raw_parts_mut(buffer.ptr.as_ptr(), size) };
        read_into(&mut file, bytes, model.sha256sum.as_deref())?;
        Ok(buffer)
    };
    read_file().with_context(|| format!("read artifact {}", path.display()))
}

fn read_into(file: &mut impl Read, bytes: &mut [u8], expected: Option<&str>) -> Result<()> {
    // Bundle inspection verified the path earlier. Recheck the actual bytes
    // passed to the plugin in case the file has since changed.
    match expected {
        None => file.read_exact(bytes)?,
        Some(expected) if bytes.len() <= 4 * CHUNK => {
            file.read_exact(bytes)?;
            check_sha256(Sha256::new_with_prefix(&*bytes), expected)?;
        }
        Some(expected) => check_sha256(read_and_hash(file, bytes)?, expected)?,
    }
    ensure!(file.read(&mut [0])? == 0, "artifact grew during read");
    Ok(())
}

fn read_and_hash(file: &mut impl Read, bytes: &mut [u8]) -> Result<Sha256> {
    // The reader only writes disjoint future chunks. The worker hashes
    // completed slices in order without copying the plan a second time.
    thread::scope(|scope| -> Result<_> {
        let (sender, receiver) = mpsc::sync_channel::<&[u8]>(2);
        let Ok(worker) = thread::Builder::new().spawn_scoped(scope, move || {
            let mut hash = Sha256::new();
            for chunk in receiver {
                hash.update(chunk);
            }
            hash
        }) else {
            file.read_exact(bytes)?;
            return Ok(Sha256::new_with_prefix(&*bytes));
        };
        for chunk in bytes.chunks_mut(CHUNK) {
            file.read_exact(chunk)?;
            sender
                .send(chunk)
                .map_err(|_| anyhow::anyhow!("hash worker stopped"))?;
        }
        drop(sender);
        worker
            .join()
            .map_err(|_| anyhow::anyhow!("hash worker failed"))
    })
}

#[cfg(test)]
#[path = "../../../../tests/unit_tests/native/artifact.rs"]
mod tests;
