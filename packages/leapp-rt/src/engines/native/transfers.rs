// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Synchronous copies using reusable per-device transfer streams.

use crate::{
    dlpack::{BorrowedTensor, SharedTensor},
    engines::memory::{cuda::HandoffStream, dlpack, Buffer},
    MemoryLocation,
};
use anyhow::Result;
use std::{collections::HashMap, sync::Arc};

#[derive(Default)]
pub(super) struct Transfers {
    streams: HashMap<u32, HandoffStream>,
    pending_sync: Vec<u32>,
    #[cfg(test)]
    pub(super) copies: Vec<(MemoryLocation, MemoryLocation)>,
    #[cfg(test)]
    pub(super) syncs: usize,
}

impl Transfers {
    pub fn new(location: MemoryLocation, options: &crate::SessionOptions) -> Result<Self> {
        let mut value = Self {
            #[cfg(test)]
            copies: Vec::new(),
            #[cfg(test)]
            syncs: 0,
            pending_sync: Vec::new(),
            streams: options
                .cuda_streams
                .iter()
                .map(|(&device, &stream)| (device, HandoffStream::borrowed(device, stream)))
                .collect(),
        };
        for location in std::iter::once(location)
            .chain(options.output_placement.default_location)
            .chain(
                options
                    .output_placement
                    .overrides
                    .values()
                    .copied()
                    .flatten(),
            )
        {
            if let MemoryLocation::Cuda { device_id } = location {
                if let std::collections::hash_map::Entry::Vacant(entry) =
                    value.streams.entry(device_id)
                {
                    entry.insert(HandoffStream::new(device_id)?);
                }
            }
        }
        Ok(value)
    }

    pub fn copy(
        &mut self,
        input: BorrowedTensor<'_>,
        target: MemoryLocation,
    ) -> Result<SharedTensor> {
        let (_, len) = dlpack::layout(input)?;
        // SAFETY: layout checked the metadata, location and byte count of this borrow.
        unsafe { self.copy_validated(input, target, len) }
    }

    /// Enqueue a copy into newly allocated storage without synchronizing CUDA streams.
    /// Caller must call `synchronize()` before exposing the returned tensor or dropping `input`.
    pub fn copy_async(
        &mut self,
        input: BorrowedTensor<'_>,
        target: MemoryLocation,
    ) -> Result<SharedTensor> {
        let (_, len) = dlpack::layout(input)?;
        // SAFETY: layout checked the metadata, location and byte count of this borrow.
        unsafe { self.copy_validated_async(input, target, len) }
    }

    /// # Safety
    /// Input must have a validated, unchanged contiguous layout of len bytes.
    pub unsafe fn copy_validated(
        &mut self,
        input: BorrowedTensor<'_>,
        target: MemoryLocation,
        len: usize,
    ) -> Result<SharedTensor> {
        // SAFETY: caller validated input layout and retains it through synchronize().
        let result = unsafe { self.copy_validated_async(input, target, len) };
        let synced = self.synchronize();
        match (result, synced) {
            (Ok(tensor), Ok(())) => Ok(tensor),
            (Err(error), _) => Err(error),
            (Ok(_), Err(error)) => Err(error),
        }
    }

    /// Enqueue a copy into newly allocated storage without synchronizing CUDA streams.
    /// Caller must call `synchronize()` before exposing the returned tensor or dropping `input`.
    /// # Safety
    /// Input must have a validated, unchanged contiguous layout of len bytes.
    pub unsafe fn copy_validated_async(
        &mut self,
        input: BorrowedTensor<'_>,
        target: MemoryLocation,
        len: usize,
    ) -> Result<SharedTensor> {
        let descriptor = input.descriptor();
        let shape = if descriptor.ndim == 0 {
            &[]
        } else {
            // SAFETY: the caller validated the metadata, retained by the input borrow.
            unsafe { std::slice::from_raw_parts(descriptor.shape, descriptor.ndim as usize) }
        };
        let buffer = Arc::new(Buffer::allocate_for_copy(len, target)?);
        // SAFETY: newly allocated output is exclusive and disjoint from input.
        unsafe {
            self.write_async(input, &buffer)?;
        }
        // SAFETY: the input layout was checked and write_async enqueued initialization of every byte;
        // caller must synchronize before exposing the tensor.
        Ok(unsafe { dlpack::from_buffer(input.descriptor().dtype, shape.to_vec(), buffer)? })
    }

    /// # Safety
    /// The input layout must match the private, writable, disjoint buffer's byte size.
    pub unsafe fn write(&mut self, input: BorrowedTensor<'_>, buffer: &Buffer) -> Result<()> {
        // SAFETY: caller owns destination exclusively and retains input through synchronize().
        let result = unsafe { self.write_async(input, buffer) };
        let synced = self.synchronize();
        result.and(synced)
    }

    /// Enqueue a copy into `buffer` without synchronizing CUDA streams.
    /// Caller must call `synchronize()` before reading `buffer` or dropping `input`/`buffer`.
    /// # Safety
    /// The input layout must match the private, writable, disjoint buffer's byte size.
    pub unsafe fn write_async(&mut self, input: BorrowedTensor<'_>, buffer: &Buffer) -> Result<()> {
        let len = buffer.len;
        if len == 0 {
            return Ok(());
        }
        let descriptor = input.descriptor();
        let source = dlpack::location(descriptor.device)?;
        #[cfg(test)]
        self.copies.push((source, buffer.location));
        let device = match (source, buffer.location) {
            (_, MemoryLocation::Cuda { device_id }) | (MemoryLocation::Cuda { device_id }, _) => {
                Some(device_id)
            }
            _ => None,
        };
        let src = descriptor
            .data
            .cast::<u8>()
            .wrapping_add(descriptor.byte_offset as usize)
            .cast();
        // SAFETY: the caller owns the destination exclusively until synchronize() completes.
        unsafe {
            if let Some(device) = device {
                // Configured execution/output devices are initialized up front.
                // A staged input can introduce another CUDA device later.
                if let std::collections::hash_map::Entry::Vacant(entry) = self.streams.entry(device)
                {
                    entry.insert(HandoffStream::new(device)?);
                }
                if !self.pending_sync.contains(&device) {
                    self.pending_sync.push(device);
                }
                self.streams[&device].copy_async(
                    buffer.ptr.as_ptr().cast(),
                    buffer.location,
                    src,
                    source,
                    len,
                )?;
            } else {
                buffer.copy_from(src)?;
            }
        }
        Ok(())
    }

    /// Synchronize every stream with pending async copies and clear the dirty set,
    /// even if a stream returns an error.
    pub fn synchronize(&mut self) -> Result<()> {
        if self.pending_sync.is_empty() {
            return Ok(());
        }
        let mut first_error = None;
        for device in self.pending_sync.drain(..) {
            #[cfg(test)]
            {
                self.syncs += 1;
            }
            if let Err(error) = self.streams[&device].synchronize() {
                if first_error.is_none() {
                    first_error = Some(error.into());
                }
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}
