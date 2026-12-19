// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::io::ErrorKind;

#[test]
fn optional_digest_covers_the_entire_buffer_in_order() {
    for size in [7, 4 * CHUNK, 5 * CHUNK + 11] {
        let input: Vec<_> = (0..size).map(|i| (i / CHUNK) as u8).collect();
        let digest = format!("{:X}", Sha256::digest(&input));
        let mut output = vec![0; size];
        for expected in [None, Some(digest.as_str())] {
            read_into(&mut input.as_slice(), &mut output, expected).unwrap();
            assert_eq!(output, input);
        }
        let mut changed = input;
        changed[size - 1] ^= 1;
        let error = read_into(&mut changed.as_slice(), &mut output, Some(&digest)).unwrap_err();
        assert!(error.to_string().contains("SHA256 mismatch"));
    }
}

#[test]
fn short_reads_cancel_the_worker_and_growth_is_rejected() {
    for size in [3, 5 * CHUNK] {
        let mut output = vec![0; size];
        let input = vec![1; size + 1];
        let error = read_into(&mut &input[..size - 1], &mut output, Some("bad")).unwrap_err();
        assert_eq!(
            error.downcast_ref::<std::io::Error>().unwrap().kind(),
            ErrorKind::UnexpectedEof
        );
        let error = read_into(&mut input.as_slice(), &mut output, None).unwrap_err();
        assert!(error.to_string().contains("grew"));
    }
}
