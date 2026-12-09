#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Locate LEAPP's native Warp runtime adapters."""

from __future__ import annotations

from pathlib import Path

from .native_runtime import operator_directory, resolve_library, shared_library_name


WARP_RUNTIME_ENVIRONMENTS = {
    "onnx": "LEAPP_WARP_ONNX_CUSTOM_OP_LIBRARY",
    "pt2": "LEAPP_WARP_PT2_CUSTOM_OP_LIBRARY",
}


def warp_runtime_build_dir() -> Path:
    return operator_directory("warp", "warp-runtime/build")


def warp_runtime_artifact_paths(
    build_dir: str | Path | None = None,
) -> dict[str, Path]:
    output_dir = (
        Path(build_dir).expanduser().resolve()
        if build_dir is not None
        else warp_runtime_build_dir()
    )
    return {
        "onnx": output_dir / shared_library_name("leapp_wrp_onnx_custom_op"),
        "pt2": output_dir / shared_library_name("leapp_wrp_torch_custom_op"),
    }


def resolve_warp_runtime_library(backend: str) -> Path:
    """Resolve one adapter, preferring its explicit environment override."""
    if backend not in WARP_RUNTIME_ENVIRONMENTS:
        raise ValueError(f"Unknown Warp runtime backend: {backend}")
    return resolve_library(
        WARP_RUNTIME_ENVIRONMENTS[backend],
        warp_runtime_artifact_paths()[backend],
        "warp",
        backend,
    )
