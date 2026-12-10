# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synchronous LEAPP execution with retained NumPy and DLPack outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Protocol

from ._native import (
    _DEFAULT_ENGINE,
    Bundle,
    BundleError,
    DLPackOutput,
    MetadataMapping,
    PortRef,
    PortSpec,
    RunResult,
    RuntimeError,
    Session,
    pack_string,
)


class ErrorCode(IntEnum):
    OK = 0
    INVALID_ARGUMENT = 1
    NOT_FOUND = 2
    UNSUPPORTED = 3
    IO = 4
    INTERNAL = 5


class _CudaStream(Protocol):
    def __cuda_stream__(self) -> tuple[int, int]: ...


@dataclass(frozen=True)
class SessionOptions:
    """Construction-time engine and device placement.

    options holds defaults for every node: each node takes the keys its backend
    defines. node_options maps node names to options interpreted by each node's
    backend, replacing defaults with the same key. cuda_graph_replay names nodes
    that replay a captured CUDA graph. cuda_streams maps device IDs to CUDA
    Stream Protocol objects. Each open native session retains its streams.
    """

    device: str = "cpu"
    output_device: str | None = None
    output_overrides: dict[str, str | None] = field(default_factory=dict)
    engine: str = _DEFAULT_ENGINE
    options: dict[str, str] = field(default_factory=dict)
    node_options: dict[str, dict[str, str]] = field(default_factory=dict)
    cuda_graph_replay: set[str] = field(default_factory=set)
    cuda_streams: dict[int, _CudaStream] = field(default_factory=dict)


__all__ = [
    "Bundle",
    "BundleError",
    "DLPackOutput",
    "ErrorCode",
    "MetadataMapping",
    "PortRef",
    "PortSpec",
    "RunResult",
    "RuntimeError",
    "Session",
    "SessionOptions",
    "pack_string",
]
