#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Locate the native libraries built for LEAPP's custom operators."""

from __future__ import annotations

import os
import sys
from pathlib import Path


# One root for every operator, shared by leapp-build-operators and lookup.
BUILD_DIR_ENVIRONMENT = "LEAPP_OPERATOR_BUILD_DIR"


def cache_root() -> Path:
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        root = (
            Path(local_app_data).expanduser()
            if local_app_data
            else Path.home() / "AppData" / "Local"
        )
    else:
        cache_home = os.environ.get("XDG_CACHE_HOME")
        root = Path(cache_home).expanduser() if cache_home else Path.home() / ".cache"
    return root / "leapp"


def operator_directory(name: str, default: str) -> Path:
    """Return ``$LEAPP_OPERATOR_BUILD_DIR/<name>``, or the operator's cache path."""
    root = os.environ.get(BUILD_DIR_ENVIRONMENT)
    if root:
        return Path(root).expanduser().resolve() / name
    return cache_root() / default


def shared_library_name(stem: str) -> str:
    if sys.platform == "win32":
        return f"{stem}.dll"
    if sys.platform == "darwin":
        return f"lib{stem}.dylib"
    return f"lib{stem}.so"


def resolve_library(environment: str, path: Path, operator: str, backend: str) -> Path:
    """Resolve one library, preferring its explicit environment override."""
    configured_path = os.environ.get(environment)
    if configured_path:
        path = Path(configured_path).expanduser()
        if path.is_file():
            return path
        raise FileNotFoundError(f"{environment} does not exist: {path}")
    if path.is_file():
        return path
    raise FileNotFoundError(
        f"LEAPP {operator} {backend} runtime was not found at {path}. Run "
        f"leapp-build-operators {operator}, or set {environment} or "
        f"{BUILD_DIR_ENVIRONMENT}."
    )
