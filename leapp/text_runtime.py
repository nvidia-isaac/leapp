# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Locate native ONNX and Torch tokenizer adapters sharing one engine."""

import argparse
from pathlib import Path
import sys

from .native_runtime import operator_directory, shared_library_name
from .native_runtime import resolve_library as _resolve


RUNTIME_ENVIRONMENTS = {
    "onnx": "LEAPP_TEXT_RUNTIME_LIBRARY",
    "pt2": "LEAPP_TEXT_PT2_RUNTIME_LIBRARY",
}


def library_name(backend="onnx"):
    if backend not in RUNTIME_ENVIRONMENTS:
        raise ValueError(f"Unknown text runtime backend: {backend}")
    return shared_library_name(
        "leapp_text_runtime" if backend == "onnx" else "leapp_text_torch"
    )


def target_directory():
    """Return the Cargo target directory; libraries are under ``release``."""
    return operator_directory("tokenizer", "text-runtime")


def artifact_paths(directory=None):
    directory = Path(directory) if directory is not None else target_directory()
    return {
        backend: directory / "release" / library_name(backend)
        for backend in RUNTIME_ENVIRONMENTS
    }


def resolve_library(backend="onnx"):
    library_name(backend)  # Rejects an unknown backend.
    path = artifact_paths()[backend]
    return _resolve(RUNTIME_ENVIRONMENTS[backend], path, "tokenizer", backend).resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Deprecated.")
    parser.add_argument("--target-dir", type=Path)
    arguments = parser.parse_args()
    if arguments.build:
        from .build_operators import build

        print(
            "python -m leapp.text_runtime --build is deprecated; use "
            "leapp-build-operators tokenizer",
            file=sys.stderr,
        )
        artifacts = build("tokenizer", arguments.target_dir)
    else:
        artifacts = {
            backend: resolve_library(backend) for backend in RUNTIME_ENVIRONMENTS
        }
    for path in artifacts.values():
        print(path)


if __name__ == "__main__":
    main()
