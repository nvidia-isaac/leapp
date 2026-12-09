#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Build the native libraries of LEAPP's custom operators.

Without arguments, build every operator whose dependencies are installed; name
operators to build only those. Each operator builds into
``$LEAPP_OPERATOR_BUILD_DIR/<name>`` when that is set, otherwise into its user
cache directory, where LEAPP finds it at runtime. Nothing is installed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib
import importlib.util
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from typing import Callable

from . import text_runtime
from .native_runtime import BUILD_DIR_ENVIRONMENT
from .warp_runtime import WARP_RUNTIME_ENVIRONMENTS, warp_runtime_artifact_paths


_OPERATORS_DIR = (
    Path(__file__).resolve().parent / "leapp_graph" / "custom_operator_registry"
)
_TOKENIZER_SOURCES = _OPERATORS_DIR / "tokenizer_operator" / "runtime"


def _warp_sources() -> Path:
    return _OPERATORS_DIR / "warp_operator" / "runtime"


def _require_module(name: str, install_hint: str):
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise RuntimeError(
            f"{name} is required to build LEAPP native operators but is not "
            "installed. "
            f"Install it first with {install_hint}. "
            "leapp-build-operators never installs dependencies."
        ) from exc


def _find_nvcc() -> Path:
    candidates = []
    if os.environ.get("CUDACXX"):
        candidates.append(Path(os.environ["CUDACXX"]))
    nvcc = shutil.which("nvcc")
    if nvcc:
        candidates.append(Path(nvcc))
    if os.environ.get("CUDA_PATH"):
        candidates.append(
            Path(os.environ["CUDA_PATH"])
            / "bin"
            / ("nvcc.exe" if sys.platform == "win32" else "nvcc")
        )
    if sys.platform != "win32":
        candidates.append(Path("/usr/local/cuda/bin/nvcc"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise RuntimeError(
        "The CUDA compiler nvcc is required to build LEAPP Warp support but "
        "was not found. Install the CUDA Toolkit or set CUDACXX."
    )


def _warp_library_name() -> str:
    if sys.platform == "win32":
        return "warp.dll"
    if sys.platform == "darwin":
        return "libwarp.dylib"
    return "warp.so"


def _onnxruntime_library_name(version: str) -> str:
    if sys.platform == "win32":
        return "onnxruntime.dll"
    if sys.platform == "darwin":
        return f"libonnxruntime.{version}.dylib"
    return f"libonnxruntime.so.{version}"


def _validate_build_resources() -> tuple[Path, Path | None]:
    if shutil.which("cmake") is None:
        raise RuntimeError(
            "CMake is required to build LEAPP Warp support but was not found."
        )

    warp = _require_module(
        "warp",
        'pip install "leapp[warp-cu12]" (CUDA 12) or '
        'pip install "leapp[warp-cu13]" (CUDA 13)',
    )
    warp_dir = Path(warp.__file__).resolve().parent
    warp_library = warp_dir / "bin" / _warp_library_name()
    apic_header = warp_dir / "native" / "apic.h"
    if not warp_library.is_file():
        raise RuntimeError(
            f"Warp is installed, but its native library was not found: {warp_library}"
        )
    if not apic_header.is_file():
        raise RuntimeError(
            f"Warp is installed, but its APIC header was not found: {apic_header}"
        )

    warp_import_library = None
    if sys.platform == "win32":
        configured_import_library = os.environ.get("LEAPP_WARP_IMPORT_LIBRARY")
        warp_import_library = (
            Path(configured_import_library).expanduser()
            if configured_import_library
            else warp_dir / "bin" / "warp.lib"
        )
        if not warp_import_library.is_file():
            raise RuntimeError(
                "The Windows Warp import library was not found: "
                f"{warp_import_library}. The warp-lang wheel does not include "
                "warp.lib; provide one with LEAPP_WARP_IMPORT_LIBRARY."
            )

    onnxruntime = _require_module("onnxruntime", "pip install onnxruntime")
    ort_library = (
        Path(onnxruntime.__file__).resolve().parent
        / "capi"
        / _onnxruntime_library_name(onnxruntime.__version__)
    )
    if not ort_library.is_file():
        raise RuntimeError(
            "ONNX Runtime is installed, but its shared library was not found: "
            f"{ort_library}"
        )

    torch = _require_module("torch", "pip install torch")
    cmake_prefix = getattr(getattr(torch, "utils", None), "cmake_prefix_path", None)
    if not cmake_prefix:
        raise RuntimeError("PyTorch is installed, but its CMake path is unavailable.")
    torch_cmake_dir = Path(cmake_prefix) / "Torch"
    if not (torch_cmake_dir / "TorchConfig.cmake").is_file():
        raise RuntimeError(
            "PyTorch is installed, but its CMake resources were not found: "
            f"{torch_cmake_dir}"
        )

    return _find_nvcc(), warp_import_library


def build_warp_runtime(
    build_dir: str | Path | None = None,
) -> dict[str, Path]:
    source_dir = _warp_sources()
    if not (source_dir / "CMakeLists.txt").is_file():
        raise RuntimeError(
            f"LEAPP Warp runtime sources were not found: {source_dir}. "
            "Reinstall LEAPP from a distribution that includes native sources."
        )

    nvcc, warp_import_library = _validate_build_resources()
    artifacts = warp_runtime_artifact_paths(build_dir)
    output_dir = next(iter(artifacts.values())).parent
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    configure_command = [
        "cmake",
        "-S",
        str(source_dir),
        "-B",
        str(output_dir),
        f"-DPython3_EXECUTABLE={sys.executable}",
        f"-DCMAKE_CUDA_COMPILER={nvcc}",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DLEAPP_WARP_BUILD_ONNX=ON",
        "-DLEAPP_WARP_BUILD_TORCH=ON",
    ]
    if warp_import_library is not None:
        configure_command.append(f"-DWARP_IMPORT_LIBRARY={warp_import_library}")
    subprocess.run(configure_command, check=True)
    subprocess.run(
        ["cmake", "--build", str(output_dir), "--config", "Release", "-j"],
        check=True,
    )

    missing = [str(path) for path in artifacts.values() if not path.is_file()]
    if missing:
        raise RuntimeError(
            "Warp runtime build completed without producing: " + ", ".join(missing)
        )
    return artifacts


def _build_torch_tokenizer(directory):
    """Link the CPU Torch dispatcher to the same engine used by ONNX Runtime."""
    import torch
    from torch.utils.cpp_extension import include_paths, library_paths

    if sys.platform == "win32":
        raise RuntimeError("The native Torch tokenizer build supports Linux/macOS")
    directory = Path(directory).resolve()
    source = _TOKENIZER_SOURCES / "torch/torch_tokenizer.cc"
    subprocess.run(
        [
            *shlex.split(os.environ.get("CXX", "c++")),
            "-std=c++20",
            "-O2",
            "-shared",
            "-fPIC",
            f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
            *[f"-I{path}" for path in include_paths()],
            *[f"-L{path}" for path in library_paths()],
            f"-L{directory}",
            str(source),
            "-lleapp_text_runtime",
            "-ltorch_cpu",
            "-lc10",
            "-Wl,-rpath,$ORIGIN"
            if sys.platform != "darwin"
            else "-Wl,-rpath,@loader_path",
            *[f"-Wl,-rpath,{path}" for path in library_paths()],
            "-o",
            str(directory / text_runtime.library_name("pt2")),
        ],
        check=True,
    )


def build_tokenizer_runtime(build_dir: str | Path | None = None) -> dict[str, Path]:
    """Build the Rust engine and its ONNX Runtime and Torch adapters."""
    if shutil.which("cargo") is None:
        raise RuntimeError(
            "Cargo (Rust 1.88+) is required to build the LEAPP tokenizer but was "
            "not found."
        )
    # PyTorch's C++ extension helpers, used for the PT2 library, import setuptools.
    _require_module("setuptools", "pip install setuptools")
    directory = (
        Path(build_dir).expanduser().resolve()
        if build_dir is not None
        else text_runtime.target_directory()
    )
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--manifest-path",
            str(_TOKENIZER_SOURCES / "Cargo.toml"),
            "--target-dir",
            str(directory),
        ],
        check=True,
    )
    _build_torch_tokenizer(directory / "release")
    artifacts = text_runtime.artifact_paths(directory)
    missing = [str(path) for path in artifacts.values() if not path.is_file()]
    if missing:
        raise RuntimeError(
            "Tokenizer build completed without producing: " + ", ".join(missing)
        )
    return artifacts


@dataclass(frozen=True)
class Operator:
    build: Callable[[Path | None], dict[str, Path]]
    artifacts: Callable[[Path | None], dict[str, Path]]
    environments: dict[str, str]
    # Why a default build skips this operator, or None to build it.
    unavailable: Callable[[], str | None]


# Add each native custom operator here to build it with leapp-build-operators.
OPERATORS = {
    "warp": Operator(
        build_warp_runtime,
        warp_runtime_artifact_paths,
        WARP_RUNTIME_ENVIRONMENTS,
        lambda: None if importlib.util.find_spec("warp") else "Warp is not installed",
    ),
    "tokenizer": Operator(
        build_tokenizer_runtime,
        text_runtime.artifact_paths,
        text_runtime.RUNTIME_ENVIRONMENTS,
        lambda: None if shutil.which("cargo") else "Cargo was not found",
    ),
}


def build(name: str, build_dir: str | Path | None = None) -> dict[str, Path]:
    """Build one operator into ``build_dir``, or where LEAPP looks for it."""
    return OPERATORS[name].build(build_dir)


def show_status(name: str, build_dir: str | Path | None = None) -> bool:
    """Print where LEAPP finds each library; return whether all exist."""
    operator = OPERATORS[name]
    found = True
    for backend, built_path in operator.artifacts(build_dir).items():
        configured_path = os.environ.get(operator.environments[backend])
        if configured_path:
            path, source = Path(configured_path).expanduser(), "environment"
        else:
            path = built_path
            source = "built" if path.is_file() else "missing"
        found = found and path.is_file()
        print(f"{name} {backend}: {path} ({source})")
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "operators", nargs="*", help=f"Operators to build: {', '.join(OPERATORS)}."
    )
    parser.add_argument(
        "--status", action="store_true", help="Show libraries without building."
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        help=f"Build into <dir>/<operator> instead of ${BUILD_DIR_ENVIRONMENT} or "
        "the user cache.",
    )
    args = parser.parse_args(argv)
    unknown = sorted(set(args.operators) - OPERATORS.keys())
    if unknown:
        parser.error(f"unknown operators {unknown}; choose from {list(OPERATORS)}")

    failed = False
    for name in args.operators or OPERATORS:
        build_dir = args.build_dir / name if args.build_dir else None
        if args.status:
            failed |= not show_status(name, build_dir)
            continue
        reason = OPERATORS[name].unavailable()
        if reason and not args.operators:
            print(f"Skipped {name}: {reason}.")
            continue
        try:
            artifacts = build(name, build_dir)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            print(f"Failed to build {name}: {exc}", file=sys.stderr)
            failed = True
            continue
        print(f"Built {name}:")
        for backend, path in artifacts.items():
            print(f"  {backend}: {path}")
    if args.build_dir and not args.status:
        print(
            f"Set {BUILD_DIR_ENVIRONMENT}={args.build_dir.expanduser().resolve()} "
            "so LEAPP finds these libraries."
        )
    return 1 if failed else 0


def deprecated_warp_main(argv: list[str] | None = None) -> int:
    """Run the deprecated ``leapp-build-warp-runtime`` command."""
    print(
        "leapp-build-warp-runtime is deprecated; use leapp-build-operators warp",
        file=sys.stderr,
    )
    parser = argparse.ArgumentParser(description="Deprecated Warp runtime builder.")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--build-dir", type=Path, help="Exact Warp build directory.")
    args = parser.parse_args(argv)
    if args.status:
        return 0 if show_status("warp", args.build_dir) else 1
    try:
        artifacts = build("warp", args.build_dir)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Failed to build warp: {exc}", file=sys.stderr)
        return 1
    for backend, path in artifacts.items():
        print(f"{backend}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
