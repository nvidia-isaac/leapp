# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Discover pip-installed backends when a session first opens.

LEAPP's backend wheels contain only its plugins. ONNX Runtime, PyTorch, CUDA and
TensorRT come from their own PyPI packages; nothing here imports them.
"""

import base64
import csv
import ctypes
from functools import cache
import hashlib
from importlib.metadata import (
    PackageNotFoundError,
    distribution,
    packages_distributions,
    version,
)
from importlib.util import find_spec
import json
import os
from pathlib import Path
import platform

CUDA = "13"
# ONNX Runtime's CUDA provider has no RUNPATH. Load the NVIDIA libraries it
# needs first, as onnxruntime.preload_dlls() does; cublasLt precedes cublas.
ONNX_CUDA = (
    f"cu{CUDA}/lib/libcublasLt.so.{CUDA}",
    f"cu{CUDA}/lib/libcublas.so.{CUDA}",
    f"cu{CUDA}/lib/libnvrtc.so.{CUDA}",
    f"cu{CUDA}/lib/libcurand.so.10",
    f"cu{CUDA}/lib/libcufft.so.12",
    f"cu{CUDA}/lib/libcudart.so.{CUDA}",
    "cudnn/lib/libcudnn.so.9",
)
CUDA_PROVIDER = "onnxruntime/capi/libonnxruntime_providers_cuda.so"


# Bundle backend names, including exporter aliases, by plugin.
BACKENDS = {
    "onnx": "onnx",
    "onnx-dynamo": "onnx",
    "onnx-torchscript": "onnx",
    "jit": "torchscript",
    "jit-script": "torchscript",
    "jit-trace": "torchscript",
    "pt2": "nativert",
    "exported-program": "nativert",
    "trt": "tensorrt",
    "tensorrt": "tensorrt",
}


def configure(bundle=None):
    """Point the runtime at pip-installed backends before a session opens.

    Reports a broken installation only for backends the bundle uses, so a
    problem with one backend's packages does not block the others.
    """
    defaults, problems, preload = _discover()
    used = set(BACKENDS.values()) if bundle is None else _used(bundle)
    for backend in sorted(used & problems.keys()):
        raise RuntimeError(problems[backend])
    for name, value in defaults.items():
        os.environ.setdefault(name, value)
    if "onnx" in used:
        _preload(preload)


def _used(bundle):
    used = set()
    for node in bundle.model_names():
        backend = str((bundle.model_parameters(node) or {}).get("backend", ""))
        used.add(BACKENDS.get(backend, backend))
    return used


@cache
def _discover():
    """Environment defaults, per-backend problems, and libraries to preload.

    Computed once, before this module sets anything, so explicit or Pixi
    settings present at the first session keep their existing behavior.
    """
    if "LEAPP_NATIVE_BACKENDS" in os.environ or "ORT_DYLIB_PATH" in os.environ:
        return {}, {}, ()
    defaults, problems, preload = {}, {}, ()
    plugins, torch_problem = _plugins()
    if plugins:
        defaults["LEAPP_NATIVE_BACKENDS"] = str(plugins[0])
        for backend in plugins[1]:
            if torch_problem and backend in ("torchscript", "nativert"):
                problems[backend] = torch_problem
    nvidia = _nvidia()
    try:
        onnx = _onnxruntime()
    except RuntimeError as error:
        problems["onnx"] = str(error)
        onnx = None
    if onnx:
        library, cuda = onnx
        defaults["ORT_DYLIB_PATH"] = str(library)
        if cuda and nvidia:
            preload = tuple(
                str(nvidia / path) for path in ONNX_CUDA if (nvidia / path).is_file()
            )
    if nvidia and (nvidia / f"cu{CUDA}/lib/libcudart.so.{CUDA}").is_file():
        defaults["CUDA_ROOT"] = str(nvidia / f"cu{CUDA}")
    return defaults, problems, preload


@cache
def _preload(paths):
    # ONNX Runtime's CUDA provider has no RUNPATH; loaded libraries satisfy it
    # by SONAME, as onnxruntime.preload_dlls() arranges in Python.
    for path in paths:
        ctypes.CDLL(path)


def _plugins():
    """(backend directory, installed plugin backends) and a torch problem, if any.

    Mismatched LEAPP plugin wheels fail every session: they are one installation.
    """
    spec = find_spec("_leapp_rt_backends")
    if spec is None:
        return None, None
    roots = list(spec.submodule_search_locations or [])
    if len(roots) != 1:
        raise RuntimeError(
            "Optional LEAPP backend wheels must share one installation prefix"
        )
    root = Path(roots[0])
    manifests = [
        json.loads(path.read_text())
        for path in sorted((root / "metadata").glob("*.json"))
    ]
    if not manifests:
        raise RuntimeError("Optional LEAPP backend wheels have no build metadata")
    if len({item["build"] for item in manifests}) != 1:
        raise RuntimeError(
            "Optional LEAPP backend wheels come from different builds; reinstall a matching set"
        )
    core = version("leapp-rt")
    target = {"x86_64": "linux-64", "aarch64": "linux-aarch64"}.get(platform.machine())
    for item in manifests:
        if item["platform"] != target:
            raise RuntimeError(
                f"Backend {item['package']} targets {item['platform']}, not {platform.machine()}"
            )
        if item["version"] != core:
            raise RuntimeError(
                f"Backend {item['package']} requires leapp-rt {item['version']}; installed {core}"
            )
        if tuple(map(int, platform.libc_ver()[1].split("."))) < tuple(
            map(int, item["glibc"].split("."))
        ):
            raise RuntimeError(
                f"Backend {item['package']} requires glibc {item['glibc']}"
            )
    backends = {item["package"].split("-")[2] for item in manifests}
    torch_problem = None
    if backends & {"torchscript", "nativert"}:
        torch = find_spec("torch")
        locations = list(torch.submodule_search_locations or []) if torch else []
        if not any((Path(p) / "lib/libtorch_cuda.so").is_file() for p in locations):
            installed = _version("torch")
            torch_problem = (
                "LEAPP's TorchScript and NativeRT backends need a CUDA build of torch, "
                + (
                    f"but torch {installed} is CPU-only. Install PyPI's build, which "
                    "uses CUDA 13: pip install --force-reinstall --no-deps "
                    f"--index-url https://pypi.org/simple 'torch=={installed.split('+')[0]}'"
                    if installed
                    else "but torch is not installed"
                )
            )
    directory = root / "backends" if (root / "backends").is_dir() else None
    return (directory, backends) if directory else None, torch_problem


def _nvidia():
    """site-packages/nvidia directory holding NVIDIA's CUDA 13 wheels, if any."""
    spec = find_spec("nvidia")
    for location in (spec.submodule_search_locations or []) if spec else []:
        if (Path(location) / f"cu{CUDA}/lib").is_dir():
            return Path(location)
    return None


def _onnxruntime():
    """ONNX Runtime library to load and whether it has the CUDA provider.

    onnxruntime and onnxruntime-gpu install into the same folder, so whichever
    pip wrote last owns the files, and uninstalling either removes them. Accept
    only an intact package, and with both installed, only an intact CUDA build.
    """
    names = sorted(set(packages_distributions().get("onnxruntime", [])))
    installed = [d for d in map(_distribution, names) if d and _library(d)]
    if not installed:
        return None
    intact = [d for d in installed if _intact(d)]
    cuda = [d for d in installed if _has(d, CUDA_PROVIDER)]
    chosen = next((d for d in intact if _has(d, CUDA_PROVIDER)), None) or next(
        iter(intact), None
    )
    if len(installed) == 1 and chosen is None:
        name = installed[0].metadata["Name"]
        raise RuntimeError(
            f"{name}'s ONNX Runtime libraries are missing or were replaced by "
            f"another package. Reinstall it: pip install --force-reinstall --no-deps {name}"
        )
    if chosen is None or (cuda and not _has(chosen, CUDA_PROVIDER)):
        listed = " and ".join(d.metadata["Name"] for d in installed)
        problem = (
            f"{chosen.metadata['Name']} replaced the CUDA build's files, so ONNX "
            "nodes cannot run on CUDA"
            if chosen
            else "their files are now mixed"
        )
        gpu = " ".join(d.metadata["Name"] for d in cuda) or "onnxruntime-gpu"
        cpu = " ".join(d.metadata["Name"] for d in installed if d not in cuda)
        raise RuntimeError(
            f"{listed} are installed together and share the onnxruntime folder: "
            f"{problem}. Keep one. For CUDA, run: pip uninstall -y {cpu} && pip "
            f"install --force-reinstall --no-deps {gpu}. For CPU only, run: pip "
            f"uninstall -y {gpu} && pip install --force-reinstall --no-deps {cpu}"
        )
    return _library(chosen), _has(chosen, CUDA_PROVIDER)


def _distribution(name):
    try:
        return distribution(name)
    except PackageNotFoundError:
        return None


def _version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _record(dist):
    """(path, hash, size) rows from dist's RECORD, including files now missing.

    Distribution.files skips missing files from Python 3.12, which would hide
    exactly the damage this module checks for.
    """
    rows = csv.reader((dist.read_text("RECORD") or "").splitlines())
    return [(row[0], row[1], row[2]) for row in rows if len(row) == 3]


def _library(dist):
    return next(
        (
            Path(dist.locate_file(name))
            for name, _, _ in _record(dist)
            if name.startswith("onnxruntime/capi/libonnxruntime.so")
        ),
        None,
    )


def _has(dist, path):
    return any(name == path for name, _, _ in _record(dist))


def _intact(dist):
    """Whether dist's native libraries are still the files it installed."""
    for name, recorded, size in _record(dist):
        if not name.startswith("onnxruntime/capi/") or ".so" not in name:
            continue
        path = Path(dist.locate_file(name))
        if not path.is_file() or (size and path.stat().st_size != int(size)):
            return False
        # Sizes can collide; check the library the core loads byte for byte.
        if recorded and name.startswith("onnxruntime/capi/libonnxruntime.so"):
            mode, _, value = recorded.partition("=")
            digest = hashlib.new(mode, path.read_bytes()).digest()
            if base64.urlsafe_b64encode(digest).decode().rstrip("=") != value:
                return False
    return True
