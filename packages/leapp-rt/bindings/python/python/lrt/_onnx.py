# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select one private ORT distribution without importing Python ONNX Runtime."""

import csv
import ctypes
import json
import os
import platform
import re
from functools import cache
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

STACKS = json.loads(Path(__file__).with_name("onnx-stacks.json").read_text())["stacks"]


@cache
def installed():
    candidates = []
    for stack in STACKS:
        try:
            dist = distribution(f"leapp-rt-onnx-{stack}")
        except PackageNotFoundError:
            continue
        root = Path(dist.locate_file(f"_leapp_rt_onnx_{stack}"))
        candidates.append((stack, root, dist))
    if len(candidates) > 1:
        names = ", ".join(f"leapp-rt-onnx-{s}" for s, _, _ in candidates)
        raise RuntimeError(
            f"Conflicting ORT backends: {names}. Keep exactly one per environment."
        )
    return candidates[0] if candidates else None


def configure(cuda=False):
    """Return whether a private stack is selected; explicit overrides win."""
    selected = installed()
    if selected is None:
        return False
    stack, root, _dist = selected
    config = STACKS[stack]
    try:
        manifest = json.loads((root / "manifest.json").read_text())
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"Invalid ORT {stack} manifest; reinstall leapp-rt-onnx-{stack}"
        ) from error
    if manifest["version"] != distribution("leapp-rt").version:
        raise RuntimeError(
            f"ORT backend requires leapp-rt {manifest['version']}; reinstall matching packages"
        )
    if manifest["stack"] != stack:
        raise RuntimeError(f"ORT backend manifest does not describe {stack}")
    machine = platform.machine()
    if manifest["architecture"] != machine:
        raise RuntimeError(
            f"ORT backend targets {manifest['architecture']}, not {machine}"
        )
    if _release(platform.libc_ver()[1]) < _release(manifest["glibc"]):
        raise RuntimeError(f"ORT backend requires glibc {manifest['glibc']}")
    library = root / "lib/libonnxruntime.so"
    if not library.is_file():
        raise RuntimeError(f"Missing {library}; reinstall leapp-rt-onnx-{stack}")
    if cuda and not config["cuda"]:
        raise RuntimeError(
            "CPU-only ORT backend selected; install leapp-rt[onnx-cuda12] or leapp-rt[onnx-cuda13]"
        )
    release = Path("/etc/nv_tegra_release")
    if config["cuda"] and not config.get("l4t_major") and release.is_file():
        raise RuntimeError(
            "Server CUDA ORT backends are not supported on Jetson; install the matching onnx-jetpack6 or onnx-jetpack7 backend"
        )
    if config.get("l4t_major"):
        text = release.read_text() if release.is_file() else ""
        match = re.search(r"\bR(\d+)\s+\(release\),\s*REVISION:\s*([\d.]+)", text)
        have = f"{match[1]}.{match[2]}" if match else "0"
        if (
            not match
            or int(match[1]) != config["l4t_major"]
            or _release(have) < _release(config["l4t_min"])
        ):
            raise RuntimeError(
                f"ORT {stack} backend requires Jetson Linux R{config['l4t_min']} or newer within R{config['l4t_major']}; select the backend for this platform"
            )
    if cuda:
        _dependencies(stack)
        if config.get("l4t_major"):
            os.environ.setdefault("CUDA_ROOT", "/usr/local/cuda")
        else:
            requirement, directory = next(iter(config["requirements"].items()))
            dep = distribution(requirement.split("==")[0])
            os.environ.setdefault(
                "CUDA_ROOT", str(Path(dep.locate_file(directory)).parent)
            )
    os.environ.setdefault("ORT_DYLIB_PATH", str(library))
    return True


def _release(value):
    return tuple(int(part) for part in value.split("."))


@cache
def _dependencies(stack):
    config = STACKS[stack]
    libraries = set()
    cudnn_other = "nvidia-cudnn-cu13" if stack == "cuda12" else "nvidia-cudnn-cu12"
    if config["requirements"]:
        try:
            distribution(cudnn_other)
        except PackageNotFoundError:
            pass
        else:
            raise RuntimeError(
                "CUDA 12 and CUDA 13 cuDNN packages share files; use separate environments"
            )
    for requirement, relative in config["requirements"].items():
        name, expected = requirement.split("==")
        try:
            dist = distribution(name)
        except PackageNotFoundError as error:
            raise RuntimeError(
                f"ORT {stack} needs {requirement}; reinstall leapp-rt[onnx-{stack}]"
            ) from error
        if dist.version != expected:
            raise RuntimeError(
                f"ORT {stack} requires {requirement}, installed {dist.version}"
            )
        directory = Path(dist.locate_file(relative))
        if not directory.is_dir():
            raise RuntimeError(
                f"Missing {relative} from {name}; reinstall {requirement}"
            )
        rows = csv.reader((dist.read_text("RECORD") or "").splitlines())
        for row in rows:
            if (
                len(row) != 3
                or Path(row[0]).parent.as_posix() != relative
                or ".so" not in Path(row[0]).name
            ):
                continue
            library = Path(dist.locate_file(row[0]))
            if not library.is_file() or (
                row[2] and library.stat().st_size != int(row[2])
            ):
                raise RuntimeError(
                    f"Missing or replaced {library} from {name}; reinstall its pinned packages"
                )
            libraries.add(library)
    # Keep handles alive. Load dependency leaves first, including the standard
    # TensorRT plugins that ORT opens dynamically rather than via DT_NEEDED.
    handles = []
    for pattern in (
        "libcudart.so.*",
        "libcublasLt.so.*",
        "libcublas.so.*",
        "libnvrtc.so.*",
        "libcurand.so.*",
        "libnvJitLink.so.*",
        "libcufft.so.*",
        "libcudnn.so.*",
        "libnvinfer.so.*",
        "libnvonnxparser.so.*",
        "libnvinfer_plugin.so.*",
    ):
        found = sorted({p.resolve() for p in libraries if p.match(pattern)})
        if config["requirements"] and not found:
            raise RuntimeError(
                f"ORT {stack} is missing {pattern}; reinstall its pinned NVIDIA packages"
            )
        for path in found:
            try:
                handles.append(ctypes.CDLL(str(path)))
            except OSError as error:
                raise RuntimeError(
                    f"Cannot load ORT {stack} dependency {path}: {error}"
                ) from error
    return tuple(handles)
