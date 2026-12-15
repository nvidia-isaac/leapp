# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Discover pip-installed backends when a session first opens.

ONNX Runtime, PyTorch, CUDA and TensorRT come from their own Python packages.
"""

import base64
import csv
import ctypes
from functools import cache
import hashlib
from importlib import import_module
from importlib.metadata import (
    PackageNotFoundError,
    distribution,
    packages_distributions,
    version,
)
from importlib.util import find_spec
import json
import operator
import os
from pathlib import Path
import platform
import re
import sys

from . import _onnx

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


def configure(bundle=None, cuda=False):
    """Point the runtime at pip-installed backends before a session opens.

    Reports a broken installation only for backends the bundle uses, so a
    problem with one backend's packages does not block the others.
    """
    defaults, problems, preload = _discover()
    used = set(BACKENDS.values()) if bundle is None else _used(bundle)
    if not os.environ.get("WARP_ROOT") and used & {"onnx", "nativert"}:
        if warp_root := _warp_root(sys.prefix):
            os.environ["WARP_ROOT"] = warp_root
    for backend in sorted(used & problems.keys()):
        raise RuntimeError(problems[backend])
    if "onnx" in used and defaults.get("ORT_DYLIB_PATH"):
        private = _onnx.installed()
        if (
            private
            and Path(defaults["ORT_DYLIB_PATH"]) == private[1] / "lib/libonnxruntime.so"
        ):
            _onnx.configure(cuda)
    for name, value in defaults.items():
        os.environ.setdefault(name, value)
    for backend in sorted(used & preload.keys()):
        if backend in ("torchscript", "nativert"):
            _prepare_torch()
        if backend != "onnx" or cuda:
            _preload(preload[backend])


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
    if "ORT_DYLIB_PATH" in os.environ:
        return {}, {}, {}
    prefix = Path(sys.prefix).resolve()
    packaged = prefix / "lib/leapp/native-backends"
    selected = os.environ.get("LEAPP_NATIVE_BACKENDS")
    if selected is not None and Path(selected).resolve() != packaged.resolve():
        return {}, {}, {}
    sdk = prefix / "share/leapp/onnx-tensorrt/current"
    managed = {}
    if sdk.is_dir() and not (packaged / "onnxruntime/manifest.json").is_file():
        managed = {
            "ORT_DYLIB_PATH": str(sdk / "lib/libonnxruntime.so"),
            "CUDA_ROOT": str(sdk),
        }
    if selected is not None:
        return managed, {}, {}
    native_installed = packaged.is_dir()
    if native_installed:
        directory, problems, preload = packaged, {}, {}
    else:
        directory, problems, preload = _plugins()
    defaults = {}
    if directory:
        defaults["LEAPP_NATIVE_BACKENDS"] = str(directory)
    try:
        private = _onnx.installed()
    except RuntimeError as error:
        problems["onnx"] = str(error)
        return defaults, problems, preload
    if private:
        defaults["ORT_DYLIB_PATH"] = str(private[1] / "lib/libonnxruntime.so")
        return defaults, problems, preload
    if managed:
        defaults.update(managed)
        return defaults, problems, preload
    if native_installed:
        return defaults, problems, preload
    nvidia = find_spec("nvidia")
    roots = [Path(p) for p in nvidia.submodule_search_locations or ()] if nvidia else []
    cuda_libs = {}
    for relative in ONNX_CUDA:
        for root in roots:
            path = root / relative
            if path.is_file():
                cuda_libs[relative] = path
                break
    try:
        onnx = _onnxruntime()
    except RuntimeError as error:
        problems["onnx"] = str(error)
        onnx = None
    if onnx:
        library, cuda = onnx
        defaults["ORT_DYLIB_PATH"] = str(library)
        if cuda:
            preload["onnx"] = tuple(map(str, cuda_libs.values()))
    if cudart := cuda_libs.get(f"cu{CUDA}/lib/libcudart.so.{CUDA}"):
        defaults["CUDA_ROOT"] = str(cudart.parent.parent)
    return defaults, problems, preload


@cache
def _warp_root(prefix):
    # The native loader finds the SDK bundled in the interpreter's prefix,
    # activated or not.
    if (Path(prefix) / "lib/leapp/vendor/warp.so").is_file():
        return None
    # Look up the optional wheel without importing Warp or initializing CUDA.
    warp = find_spec("warp")
    if warp is not None:
        for location in warp.submodule_search_locations or ():
            if (Path(location) / "bin/warp.so").is_file():
                return str(location)
    return None


@cache
def _preload(paths):
    # ONNX Runtime's CUDA provider has no RUNPATH; loaded libraries satisfy it
    # by SONAME, as onnxruntime.preload_dlls() arranges in Python.
    return tuple(ctypes.CDLL(path) for path in paths)


@cache
def _prepare_torch():
    # LibTorch's own RUNPATH covers an intact vendor installation, even if
    # LEAPP lives elsewhere. Let PyTorch initialize transitive CUDA libraries
    # when pip placed those wheels in a different site-packages from torch.
    torch = find_spec("torch")
    if torch and torch.submodule_search_locations:
        site = Path(next(iter(torch.submodule_search_locations))).resolve().parent
        for entry in sys.path:
            if (
                isinstance(entry, str)
                and (Path(entry) / "nvidia").is_dir()
                and Path(entry).resolve() != site
            ):
                import_module("torch")
                break


def _plugins():
    """Backend directory, per-backend problems, and split-prefix libraries.

    Mismatched LEAPP plugin wheels fail every session: they are one installation.
    """
    # Resolve bundled plugins beside this copy of lrt. A virtual environment
    # can expose both its wheel and a system installation on sys.path.
    root = Path(__file__).resolve().parents[1] / "_leapp_rt_bundled_backends"
    if not root.is_dir():
        spec = find_spec("_leapp_rt_backends")
        if spec is None:
            return None, {}, {}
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
    problems, preload = {}, {}
    # Release wheels bundle every plugin, so check the packages its extra
    # installs: LibTorch and TensorRT plugins must load the release they were
    # built against. Older manifests rely on their wheel's Requires-Dist.
    for item in manifests:
        if unmet := _unmet(item.get("requirements", ())):
            backend = item["package"].split("-")[2]
            problems[backend] = _install_hint(backend, ", ".join(unmet))
    unusable = set(problems)
    torch_backends = {item["package"].split("-")[2] for item in manifests} & {
        "torchscript",
        "nativert",
    } - unusable
    if torch_backends:
        torch = find_spec("torch")
        locations = list(torch.submodule_search_locations or []) if torch else []
        if not any((Path(p) / "lib/libtorch_cuda.so").is_file() for p in locations):
            installed = _version("torch")
            for backend in torch_backends:
                problems[backend] = (
                    "LEAPP's TorchScript and NativeRT backends need a CUDA build of "
                    f"torch, but torch {installed} is CPU-only. Install PyPI's build, "
                    "which uses CUDA 13: pip install --force-reinstall --index-url "
                    f"https://pypi.org/simple 'torch=={installed.split('+')[0]}'"
                    if installed
                    else _install_hint(
                        backend, "a CUDA build of torch, which is not installed"
                    )
                )
    for item in manifests:
        backend = item["package"].split("-")[2]
        if backend in problems:
            continue
        try:
            paths = _external_preloads(root.parent, item.get("external_libraries", {}))
            preload[backend] = paths
        except RuntimeError as error:
            problems[backend] = str(error)
    # With no extra installed, keep the core's own defaults ($CONDA_PREFIX,
    # /opt/leapp-rt/backends), including its ONNX Runtime fallback, as a
    # core-only installation did before plugins were bundled.
    if unusable >= {item["package"].split("-")[2] for item in manifests}:
        return None, problems, preload
    return root / "backends", problems, preload


def _unmet(requirements):
    unmet = []
    for requirement in requirements:
        name, specifier = re.fullmatch(r"([A-Za-z0-9._-]+)(.*)", requirement).groups()
        installed = _version(name)
        if installed is None:
            unmet.append(f"{requirement} (not installed)")
        elif not _satisfies(installed, specifier):
            unmet.append(f"{requirement} (installed {installed})")
    return unmet


COMPARE = {
    "==": operator.eq,
    "!=": operator.ne,
    ">=": operator.ge,
    "<=": operator.le,
    ">": operator.gt,
    "<": operator.lt,
}


def _satisfies(installed, specifier):
    """Compare releases against the ranges wheels.provider() writes.

    Local labels such as +cu130 are ignored, as pip does for these ranges.
    """
    have = _release(installed)
    for clause in filter(None, (part.strip() for part in specifier.split(","))):
        op, value = re.fullmatch(r"(==|!=|>=|<=|>|<)\s*(\S+)", clause).groups()
        want = _release(value)
        width = max(len(have), len(want))
        have, want = (r + (0,) * (width - len(r)) for r in (have, want))
        if not COMPARE[op](have, want):
            return False
    return True


def _release(text):
    return tuple(map(int, re.match(r"\d+(?:\.\d+)*", text).group().split(".")))


def _install_hint(backend, problem):
    index = (
        "--extra-index-url https://pypi.nvidia.com " if backend == "tensorrt" else ""
    )
    return (
        f"LEAPP's {backend} backend needs {problem}. Install its packages with: "
        f"pip install {index}'leapp-rt[{backend}]'"
    )


def _external_preloads(site, libraries):
    """Resolve direct ELF dependencies when pip reused wheels in another prefix."""
    paths = []
    split = False
    # The CUDA runtime must be loaded before libraries which depend on it.
    for relative, package in sorted(libraries.items()):
        dist = _distribution(package)
        path = Path(dist.locate_file(relative)) if dist else None
        if path is None or not path.is_file():
            raise RuntimeError(
                f"Missing {relative} from {package}; reinstall {package}"
            )
        split |= path.resolve() != (site / relative).resolve()
        paths.append(str(path))
    return tuple(paths) if split else ()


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
