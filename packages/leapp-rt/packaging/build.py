# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build once on a native Linux SDK host; stage independently installable outputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tomllib

from sdk import ROOT, cuda_library, inspect_sdk, jetson_release, native_platform

SHARED_OPERATORS = (ROOT / "src/operators/warp", ROOT / "src/operators/tokenizer")
BACKENDS = ("onnx", "torchscript", "nativert", "aoti", "tensorrt")


def run(*args, **kwargs):
    print("+", *map(str, args), flush=True)
    subprocess.run(list(map(str, args)), check=True, **kwargs)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def required(variable):
    value = os.environ.get(variable)
    if not value or not Path(value).exists():
        raise SystemExit(f"Set {variable} to an existing SDK path")
    return Path(value).resolve()


def select_sdk(backends, engines, cuda=False, warp=False):
    """Require only SDKs needed by the selected binary payloads."""
    triton = required("TRITON_ROOT") if "triton" in engines else None
    needs_cuda = bool(cuda or warp or triton or set(backends) - {"onnx"})
    onnx = None
    if "onnx" in backends:
        onnx = (
            triton / "backends/onnxruntime/libonnxruntime.so"
            if triton
            else required("ORT_DYLIB_PATH")
        )
        if not onnx.is_file():
            raise RuntimeError(f"Missing ONNX Runtime library: {onnx}")
        if triton and cuda:
            provider = onnx.parent / "libonnxruntime_providers_tensorrt.so"
            if not provider.is_file():
                raise RuntimeError(f"Missing Triton ONNX TensorRT provider: {provider}")
    return {
        "triton": str(triton) if triton else None,
        "cuda": str(required("CUDA_ROOT")) if needs_cuda else None,
        "onnx": str(onnx) if onnx else None,
        "torch": str(required("TORCH_ROOT"))
        if set(backends) & {"torchscript", "nativert", "aoti"}
        else None,
        "tensorrt": str(required("TENSORRT_ROOT")) if "tensorrt" in backends else None,
    }


def release_source(version):
    """A public core version is usable only with plugins from its clean release."""
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    tag = subprocess.run(
        ["git", "rev-parse", "--verify", f"refs/tags/runtime-v{version}^{{commit}}"],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    dirty = subprocess.check_output(
        [
            "git",
            "status",
            "--porcelain",
            "--",
            ".",
            "../../LICENSE",
            *(p.resolve() for p in SHARED_OPERATORS),
        ],
        cwd=ROOT,
        text=True,
    ).strip()
    return (
        revision,
        not dirty and tag.returncode == 0 and tag.stdout.strip() == revision,
    )


def cmake(source, build, prefix, *options):
    run(
        "cmake",
        "-S",
        ROOT / source,
        "-B",
        build,
        "-GNinja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_TESTING=OFF",
        "-DCMAKE_INSTALL_LIBDIR=lib",
        f"-DCMAKE_INSTALL_PREFIX={prefix}",
        *options,
    )
    run(
        "cmake",
        "--build",
        build,
        "--parallel",
        os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", "2"),
    )
    run("cmake", "--install", build)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--glibc", required=True, help="Minimum deployment glibc version, e.g. 2.39"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "target/packaging")
    parser.add_argument("--backends", nargs="*", choices=BACKENDS, default=[])
    parser.add_argument(
        "--engines", nargs="+", choices=["native", "triton"], default=["native"]
    )
    parser.add_argument(
        "--cuda",
        action="store_true",
        help="Include ONNX CUDA and Triton's TensorRT provider",
    )
    parser.add_argument(
        "--bindings",
        nargs="*",
        choices=["python", "cxx"],
        default=[],
        help="Optionally stage local bindings for unreleased source builds",
    )
    parser.add_argument(
        "--warp",
        type=Path,
        help="Warp SDK root for native, or built Warp adapters for Triton",
    )
    parser.add_argument(
        "--sdk-origin",
        help="Immutable SDK image digest or artifact URL and SHA256",
    )
    args = parser.parse_args()
    if args.warp and not set(args.backends) & {"onnx", "nativert", "aoti"}:
        parser.error("--warp requires an ONNX, NativeRT, or AOTI backend")
    target = native_platform()
    if not re.fullmatch(r"[0-9]+\.[0-9]+", args.glibc):
        parser.error("--glibc must be a major.minor version, e.g. 2.39")
    if platform.libc_ver()[0] != "glibc":
        parser.error("The native Linux build requires glibc")
    if os.environ.get("LEAPP_ANALYSIS_ONLY"):
        parser.error("LEAPP_ANALYSIS_ONLY cannot produce deployment binaries")
    sdk = select_sdk(args.backends, args.engines, args.cuda, args.warp)
    if any(sdk.values()) and not args.sdk_origin:
        parser.error("--sdk-origin is required when packaging SDK libraries")
    triton = Path(sdk["triton"]) if sdk["triton"] else None
    cuda = Path(sdk["cuda"]) if sdk["cuda"] else None
    torch = Path(sdk["torch"]) if sdk["torch"] else None
    pytorch = required("PYTORCH_SOURCE") if "nativert" in args.backends else None
    if pytorch:
        sdk["pytorch_source"] = str(pytorch)
    if args.warp and "native" in args.engines:
        library = args.warp.resolve() / "bin/warp.so"
        if library.is_file():
            sdk["warp"] = str(library)
        else:
            # Legacy invocations pass a directory of already-linked Triton adapters.
            backend = "onnx" if "onnx" in args.backends else "torch"
            adapter = args.warp.resolve() / f"libleapp_wrp_{backend}_custom_op.so"
            if not adapter.is_file():
                parser.error(f"expected a Warp SDK containing bin/warp.so or {adapter}")
            sdk["warp_adapter"] = str(adapter)
    versions = inspect_sdk(sdk, args.backends)
    if "python" in args.bindings:
        versions["python"] = f"{sys.version_info.major}.{sys.version_info.minor}"
    out = args.output.resolve()
    stage = out / "stage"
    if stage.exists():
        parser.error(
            f"{stage} already exists; select a new output directory for a clean build"
        )
    stage.mkdir(parents=True)
    version = tomllib.loads((ROOT / "Cargo.toml").read_text())["package"]["version"]
    source_revision, runtime_release = release_source(version)
    source_hash = hashlib.sha256()
    # Include uncommitted source. Ignore caches and build products, not source edits.
    trees = [ROOT, *(p for p in SHARED_OPERATORS if p.is_symlink())]
    for path in sorted(path for tree in trees for path in tree.rglob("*")):
        if any(
            part
            in {"target", "build", ".pixi", ".venv", "__pycache__", ".pytest_cache"}
            for part in path.relative_to(ROOT).parts
        ):
            continue
        if path.is_file():
            source_hash.update(str(path.relative_to(ROOT)).encode())
            source_hash.update(bytes.fromhex(digest(path)))
    provenance = {
        "platform": target,
        "version": version,
        "source_sha256": source_hash.hexdigest(),
        "source_revision": source_revision,
        "runtime_release": runtime_release,
        "sdk_origin": args.sdk_origin,
        "versions": versions,
        "glibc": args.glibc,
        "l4t": jetson_release(),
        "backends": args.backends,
        "engines": sorted(set(args.engines)),
        "onnx_cuda": args.cuda,
        "host": platform.platform(),
        "tools": {},
    }
    tools = ["rustc", "cmake"]
    if "cxx" in args.bindings or set(args.backends) & {
        "torchscript",
        "nativert",
        "aoti",
    }:
        tools.append("c++")
    for tool in tools:
        provenance["tools"][tool] = subprocess.check_output(
            [tool, "--version"], text=True
        ).splitlines()[0]
    if pytorch:
        source_files = []
        for directory in [
            "torch/nativert",
            "torch/csrc/inductor/aoti_torch",
            "third_party/nlohmann",
            "third_party/concurrentqueue",
        ]:
            source_files.extend(
                p for p in (pytorch / directory).rglob("*") if p.is_file()
            )
        source_digest = hashlib.sha256()
        for path in sorted(source_files):
            source_digest.update(str(path.relative_to(pytorch)).encode())
            source_digest.update(bytes.fromhex(digest(path)))
        provenance["nativert_source_sha256"] = source_digest.hexdigest()
    (out / "build.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (out / "sdk.json").write_text(json.dumps(sdk, indent=2) + "\n")
    if "python" in args.bindings:
        wheel_dir = out / "wheels"
        run(
            "maturin",
            "build",
            "--locked",
            "--release",
            "--manifest-path",
            ROOT / "bindings/python/Cargo.toml",
            "--auditwheel",
            "skip",
            "--target-dir",
            out / "cargo",
            "--out",
            wheel_dir,
            "--interpreter",
            sys.executable,
        )
        wheels = list(wheel_dir.glob("*.whl"))
        if len(wheels) != 1:
            raise RuntimeError(f"Expected one wheel, found {wheels}")
        run(
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-compile",
            "--no-index",
            "--ignore-installed",
            "--prefix",
            stage / "leapp-rt-python",
            wheels[0],
        )
        for path in (stage / "leapp-rt-python").rglob("direct_url.json"):
            path.unlink()
    if "cxx" in args.bindings:
        cmake("bindings/cxx", out / "build-cxx", stage / "leapp-rt-cxx")
    if pytorch:
        nativert = stage / "leapp-libs-nativert"
        cmake(
            "src/engines/triton/backends/torch/nativert",
            out / "build-nativert-library",
            nativert,
            f"-DPYTORCH_SOURCE={pytorch}",
            f"-DTORCH_ROOT={torch}",
        )
        os.environ["NATIVERT_LIBRARY"] = str(nativert / "lib/libleapp_nativert.so")
    for backend in args.backends:
        prefix = stage / f"leapp-backend-{backend}"
        triton_prefix = stage / f"leapp-triton-{backend}"
        native = prefix / "lib/leapp/native-backends"
        if backend == "onnx":
            if "native" in args.engines:
                (prefix / "bin").mkdir(parents=True)
                shutil.copy2(
                    ROOT / "scripts/leapp-install-onnx-tensorrt",
                    prefix / "bin/leapp-install-onnx-tensorrt-native",
                )
            if not triton:
                continue
            destination = triton_prefix / "lib/leapp/triton-backends/onnxruntime"
            destination.mkdir(parents=True)
            adapter = triton / "backends/onnxruntime/libtriton_onnxruntime.so"
            shutil.copy2(adapter, destination)
            continue
        options = [
            f"-DCUDA_ROOT={cuda}",
            f"-DCUDAToolkit_ROOT={os.environ.get('CUDAToolkit_ROOT', cuda)}",
            f"-DCUDA_cudart_LIBRARY={cuda_library(sdk)}",
        ]
        if torch and backend != "tensorrt":
            options += [f"-DTORCH_ROOT={torch}"]
        if backend == "tensorrt":
            options += [f"-DTENSORRT_ROOT={required('TENSORRT_ROOT')}"]
        if backend == "nativert":
            options += [
                f"-DPYTORCH_SOURCE={pytorch}",
                f"-DNATIVERT_LIBRARY={os.environ['NATIVERT_LIBRARY']}",
            ]
        if "native" in args.engines:
            cmake(
                f"src/engines/native/backends/{backend}",
                out / f"build-{backend}",
                native,
                *options,
            )
        if not triton or backend == "aoti":
            continue
        if backend == "tensorrt":
            destination = triton_prefix / "lib/leapp/triton-backends/tensorrt"
            destination.mkdir(parents=True)
            shutil.copy2(
                triton / "backends/tensorrt/libtriton_tensorrt.so", destination
            )
        else:
            name = "jit" if backend == "torchscript" else "pt2"
            temporary = out / f"install-triton-{name}"
            cmake(
                f"src/engines/triton/backends/torch/{name}",
                out / f"build-triton-{name}",
                temporary,
                f"-DTRITON_ROOT={triton}",
                *options,
            )
            shutil.copytree(
                temporary / "backends",
                triton_prefix / "lib/leapp/triton-backends",
                dirs_exist_ok=True,
            )
    if args.warp and "triton" in args.engines:
        for backend, library, triton_name in [
            ("onnx", "libleapp_wrp_onnx_custom_op.so", "onnxruntime"),
            ("nativert", "libleapp_wrp_torch_custom_op.so", "leapp_pt2"),
        ]:
            if backend not in args.backends:
                continue
            source = args.warp.resolve() / library
            if not source.is_file():
                raise RuntimeError(f"Missing Warp adapter: {source}")
            prefix = stage / f"leapp-warp-triton-{backend}"
            dest = prefix / f"lib/leapp/triton-backends/{triton_name}"
            dest.mkdir(parents=True)
            shutil.copy2(source, dest)
    print(f"Built outputs in {stage}; next run package-runtime --input {out}")


if __name__ == "__main__":
    main()
