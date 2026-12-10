# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare shared backend payloads for Conda packages and Python wheels.

Run only against trusted SDK binaries: ldd uses the host's ELF loader. The source
libraries, checksums, dependencies and relocated file hashes are kept in the
channel report and in each package. Nothing is uploaded.
"""

from collections import defaultdict
import hashlib
from importlib.metadata import Distribution
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import lief

from build import ROOT, digest
from sdk import cuda_library, inspect_sdk, onnx_library, verify_binary

SYSTEM = re.compile(r"^(ld-linux.*|lib(c|m|dl|pthread|rt|util|resolv|anl)\.so\..*)$")
DRIVER = re.compile(
    r"^(libcuda\.so.*|libnvidia-.*|"
    r"libnv(rm_(gpu|sync|mem|host1x|chip)|cu(compat|extend)|os|socsys|tegrahv|sciipc)\.so)$"
)
GROUPS = {
    "libtritonserver": "libs-triton",
    "libonnxruntime": "libs-onnx",
    "libopenvino": "libs-onnx",
    "libtbb": "libs-onnx",
    "libtorch": "libs-torch",
    "libc10": "libs-torch",
    "libarm_compute": "libs-torch",
    "libnvpl": "libs-torch",
    "libnvinfer_builder_resource": "libs-tensorrt-builder",
    "libnvonnxparser": "libs-tensorrt-parser",
    "libleapp_nativert.": "libs-nativert",
    "libnvinfer": "libs-tensorrt",
    "libcudart": "libs-cudart",
    "libcublas": "libs-cublas",
    "libcudnn": "libs-cudnn",
    "libcufft": "libs-cufft",
    "libcurand": "libs-curand",
    "libcusolver": "libs-cusolver",
    "libcusparseLt": "libs-cusparselt",
    "libcusparse": "libs-cusparse",
    "libnvJitLink": "libs-nvjitlink",
    "libnvrtc": "libs-nvrtc",
    "libnccl": "libs-nccl",
    "warp.so": "libs-warp",
    "libnvshmem": "libs-nvshmem",
    "libcupti": "libs-cupti",
    "libcufile": "libs-cufile",
}


# Both Torch adapters instantiate C++ templates from PyTorch and its
# LLVM-derived ArrayRef/SmallVector headers.
TORCH_LICENSE = (
    "Apache-2.0 AND BSD-3-Clause AND NCSA AND (Apache-2.0 WITH LLVM-exception)"
)
# Notice sets follow the source compiled into each binary. The Warp Torch
# operators use PyTorch headers, and Triton's shared adapter code uses JSON.
TORCH_HEADERS = ("LICENSE", "third_party/llvm-openmp/LICENSE.txt")
JSON_NOTICE = "third_party/nlohmann/LICENSE.MIT"
NATIVERT_HEADERS = (
    *TORCH_HEADERS,
    JSON_NOTICE,
    "third_party/fmt/LICENSE",
    "third_party/concurrentqueue/moodycamel/LICENSE.md",
)
TORCH_NOTICES = {
    "torch": (TORCH_LICENSE, TORCH_HEADERS),
    "triton-torchscript": (TORCH_LICENSE + " AND MIT", TORCH_HEADERS),
    "nativert": (
        TORCH_LICENSE + " AND MIT AND (BSD-2-Clause OR BSL-1.0)",
        NATIVERT_HEADERS,
    ),
    # The backend also links the Rust tokenizer, including Oniguruma's C code.
    "nativert-backend": (
        TORCH_LICENSE + " AND MIT AND BSD-2-Clause AND (BSD-2-Clause OR BSL-1.0)",
        NATIVERT_HEADERS,
    ),
}
TORCH_COMPONENTS = {
    "leapp-backend-torchscript": "torch",
    "leapp-triton-torchscript": "triton-torchscript",
    "leapp-backend-nativert": "nativert-backend",
    "leapp-triton-nativert": "nativert",
    "leapp-libs-nativert": "nativert",
    "leapp-warp-triton-nativert": "torch",
}


def component_license(component, default="Apache-2.0"):
    if component in TORCH_COMPONENTS:
        return TORCH_NOTICES[TORCH_COMPONENTS[component]][0]
    return default


def torch_notices(sdk, torch_version, component):
    """Ship notices for the Torch headers and sources compiled into the plugin."""
    torch = Path(sdk["torch"])
    roots = []
    source = sdk.get("pytorch_source") or os.environ.get("PYTORCH_SOURCE")
    if source:
        version_file = Path(source) / "version.txt"
        if version_file.is_file() and re.match(
            re.escape(torch_version) + r"(?![\d.])", version_file.read_text().strip()
        ):
            roots.append(Path(source))
    for dist in Distribution.discover(name="torch", path=[str(torch.parent)]):
        if dist.version.partition("+")[0] == torch_version:
            roots.extend(
                Path(dist.locate_file(path)).parent
                for path in dist.files or ()
                if path.as_posix().endswith(".dist-info/licenses/LICENSE")
            )
    roots.extend((torch, torch / "share/licenses/libtorch"))
    notices = []
    for relative in TORCH_NOTICES[TORCH_COMPONENTS[component]][1]:
        for root in roots:
            notice = root / relative
            if notice.is_file() and notice.stat().st_size:
                notices.append(notice)
                break
        else:
            # Older LibTorch wheels put both LLVM licenses in the main LICENSE.
            if relative == "third_party/llvm-openmp/LICENSE.txt" and any(
                b"University of Illinois" in (text := path.read_bytes())
                and b"LLVM Exceptions" in text
                for path in notices
            ):
                continue
            raise RuntimeError(
                f"Missing {component} notice {relative}; set PYTORCH_SOURCE to the "
                f"PyTorch {torch_version} source tree with its third-party notices"
            )
    notices.extend(root / "NOTICE" for root in roots if (root / "NOTICE").is_file())
    return notices


def elf(path):
    if path.is_symlink() or not path.is_file():
        return False
    with path.open("rb") as stream:
        return stream.read(4) == b"\x7fELF"


def libraries(path, environment):
    output = subprocess.check_output(["ldd", str(path)], env=environment, text=True)
    if "not found" in output:
        raise RuntimeError(f"Unresolved SDK dependency for {path}:\n{output}")
    return [Path(match) for match in re.findall(r"(?:=>\s+)?(/[^\s]+)\s+\(", output)]


def relocate(path, runpath):
    binary = lief.ELF.parse(path)
    if binary is None:
        raise RuntimeError(f"Cannot read ELF binary: {path}")
    if any(name.startswith("/") for name in binary.libraries):
        raise RuntimeError(f"Absolute SDK library dependency in {path}")
    binary.remove(lief.ELF.DynamicEntry.TAG.RPATH)
    binary.remove(lief.ELF.DynamicEntry.TAG.RUNPATH)
    binary.add(lief.ELF.DynamicEntryRunPath(runpath))
    temporary = path.with_name(path.name + ".relocated")
    try:
        binary.write(temporary)
        if not temporary.is_file() or not temporary.stat().st_size:
            raise RuntimeError(f"Cannot write relocated ELF binary: {path}")
        shutil.copymode(path, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def owner(path):
    return "leapp-" + next(
        (group for prefix, group in GROUPS.items() if path.name.startswith(prefix)),
        "libs-system",
    )


def licenses(path, sdk):
    candidates = []
    for installation in ("triton", "torch", "tensorrt", "cuda"):
        if sdk.get(installation):
            root = Path(sdk[installation])
            if path.is_relative_to(root):
                candidates += list(root.glob("LICENSE*"))
                candidates += list(path.parent.glob("LICENSE*"))
    if path.name == "warp.so":
        candidates += list(path.parent.parent.glob("LICENSE*"))
    if sdk.get("onnx") and path.name.startswith("libonnxruntime"):
        parent = Path(sdk["onnx"]).parent
        candidates += list(parent.glob("LICENSE*"))
        candidates += list(parent.parent.glob("LICENSE*"))
    # This wheel-layout heuristic identifies shared libraries. CMake configs
    # under site-packages must not inherit the Python cmake tool's own notices.
    for parent in path.parents:
        if ".so" in path.name and parent.name in {"site-packages", "dist-packages"}:
            family = (
                "torch"
                if "torch" in path.parts
                else "warp"
                if "warp" in path.parts
                else path.parent.parent.name.replace("cu13", "cuda")
            )
            distributions = set(parent.glob(f"{family}*.dist-info"))
            if "nvidia" in path.parts:
                distributions.update(parent.glob("nvidia_*.dist-info"))
            for dist in distributions:
                candidates += [
                    p
                    for p in dist.rglob("*")
                    if p.is_file()
                    and ("license" in str(p).lower() or p.name == "NOTICE")
                ]
            break
    # Collect installed Conda notices from the package that owns this library.
    for prefix in path.parents:
        metadata = prefix / "conda-meta"
        if not metadata.is_dir():
            continue
        for record in metadata.glob("*.json"):
            record = json.loads(record.read_text())
            files = record.get("files", [])
            if str(path.relative_to(prefix)) not in files:
                continue
            installed = [
                prefix / name for name in files if name.startswith("share/licenses/")
            ]
            candidates.extend(installed)
            # Conda packages can keep their notices only in the archive's
            # info/licenses directory. Use the cache for the owning build.
            extracted = record.get("extracted_package_dir") or (
                record.get("link") or {}
            ).get("source")
            if extracted and not any(p.is_file() for p in installed):
                candidates.extend((Path(extracted) / "info/licenses").rglob("*"))
        break
    if shutil.which("dpkg-query"):
        result = subprocess.run(
            ["dpkg-query", "-S", str(path)], text=True, capture_output=True
        )
        for line in result.stdout.splitlines():
            package = line.split(": ", 1)[0].split(":", 1)[0]
            candidates.append(Path("/usr/share/doc") / package / "copyright")
    # CUDA /usr/local/cuda is commonly a symlink; dpkg records the real path.
    if not candidates and path != path.resolve():
        return licenses(path.resolve(), sdk)
    return sorted(set(p for p in candidates if p.is_file()))


def triton_json_notices(cache):
    """Find the notice for the nlohmann/json installation the adapter compiled."""
    override = os.environ.get("NLOHMANN_JSON_LICENSE")
    if override:
        path = Path(override)
        if path.is_file() and path.stat().st_size:
            return [path]
        raise RuntimeError(f"Missing nlohmann/json license: {path}")
    if cache.is_file():
        match = re.search(
            r"^nlohmann_json_DIR:[^=]+=([^\n]+)$", cache.read_text(), re.MULTILINE
        )
        if match:
            directory = Path(match[1])
            for config in ("nlohmann_jsonConfig.cmake", "nlohmann_json-config.cmake"):
                if (directory / config).is_file():
                    candidates = licenses(directory / config, {})
                    candidates.extend(directory.glob("LICENSE*"))
                    for parent in directory.parents:
                        if parent.name in {"share", "lib", "lib64"}:
                            candidates.extend(
                                (parent.parent / "share/licenses/nlohmann_json").glob(
                                    "LICENSE*"
                                )
                            )
                            break
                    found = [p for p in candidates if p.is_file() and p.stat().st_size]
                    if found:
                        return found
    raise RuntimeError(
        "Missing license for the nlohmann/json headers used by Triton; "
        "set NLOHMANN_JSON_LICENSE to the license from that installation"
    )


def prepare_payloads(work):
    """Collect, license, and relocate each component with its exact dependencies."""
    work = work.resolve()
    info = json.loads((work / "build.json").read_text())
    sdk = json.loads((work / "sdk.json").read_text())
    versions = {
        key: value for key, value in info["versions"].items() if key != "python"
    }
    if inspect_sdk(sdk, info["backends"]) != versions:
        raise RuntimeError(
            "The SDK versions changed since compilation; rebuild before packaging"
        )
    stage = work / "payloads"
    if info.get("onnx_tensorrt"):
        raise RuntimeError(
            "Rebuild this legacy SDK stage and run leapp-install-onnx-tensorrt in the deployment environment"
        )
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(work / "stage", stage, symlinks=True)
    triton_onnx = stage / "leapp-triton-onnx"
    triton_cuda = stage / "leapp-triton-onnx-cuda"
    if triton_onnx.is_dir() and info["onnx_cuda"]:
        # Both variants contain the SDK adapter. Only the GPU installation
        # needs the SDK's matching TensorRT provider and its builder kernels.
        shutil.copytree(triton_onnx, triton_cuda, symlinks=True)
    dependencies = defaultdict(set)
    records = defaultdict(list)
    roots = [
        (component.name, path)
        for component in stage.iterdir()
        for path in component.rglob("*")
        if elf(path)
    ]
    known = {path.name: (package, path) for package, path in roots}
    environment = dict(os.environ)
    environment["LD_LIBRARY_PATH"] = (
        ":".join(str(p / "lib") for p in stage.iterdir())
        + ":"
        + environment.get("LD_LIBRARY_PATH", "")
    )
    vendor_roots = []
    warp = Path(sdk["warp"]) if sdk.get("warp") else None
    header_digests = {}
    if warp is None and sdk.get("warp_adapter"):
        linked = libraries(Path(sdk["warp_adapter"]), environment)
        warp = next((library for library in linked if library.name == "warp.so"), None)
        if warp is None:
            raise RuntimeError(
                "Warp adapter does not link warp.so; supply its SDK root"
            )
    if warp is not None:
        vendor_roots.append(warp)
        warp_headers = warp.resolve().parent.parent / "native"
        if not (warp_headers / "builtin.h").is_file():
            raise RuntimeError(
                f"Missing Warp SDK headers for kernel recompilation: {warp_headers}"
            )
        for header in sorted(warp_headers.rglob("*")):
            if header.is_file() and header.suffix in {".h", ".hpp", ".inl", ".cuh"}:
                dest = (
                    stage
                    / "leapp-libs-warp/lib/leapp/native"
                    / header.relative_to(warp_headers)
                )
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(header, dest)
                header_digests[str(header.relative_to(warp_headers))] = digest(header)
    if sdk.get("triton"):
        vendor_roots.append(Path(sdk["triton"]) / "lib/libtritonserver.so")
    if sdk.get("cuda"):
        vendor_roots.append(cuda_library(sdk))
    if "onnx" in info["backends"]:
        ort = onnx_library(sdk)
        vendor_roots.append(ort)
        if info["onnx_cuda"]:
            vendor_roots.append(ort.parent / "libonnxruntime_providers_shared.so")
    pending = roots + [(owner(path), path) for path in vendor_roots]
    provider = None
    if triton_cuda.is_dir():
        provider = ort.parent / "libonnxruntime_providers_tensorrt.so"
        if not provider.is_file():
            raise RuntimeError(f"Missing Triton ONNX TensorRT provider: {provider}")
        pending.append((triton_cuda.name, provider))
    if info["onnx_cuda"] and "onnx" in info["backends"]:
        pending.append(
            (
                "leapp-onnx-cuda",
                onnx_library(sdk).parent / "libonnxruntime_providers_cuda.so",
            )
        )
    visited = set()
    copied = {}
    license_sources = defaultdict(set)
    if triton_onnx.is_dir():
        adapter = ort.parent / "libtriton_onnxruntime.so"
        relative = Path("lib/leapp/triton-backends/onnxruntime") / adapter.name
        checksum = digest(adapter)
        notices = licenses(adapter, sdk)
        for component in (triton_onnx, triton_cuda):
            if component.is_dir():
                if digest(component / relative) != checksum:
                    raise RuntimeError(
                        f"The Triton adapter changed since compilation: {adapter}"
                    )
                records[component.name].append(
                    {"source": str(adapter), "sha256": checksum, "file": str(relative)}
                )
                license_sources[component.name].update(notices)
    while pending:
        package, source = pending.pop()
        key = (package, source)
        if key in visited:
            continue
        visited.add(key)
        if not source.is_relative_to(stage):
            dest = stage / package / "lib/leapp/vendor" / source.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and digest(dest) != digest(source):
                raise RuntimeError(f"Conflicting SDK libraries named {source.name}")
            original = (package, source.resolve())
            if not dest.exists():
                if original in copied:
                    dest.symlink_to(copied[original].name)
                else:
                    shutil.copy2(source, dest)
            copied.setdefault(original, dest)
            records[package].append(
                {
                    "source": str(source),
                    "sha256": digest(source),
                    "file": str(dest.relative_to(stage / package)),
                }
            )
            license_sources[package].update(licenses(source, sdk))
        known[source.name] = (package, source)
        linked = libraries(source, environment)
        if source == provider:
            nvinfer = next(
                (path for path in linked if path.name.startswith("libnvinfer.so.")),
                None,
            )
            if not nvinfer:
                raise RuntimeError(f"Missing TensorRT runtime dependency for {source}")
            # ORT dlopens TensorRT's standard plugins by major SONAME. The
            # builder also dlopens architecture-specific kernels at runtime.
            major = nvinfer.name.removeprefix("libnvinfer.so.").split(".")[0]
            plugin = nvinfer.with_name(f"libnvinfer_plugin.so.{major}")
            if not plugin.is_file():
                raise RuntimeError(f"Missing TensorRT plugin library: {plugin}")
            resources = [
                path
                for path in nvinfer.parent.glob("libnvinfer_builder_resource*.so*")
                if path.is_file() and "_win_" not in path.name
            ]
            if not resources:
                raise RuntimeError(
                    f"Missing TensorRT builder resources beside {nvinfer}"
                )
            for path in [plugin, *resources]:
                dependency = owner(path)
                pending.append((dependency, path))
                dependencies[package].add(dependency)
        for library in linked:
            if SYSTEM.match(library.name) or DRIVER.match(library.name):
                continue
            dependency, location = known.get(library.name, (owner(library), library))
            if dependency != package:
                dependencies[package].add(dependency)
            pending.append((dependency, location))
        # These runtimes load sibling kernels dynamically, outside DT_NEEDED.
        for prefix, pattern in (
            ("libcudnn.so", "libcudnn*.so*"),
            ("libnvrtc.so", "libnvrtc-builtins.so*"),
        ):
            if source.name.startswith(prefix):
                pending += [
                    (package, path)
                    for path in source.parent.glob(pattern)
                    if not path.is_symlink()
                ]
    # Vendor dependencies live privately so they cannot overwrite Conda's
    # Python/NumPy libraries. NativeRT is built locally but shares that layout.
    nativert = stage / "leapp-libs-nativert/lib/libleapp_nativert.so"
    if nativert.exists():
        destination = nativert.parent / "leapp/vendor" / nativert.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        nativert.rename(destination)
    if (stage / "leapp-onnx-cuda").exists():
        dependencies["leapp-onnx-cuda"].add("leapp-libs-onnx")
    # Older build stages placed the helper only in the Python binding, or
    # omitted it for native-only builds. Pin the selected bytes in the build ID.
    native_helper = stage / "leapp-backend-onnx/bin/leapp-install-onnx-tensorrt-native"
    if native_helper.parents[1].is_dir() and not native_helper.is_file():
        binding_helper = stage / "leapp-rt-python/bin/leapp-install-onnx-tensorrt"
        source = (
            binding_helper
            if binding_helper.is_file()
            else ROOT / "scripts/leapp-install-onnx-tensorrt"
        )
        native_helper.parent.mkdir(exist_ok=True)
        shutil.copy2(source, native_helper)
    # Plugin lookup remains configurable through the existing environment API.
    core = stage / "leapp-rt-environment"
    activate = core / "etc/conda/activate.d/leapp.sh"
    activate.parent.mkdir(parents=True, exist_ok=True)
    activate.write_text(
        'export LEAPP_NATIVE_BACKENDS="${LEAPP_NATIVE_BACKENDS:-$CONDA_PREFIX/lib/leapp/native-backends}"\n'
        'export LEAPP_TRITON_BACKENDS="${LEAPP_TRITON_BACKENDS:-$CONDA_PREFIX/lib/leapp/triton-backends}"\n'
        'export TRITON_ROOT="${TRITON_ROOT:-$CONDA_PREFIX/lib/leapp/triton}"\n'
    )
    for package, directory in (
        ("leapp-libs-triton", "triton"),
        ("leapp-libs-cudart", "cuda"),
    ):
        if (stage / package).exists():
            alias = stage / package / "lib/leapp" / directory / "lib"
            alias.parent.mkdir(parents=True, exist_ok=True)
            alias.symlink_to("../vendor", target_is_directory=True)
    if (stage / "leapp-backend-onnx").exists():
        # Native canonicalizes its library path before loading ORT. Triton finds
        # the SONAME through its RPATH directly in vendor/, keeping provider
        # discovery and CUDA dependency lookup in that same directory.
        directory = stage / "leapp-backend-onnx/lib/leapp/native-backends/onnxruntime"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "libonnxruntime.so").symlink_to(
            "../../vendor/" + onnx_library(sdk).name
        )
        dependencies["leapp-backend-onnx"].add("leapp-libs-onnx")
    if triton_onnx.is_dir():
        dependencies[triton_onnx.name].add("leapp-libs-onnx")
    if triton_cuda.is_dir():
        dependencies[triton_cuda.name].add("leapp-onnx-cuda")
    components = {p.name for p in stage.iterdir()}
    if "leapp-libs-nativert" in components:
        license_sources["leapp-libs-nativert"].update(
            licenses(Path(sdk["torch"]) / "lib/libtorch.so", sdk)
        )
    for name in components & TORCH_COMPONENTS.keys():
        license_sources[name].update(torch_notices(sdk, versions["torch"], name))
    for backend, target in (("torchscript", "jit"), ("nativert", "pt2")):
        name = f"leapp-triton-{backend}"
        if name in components:
            license_sources[name].update(
                triton_json_notices(work / f"build-triton-{target}/CMakeCache.txt")
            )
    # Use one compatibility build across the binding and plugin packages. A
    # source or SDK change cannot silently mix a new plugin with an old core.
    identity = {
        "target": {key: info[key] for key in ("platform", "glibc", "l4t", "versions")},
        "tools": info["tools"],
        "source": info["source_sha256"],
        "nativert_source": info.get("nativert_source_sha256"),
        "native_helper": digest(native_helper) if native_helper.is_file() else None,
        "notices": sorted(
            (package, path.name, digest(path))
            for package, paths in license_sources.items()
            for path in paths
        ),
        "packaging": {
            str(path.relative_to(ROOT)): digest(path)
            for path in (ROOT / "packaging").rglob("*")
            if path.is_file() and path.suffix in {".py", ".yaml", ".toml"}
        },
        "sdk": sorted(
            (Path(r["source"]).name, r["sha256"])
            for rows in records.values()
            for r in rows
        ),
    }
    if header_digests:
        identity["warp_headers"] = header_digests
    build = f"h{hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]}_0"
    for name in components:
        if (
            name.startswith(
                ("leapp-rt-", "leapp-backend-", "leapp-triton-", "leapp-warp-")
            )
            and name != "leapp-rt-environment"
        ):
            dependencies[name].add("leapp-rt-environment")
        if name.startswith("leapp-triton-"):
            dependencies[name].add("leapp-libs-triton")
        if name.startswith("leapp-warp-"):
            engine, backend = name.removeprefix("leapp-warp-").split("-", 1)
            adapter = f"leapp-{'backend' if engine == 'native' else 'triton'}-{backend}"
            if adapter == triton_onnx.name and triton_cuda.is_dir():
                adapter = triton_cuda.name
            dependencies[name].add(adapter)
    for name in components:
        prefix = stage / name
        license_dir = prefix / "share/licenses" / name
        license_dir.mkdir(parents=True, exist_ok=True)
        if (
            name.startswith(
                ("leapp-rt-", "leapp-backend-", "leapp-triton-", "leapp-warp-")
            )
            or name == "leapp-libs-nativert"
        ):
            shutil.copy2(ROOT.parents[1] / "LICENSE", license_dir / "LEAPP-LICENSE")
        if name in {"leapp-backend-nativert", "leapp-rt-cxx"}:
            shutil.copy2(ROOT / "bindings/python/THIRD-PARTY-NOTICES.txt", license_dir)
        if not license_sources[name] and records[name]:
            raise RuntimeError(
                f"Missing license files for {name}: {[r['source'] for r in records[name]]}"
            )
        for source in license_sources[name]:
            shutil.copy2(
                source, license_dir / (digest(source)[:12] + "-" + source.name)
            )
        for path in prefix.rglob("*"):
            if elf(path):
                verify_binary(path, info["platform"], info["glibc"])
                relative = os.path.relpath(prefix / "lib/leapp/vendor", path.parent)
                relocate(
                    path,
                    "$ORIGIN"
                    + (":" + "$ORIGIN/" + relative if relative != "." else ""),
                )
        metadata = prefix / "share/leapp/packages" / f"{name}.json"
        metadata.parent.mkdir(parents=True, exist_ok=True)
        metadata.write_text(
            json.dumps(
                {
                    **info,
                    "package": name,
                    "build": build,
                    "libraries": records[name],
                    "files": {
                        str(p.relative_to(prefix)): digest(p)
                        for p in prefix.rglob("*")
                        if p.is_file() and not p.is_symlink()
                    },
                },
                indent=2,
            )
            + "\n"
        )
    return {**info, "build": build}, stage, dependencies, records
