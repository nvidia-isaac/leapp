# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build optional backend wheels containing only LEAPP-compiled binaries.

Third-party libraries come from their own PyPI packages, which the wheels
require; nothing built by another project is copied into a wheel.
"""

import argparse
import base64
import csv
from email.message import EmailMessage
import io
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import tomllib
from zipfile import ZipFile, ZIP_DEFLATED

from auditwheel.architecture import Architecture
from auditwheel.libc import Libc
from auditwheel.policy import WheelPolicies
import lief
from packaging.requirements import Requirement

from build import ROOT, digest
from payloads import DRIVER, SYSTEM, elf, relocate, torch_notices
from sdk import inspect_sdk, verify_binary

NAMESPACE = "_leapp_rt_backends"
BUNDLED_NAMESPACE = "_leapp_rt_bundled_backends"
# Backends with a LEAPP plugin. ONNX needs none: the core loads ONNX Runtime
# from the onnxruntime or onnxruntime-gpu package that its extras install.
PLUGINS = {
    "torchscript": "libleapp_torchscript.so",
    "nativert": "libleapp_nativert_backend.so",
    "aoti": "libleapp_aoti_backend.so",
    "tensorrt": "libleapp_tensorrt_backend.so",
}
# Every manylinux system provides these, like glibc; wheels never require them.
CXX_RUNTIME = re.compile(r"^(libstdc\+\+\.so\.6|libgcc_s\.so\.1)$")


def provider(library, versions, backend):
    """PyPI requirement and site-packages directory providing a library, or None.

    Ranges match the conda-forge feedstock's run requirements.
    """
    cuda = versions.get("cuda", "").split(".")[0]
    if library.startswith(("libtorch", "libc10")):
        torch = versions["torch"]
        if backend == "nativert":
            # NativeRT is compiled from this release's sources against its
            # internal C++ API, so it needs exactly this LibTorch.
            return f"torch=={torch}", "torch/lib"
        # LibTorch's C++ ABI changes between minor releases, not within one.
        major, minor = map(int, torch.split(".")[:2])
        return f"torch>={torch},<{major}.{minor + 1}", "torch/lib"
    if cuda and library == f"libcudart.so.{cuda}":
        # CUDA 13 wheels install every toolkit library in nvidia/cuXX/lib.
        return f"nvidia-cuda-runtime>={cuda},<{int(cuda) + 1}", f"nvidia/cu{cuda}/lib"
    if cuda and library.startswith(("libnvinfer.so.", "libnvinfer_plugin.so.")):
        # TensorRT keeps its ABI within a major release. Engines still load only
        # with the release that built them, so users build them with theirs.
        tensorrt = versions["tensorrt"]
        major = int(tensorrt.split(".")[0])
        return f"tensorrt-cu{cuda}-libs>={tensorrt},<{major + 1}", "tensorrt_libs"
    return None


def payload(stage, backend):
    """LEAPP-built files for one backend, with their paths under NAMESPACE."""
    plugins = stage / f"leapp-backend-{backend}/lib/leapp/native-backends"
    adapter = PurePosixPath(backend, PLUGINS[backend])
    files = [(plugins / adapter, PurePosixPath("backends") / adapter)]
    if backend == "nativert":
        library = stage / "leapp-libs-nativert/lib/libleapp_nativert.so"
        files.append((library, PurePosixPath("lib", library.name)))
    for source, _ in files:
        if not elf(source):
            raise RuntimeError(
                f"Missing or invalid compiled {backend} library: {source}"
            )
    return files


def link(source, target, own, versions, backend, policies, glibc, namespace):
    """Requirements, provider libraries and RUNPATH for one LEAPP binary."""
    binary = lief.ELF.parse(str(source))
    if binary is None:
        raise RuntimeError(f"Cannot read ELF binary: {source}")
    symbols = {
        entry.name: {symbol.name for symbol in entry.get_auxiliary_symbols()}
        for entry in binary.symbols_version_requirement
        if CXX_RUNTIME.fullmatch(entry.name)
    }
    required = policies.versioned_symbols_policy(symbols)
    if required == policies.linux or tuple(
        map(int, required.name.split("_")[1:3])
    ) > tuple(map(int, glibc.split("."))):
        names = ", ".join(sorted(set().union(*symbols.values())))
        raise RuntimeError(
            f"{source.name}: C++ runtime symbols {names} exceed the manylinux {glibc} baseline"
        )
    # Directories are relative to site-packages, where pip installs every wheel.
    origin = f"{namespace}/{target.parent}"
    requirements = set()
    external = {}
    directories = [origin]
    for library in binary.libraries:
        if SYSTEM.match(library) or DRIVER.match(library) or CXX_RUNTIME.match(library):
            continue
        if library in own:
            found = (None, f"{namespace}/{own[library].parent}")
        else:
            found = provider(library, versions, backend)
        if found is None:
            raise RuntimeError(
                f"{source.name} needs {library}, which none of its required PyPI "
                "packages provide; map it to its package in wheels.provider"
            )
        requirement, directory = found
        if requirement:
            requirements.add(requirement)
            external[f"{directory}/{library}"] = Requirement(requirement).name
        if directory not in directories:
            directories.append(directory)
    runpath = [
        "$ORIGIN"
        if directory == origin
        else f"$ORIGIN/{os.path.relpath(directory, origin)}"
        for directory in directories
    ]
    return requirements, external, runpath


def build_wheels(work, output, allow_unreleased=False, wheel_source=None):
    """Package the plugins independently or stage them for the release wheel."""
    info = json.loads((work / "build.json").read_text())
    sdk = json.loads((work / "sdk.json").read_text())
    if (
        not info["backends"]
        or not set(info["backends"]) <= {"onnx", *PLUGINS}
        or set(info["engines"]) != {"native"}
    ):
        raise RuntimeError(
            "Backend wheels support native ONNX, TorchScript, NativeRT, and TensorRT"
        )
    if info.get("onnx_tensorrt"):
        raise RuntimeError(
            "Rebuild this legacy SDK stage and run leapp-install-onnx-tensorrt in the deployment environment"
        )
    if not info["runtime_release"] and not allow_unreleased:
        raise RuntimeError(
            "Build backend wheels from the clean matching runtime-vVERSION tag; "
            "--allow-unreleased permits local development wheels only"
        )
    versions = {
        key: value for key, value in info["versions"].items() if key != "python"
    }
    if inspect_sdk(sdk, info["backends"]) != versions:
        raise RuntimeError(
            "The SDK versions changed since compilation; rebuild before packaging"
        )
    stage = work / "stage"
    backends = [backend for backend in PLUGINS if backend in info["backends"]]
    payloads = {backend: payload(stage, backend) for backend in backends}
    # One compatibility build across a wheel set: a source or SDK change cannot
    # silently mix a new plugin with an old one.
    identity = {
        "target": {key: info[key] for key in ("platform", "glibc", "versions")},
        "tools": info["tools"],
        "source": info["source_sha256"],
        "nativert_source": info.get("nativert_source_sha256"),
        "packaging": {
            str(path.relative_to(ROOT)): digest(path)
            for path in (ROOT / "packaging").rglob("*")
            if path.is_file() and path.suffix in {".py", ".yaml", ".toml"}
        },
        "files": sorted(
            (str(target), digest(source))
            for files in payloads.values()
            for source, target in files
        ),
    }
    build = f"h{hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]}_0"
    if wheel_source is not None:
        stage_for_maturin(wheel_source, info, build, payloads, sdk, versions)
        return
    # The wheel tag describes the host ABI. Vendor SDK support is platform-specific.
    architecture = {"linux-64": "x86_64", "linux-aarch64": "aarch64"}[info["platform"]]
    tag = f"py3-none-manylinux_{info['glibc'].replace('.', '_')}_{architecture}"
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "backend-wheels.json"
    if report_path.exists() and json.loads(report_path.read_text())["build"] != build:
        raise RuntimeError(
            "Output contains another SDK build; select a clean wheel directory"
        )
    report = {**info, "l4t": None, "build": build, "packages": {}}
    # Write the set elsewhere and move it in only when every wheel succeeded, so
    # a failure leaves no truncated wheel or partial set beside older ones.
    pending = Path(tempfile.mkdtemp(prefix=".backend-wheels-", dir=output))
    try:
        for backend in backends:
            name, package = write_wheel(
                backend, pending, info, build, payloads[backend], sdk, versions, tag
            )
            report["packages"][name] = package
        for wheel in sorted(pending.glob("*.whl")):
            wheel.replace(output / wheel.name)
    finally:
        shutil.rmtree(pending, ignore_errors=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def stage_plugin(backend, root, info, build, files, sdk, versions):
    """Relocate a backend and generate its discovery manifest."""
    cuda = versions.get("cuda", "").split(".")[0]
    name = f"leapp-rt-{backend}-cuda{cuda}"
    own = {source.name: target for source, target in files}
    arch = {"linux-64": Architecture.x86_64, "linux-aarch64": Architecture.aarch64}[
        info["platform"]
    ]
    policies = WheelPolicies(libc=Libc.GLIBC, arch=arch)
    notices = {"LEAPP-LICENSE": ROOT.parents[1] / "LICENSE"}
    if backend in ("torchscript", "nativert", "aoti"):
        upstream = torch_notices(sdk, versions["torch"], f"leapp-backend-{backend}")
        notices.update((f"{digest(path)[:12]}-{path.name}", path) for path in upstream)
    if backend in ("nativert", "aoti"):
        notices["THIRD-PARTY-NOTICES.txt"] = (
            ROOT / "bindings/python/THIRD-PARTY-NOTICES.txt"
        )
    requirements = set()
    installed = {}
    external = {}
    for source, target in files:
        staged = root / target
        staged.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, staged)
        verify_binary(staged, info["platform"], info["glibc"])
        needed, providers, runpath = link(
            staged, target, own, versions, backend, policies, info["glibc"], root.name
        )
        external.update(providers)
        requirements.update(needed)
        relocate(staged, ":".join(runpath))
        installed[str(target)] = digest(staged)
    manifest = root / "metadata" / f"{name}.json"
    manifest.parent.mkdir(exist_ok=True)
    manifest.write_text(
        json.dumps(
            {
                **info,
                "l4t": None,
                "build": build,
                "package": name,
                "files": installed,
                "external_libraries": external,
                # Checked when a session opens: bundled plugins are installed
                # whether or not their extra is.
                "requirements": sorted(requirements),
            },
            indent=2,
        )
    )
    return name, requirements, notices


def stage_for_maturin(source, info, build, payloads, sdk, versions):
    """Populate the extracted source's wheel-data and license files."""
    pyproject = source / "pyproject.toml"
    text = pyproject.read_text()
    project = tomllib.loads(text)["project"]
    namespace = source / "wheel-data/platlib" / BUNDLED_NAMESPACE
    licenses = source / "backend-licenses"
    if (
        project["version"] != info["version"]
        or set(payloads) != PLUGINS.keys()
        or info["glibc"] != "2.39"
        or versions.get("cuda", "").split(".")[0] != "13"
    ):
        raise RuntimeError(
            "The release wheel requires a matching CUDA 13 plugin set for glibc 2.39"
        )
    if namespace.exists() or licenses.exists():
        raise RuntimeError("Start with a fresh wheel source directory")

    with tempfile.TemporaryDirectory(dir=source) as directory:
        staging = Path(directory)
        for backend, files in payloads.items():
            _, requirements, notices = stage_plugin(
                backend, staging / BUNDLED_NAMESPACE, info, build, files, sdk, versions
            )
            for extra in (backend, f"{backend}-cuda13"):
                declared = project["optional-dependencies"].get(extra, [])
                missing = {Requirement(req) for req in requirements} - {
                    Requirement(req) for req in declared
                }
                if missing:
                    raise RuntimeError(
                        f"{extra} is missing plugin requirements: {sorted(map(str, missing))}"
                    )
            # The wheel keeps LEAPP's Apache-2.0 declaration; the notices for
            # third-party code compiled into each plugin ship as license files.
            for name, notice in notices.items():
                path = staging / licenses.name / backend / name
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(notice, path)

        files = [*project["license-files"], "backend-licenses/**/*"]
        text, count = re.subn(
            r"^license-files = .+$",
            f"license-files = {json.dumps(files)}",
            text,
            flags=re.M,
        )
        if count != 1:
            raise RuntimeError(f"Expected one license-files declaration in {pyproject}")
        namespace.parent.mkdir(parents=True, exist_ok=True)
        (staging / BUNDLED_NAMESPACE).rename(namespace)
        (staging / licenses.name).rename(licenses)
        pyproject.write_text(text)


def write_wheel(backend, output, info, build, files, sdk, versions, tag):
    """Write one backend's wheel into output; return its name and report entry."""
    cuda = versions.get("cuda", "").split(".")[0]
    name = f"leapp-rt-{backend}-cuda{cuda}"
    normalized = name.replace("-", "_")
    dist = f"{normalized}-{info['version']}.dist-info"
    wheel = output / f"{normalized}-{info['version']}-{tag}.whl"
    rows = []
    metadata = EmailMessage()
    with (
        tempfile.TemporaryDirectory(prefix="leapp-backend-wheel-") as temporary,
        ZipFile(wheel, "w", ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive,
    ):

        def add(path, data):
            archive.writestr(path, data)
            checksum = hashlib.sha256(data).digest()
            encoded = base64.urlsafe_b64encode(checksum).decode().rstrip("=")
            rows.append((path, "sha256=" + encoded, len(data)))

        root = Path(temporary) / NAMESPACE
        _, requirements, notices = stage_plugin(
            backend, root, info, build, files, sdk, versions
        )
        for path in sorted(root.rglob("*")):
            if path.is_file():
                add(path.relative_to(root.parent).as_posix(), path.read_bytes())
        for license_name, notice in notices.items():
            # Relative to the dist-info licenses/ directory (PEP 639).
            metadata["License-File"] = license_name
            add(f"{dist}/licenses/{license_name}", notice.read_bytes())
        requirements = [f"leapp-rt=={info['version']}", *sorted(requirements)]
        for key, value in [
            ("Metadata-Version", "2.4"),
            ("Name", name),
            ("Version", info["version"]),
            ("Summary", f"LEAPP runtime {backend} backend plugin"),
            ("Description-Content-Type", "text/plain"),
            ("Requires-Python", ">=3.11"),
            ("License-Expression", "Apache-2.0"),
        ]:
            metadata[key] = value
        for requirement in requirements:
            metadata["Requires-Dist"] = requirement
        metadata.set_payload(
            f"The {backend} backend plugin for LEAPP runtime {info['version']}.\n"
            "Install with the matching leapp-rt core. Contains only LEAPP's "
            "own binaries; third-party libraries come from the required packages.\n"
        )
        add(f"{dist}/METADATA", metadata.as_bytes())
        add(
            f"{dist}/WHEEL",
            f"Wheel-Version: 1.0\nGenerator: leapp-rt\nRoot-Is-Purelib: false\nTag: {tag}\n".encode(),
        )
        record = io.StringIO(newline="")
        csv.writer(record, lineterminator="\n").writerows(
            [*rows, (f"{dist}/RECORD", "", "")]
        )
        archive.writestr(f"{dist}/RECORD", record.getvalue())
    print(name, flush=True)
    return name, {
        "archive": wheel.name,
        "sha256": digest(wheel),
        "dependencies": requirements,
        "download_bytes": wheel.stat().st_size,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "target/packaging")
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--output", type=Path)
    destination.add_argument(
        "--wheel-source", type=Path, help="Stage into an extracted sdist"
    )
    parser.add_argument(
        "--allow-unreleased",
        action="store_true",
        help="Permit local development artifacts",
    )
    args = parser.parse_args()
    build_wheels(
        args.input.resolve(),
        (args.output or args.input / "backend-wheels").resolve(),
        args.allow_unreleased,
        args.wheel_source,
    )


if __name__ == "__main__":
    main()
