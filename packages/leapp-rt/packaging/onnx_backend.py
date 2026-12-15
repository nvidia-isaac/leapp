# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build and package a private ORT SDK as a wheel and a Python-free archive.

SDK acquisition is explicit. Pass either a pinned ORT source checkout to build,
or an existing SDK's lib directory to package. The same stack definition supplies
pip pins and native dependencies, including native CUDA 12's TensorRT payload.
"""

import argparse
import base64
import csv
import hashlib
import io
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
from email.message import EmailMessage
from importlib.metadata import distribution
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import lief
import yaml
from auditwheel.architecture import Architecture
from auditwheel.libc import Libc
from auditwheel.policy import WheelPolicies
from payloads import DRIVER, SYSTEM, relocate
from sdk import ROOT, header_version, native_platform, verify_binary

DEFINITION = ROOT / "bindings/python/python/lrt/onnx-stacks.json"
CONFIG = json.loads(DEFINITION.read_text())
STACKS = CONFIG["stacks"]
SYSTEM_CXX = {"libstdc++.so.6", "libgcc_s.so.1"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(*args, **kwargs):
    print("+", *map(str, args), flush=True)
    subprocess.run(list(map(str, args)), check=True, **kwargs)


def cccl_workaround(source, cuda, output):
    """Apply ORT's existing 13.3 header fix to affected CUDA 13.2 SDKs.

    NVIDIA/cccl#8833 affects both versions. Corrected headers live in the build
    tree; neither the SDK nor the pinned ORT checkout is modified.
    """
    originals = {}
    for name in (
        "cub/device/device_transform.cuh",
        "cub/device/dispatch/tuning/tuning_transform.cuh",
    ):
        path = cuda / "include/cccl" / name
        if (
            path.is_file()
            and "struct ::cuda::proclaims_copyable_arguments" in path.read_text()
        ):
            originals[name] = digest(path)
    if not originals:
        return None
    helper = source / "cmake/onnxruntime_cuda_cccl.cmake"
    if not helper.is_file():
        raise RuntimeError("Missing pinned ORT CCCL compatibility helper")
    root = output / "cccl-compat"
    root.mkdir(parents=True, exist_ok=True)
    hook = root / "configure.cmake"
    lines = [f"include([==[{helper}]==])"]
    for name in originals:
        lines.extend(
            [
                f"ort_cuda133_patch_cccl_header([==[{cuda / 'include/cccl' / name}]==] [==[{root / name}]==])",
                f"if(NOT EXISTS [==[{root / name}]==])",
                '  message(FATAL_ERROR "ORT did not generate the required CCCL header fix")',
                "endif()",
            ]
        )
    lines.append(f"include_directories(BEFORE [==[{root}]==])")
    hook.write_text("\n".join(lines) + "\n")
    return hook, root, originals


def build(source, output, stack, cuda=None, cudnn=None, tensorrt=None, jobs=2):
    """Build shared CPU/CUDA/TRT providers from one immutable ORT revision."""
    config = STACKS[stack]
    expected_revision = config.get("ort_revision", CONFIG["ort_revision"])
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != expected_revision:
        raise RuntimeError(f"Expected ORT {expected_revision}, found {revision}")
    if subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    ).strip():
        raise RuntimeError("Build ORT from a clean pinned source checkout")
    options = []
    defines = ["onnxruntime_BUILD_UNIT_TESTS=OFF", "CMAKE_PROJECT_TOP_LEVEL_INCLUDES="]
    cccl = None
    if config["cuda"]:
        if not all((cuda, cudnn, tensorrt)):
            raise RuntimeError(
                "GPU builds require --cuda-root, --cudnn-root and --tensorrt-root"
            )
        compiler_version = subprocess.check_output(
            [str(cuda / "bin/nvcc"), "--version"], text=True
        )
        match = re.search(r"release (\d+\.\d+)", compiler_version)
        version = match[1] if match else "unknown"
        if version != config["cuda"]:
            raise RuntimeError(
                f"Stack {stack} requires CUDA {config['cuda']}, found {version}"
            )
        headers = sorted((tensorrt / "include").glob("**/NvInferVersion.h"))
        if not headers:
            raise RuntimeError("Missing TensorRT SDK headers")
        trt = ".".join(
            header_version(
                headers[0],
                "NV_TENSORRT_MAJOR",
                "NV_TENSORRT_MINOR",
                "NV_TENSORRT_PATCH",
                "NV_TENSORRT_BUILD",
            )
        )
        if not (trt == config["tensorrt"] or trt.startswith(config["tensorrt"] + ".")):
            raise RuntimeError(
                f"Stack {stack} requires TensorRT {config['tensorrt']}, found {trt}"
            )
        architectures = ";".join(config["cuda_architectures"])
        options = [
            "--use_cuda",
            "--cuda_home",
            cuda,
            "--cudnn_home",
            cudnn,
            "--use_tensorrt",
            "--tensorrt_home",
            tensorrt,
        ]
        defines.extend(
            [
                f"CMAKE_CUDA_ARCHITECTURES={architectures}",
                *config.get("cmake_defines", []),
            ]
        )
        if version == "13.2":
            cccl = cccl_workaround(source, cuda, output)
            if cccl:
                defines[1] = f"CMAKE_PROJECT_TOP_LEVEL_INCLUDES={cccl[0]}"
    run(
        "bash",
        source / "build.sh",
        "--allow_running_as_root",
        "--config",
        "Release",
        "--parallel",
        jobs,
        "--build_dir",
        output,
        "--build_shared_lib",
        "--skip_tests",
        "--compile_no_warning_as_error",
        *options,
        "--cmake_extra_defines",
        *defines,
        cwd=source,
    )
    info = {
        "ort_revision": revision,
        "cuda_architectures": config.get("cuda_architectures", []),
    }
    if cccl:
        _, root, originals = cccl
        info["cccl_workaround"] = {
            "upstream": "https://github.com/NVIDIA/cccl/issues/8833",
            "headers": {
                name: {
                    "original_sha256": original,
                    "patched_sha256": digest(root / name),
                }
                for name, original in originals.items()
            },
        }
    sdk = output / "Release"
    (sdk / "leapp-build.json").write_text(json.dumps(info, indent=2) + "\n")
    return sdk


def libraries(directory, stack):
    version = STACKS[stack].get("ort_version", CONFIG["ort_version"])
    cores = sorted(p for p in directory.glob("libonnxruntime.so.*") if p.is_file())
    if not cores:
        raise RuntimeError(f"No versioned libonnxruntime.so in {directory}")
    # A mismatched ORT core/provider pair is unsupported. Require one SDK tree.
    core = next(
        (p for p in cores if p.name == f"libonnxruntime.so.{version}"),
        None,
    )
    if core is None:
        raise RuntimeError(f"Expected libonnxruntime.so.{version}")
    result = {"libonnxruntime.so": core}
    if STACKS[stack]["cuda"]:
        for suffix in ("shared", "cuda", "tensorrt"):
            name = f"libonnxruntime_providers_{suffix}.so"
            if not (directory / name).is_file():
                raise RuntimeError(
                    f"Missing {name}; GPU stacks require both CUDA and TensorRT providers"
                )
            result[name] = directory / name
        trt = lief.ELF.parse(str(result["libonnxruntime_providers_tensorrt.so"]))
        major = STACKS[stack]["tensorrt"].split(".")[0]
        for name in ("libnvinfer", "libnvonnxparser"):
            if f"{name}.so.{major}" not in trt.libraries:
                raise RuntimeError(f"TRT provider must link {name}.so.{major}")
        cuda = lief.ELF.parse(str(result["libonnxruntime_providers_cuda.so"]))
        major = STACKS[stack]["cuda"].split(".")[0]
        if f"libcudart.so.{major}" not in cuda.libraries:
            raise RuntimeError(f"CUDA provider must link libcudart.so.{major}")
    return result


def package(directory, output, stack, notices, origin, glibc=None, conda=False):
    """Create relocatable artifacts with the selected deployment dependencies."""
    if not re.search(
        r"(?:#sha256=[0-9a-f]{64}|@sha256:[0-9a-f]{64}|/tree/[0-9a-f]{40})$", origin
    ):
        raise RuntimeError(
            "--origin must identify an immutable SDK artifact or source revision"
        )
    config = STACKS[stack]
    target = native_platform()
    architecture = {"linux-64": "x86_64", "linux-aarch64": "aarch64"}[target]
    if architecture not in config["architectures"]:
        raise RuntimeError(
            f"Stack {stack} is available for {config['architectures']}, not {architecture}"
        )
    glibc = glibc or config["glibc"]
    version = tomllib.loads((ROOT / "Cargo.toml").read_text())["package"]["version"]
    name = f"leapp-rt-onnx-{stack}"
    namespace = f"_leapp_rt_onnx_{stack}"
    tag = f"py3-none-manylinux_{glibc.replace('.', '_')}_{architecture}"
    files = libraries(directory, stack)
    output.mkdir(parents=True, exist_ok=True)
    # Resolve only DT_NEEDED dependencies supplied by the selected pinned wheels.
    # Their RECORDs make library ownership explicit, including split prefixes.
    external, runpaths = external_libraries(files, config)
    manifest = {
        "package": name,
        "version": version,
        "stack": stack,
        "architecture": architecture,
        "glibc": glibc,
        "ort_version": config.get("ort_version", CONFIG["ort_version"]),
        "origin": origin,
        "requirements": list(config["requirements"]),
        "external_libraries": external,
        "cuda": config["cuda"],
        "cuda_architectures": config.get("cuda_architectures", []),
        "tensorrt": config["tensorrt"],
        "l4t_major": config.get("l4t_major"),
        "l4t_min": config.get("l4t_min"),
        "source_sha256": {name: digest(path) for name, path in files.items()},
    }
    if (directory / "leapp-build.json").is_file():
        manifest["build"] = json.loads((directory / "leapp-build.json").read_text())
    with tempfile.TemporaryDirectory(prefix=".onnx-", dir=output) as temporary:
        work = Path(temporary)
        root = work / namespace
        lib = root / "lib"
        lib.mkdir(parents=True)
        policies = WheelPolicies(libc=Libc.GLIBC, arch=Architecture(architecture))
        for name, source in files.items():
            destination = lib / name
            shutil.copyfile(source, destination)
            verify_binary(destination, target, glibc)
            binary = lief.ELF.parse(str(destination))
            symbols = {
                entry.name: {s.name for s in entry.get_auxiliary_symbols()}
                for entry in binary.symbols_version_requirement
                if entry.name in SYSTEM_CXX
            }
            policy = policies.versioned_symbols_policy(symbols)
            if policy == policies.linux or tuple(
                map(int, policy.name.split("_")[1:3])
            ) > tuple(map(int, glibc.split("."))):
                raise RuntimeError(
                    f"{source.name} requires a newer C++ runtime than manylinux {glibc}"
                )
            paths = ["$ORIGIN", *(f"$ORIGIN/../../{p}" for p in runpaths)]
            if config.get("l4t_major"):
                paths.extend(["/usr/lib/aarch64-linux-gnu", "/usr/local/cuda/lib64"])
            relocate(destination, ":".join(paths))
        notice_root = root / "licenses"
        notice_root.mkdir()
        if not notices or any(not p.is_file() or not p.stat().st_size for p in notices):
            raise RuntimeError(
                "Supply ORT LICENSE and ThirdPartyNotices.txt with --notice"
            )
        if not any(p.name.lower() == "license" for p in notices) or not any(
            "thirdparty" in p.name.lower().replace("-", "") for p in notices
        ):
            raise RuntimeError(
                "ORT LICENSE and ThirdPartyNotices.txt are both required"
            )
        for i, notice in enumerate(notices):
            shutil.copyfile(notice, notice_root / f"{i}-{notice.name}")
        manifest["files"] = {
            p.relative_to(root).as_posix(): digest(p)
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        wheel = write_wheel(work, root, version, tag, config)
        # Native archives use the established backend-tree layout. All native
        # consumers use the same ORT bytes, with prefix-relative dependency paths.
        native = work / "native/lib/leapp/native-backends/onnxruntime"
        shutil.copytree(lib, native)
        for path in native.iterdir():
            relocate(path, "$ORIGIN:$ORIGIN/../../..:/usr/local/cuda/lib64")
        shutil.copytree(
            notice_root, work / "native/share/licenses" / manifest["package"]
        )
        vendor = {}
        native_notices = work / "native/share/licenses" / manifest["package"]
        if config.get("bundle_native_tensorrt"):
            vendor = bundle_tensorrt(native, native_notices, config, target, glibc)
        native_license_files = [
            path.relative_to(work / "native").as_posix()
            for path in sorted(native_notices.iterdir())
            if path.is_file()
        ]
        native_manifest = {
            **manifest,
            "vendored_libraries": vendor,
            "files": {
                p.relative_to(work / "native").as_posix(): digest(p)
                for p in sorted((work / "native").rglob("*"))
                if p.is_file()
            },
        }
        (native / "manifest.json").write_text(
            json.dumps(native_manifest, indent=2) + "\n"
        )
        archive = work / f"{manifest['package']}-{version}-{architecture}.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for path in sorted((work / "native").iterdir()):
                tar.add(path, arcname=path.name)
        for artifact in (wheel, archive):
            if (output / artifact.name).exists():
                raise RuntimeError(f"Refusing to overwrite {output / artifact.name}")
        wheel.replace(output / wheel.name)
        archive.replace(output / archive.name)
    report = {**manifest, "wheel": wheel.name, "archive": archive.name}
    report["native_vendored_libraries"] = vendor
    report["artifact_sha256"] = {
        name: digest(output / name) for name in (wheel.name, archive.name)
    }
    requirements = native_requirements(config)
    recipe = {
        "package": {"name": "leapp-backend-onnx", "version": version},
        "source": {
            "url": (output / archive.name).as_uri(),
            "sha256": digest(output / archive.name),
        },
        "build": {
            "string": f"{stack}_h{digest(output / archive.name)[:10]}_0",
            "script": 'mkdir -p "$PREFIX/lib" "$PREFIX/share"\ncp -a lib/. "$PREFIX/lib/"\ncp -a share/. "$PREFIX/share/"',
        },
        "requirements": {
            "run": [
                f"__glibc >={glibc}",
                "libstdcxx >=14",
                "libgcc >=14",
                *requirements,
            ],
            "run_constraints": [f"leapp-rt =={version}", f"libleapp-rt =={version}"],
        },
        "about": {
            "license": "MIT AND LicenseRef-NVIDIA-TensorRT" if vendor else "MIT",
            "license_file": native_license_files,
            "summary": f"LEAPP private ORT {manifest['ort_version']} ({stack})",
        },
    }
    recipe_path = output / f"{manifest['package']}-{architecture}.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe, sort_keys=False))
    report.update(conda_recipe=recipe_path.name, native_requirements=requirements)
    if conda:
        # Rattler includes the recipe's entire directory in package metadata.
        # Keep SDK archives, wheels and other build outputs out of that copy.
        with tempfile.TemporaryDirectory(prefix="leapp-onnx-recipe-") as directory:
            isolated_recipe = Path(directory) / "recipe.yaml"
            shutil.copyfile(recipe_path, isolated_recipe)
            run(
                "rattler-build",
                "build",
                "--recipe",
                isolated_recipe,
                "--target-platform",
                target,
                "--output-dir",
                output / "channel",
                "--channel",
                "conda-forge",
                "--no-config",
            )
    (output / f"{manifest['package']}-{architecture}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return report


def bundle_tensorrt(destination, notices, config, target, glibc):
    """Native CUDA 12 has no conda-forge TRT 10 package; ship its Linux SDK.

    The Windows cross-build resource is unnecessary for Linux execution.
    Pip wheels still use NVIDIA's original TensorRT dependency package.
    """
    requirement = next(
        name for name in config["requirements"] if name.startswith("tensorrt-")
    )
    name, version = requirement.split("==")
    dist = distribution(name)
    if dist.version != version:
        raise RuntimeError(f"Native SDK requires {requirement}, found {dist.version}")
    source = Path(dist.locate_file("tensorrt_libs"))
    libraries = sorted(p for p in source.glob("*.so.*") if "_win" not in p.name)
    for required in (
        "libnvinfer.so.10",
        "libnvinfer_plugin.so.10",
        "libnvonnxparser.so.10",
    ):
        if not (source / required).is_file():
            raise RuntimeError(f"Missing {required} from {requirement}")
    if not any("builder_resource" in p.name for p in libraries):
        raise RuntimeError(f"Missing TensorRT builder resources from {requirement}")
    licenses = [
        Path(dist.locate_file(path))
        for path in dist.files or []
        if "license" in str(path).lower() and Path(dist.locate_file(path)).is_file()
    ]
    if not licenses:
        raise RuntimeError(f"Missing TensorRT license from {requirement}")
    for i, license in enumerate(licenses):
        shutil.copyfile(license, notices / f"TensorRT-{i}-{license.name}")
    records = {}
    for library in libraries:
        staged = destination / library.name
        verify_binary(library, target, glibc)
        records[library.name] = {
            "requirement": requirement,
            "source_sha256": digest(library),
        }
        shutil.copyfile(library, staged)
        relocate(staged, "$ORIGIN:$ORIGIN/../../..")
    return records


def native_requirements(config):
    if not config["cuda"]:
        return []
    if config.get("l4t_major"):
        return [f"__cuda >={config['cuda']}"]
    mapping = {
        "nvidia-cuda-runtime": "cuda-cudart",
        "nvidia-cublas": "libcublas",
        "nvidia-cufft": "libcufft",
        "nvidia-curand": "libcurand",
        "nvidia-cuda-nvrtc": "cuda-nvrtc",
        "nvidia-cudnn": "cudnn",
        "nvidia-nvjitlink": "libnvjitlink",
    }
    requirements = [f"cuda-version {config['cuda']}.*", f"__cuda >={config['cuda']}"]
    for requirement in config["requirements"]:
        name, version = requirement.split("==")
        if name.startswith("tensorrt"):
            if config.get("bundle_native_tensorrt"):
                continue
            native = "10.3.0.26" if version == "10.3.0" else version
            requirements.extend(
                f"{package} =={native}"
                for package in ("libnvinfer", "libnvinfer-plugin", "libnvonnxparser")
            )
        else:
            family = re.sub(r"-cu\d+$", "", name)
            native = (
                "libcudnn"
                if family == "nvidia-cudnn"
                and tuple(map(int, version.split(".")[:2])) >= (9, 10)
                else mapping[family]
            )
            requirements.append(f"{native} =={version}")
    return requirements


def external_libraries(files, config):
    available = {}
    for requirement, directory in config["requirements"].items():
        name, expected = requirement.split("==")
        dist = distribution(name)
        if dist.version != expected:
            raise RuntimeError(f"Build with {requirement}, found {dist.version}")
        for path in dist.files or []:
            if str(path).startswith(directory + "/") and ".so" in path.name:
                available[path.name] = (str(path), name)
    needed = {
        name for path in files.values() for name in lief.ELF.parse(str(path)).libraries
    }
    external = {}
    for name in sorted(needed - files.keys()):
        if SYSTEM.match(name) or DRIVER.match(name) or name in SYSTEM_CXX:
            continue
        if config.get("l4t_major"):
            continue  # JetPack's system libraries are checked on the target.
        if name not in available:
            raise RuntimeError(f"No pinned dependency provides {name}")
        relative, package = available[name]
        external[relative] = package
    return external, sorted(set(config["requirements"].values()))


def write_wheel(work, root, version, tag, config):
    name = f"leapp-rt-onnx-{root.name.removeprefix('_leapp_rt_onnx_')}"
    dist = f"{name.replace('-', '_')}-{version}.dist-info"
    destination = work / f"{name.replace('-', '_')}-{version}-{tag}.whl"
    metadata = EmailMessage()
    for key, value in [
        ("Metadata-Version", "2.4"),
        ("Name", name),
        ("Version", version),
        ("Summary", "Private ONNX Runtime libraries for LEAPP"),
        ("Requires-Python", ">=3.11"),
        ("License-Expression", "MIT"),
        ("Description-Content-Type", "text/plain"),
        ("Requires-Dist", f"leapp-rt=={version}"),
    ]:
        metadata[key] = value
    for requirement in config["requirements"]:
        metadata["Requires-Dist"] = requirement
    metadata.set_payload(
        "Private ONNX Runtime core and execution providers for LEAPP. Install one matching CPU, CUDA, or JetPack stack per environment.\n"
    )
    rows = []
    with ZipFile(destination, "w", ZIP_DEFLATED, allowZip64=True) as archive:

        def add(name, data):
            archive.writestr(name, data)
            value = (
                base64.urlsafe_b64encode(hashlib.sha256(data).digest())
                .decode()
                .rstrip("=")
            )
            rows.append((name, "sha256=" + value, len(data)))

        for path in sorted(root.rglob("*")):
            if path.is_file():
                add(path.relative_to(work).as_posix(), path.read_bytes())
        for path in sorted((root / "licenses").iterdir()):
            metadata["License-File"] = path.name
            add(f"{dist}/licenses/{path.name}", path.read_bytes())
        add(f"{dist}/METADATA", metadata.as_bytes())
        add(
            f"{dist}/WHEEL",
            f"Wheel-Version: 1.0\nGenerator: leapp-rt\nRoot-Is-Purelib: false\nTag: {tag}\n".encode(),
        )
        text = io.StringIO(newline="")
        csv.writer(text, lineterminator="\n").writerows(
            [*rows, (f"{dist}/RECORD", "", "")]
        )
        archive.writestr(f"{dist}/RECORD", text.getvalue())
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stack", choices=STACKS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--sdk", type=Path, help="Directory with matching ORT shared libraries"
    )
    source.add_argument(
        "--source",
        type=Path,
        help="Clean pinned ORT Git checkout; build before packaging",
    )
    parser.add_argument(
        "--origin", required=True, help="SDK URL#sha256=HASH or source URL/tree/COMMIT"
    )
    parser.add_argument("--notice", type=Path, action="append", default=[])
    parser.add_argument(
        "--glibc", help="Override deployment baseline (all binary symbols are checked)"
    )
    parser.add_argument("--cuda-root", type=Path)
    parser.add_argument("--cudnn-root", type=Path)
    parser.add_argument("--tensorrt-root", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--conda", action="store_true", help="Also build the generated Conda recipe"
    )
    args = parser.parse_args()
    sdk = args.sdk
    if args.source:
        sdk = build(
            args.source.resolve(),
            args.output.resolve() / "build",
            args.stack,
            args.cuda_root,
            args.cudnn_root,
            args.tensorrt_root,
            args.jobs,
        )
    report = package(
        sdk.resolve(),
        args.output.resolve(),
        args.stack,
        args.notice,
        args.origin,
        args.glibc,
        args.conda,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
