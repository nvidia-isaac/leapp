# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lock a public Python core or source-built core to selected backend packages."""

import argparse
import json
from pathlib import Path
import tomllib

from sdk import ROOT, jetson_release, native_platform


def onnx_environment(args, parser):
    """Select the same ORT profile as pip for Python-free or Python consumers."""
    definition = json.loads(
        (ROOT / "bindings/python/python/lrt/onnx-stacks.json").read_text()
    )
    config = definition["stacks"][args.onnx_stack]
    if args.backends not in ([], ["onnx"]) or args.engines != ["native"] or args.warp:
        parser.error(
            "--onnx-stack selects one native ONNX backend; use another environment for additional stacks"
        )
    if args.core_source != "pypi" or args.binding not in {"python", "none"}:
        parser.error(
            "--onnx-stack supports --binding python or none; build native cores with Cargo/CMake/Bazel"
        )
    if config.get("l4t_major"):
        have = jetson_release()
        if (
            not have
            or not have.startswith(str(config["l4t_major"]) + ".")
            or tuple(map(int, have.split(".")))
            < tuple(map(int, config["l4t_min"].split(".")))
        ):
            parser.error(
                f"{args.onnx_stack} requires Jetson Linux {config['l4t_min']} or newer within R{config['l4t_major']}"
            )
    version = (
        args.runtime_version
        or tomllib.loads((ROOT / "Cargo.toml").read_text())["package"]["version"]
    )
    channels = ([args.channel.resolve().as_uri()] if args.channel else []) + [
        "conda-forge"
    ]
    target = native_platform()
    architecture = {"linux-64": "x86_64", "linux-aarch64": "aarch64"}[target]
    if architecture not in config["architectures"]:
        parser.error(f"Profile {args.onnx_stack} is unavailable for {architecture}")
    text = (
        f'[workspace]\nname = "leapp-onnx"\nchannels = {json.dumps(channels)}\n'
        f'platforms = [{{ name = "leapp-{args.onnx_stack}", platform = "{target}", glibc = "{config["glibc"]}"'
        + (f', cuda = "{config["cuda"]}"' if config["cuda"] else "")
        + " }]\n\n[dependencies]\n"
        f'leapp-backend-onnx = {{ version = "=={version}", build = "{args.onnx_stack}_*" }}\n'
    )
    if args.binding == "python":
        text += f'python = "3.12.*"\n\n[pypi-dependencies]\nleapp-rt = "=={version}"\n'
    text += '\n[activation.env]\nLEAPP_NATIVE_BACKENDS = "${LEAPP_NATIVE_BACKENDS:-$CONDA_PREFIX/lib/leapp/native-backends}"\n'
    if config["cuda"]:
        cuda_root = "/usr/local/cuda" if config.get("l4t_major") else "$CONDA_PREFIX"
        text += f'CUDA_ROOT = "${{CUDA_ROOT:-{cuda_root}}}"\n'
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "pixi.toml"
    if manifest.exists():
        parser.error(f"Refusing to overwrite {manifest}")
    manifest.write_text(text)
    print(f"Created {manifest}. Run: pixi install --manifest-path {manifest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--channel",
        type=Path,
        help="Local backend channel; optional for core-only installs",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--binding", choices=["python", "cxx", "both", "none"], default="python"
    )
    parser.add_argument("--core-source", choices=["pypi", "channel"], default="pypi")
    parser.add_argument(
        "--runtime-version", help="Core version for an environment without a channel"
    )
    parser.add_argument(
        "--engines", nargs="+", choices=["native", "triton"], default=["native"]
    )
    parser.add_argument(
        "--backends",
        nargs="*",
        choices=["onnx", "torchscript", "nativert", "tensorrt"],
        default=[],
    )
    parser.add_argument("--warp", nargs="*", choices=["onnx", "nativert"], default=[])
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument(
        "--onnx-stack",
        choices=["cpu", "cuda12", "cuda13", "jetpack6", "jetpack7"],
        help="Select a private ORT package variant",
    )
    args = parser.parse_args()
    if args.onnx_stack:
        onnx_environment(args, parser)
        return
    channel = args.channel.resolve() if args.channel else None
    report = (
        json.loads((channel / "packages.json").read_text())
        if channel
        else {
            "version": args.runtime_version
            or tomllib.loads((ROOT / "Cargo.toml").read_text())["package"]["version"],
            "platform": native_platform(),
            "glibc": "2.28",
            "l4t": None,
            "engines": ["native"],
            "versions": {},
            "packages": {},
        }
    )
    if args.runtime_version and args.runtime_version != report["version"]:
        parser.error(
            "--runtime-version must match the backend channel's runtime version"
        )
    if args.core_source == "pypi" and args.binding in {"cxx", "both"}:
        parser.error(
            "C++ consumers use --binding none and build with CMake; local binaries require --core-source channel"
        )
    if args.core_source == "channel" and not channel:
        parser.error("--core-source channel requires --channel")
    if not set(args.engines) <= set(report["engines"]):
        parser.error("Selected engines have not been built in this channel")
    if report["l4t"] and jetson_release() != report["l4t"]:
        parser.error(
            f"This channel requires Jetson Linux {report['l4t']}; generate the environment on that target"
        )
    if not set(args.warp) <= set(args.backends):
        parser.error("Select each Warp adapter's backend as well")
    if ("tensorrt" in args.backends or args.warp) and not args.cuda:
        parser.error("TensorRT and Warp require --cuda")
    if args.cuda and "cuda" not in report["versions"]:
        parser.error("This channel has no CUDA runtime")
    if args.cuda and "onnx" in args.backends and not report.get("onnx_cuda"):
        parser.error("Rebuild the ONNX backend channel with --cuda")
    if (
        channel
        and args.core_source == "pypi"
        and args.binding == "python"
        and not report.get("runtime_release")
    ):
        parser.error(
            "PyPI cores require plugins built from the clean matching runtime-vVERSION tag; use --core-source channel for development builds"
        )
    bindings = (
        ["python", "cxx"]
        if args.binding == "both"
        else ([] if args.binding == "none" else [args.binding])
    )
    selected = ["leapp-rt-environment"] if channel else []
    if args.core_source == "channel":
        selected += [f"leapp-rt-{binding}" for binding in bindings]
    for engine in sorted(set(args.engines)):
        kind = "backend" if engine == "native" else "triton"
        for name in args.backends:
            variant = (
                "-cuda" if engine == "triton" and name == "onnx" and args.cuda else ""
            )
            selected.append(f"leapp-{kind}-{name}{variant}")
        if engine == "native" and args.warp:
            selected.append("leapp-libs-warp")
        elif engine == "triton":
            selected += [f"leapp-warp-triton-{name}" for name in args.warp]
    if "triton" in args.engines:
        selected.append("leapp-libs-triton")
    if args.cuda:
        selected.append("leapp-libs-cudart")
        if "onnx" in args.backends:
            selected.append("leapp-onnx-cuda")
    missing = set(selected) - report["packages"].keys()
    if missing:
        parser.error(f"Packages have not been built: {sorted(missing)}")
    platform = f'{{ name = "leapp", platform = "{report["platform"]}", glibc = "{report["glibc"]}"'
    if args.cuda:
        platform += f', cuda = "{report["versions"]["cuda"]}"'
    platform += " }"
    text = (
        f'[workspace]\nname = "leapp-consumer"\nrequires-pixi = ">=0.84.0"\n'
        f'channels = [{json.dumps(channel.as_uri()) + ", " if channel else ""}"conda-forge"]\n'
        f"platforms = [{platform}]\n\n[dependencies]\n"
    )
    for name in selected:
        text += f'{name} = {{ version = "=={report["version"]}", build = "{report["build"]}" }}\n'
    if args.core_source == "pypi" and args.binding == "python":
        text += 'python = "3.12.*"\n\n[pypi-dependencies]\n'
        text += f'leapp-rt = "=={report["version"]}"\n'
    # Explicit overrides are preserved. Pixi expands these at activation, not
    # when writing the manifest, so another install prefix works unchanged.
    text += (
        "\n[activation.env]\n"
        'LEAPP_NATIVE_BACKENDS = "${LEAPP_NATIVE_BACKENDS:-$CONDA_PREFIX/lib/leapp/native-backends}"\n'
        'LEAPP_TRITON_BACKENDS = "${LEAPP_TRITON_BACKENDS:-$CONDA_PREFIX/lib/leapp/triton-backends}"\n'
        'TRITON_ROOT = "${TRITON_ROOT:-$CONDA_PREFIX/lib/leapp/triton}"\n'
    )
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "pixi.toml"
    if manifest.exists():
        parser.error(
            f"Refusing to overwrite {manifest}; edit its dependencies with pixi add/remove"
        )
    manifest.write_text(text)
    print(f"Created {manifest}. Run: pixi install --manifest-path {manifest}")


if __name__ == "__main__":
    main()
