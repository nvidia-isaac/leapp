# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check TensorRT compilation, caching, profiles, and engine-specific options."""

import argparse
import sys
from pathlib import Path

import lrt
import numpy as np


def tensorrt(options):
    """Select TensorRT and pass through its provider settings."""
    return {
        "ort.execution_provider": "tensorrt",
        **{f"ort.tensorrt.{key}": value for key, value in options.items()},
    }


def check_cache(
    bundle, directory, engine, provider_options, expect_engine, inspect, sizes=(4, 4)
):
    directory.mkdir(parents=True, exist_ok=True)
    parameters = {
        "trt_engine_cache_enable": "1",
        "trt_engine_cache_path": str(directory),
        "trt_builder_optimization_level": "0",
        **{
            f"trt_profile_{kind}_shapes": f"left:{size},right:{size}"
            for kind, size in [("min", 1), ("opt", 4), ("max", 8)]
        },
        **provider_options,
    }
    options = lrt.SessionOptions(
        engine=engine,
        device="cuda:0",
        output_device="cpu",
        options={"ort.disable_cpu_fallback": "1"} if engine == "native" else {},
        node_options={"arithmetic": tensorrt(parameters)},
    )
    snapshot = None
    for size in sizes:
        left = np.arange(size, dtype=np.float32)
        right = left * 2
        inputs = {"arithmetic/left": left, "arithmetic/right": right}
        with lrt.Session.open(bundle, options) as session:
            if engine == "native":
                import cupy as cp

                inputs = {port: cp.asarray(value) for port, value in inputs.items()}
            result = session.run(inputs)
            for port, expected in (("sum", left + right), ("difference", left - right)):
                np.testing.assert_allclose(
                    np.from_dlpack(result[f"arithmetic/{port}"]), expected
                )
            inspect()
        engines = {
            p.name: (p.stat().st_size, p.stat().st_mtime_ns)
            for p in directory.glob("*.engine")
        }
        assert bool(engines) == expect_engine and all(
            size > 0 for size, _ in engines.values()
        ), engines
        if snapshot is not None:
            assert engines == snapshot, "Cache was rebuilt on warm open"
        snapshot = engines


def check_managed(fixtures, cache):
    sdk = Path(sys.prefix) / "share/leapp/onnx-tensorrt/current/lib"
    provider = (sdk / "libonnxruntime_providers_tensorrt.so").resolve(strict=True)

    def inspect():
        mapped = {
            line.split(maxsplit=5)[-1]
            for line in Path("/proc/self/maps").read_text().splitlines()
        }
        assert str(provider) in mapped, f"Expected the installed provider at {provider}"

    bundle = lrt.Bundle.open(fixtures / "named_ports_dynamic.yaml")
    check_cache(
        bundle,
        cache,
        "native",
        {"trt_min_subgraph_size": "1"},
        True,
        inspect,
        sizes=(4, 7),
    )
    print(
        "PASS: installed ORT TensorRT provider, cold inference and warm engine cache reuse"
    )


def check_private(fixtures, cache):
    from lrt import _onnx

    selected = _onnx.installed()
    assert selected is not None, "Install a private ORT GPU stack"
    provider = (selected[1] / "lib/libonnxruntime_providers_tensorrt.so").resolve(
        strict=True
    )

    def inspect():
        mappings = Path("/proc/self/maps").read_text()
        assert str(provider) in mappings, (
            f"Expected private TensorRT provider {provider}"
        )

    check_cache(
        lrt.Bundle.open(fixtures / "named_ports_dynamic.yaml"),
        cache,
        "native",
        {"trt_min_subgraph_size": "1"},
        True,
        inspect,
        sizes=(4, 7),
    )
    print("PASS private ORT: TensorRT cold/warm inference, CPU fallback disabled")


def check(fixtures, cache, engine, inspect=lambda: None):
    bundle = lrt.Bundle.open(fixtures / "named_ports_dynamic.yaml")
    if engine == "triton":
        check_cache(
            bundle, cache / "default", engine, {"precision_mode": "FP16"}, True, inspect
        )
    else:
        for excluded, expect_engine in [("Identity", True), ("Add,Sub", False)]:
            parameters = {"trt_fp16_enable": "1", "trt_op_types_to_exclude": excluded}
            check_cache(
                bundle, cache / excluded, engine, parameters, expect_engine, inspect
            )
            print(
                f"PASS {engine}: profiles, cache reuse, operator exclusion {excluded}"
            )
    if engine == "native":
        invalid_options = [
            ({"trt_fp16_enable": "invalid"}, "Failed to parse provider option"),
            ({"unknown_option": "1"}, "Unknown provider option"),
            ({"unknown_option": ""}, "key/value cannot be empty"),
        ]
    else:
        invalid_options = [
            ({"precision_mode": "invalid"}, "precision"),
            ({"unknown_option": "1"}, "unknown parameter"),
            ({"unknown_option": ""}, "unknown parameter"),
            ({"trt_op_types_to_exclude": "Add,Sub"}, "unknown parameter"),
        ]
    for parameters, expected_error in invalid_options:
        # Without a cache, the error comes from the option, not from creating the
        # default cache beside read-only fixtures.
        parameters = {"trt_engine_cache_enable": "0", **parameters}
        try:
            with lrt.Session.open(
                bundle,
                lrt.SessionOptions(
                    engine=engine,
                    device="cuda:0",
                    node_options={"arithmetic": tensorrt(parameters)},
                ),
            ):
                raise AssertionError(f"Invalid parameters accepted: {parameters}")
        except lrt.RuntimeError as error:
            assert expected_error in str(error), str(error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--engine", choices=["native", "triton"])
    mode.add_argument(
        "--private-install",
        action="store_true",
        help="Check the selected private ORT GPU package",
    )
    mode.add_argument(
        "--managed-install",
        action="store_true",
        help="Check the installed native helper SDK",
    )
    args = parser.parse_args()
    if args.private_install:
        check_private(args.fixtures, args.cache)
    elif args.managed_install:
        check_managed(args.fixtures, args.cache)
    else:
        check(args.fixtures, args.cache, args.engine)
