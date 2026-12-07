# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate explicit bundle requirements before any model is deserialized."""

import importlib
from importlib.metadata import version
import warnings

import torch

from leapp.utils.utils import get_system_info

# YAML selects known checks, never arbitrary import paths.
_RUNTIMES = {
    "warp version": ("warp", "warp-lang", 'pip install "warp-lang=={version}"'),
    "executorch version": (
        "executorch.runtime",
        "executorch",
        'pip install "executorch=={version}"',
    ),
    "torch tensorrt runtime version": (
        "torch_tensorrt_executorch_runtime",
        "torch-tensorrt-executorch-runtime",
        'pip install "torch-tensorrt-executorch-runtime=={version}"',
    ),
}
_DELEGATES = {
    "xnnpack": "XnnpackBackend",
    "cuda": "CudaBackend",
    "tensorrt": "TensorRTBackend",
}
_SOFT_FIELDS = (
    "os",
    "python version",
    "cpu architecture",
    "processor",
    "gpu models",
    "torch version",
    "cuda version",
)


def validate_system_requirements(system_info):
    """Raise for unmet hard requirements; warn for descriptive differences.

    Missing ``hard requirements`` means legacy loading without new constraints.
    Runtime imports also register their native delegates before model loading.
    """
    if not isinstance(system_info, dict):
        raise ValueError("system information must be a mapping")
    requirements = system_info.get("hard requirements", {})
    if not isinstance(requirements, dict):
        raise ValueError("system information.hard requirements must be a mapping")

    errors = []
    runtimes = {}
    for name, expected in requirements.items():
        if name in _RUNTIMES:
            if not isinstance(expected, str) or not expected.strip():
                errors.append(
                    f"{name}: expected a nonempty version string, got {expected!r}"
                )
                continue
            module, distribution, install = _RUNTIMES[name]
            hint = install.format(version=expected)
            try:
                runtime = importlib.import_module(module)
                actual = (
                    str(runtime.__version__)
                    if name == "warp version"
                    else version(distribution)
                )
                runtimes[name] = runtime
            except Exception as exc:
                # Native runtime imports can fail with ImportError, OSError,
                # RuntimeError, or a provider-specific exception. Preserve why.
                errors.append(
                    f"{name}: expected {expected!r}, runtime unavailable ({exc}). {hint}"
                )
                continue
            if actual != expected:
                errors.append(
                    f"{name}: expected {expected!r}, found {actual!r}. {hint}"
                )
        elif name == "cuda available":
            if expected is not True:
                errors.append(f"cuda available: expected true, got {expected!r}")
            elif not torch.cuda.is_available():
                errors.append(
                    "cuda available: expected true, found false. Check the visible GPUs, driver, and CUDA-enabled PyTorch installation."
                )
        elif name != "executorch delegates":
            errors.append(
                f"{name!r}: unknown hard requirement; use a LEAPP runtime that supports it"
            )

    # Check delegates after importing every runtime, regardless of YAML order.
    if "executorch delegates" in requirements:
        delegates = requirements["executorch delegates"]
        if (
            not isinstance(delegates, list)
            or not delegates
            or any(not isinstance(d, str) or d not in _DELEGATES for d in delegates)
        ):
            errors.append(
                f"executorch delegates: expected a nonempty list from {list(_DELEGATES)}, got {delegates!r}"
            )
        elif "executorch version" not in requirements:
            errors.append(
                "executorch delegates requires an executorch version requirement"
            )
        elif "executorch version" in runtimes:
            try:
                registry = runtimes["executorch version"].Runtime.get().backend_registry
                for delegate in delegates:
                    if not registry.is_available(_DELEGATES[delegate]):
                        errors.append(
                            f"executorch delegates: expected {delegate!r}, delegate unavailable. Install an ExecuTorch build with {_DELEGATES[delegate]} and its runtime libraries."
                        )
            except Exception as exc:
                errors.append(
                    f"executorch delegates: could not query the runtime registry ({exc})"
                )

    if errors:
        raise RuntimeError(
            "Bundle hard requirements are not satisfied:\n- " + "\n- ".join(errors)
        )

    actual_info = get_system_info()["system information"]
    differences = [
        f"{name}: exported {system_info[name]!r}, current {actual_info[name]!r}"
        for name in _SOFT_FIELDS
        if system_info.get(name) is not None and system_info[name] != actual_info[name]
    ]
    if differences:
        warnings.warn(
            "Bundle system information differs (soft requirements; loading continues):\n- "
            + "\n- ".join(differences)
            + "\nUse the export environment or validate inference on this deployment.",
            RuntimeWarning,
            stacklevel=2,
        )
