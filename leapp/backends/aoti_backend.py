#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Export node graphs via ``torch.export`` + AOTInductor (``aoti_compile_and_package``)."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Tuple

import torch

from leapp.backends.exported_program_backend import ExportedProgramExportBackend
from leapp.leapp_graph.custom_operator_registry import (
    setup_torch_runtimes_for_aoti_package,
)
from leapp.utils.dtype import map_to_torch_dtype
from leapp.utils.logging import _get_logger
from leapp.utils.shape_contracts import get_shape_contract, validate_shape_contract


@dataclass(frozen=True)
class _InputSpec:
    name: str
    dtype: torch.dtype
    shape: tuple[int | None, ...]
    shape_contract: dict[str, Any] | None = None


def _extract_input_specs(node_context: Any) -> tuple[_InputSpec, ...] | None:
    if node_context is None:
        return None
    if hasattr(node_context, "input_descriptions"):
        specs = []
        for desc in node_context.input_descriptions:
            specs.append(
                _InputSpec(
                    name=desc["name"],
                    dtype=map_to_torch_dtype(desc["dtype"]),
                    shape=tuple(desc["shape"]),
                    shape_contract=desc.get("_shape_contract"),
                )
            )
        return tuple(specs)
    if hasattr(node_context, "inputs"):
        specs = []
        for td in node_context.inputs:
            name = getattr(td, "name_str", None) or getattr(td, "name", "input")
            dtype = (
                td.dtype
                if isinstance(td.dtype, torch.dtype)
                else map_to_torch_dtype(td.dtype)
            )
            specs.append(
                _InputSpec(
                    name=name,
                    dtype=dtype,
                    shape=tuple(td.shape),
                    shape_contract=get_shape_contract(td),
                )
            )
        return tuple(specs)
    return None


class _AotiCallable:
    """Validated callable adapter matching ``ExportedProgram.module()`` invocation."""

    def __init__(
        self,
        runner: Any,
        *,
        device: str,
        input_specs: tuple[_InputSpec, ...] | None = None,
    ) -> None:
        self._runner = runner
        self._device = device
        self._input_specs = input_specs

    def _validate_inputs(self, inputs: tuple[Any, ...]) -> None:
        if self._input_specs is not None and len(inputs) != len(self._input_specs):
            raise ValueError(
                f"Expected {len(self._input_specs)} inputs, got {len(inputs)}"
            )
        for idx, tensor in enumerate(inputs):
            spec = self._input_specs[idx] if self._input_specs is not None else None
            label = spec.name if spec is not None else f"input_{idx}"
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"{label}: expected a torch.Tensor, got {type(tensor).__name__}"
                )
            if tensor.device.type != self._device:
                raise ValueError(
                    f"{label}: expected tensor on {self._device}, got {tensor.device}"
                )
            if not tensor.is_contiguous():
                raise ValueError(f"{label}: expected a contiguous tensor")
            if spec is None:
                continue
            if tensor.dtype != spec.dtype:
                raise ValueError(
                    f"{label}: expected dtype {spec.dtype}, got {tensor.dtype}"
                )
            if (
                spec.shape_contract is not None
                and "dimension_ranges" in spec.shape_contract
            ):
                validate_shape_contract(spec.shape_contract, tensor.shape, name=label)
            else:
                if len(tensor.shape) != len(spec.shape):
                    raise ValueError(
                        f"{label}: expected shape {spec.shape}, got {tuple(tensor.shape)}"
                    )
                for actual, expected in zip(tensor.shape, spec.shape):
                    if expected is not None and expected >= 0 and actual != expected:
                        raise ValueError(
                            f"{label}: expected shape {spec.shape}, got {tuple(tensor.shape)}"
                        )

    def __call__(self, *inputs: torch.Tensor) -> Any:
        self._validate_inputs(inputs)
        outputs = self._runner(*inputs)
        if isinstance(outputs, list):
            return tuple(outputs)
        return outputs


class AotiExportBackend(ExportedProgramExportBackend):
    """Export node graphs through ``torch.export`` + AOTInductor into ``.pt2`` packages."""

    def __init__(self, node_context, backend_params=None):
        super().__init__(node_context, backend_params)
        self._export_torch_device: torch.device | None = None

    def get_backend_model_type(self) -> str:
        return "aoti"

    def _resolve_export_device(self) -> torch.device:
        devices: set[torch.device] = set()
        if self.node_context is not None:
            for tensor_desc in getattr(self.node_context, "inputs", ()):
                val = getattr(tensor_desc, "value", None)
                if isinstance(val, torch.Tensor):
                    devices.add(val.device)
        if self.exported_program is not None:
            for tensor in self.exported_program.state_dict.values():
                if isinstance(tensor, torch.Tensor):
                    devices.add(tensor.device)
            for tensor in self.exported_program.constants.values():
                if isinstance(tensor, torch.Tensor):
                    devices.add(tensor.device)
        if len(devices) > 1:
            raise ValueError(
                "AOTI export does not support mixed devices: "
                f"{sorted(str(d) for d in devices)}"
            )
        if len(devices) == 1:
            device = next(iter(devices))
        elif self.runtime_device in ("cpu", "cuda"):
            device = torch.device(self.runtime_device)
        elif isinstance(self.backend_params, dict) and self.backend_params.get(
            "device"
        ) in ("cpu", "cuda"):
            device = torch.device(self.backend_params["device"])
        else:
            raise ValueError(
                "Cannot determine AOTI export device from inputs or exported state"
            )
        if device.type not in ("cpu", "cuda"):
            raise ValueError(f"Unsupported AOTI device: {device}")
        return device

    def compile(self, m: torch.nn.Module):
        exported = super().compile(m)
        self._export_torch_device = self._resolve_export_device()
        return exported

    def get_backend_metadata(self) -> dict[str, Any]:
        device = self._export_torch_device or self._resolve_export_device()
        metadata: dict[str, Any] = {
            "torch_version": str(torch.__version__),
            "device": device.type,
        }
        if device.type == "cuda" and torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(device)
            metadata["cuda_arch"] = f"sm_{major}{minor}"
        return metadata

    def _inductor_configs(self) -> dict[str, Any]:
        configs: dict[str, Any] = {"max_autotune": False}
        if isinstance(self.backend_params, dict):
            user_cfg = self.backend_params.get("inductor_configs")
            if isinstance(user_cfg, dict):
                configs.update(user_cfg)
        return configs

    def save(self, save_path: str) -> Tuple[str, str, str]:
        if self.exported_program is None:
            _get_logger().fatal(
                f"No exported program found for {self.node_context.name}",
                error_type=RuntimeError,
            )

        path = os.path.join(save_path, f"{self.node_context.name}.pt2")
        torch._inductor.aoti_compile_and_package(
            self.exported_program,
            package_path=path,
            inductor_configs=self._inductor_configs(),
        )
        md5sum, sha256sum = self._verify_model_location_and_get_hash(path)
        self.load(path, sha256sum)
        return path, md5sum, sha256sum

    def _resolve_loaded_device(self, runner: Any) -> str:
        device: str | None = None
        get_metadata = getattr(runner, "get_metadata", None)
        if callable(get_metadata):
            pkg_meta = get_metadata()
            if isinstance(pkg_meta, dict):
                device_key = pkg_meta.get("AOTI_DEVICE_KEY")
                if device_key in ("cpu", "cuda"):
                    device = device_key
        if device is None and isinstance(self.backend_params, dict):
            param_device = self.backend_params.get("device")
            if param_device in ("cpu", "cuda"):
                device = param_device
        if device is None:
            raise RuntimeError(
                "AOTI package metadata is missing a supported AOTI_DEVICE_KEY"
            )
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "AOTI package was compiled for CUDA, but CUDA is unavailable"
            )
        return device

    def load(self, model_path: str, sha256sum: str):
        _, actual_sha256sum = self._verify_model_location_and_get_hash(model_path)
        if actual_sha256sum != sha256sum:
            _get_logger().fatal(
                f"SHA256 checksum mismatch for {model_path}: "
                f"expected {sha256sum}, got {actual_sha256sum}",
                error_type=ValueError,
            )

        setup_torch_runtimes_for_aoti_package(model_path)
        runner = torch._inductor.aoti_load_package(model_path)
        self.runtime_device = self._resolve_loaded_device(runner)
        self.compiled_model = _AotiCallable(
            runner,
            device=self.runtime_device,
            input_specs=_extract_input_specs(self.node_context),
        )
        self.compiled_module = None
