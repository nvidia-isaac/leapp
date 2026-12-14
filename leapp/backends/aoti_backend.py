#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Export node graphs via ``torch.export`` + AOTInductor (``aoti_compile_and_package``)."""

from __future__ import annotations

import os
from typing import Any, Tuple

import torch

from leapp.backends.exported_program_backend import ExportedProgramExportBackend
from leapp.utils.logging import _get_logger


def _load_available_torch_runtimes() -> None:
    """Best-effort registration of native Torch custom op libraries before dlopen."""
    try:
        from leapp.leapp_graph.custom_operator_registry.warp_operator import (
            _load_torch_runtime as load_warp_runtime,
        )

        load_warp_runtime()
    except Exception:
        pass
    try:
        from leapp.leapp_graph.custom_operator_registry.tokenizer_operator import (
            load_runtime as load_tokenizer_runtime,
        )

        load_tokenizer_runtime()
    except Exception:
        pass


class _AotiCallable:
    """Thin callable adapter matching ``ExportedProgram.module()`` positional invocation."""

    def __init__(self, runner: Any) -> None:
        self._runner = runner

    def __call__(self, *inputs: torch.Tensor) -> Any:
        outputs = self._runner(*inputs)
        if isinstance(outputs, list):
            return tuple(outputs)
        return outputs


class AotiExportBackend(ExportedProgramExportBackend):
    """Export node graphs through ``torch.export`` + AOTInductor into ``.pt2`` packages."""

    def get_backend_model_type(self) -> str:
        return "aoti"

    def _infer_export_device(self) -> torch.device:
        if self.exported_program is not None:
            for tensor in self.exported_program.state_dict.values():
                if isinstance(tensor, torch.Tensor):
                    return tensor.device
            for tensor in self.exported_program.constants.values():
                if isinstance(tensor, torch.Tensor):
                    return tensor.device
        if self.node_context is not None:
            for tensor_desc in getattr(self.node_context, "inputs", ()):
                val = getattr(tensor_desc, "value", None)
                if isinstance(val, torch.Tensor):
                    return val.device
        if self.compiled_module is not None:
            for tensor in self.compiled_module.parameters():
                return tensor.device
            for tensor in self.compiled_module.buffers():
                return tensor.device
        return torch.device("cpu")

    def get_backend_metadata(self) -> dict[str, Any]:
        device = self._infer_export_device()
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
        return path, md5sum, sha256sum

    def _resolve_loaded_device(self, runner: Any) -> str:
        get_metadata = getattr(runner, "get_metadata", None)
        if callable(get_metadata):
            pkg_meta = get_metadata()
            if isinstance(pkg_meta, dict):
                device_key = pkg_meta.get("AOTI_DEVICE_KEY")
                if device_key in ("cpu", "cuda"):
                    return device_key
        if isinstance(self.backend_params, dict):
            param_device = self.backend_params.get("device")
            if param_device in ("cpu", "cuda"):
                return param_device
        return self._select_runtime_device()

    def load(self, model_path: str, sha256sum: str):
        _, actual_sha256sum = self._verify_model_location_and_get_hash(model_path)
        if actual_sha256sum != sha256sum:
            _get_logger().fatal(
                f"SHA256 checksum mismatch for {model_path}: "
                f"expected {sha256sum}, got {actual_sha256sum}",
                error_type=ValueError,
            )

        _load_available_torch_runtimes()
        runner = torch._inductor.aoti_load_package(model_path)
        self.runtime_device = self._resolve_loaded_device(runner)
        self.compiled_model = _AotiCallable(runner)
        self.compiled_module = None
