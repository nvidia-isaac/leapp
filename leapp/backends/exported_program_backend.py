#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

import os
import json
from typing import Tuple

import torch
from torch.export.passes import move_to_device_pass

from leapp.backends.export_backend import ExportBackend, prepare_tensors_for_export
from leapp.utils.logging import _get_logger
from leapp.warp_runtime import resolve_warp_runtime_library


class ExportedProgramExportBackend(ExportBackend):
    """Export node graphs via ``torch.export`` to ``.pt2`` artifacts."""

    def __init__(self, node_context, backend_params=None):
        super().__init__(node_context, backend_params)
        self.exported_program = None

    @staticmethod
    def _load_warp_runtime(
        exported_program: torch.export.ExportedProgram,
    ) -> None:
        from leapp.leapp_graph.custom_operator_registry.warp_operator import (
            module_contains_warp_runner,
        )

        if not module_contains_warp_runner(exported_program.graph_module):
            return

        library_path = resolve_warp_runtime_library("pt2")
        try:
            torch.ops.load_library(str(library_path))
        except OSError as exc:
            _get_logger().fatal(
                f"Failed to load the PT2 Warp custom operator library: {library_path}",
                error_type=RuntimeError,
                cause=exc,
            )

    @staticmethod
    def _load_text_runtime(exported_program):
        from .string.tokenizer import load_runtime, register_operator

        operation = register_operator()
        if any(
            node.op == "call_function" and node.target == operation
            for node in exported_program.graph.nodes
        ):
            load_runtime()

    def get_backend_metadata(self):
        return {"torch_version": str(torch.__version__)}

    def get_backend_model_type(self):
        return "pt2"

    def compile(self, m: torch.nn.Module):
        m = m.eval()

        input_values = [tensor_desc.value for tensor_desc in self.node_context.inputs]
        input_values = prepare_tensors_for_export(input_values)
        export_args = tuple(input_values)

        export_kwargs = {}
        if "strict" in self.backend_params:
            export_kwargs["strict"] = self.backend_params["strict"]
        if hasattr(self.node_context, "utf8_layout"):
            from leapp.utils.shape_export import build_torch_dynamic_shapes

            export_kwargs.setdefault("strict", False)
            export_kwargs["dynamic_shapes"] = build_torch_dynamic_shapes(
                self.node_context
            )

        self.exported_program = getattr(self.node_context, "shape_program", None)
        if self.exported_program is None:
            self.exported_program = torch.export.export(m, export_args, **export_kwargs)
        self._load_warp_runtime(self.exported_program)
        self._load_text_runtime(self.exported_program)
        self.compiled_model = self.exported_program.module()
        self.compiled_model.text_definition = getattr(
            self.node_context, "text_definition", None
        )
        self.compiled_module = m
        return self.exported_program

    def save(self, save_path: str) -> Tuple[str, str, str]:
        if self.exported_program is None:
            _get_logger().fatal(
                f"No exported program found for {self.node_context.name}",
                error_type=RuntimeError,
            )

        path = os.path.join(save_path, f"{self.node_context.name}.pt2")
        definition = getattr(self.node_context, "text_definition", None)
        extra_files = {"leapp.string": json.dumps(definition)} if definition else None
        torch.export.save(self.exported_program, path, extra_files=extra_files)
        md5sum, sha256sum = self._verify_model_location_and_get_hash(path)
        return path, md5sum, sha256sum

    def load(self, model_path: str, sha256sum: str):
        _, actual_sha256sum = self._verify_model_location_and_get_hash(model_path)
        if actual_sha256sum != sha256sum:
            _get_logger().fatal(
                f"SHA256 checksum mismatch for {model_path}: "
                f"expected {sha256sum}, got {actual_sha256sum}",
                error_type=ValueError,
            )

        from .string.tokenizer import register_operator

        register_operator()
        extra_files = {"leapp.string": ""}
        self.exported_program = torch.export.load(model_path, extra_files=extra_files)
        definition = json.loads(extra_files["leapp.string"] or "null")
        if definition is not None:
            from .string import FORMAT

            if definition.get("format") != FORMAT:
                raise ValueError("Unsupported native tokenizer PT2 description")
        self._load_warp_runtime(self.exported_program)
        self._load_text_runtime(self.exported_program)
        # Native tokenizer models run on CPU; connect a tensor node for the GPU.
        self.runtime_device = (
            "cpu" if definition is not None else self._select_runtime_device()
        )
        # Relocate graph transfers and factories along with parameters/constants.
        # Module.to() alone leaves captured CPU operations behind.
        # Torch 2.7 misses positional devices; newer passes assume this form.
        for node in self.exported_program.graph.nodes:
            if node.op == "call_function" and node.target is torch.ops.aten.to.device:
                args, kwargs = list(node.args), dict(node.kwargs)
                for name in ("self", "device", "dtype")[len(args) :]:
                    args.append(kwargs.pop(name))
                args[1] = self.runtime_device
                node.args, node.kwargs = tuple(args), kwargs
        self.exported_program = move_to_device_pass(
            self.exported_program, self.runtime_device
        )
        self.compiled_model = self.exported_program.module()
        self.compiled_model.text_definition = definition
        self.compiled_module = None
