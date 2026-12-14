#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Generic export and runtime hooks for LEAPP custom operators.

Each custom op package (e.g. ``warp_operator``) registers callbacks here at import
time. ``leapp_node.compile_model`` calls :func:`prepare_and_validate` before any
export backend compiles, :func:`register_onnx_translation` lowers each op in
``torch.onnx.export``, and backends load native runtimes through
:func:`setup_onnx_runtimes` and :func:`setup_torch_runtimes`, so backends stay
unaware of individual ops.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import functools
from typing import TYPE_CHECKING, Any
import zipfile

if TYPE_CHECKING:
    import onnx
    import onnxruntime
    import torch

# (module, backend) -> None
PreCompileHook = Callable[["torch.nn.Module", str], None]
# module -> bool
DetectInModuleHook = Callable[["torch.nn.Module"], bool]
# backend -> error message
UnsupportedMessageHook = Callable[[str], str]


@dataclass(frozen=True)
class CustomOpExportHooks:
    """Export constraints, graph prep and native runtimes for one custom op."""

    op_name: str
    detect_in_module: DetectInModuleHook
    supported_backends: frozenset[str]
    unsupported_message: UnsupportedMessageHook
    pre_compile: PreCompileHook | None = None
    # (domain, op_type) of the exported ONNX node and its ORT custom-op library
    onnx_op: tuple[str, str] | None = None
    onnx_library: Callable[[], Any] | None = None
    # Loads the native Torch kernels that execute the op
    load_torch_runtime: Callable[[], Any] | None = None
    # Output sizes depend on input values, so they need declared bounds
    data_dependent_outputs: bool = False


_HOOKS: list[CustomOpExportHooks] = []
# op overload -> ONNX dynamo translation
_ONNX_TRANSLATIONS: dict[Any, Callable[..., Any]] = {}


def register_export_hooks(
    *,
    op_name: str,
    detect_in_module: DetectInModuleHook,
    supported_backends: frozenset[str],
    unsupported_message: UnsupportedMessageHook,
    pre_compile: PreCompileHook | None = None,
    onnx_op: tuple[str, str] | None = None,
    onnx_library: Callable[[], Any] | None = None,
    load_torch_runtime: Callable[[], Any] | None = None,
    data_dependent_outputs: bool = False,
) -> None:
    """Register export hooks for a custom op (typically at import time)."""
    _HOOKS.append(
        CustomOpExportHooks(
            op_name=op_name,
            detect_in_module=detect_in_module,
            supported_backends=supported_backends,
            unsupported_message=unsupported_message,
            pre_compile=pre_compile,
            onnx_op=onnx_op,
            onnx_library=onnx_library,
            load_torch_runtime=load_torch_runtime,
            data_dependent_outputs=data_dependent_outputs,
        )
    )


def prepare_and_validate(module: "torch.nn.Module | None", backend: str) -> None:
    """Validate backend support, then run any registered ``pre_compile`` hooks.

    Called from ``leapp_node.compile_model`` before ``export_backend.compile``.
    Raises ``NotImplementedError`` when the module contains a registered custom op
    that does not support the chosen ``export_with`` backend.
    """
    if module is None:
        return
    active = [hooks for hooks in _HOOKS if hooks.detect_in_module(module)]
    for hooks in active:
        if backend not in hooks.supported_backends:
            raise NotImplementedError(hooks.unsupported_message(backend))
    for hooks in active:
        if hooks.pre_compile is not None:
            hooks.pre_compile(module, backend)


def register_onnx_translation(op: Any, translation: Callable[..., Any]) -> None:
    """Lower ``op`` with ``translation`` in every ``torch.onnx.export`` call."""
    if not _ONNX_TRANSLATIONS:
        _patch_torch_onnx_export()
    _ONNX_TRANSLATIONS[op] = translation


def _patch_torch_onnx_export() -> None:
    """Merge LEAPP custom ONNX lowerings into every ``torch.onnx.export`` call."""
    import torch

    original_export = torch.onnx.export

    @functools.wraps(original_export)
    def export_with_leapp_custom_ops(*args, custom_translation_table=None, **kwargs):
        merged = dict(_ONNX_TRANSLATIONS)
        if custom_translation_table:
            merged.update(custom_translation_table)
        return original_export(
            *args,
            custom_translation_table=merged or None,
            **kwargs,
        )

    torch.onnx.export = export_with_leapp_custom_ops


def has_data_dependent_outputs(module: "torch.nn.Module | None") -> bool:
    """Whether ``module`` uses a custom op whose output sizes depend on values."""
    return module is not None and any(
        hooks.data_dependent_outputs and hooks.detect_in_module(module)
        for hooks in _HOOKS
    )


def setup_onnx_runtimes(
    session_options: "onnxruntime.SessionOptions", model: "onnx.ModelProto"
) -> None:
    """Register the ORT library of each custom op used in ``model``."""
    for hooks in _HOOKS:
        if hooks.onnx_library and _onnx_graph_uses(model.graph, hooks.onnx_op):
            session_options.register_custom_ops_library(str(hooks.onnx_library()))


def setup_torch_runtimes(module: "torch.nn.Module") -> None:
    """Load the native Torch kernels of each custom op used in ``module``."""
    for hooks in _HOOKS:
        if hooks.load_torch_runtime and hooks.detect_in_module(module):
            hooks.load_torch_runtime()


def setup_torch_runtimes_for_aoti_package(model_path: str) -> None:
    """Load native Torch kernels for custom ops referenced in an AOTI ``.pt2`` archive."""
    relevant = [hooks for hooks in _HOOKS if hooks.load_torch_runtime]
    if not relevant:
        return
    needles = [(hooks, hooks.op_name.encode("utf-8")) for hooks in relevant]
    found: set[str] = set()
    with zipfile.ZipFile(model_path) as archive:
        for member in archive.namelist():
            if not member.endswith((".cpp", ".so")):
                continue
            payload = archive.read(member)
            for hooks, needle in needles:
                if hooks.op_name not in found and needle in payload:
                    found.add(hooks.op_name)
    for hooks in relevant:
        if hooks.op_name in found:
            hooks.load_torch_runtime()


def _onnx_graph_uses(graph: "onnx.GraphProto", op: tuple[str, str]) -> bool:
    """Search the main graph and graph attributes for a ``(domain, op_type)`` node."""
    for node in graph.node:
        if (node.domain, node.op_type) == op:
            return True
        for attribute in node.attribute:
            if attribute.HasField("g") and _onnx_graph_uses(attribute.g, op):
                return True
            if any(_onnx_graph_uses(child, op) for child in attribute.graphs):
                return True
    return False
