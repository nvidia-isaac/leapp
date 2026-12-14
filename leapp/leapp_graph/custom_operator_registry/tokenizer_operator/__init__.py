# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Registration of the ``leapp_text::tokenize`` custom operator.

Implementation is split as for ``warp_operator``:
- ``schema.py`` — op identity and ONNX domain
- ``capture.py`` — checks that a Hugging Face call matches the native operator
- ``fx.py`` — fake kernel, lazy runtime loading, and FX replay
- ``onnx.py`` — dynamo ONNX lowering to ``com.leapp.text::HfTokenizerUtf8``
"""

import torch

from ..registry import register_export_hooks, register_onnx_translation
from .capture import call_stock, validate_options, validate_tokenizer
from .fx import (
    TokenizerCall,
    keep_lazy_tokenizer,
    load_runtime,
    tokenize,
    tokenize_fake,
)
from .onnx import onnx_translation
from .schema import ONNX_DOMAIN, ONNX_OP_TYPE, QUALIFIED_NAME, SCHEMA


def module_uses_tokenizer(module):
    if module is None:
        return False
    operation = getattr(torch.ops.leapp_text, "tokenize", None)
    for submodule in module.modules():
        if isinstance(submodule, TokenizerCall):
            return True
        graph = getattr(submodule, "graph", None)
        if graph is not None and any(
            node.op == "call_function"
            and (
                node.target is tokenize
                or (
                    operation is not None
                    and node.target in (operation, operation.default)
                )
            )
            for node in graph.nodes
        ):
            return True
    return False


def _unsupported_message(backend):
    return (
        f"export_with='{backend}' cannot export the native tokenizer "
        f"({ONNX_DOMAIN}::{ONNX_OP_TYPE}). Use export_with='onnx' or 'pt2'."
    )


def _onnx_library():
    from leapp.text_runtime import resolve_library

    return resolve_library("onnx")


def _register():
    """Register graph/schema support without requiring a native runtime."""
    # The native library also defines the schema when loaded without LEAPP first.
    if not hasattr(torch.ops.leapp_text, "tokenize"):
        torch.library.define(QUALIFIED_NAME, SCHEMA)
    torch.library.register_fake(QUALIFIED_NAME, tokenize_fake)
    register_onnx_translation(torch.ops.leapp_text.tokenize.default, onnx_translation)
    register_export_hooks(
        op_name=QUALIFIED_NAME,
        detect_in_module=module_uses_tokenizer,
        supported_backends=frozenset({"onnx-dynamo", "exported-program", "aoti"}),
        unsupported_message=_unsupported_message,
        onnx_op=(ONNX_DOMAIN, ONNX_OP_TYPE),
        onnx_library=_onnx_library,
        load_torch_runtime=load_runtime,
        data_dependent_outputs=True,
    )


_register()

__all__ = [
    "ONNX_DOMAIN",
    "ONNX_OP_TYPE",
    "QUALIFIED_NAME",
    "TokenizerCall",
    "call_stock",
    "keep_lazy_tokenizer",
    "load_runtime",
    "module_uses_tokenizer",
    "tokenize",
    "validate_options",
    "validate_tokenizer",
]
