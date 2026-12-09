# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fake kernel, lazy runtime loading, and FX replay for the native tokenizer."""

import functools

import torch
from torch._subclasses.fake_tensor import FakeTensor

from leapp.leapp_graph.datatypes.primitives.traced_string import StringCaptureError
from leapp.leapp_graph.datatypes.primitives.utf8 import text

from .capture import validate_options


@functools.lru_cache(maxsize=1)
def load_runtime():
    """Load the native CPU and CUDA kernels used by eager FX and PT2 replay."""
    from leapp.text_runtime import resolve_library

    torch.ops.load_library(str(resolve_library("pt2")))
    return torch.ops.leapp_text.tokenize.default


def tokenize(data, lengths, configuration, special=True):
    # Tracing needs only the registered schema and fake kernel, not the library.
    if not isinstance(data, FakeTensor) and not torch.compiler.is_compiling():
        load_runtime()
    return torch.ops.leapp_text.tokenize.default(data, lengths, configuration, special)


def keep_lazy_tokenizer(graph):
    """Restore lazy loading when mutation normalization inlines the tokenizer."""
    operation = getattr(torch.ops.leapp_text, "tokenize", None)
    if operation is not None:
        for node in graph.nodes:
            if node.op == "call_function" and node.target in (
                operation,
                operation.default,
            ):
                node.target = tokenize


def tokenize_fake(data, lengths, configuration, special=True):
    torch._check(data.dtype == torch.uint8)
    torch._check(lengths.dtype == torch.int64)
    torch._check(data.device == lengths.device)
    torch._check(data.dim() == 2)
    torch._check(lengths.dim() == 1)
    torch._check(data.shape[0] == lengths.shape[0])
    torch._check(data.shape[0] > 0)
    torch._check(data.shape[1] > 0)
    width = torch.library.get_ctx().new_dynamic_size(min=0)
    return tuple(
        data.new_empty((data.shape[0], width), dtype=torch.int64) for _ in range(3)
    )


class TokenizerCall(torch.nn.Module):
    def __init__(self, configuration, names, keywords):
        super().__init__()
        options = {}
        for key, value in keywords.items():
            if key == "text":
                continue
            if type(value) not in (str, int, bool, type(None)):
                raise StringCaptureError(f"Tokenizer option {key} must be constant")
            if (
                key in ("text_pair", "text_target", "text_pair_target")
                and value is None
            ):
                continue
            options[key] = value
        self.configuration = configuration
        self.special = validate_options(options)
        self.outputs = tuple(names)

    def forward(self, *args, **kwargs):
        if len(args) == 2 and args[1] is None:
            args = args[:1]
        if len(args) == 1 and "text" not in kwargs:
            value = args[0]
        elif not args and "text" in kwargs:
            value = kwargs["text"]
        else:
            raise StringCaptureError(
                "Tokenizer requires one text argument and no text pair"
            )
        value = text(value)
        results = tokenize(value.data, value.lengths, self.configuration, self.special)
        return {
            name: result
            for name, result in zip(
                ("input_ids", "attention_mask", "token_type_ids"), results
            )
            if name in self.outputs
        }
