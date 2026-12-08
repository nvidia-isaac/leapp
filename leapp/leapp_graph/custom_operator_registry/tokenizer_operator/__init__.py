# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Hugging Face fast tokenizers and dispatch the native Torch operator."""

import functools
import gc
import sys

import torch
from torch._subclasses.fake_tensor import FakeTensor

from leapp.leapp_graph.datatypes.primitives.traced_string import StringCaptureError
from leapp.leapp_graph.datatypes.primitives.utf8 import text


ONNX_DOMAIN = "com.leapp.text"
ONNX_OP_TYPE = "HfTokenizerUtf8"
# Code outside Transformers that a stock call runs: the standard library, tensor
# conversion for return_tensors="pt"/"np", and LEAPP's own patched methods.
_LIBRARIES = {"leapp", "numpy", "torch"}
# Handlers and hooks these modules call observe the call; they cannot change it.
_OBSERVERS = {"logging", "warnings"}
# Transformers 4 overrides in these official models only reject pretokenized
# input, which capture never passes. Other model overrides can transform text in
# Python, even in official models such as CPM and Code Llama.
_REVIEWED_MODELS = (
    "bart",
    "blenderbot",
    "bloom",
    "codegen",
    "cohere",
    "deberta",
    "gpt2",
    "led",
    "longformer",
    "mvp",
    "roberta",
    "whisper",
)
_REVIEWED_FUNCTIONS = ("_encode_plus", "_batch_encode_plus")


def tokenize(data, lengths, configuration, special=True):
    if not isinstance(data, FakeTensor):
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


@functools.lru_cache(maxsize=1)
def register_operator():
    """Register graph/schema support without requiring a native runtime."""
    # The native library also defines the schema when loaded without LEAPP first.
    if not hasattr(torch.ops.leapp_text, "tokenize"):
        torch.library.define(
            "leapp_text::tokenize",
            "(Tensor data, Tensor lengths, str configuration, bool special=True) -> (Tensor, Tensor, Tensor)",
        )

    @torch.library.register_fake("leapp_text::tokenize")
    def fake(data, lengths, configuration, special=True):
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

    from ..warp_operator.onnx import _GLOBAL_ONNX_TRANSLATIONS, _patch_torch_onnx_export
    from .onnx import onnx_translation

    _GLOBAL_ONNX_TRANSLATIONS[torch.ops.leapp_text.tokenize.default] = onnx_translation
    _patch_torch_onnx_export()
    return torch.ops.leapp_text.tokenize.default


@functools.lru_cache(maxsize=1)
def load_runtime():
    """Load the native CPU and CUDA kernels used by eager FX and PT2 replay."""
    from leapp.text_runtime import resolve_library

    operation = register_operator()
    torch.ops.load_library(str(resolve_library("pt2")))
    return operation


def validate_tokenizer(tokenizer):
    try:
        from transformers import PreTrainedTokenizerFast
    except ImportError as error:
        raise StringCaptureError(
            "Install Transformers to capture an HF tokenizer"
        ) from error

    if not isinstance(tokenizer, PreTrainedTokenizerFast):
        raise StringCaptureError(
            "Native string resources require a Hugging Face fast tokenizer; "
            "slow/Python tokenizers require an explicit adapter"
        )
    if getattr(tokenizer, "_in_target_context_manager", False):
        raise StringCaptureError(
            "Target-mode tokenization requires an explicit adapter"
        )
    if tokenizer.split_special_tokens:
        raise StringCaptureError(
            "Native tokenizer export requires split_special_tokens=False"
        )
    if set(tokenizer.model_input_names) - {
        "input_ids",
        "attention_mask",
        "token_type_ids",
    }:
        raise StringCaptureError(
            "Native tokenizer export only supports input_ids, attention_mask and token_type_ids"
        )


def call_stock(method, tokenizer, args, kwargs):
    """Run one HF tokenizer call, rejecting Python code outside the stock fast path.

    The native operator replays the Rust backend JSON with the call options.
    Model or application Python code that runs during the call can change text
    or outputs in ways that JSON does not record. Check where the code that
    actually runs is defined instead of naming private hooks, which Transformers
    renames between releases; a renamed hook cannot hide an override.
    """
    from transformers import (
        BatchEncoding,
        PreTrainedTokenizerBase,
        PreTrainedTokenizerFast,
    )

    # Resolve the generic tokenizer modules from public classes.
    generic = {
        cls.__module__
        for cls in (PreTrainedTokenizerBase, PreTrainedTokenizerFast, BatchEncoding)
    }
    outer = sys._getframe()
    foreign = []

    def module(frame):
        return frame.f_globals.get("__name__") or ""

    def profile(frame, event, arg):
        if event != "call" or foreign:
            return
        name = module(frame)
        package = name.partition(".")[0]
        if (
            name in generic
            or name == "transformers.utils"
            or name.startswith("transformers.utils.")
            or package in _LIBRARIES
            or package in sys.stdlib_module_names
        ):
            return
        code = frame.f_code
        if code.co_name in _REVIEWED_FUNCTIONS and any(
            name == f"transformers.models.{model}.tokenization_{model}_fast"
            for model in _REVIEWED_MODELS
        ):
            return
        caller = frame.f_back
        while caller is not None and caller is not outer:
            if module(caller).partition(".")[0] in _OBSERVERS:
                return
            caller = caller.f_back
        # Code objects keep their defining module even under functools.wraps.
        foreign.append(f"{name}.{getattr(code, 'co_qualname', code.co_name)}")

    # Finalizers of unrelated objects would otherwise appear as foreign code.
    collecting = gc.isenabled()
    gc.disable()
    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        result = method(tokenizer, *args, **kwargs)
    finally:
        sys.setprofile(previous)
        if collecting:
            gc.enable()
    if foreign:
        raise StringCaptureError(
            f"Tokenizer call runs Python code outside the Hugging Face fast path "
            f"({foreign[0]}); supply an explicit adapter"
        )
    return result


def validate_options(options):
    """Validate supported call options and return the special-token policy."""
    options = dict(options)
    tensors = options.pop("return_tensors", None)
    special = options.pop("add_special_tokens", True)
    for key in ("return_attention_mask", "return_token_type_ids"):
        enabled = options.pop(key, None)
        if enabled is not None and type(enabled) is not bool:
            raise StringCaptureError(
                f"Tokenizer {key} must be a constant boolean or None"
            )
    for key in (
        "is_split_into_words",
        "return_overflowing_tokens",
        "return_special_tokens_mask",
        "return_offsets_mapping",
        "return_length",
        "split_special_tokens",
    ):
        if options.pop(key, False) is not False:
            raise StringCaptureError(
                f"Tokenizer option {key}=True requires an additional lowering"
            )
    options.pop("verbose", True)
    if tensors not in ("pt", "np") or type(special) is not bool:
        raise StringCaptureError(
            "Tokenizer requires return_tensors='pt'/'np' and add_special_tokens=bool"
        )
    if options.keys() - {
        "padding",
        "truncation",
        "max_length",
        "stride",
        "pad_to_multiple_of",
        "padding_side",
    }:
        raise StringCaptureError(f"Unsupported tokenizer options: {sorted(options)}")

    return special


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
        register_operator()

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


def onnx_graph_uses_tokenizer(graph) -> bool:
    """Detect the tokenizer op in the main graph and graph attributes."""
    for node in graph.node:
        if (node.domain, node.op_type) == (ONNX_DOMAIN, ONNX_OP_TYPE):
            return True
        for attribute in node.attribute:
            if attribute.HasField("g") and onnx_graph_uses_tokenizer(attribute.g):
                return True
            if any(onnx_graph_uses_tokenizer(child) for child in attribute.graphs):
                return True
    return False
