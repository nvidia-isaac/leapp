# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check that a Hugging Face tokenizer call matches the native operator."""

import gc
import sys

from leapp.leapp_graph.datatypes.primitives.traced_string import StringCaptureError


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
