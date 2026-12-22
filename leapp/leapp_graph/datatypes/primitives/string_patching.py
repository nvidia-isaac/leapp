# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Intercept string operations during capture and record their tensor lowerings.

Only ordinary descriptors are replaced. Operators need traced value methods;
changing a type dictionary does not update CPython's special-method slots.
"""

from enum import Enum, IntEnum, IntFlag
import ctypes
import functools
import gc
import json
import operator
import re
import sys
import threading
import types

import numpy as np
import torch

from leapp.export_manager import ExportManager
from leapp.leapp_graph.custom_operator_registry import tokenizer_operator
from leapp.leapp_graph.datatypes import TracedData, as_traced
from leapp.leapp_graph.datatypes._attribute_patching import AttributePatchRegistry
from leapp.leapp_graph.datatypes.patching import _create_user_patch
from leapp.utils.logging import _get_logger

from .json_encoding import JsonEncode
from .traced_string import ACTIVE, BUSY, StringCaptureError, TracedString
from .utf8 import ByteTranslation, TextOperations, compose_replacements, unsupported


def plain(value):
    return TracedData._map_structure(
        value,
        lambda item: (
            item.native
            if isinstance(item, TracedData)
            else plain(item._value)
            if isinstance(item, UnloweredValue)
            else item
        ),
    )


class UnloweredValue:
    """Retain unsupported results until pruning; reject Python control/conversions."""

    def __init__(self, value, capture, proxy):
        self._value, self.capture, self.proxy = value, capture, proxy
        self.capture_token = capture.token

    _control = TracedString._control
    __bool__ = __len__ = __iter__ = __contains__ = _control
    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _control
    __int__ = __float__ = __index__ = __str__ = __repr__ = __format__ = _control
    __hash__ = __getattr__ = _control

    def __getitem__(self, key):
        capture = self.capture
        if ACTIVE.get() is not capture:
            raise StringCaptureError("Declare a new input before reusing captured text")
        proxy = reference(capture, self)
        return wrap(
            capture,
            self._value[plain(key)],
            record(
                capture.node,
                "call_function",
                operator.getitem,
                (proxy, arguments(capture, key)),
                {},
            ),
        )


def reference(capture, value):
    if isinstance(value, (TracedString, UnloweredValue)):
        if value.capture is not capture or value.capture_token is not capture.token:
            raise StringCaptureError("Text belongs to another capture")
        return value.proxy
    node = capture.node
    if (
        isinstance(value, TracedData)
        and value.context_obj is node
        and node.is_tracing
        and value.proxy is not None
    ):
        return value.proxy
    return None


def observes(capture, value):
    found = False

    def visit(item):
        nonlocal found
        found |= reference(capture, item) is not None
        return item

    TracedData._map_structure(value, visit)
    return found


def arguments(capture, value):
    def convert(item):
        proxy = reference(capture, item)
        if proxy is not None:
            return proxy
        if isinstance(item, (IntEnum, IntFlag)):
            return int(item)
        if isinstance(item, str) and isinstance(item, Enum):
            return str.__str__(item)
        if type(item) in (str, int, bool, type(None)):
            return item
        raise StringCaptureError(
            f"Untraced value in string capture: {type(item).__name__}"
        )

    return TracedData._map_structure(value, convert)


def record(node, operation, target, args, kwargs):
    node.check_capture_thread()
    return node.tracer.create_proxy(operation, target, args, kwargs)


def wrap(capture, value, proxy):
    node = capture.node
    if type(value) is str:
        return TracedString(value, capture, proxy)
    if isinstance(value, dict) or hasattr(value, "items"):
        return {
            key: wrap(
                capture,
                item,
                record(node, "call_function", operator.getitem, (proxy, key), {}),
            )
            for key, item in value.items()
        }
    if isinstance(value, (torch.Tensor, np.ndarray)):
        value = as_traced(
            value, proxy.node.name, node, proxy if node.is_tracing else None
        )
        value._data_dependent_shape = True
        return value
    return UnloweredValue(value, capture, proxy)


def _is_byte_replacement(node):
    if node.op != "call_module" or node.target != "_leapp_text" or node.kwargs:
        return False
    if node.args[0] != "replace" or len(node.args) not in (4, 5):
        return False
    _, receiver, old, new, *count = node.args
    return (
        isinstance(receiver, torch.fx.Node)
        and type(old) is str
        and len(old) == 1
        and old.isascii()
        and type(new) is str
        and (not count or (type(count[0]) is int and count[0] < 0))
    )


def fuse_replacements(graph, root):
    """Lower each consumed replacement chain relative to its original input."""
    # Visit consumers first. Bypassed calls disappear unless another consumer
    # still needs that prefix, in which case it gets its own translation.
    for tail in reversed(graph.nodes):
        if not _is_byte_replacement(tail):
            continue
        if not tail.users:
            graph.erase_node(tail)
            continue
        rules = []
        source = tail
        while _is_byte_replacement(source):
            rules.append(source.args[2:4])
            source = source.args[1]
        groups = [
            ByteTranslation(rows) for rows in compose_replacements(reversed(rules))
        ]
        target = f"{tail.name}_translation"
        root.add_module(target, torch.nn.Sequential(*reversed(groups)))
        tail.target = target
        tail.args = (source,)


def capture_method(capture, name, implementation, args, kwargs):
    supported = name in {
        "add",
        "join",
        "lower",
        "upper",
        "strip",
        "lstrip",
        "rstrip",
        "replace",
    }
    return capture_call(
        capture,
        name,
        implementation,
        args,
        kwargs,
        factory=(lambda result, keywords: TextOperations()) if supported else None,
        prefix=(name,) if supported else (),
    )


def capture_call(
    capture, name, implementation, args, kwargs, *, factory=None, prefix=()
):
    node = capture.node
    positional, keywords = arguments(capture, (args, kwargs))
    target = "_leapp_text" if prefix else f"_leapp_text_{len(node.graph.nodes)}"
    result = implementation(*plain(args), **plain(kwargs))
    reason = "has no tensor lowering"
    if (
        factory is not None
        and node.is_tracing
        and not hasattr(node.tracer.root, target)
    ):
        # A failed lowering is recorded; pruning or export rejection decides later.
        try:
            node.tracer.root.add_module(target, factory(result, keywords))
        except StringCaptureError as error:
            factory, reason = None, f"cannot be lowered: {error}"
    if factory is None:
        _get_logger().error(f"String call {name!r} {reason}")
        dependencies = []
        TracedData._map_structure(
            (positional, keywords),
            lambda item: (
                dependencies.append(item) if isinstance(item, torch.fx.Proxy) else item
            ),
        )
        target, positional, keywords = unsupported, (name, *dependencies), {}
    else:
        positional = (*prefix, *positional)
    proxy = record(
        node,
        "call_module" if factory else "call_function",
        target,
        positional,
        keywords,
    )
    if factory is None:
        proxy.node.meta["leapp_capture_error"] = f"unsupported call: {name} {reason}"
    return wrap(capture, result, proxy)


def _json_constants(encoder, o):
    # The ordinary argument walk only sees dictionary values. Keys and the
    # options json.dumps stored on its encoder must also be checked for proxies.
    def keys(value):
        if isinstance(value, dict):
            yield from value
            value = value.values()
        elif not isinstance(value, (list, tuple)):
            return
        for item in value:
            yield from keys(item)

    # Custom encoders may store arbitrary, even cyclic, application state.
    options = (
        "skipkeys",
        "ensure_ascii",
        "check_circular",
        "allow_nan",
        "sort_keys",
        "indent",
        "item_separator",
        "key_separator",
    )
    settings = vars(encoder)
    return tuple(settings.get(name) for name in options), tuple(keys(o))


def _capture_json(capture, original, encoder, o):
    encode = functools.partial(original, encoder)
    result = encode(plain(o))
    inputs = []

    # Use a marker absent from the encoded sample, including keys, constants
    # and separators. Numbering the slots preserves identity through sort_keys.
    marker = "@leapp@"
    while marker in result:
        marker += marker

    def slot(item):
        if reference(capture, item) is None:
            return item
        inputs.append(item)
        return f"{marker}{len(inputs) - 1}{marker}"

    template = TracedData._map_structure(o, slot)

    def factory(sample, keywords):
        if type(encoder) is not json.JSONEncoder or "default" in vars(encoder):
            raise StringCaptureError("json.dumps requires the standard JSON encoder")
        if observes(capture, _json_constants(encoder, o)):
            raise StringCaptureError(
                "json.dumps requires constant keys and formatting options"
            )
        if not all(isinstance(item, TracedString) for item in inputs):
            raise StringCaptureError("json.dumps only supports dynamic string values")
        return JsonEncode(encode(template), marker, encoder.ensure_ascii)

    return capture_call(
        capture, "json.dumps", lambda *args: result, tuple(inputs), {}, factory=factory
    )


def _check_worker_arguments(args, kwargs, *, nested):
    """Look for traced operands without rebuilding or recursing into native objects."""
    pending = list(args)
    pending.extend(kwargs.values())
    seen = set()
    while pending:
        item = pending.pop()
        if issubclass(type(item), (TracedData, UnloweredValue)):
            ExportManager.check_capture_thread()
        if nested and type(item) in (list, tuple, dict) and id(item) not in seen:
            seen.add(id(item))
            pending.extend(item)
            if type(item) is dict:
                pending.extend(item.values())


def intercept(original, lower, *, extra_inputs=None):
    # Only these hooks consume containers of text. Ordinary string methods
    # should never walk application objects passed to e.g. str.format().
    nested = (
        getattr(original, "__name__", None)
        in ("join", "startswith", "endswith", "__call__")
        or extra_inputs is not None
    )

    def wrapped(*args, **kwargs):
        if BUSY.get():
            return original(*args, **kwargs)
        if ExportManager._on_other_thread():
            _check_worker_arguments(args, kwargs, nested=nested)
            return original(*args, **kwargs)
        capture = ACTIVE.get()
        if capture is None:
            return original(*args, **kwargs)
        token = BUSY.set(True)
        try:
            if not observes(capture, (args, kwargs)) and (
                extra_inputs is None
                or not observes(capture, extra_inputs(*args, **kwargs))
            ):
                return original(*args, **kwargs)
            return lower(capture, args, kwargs)
        finally:
            BUSY.reset(token)

    return wrapped


_CAPTURE_LOCK = threading.Lock()
# Code shared by every user FunctionPatch wrapper.
_USER_PATCH_CODE = _create_user_patch(None, None).__code__


class _Registry(AttributePatchRegistry):
    @staticmethod
    def _set(owner, name, value):
        if owner not in (str, re.Pattern):
            return setattr(owner, name, value)
        # CPython exposes the dictionary through a read-only mappingproxy.
        # Avoid casting PyTypeObject: its layout changes between versions.
        dictionaries = gc.get_referents(owner.__dict__)
        if len(dictionaries) != 1 or type(dictionaries[0]) is not dict:
            raise RuntimeError("Cannot access CPython's type dictionary")
        dictionaries[0][name] = value
        ctypes.pythonapi.PyType_Modified(ctypes.py_object(owner))


class Patches:
    def __init__(self):
        self._registry = _Registry()
        self._owns_lock = False
        self._active_token = None

    def activate(self, capture):
        if self._active_token is not None:
            raise StringCaptureError("Finish the active string capture first")
        if self._owns_lock:
            try:
                self._refresh_tokenizers()
            except BaseException:
                self.restore()
                raise
        else:
            self.install()
        self._active_token = ACTIVE.set(capture)

    def deactivate(self, capture=None):
        if self._active_token is not None and (
            capture is None or ACTIVE.get() is capture
        ):
            ACTIVE.reset(self._active_token)
            self._active_token = None

    def _replace(self, owner, name, wrapper):
        self._registry.install(owner, name, vars(owner)[name], wrapper)

    def install(self):
        if sys.implementation.name != "cpython":
            raise RuntimeError("String method patching requires CPython")
        if not _CAPTURE_LOCK.acquire(blocking=False):
            raise RuntimeError("Concurrent string capture sessions are unsupported")
        self._owns_lock = True
        try:
            for name, original in tuple(str.__dict__.items()):
                if not name.startswith("_") and isinstance(
                    original, types.MethodDescriptorType
                ):
                    self._replace(str, name, self._method(name, original))
            self._replace(re, "sub", self._function(re.sub, "re.sub"))
            # Patching the compiled methods also covers saved re module functions.
            for name in (
                "sub",
                "subn",
                "match",
                "fullmatch",
                "search",
                "split",
                "findall",
                "finditer",
            ):
                original = getattr(re.Pattern, name)
                self._replace(
                    re.Pattern,
                    name,
                    self._function(original, f"re.Pattern.{name}", bound=True),
                )
            # Hook the encoder, so saved json.dumps references also reach us.
            self._replace(
                json.JSONEncoder,
                "encode",
                self._function(
                    json.JSONEncoder.encode,
                    "json.encoder.JSONEncoder.encode",
                    bound=True,
                ),
            )
            self._refresh_tokenizers()
        except BaseException:
            self.restore()
            raise

    def _refresh_tokenizers(self):
        try:
            from transformers.tokenization_utils_base import PreTrainedTokenizerBase
        except ModuleNotFoundError as error:
            if error.name != "transformers":
                raise
        else:
            # Intercept loaded overrides too: an unsupported wrapper must
            # not bypass discovery and publish constant capture-time IDs.
            pending, seen = [PreTrainedTokenizerBase], set()
            while pending:
                owner = pending.pop()
                if owner in seen:
                    continue
                seen.add(owner)
                pending.extend(owner.__subclasses__())
                if "__call__" in owner.__dict__ and not self._registry.contains(
                    owner, "__call__"
                ):
                    self._replace(owner, "__call__", self._tokenizer(owner.__call__))

    def _method(self, name, original):
        return intercept(
            original,
            lambda capture, args, kwargs: capture_method(
                capture, name, original, args, kwargs
            ),
        )

    def _function(self, original, binding, *, bound=False):
        if getattr(original, "__code__", None) is _USER_PATCH_CODE:

            @functools.wraps(original)
            def checked(*args, **kwargs):
                # Validate string ownership before ordinary FunctionPatch dispatch.
                capture = ACTIVE.get()
                if capture is not None and not BUSY.get():
                    observes(capture, (args, kwargs))
                return original(*args, **kwargs)

            return checked

        if binding == "json.encoder.JSONEncoder.encode":
            intercepted = intercept(
                original,
                lambda capture, args, kwargs: _capture_json(capture, original, *args),
                extra_inputs=_json_constants,
            )

            # Bind keyword calls using JSONEncoder.encode's public signature.
            @functools.wraps(original)
            def encode(self, o):
                return intercepted(self, o)

            return encode

        def lower(capture, args, kwargs):
            if binding in (
                "re.Pattern.match",
                "re.Pattern.fullmatch",
                "re.Pattern.search",
            ):
                # A match result can be tested with "is None" without calling a
                # Python method on the result. Reject at the call boundary.
                capture.error = (
                    f"Input-dependent string control is unsupported: {binding}"
                )
                raise StringCaptureError(capture.error)
            call = original
            if bound:
                call, args = functools.partial(original, args[0]), args[1:]
            return capture_call(capture, binding, call, args, kwargs)

        return intercept(original, lower)

    def _tokenizer(self, original):
        def lower(capture, args, kwargs):
            receiver, args = args[0], args[1:]
            tokenizer_operator.validate_tokenizer(receiver)

            def call(*args, **kwargs):
                return tokenizer_operator.call_stock(original, receiver, args, kwargs)

            def factory(result, keywords):
                # HF has already applied per-call padding/truncation to its backend.
                # Freeze that exact configuration before a later call changes it.
                return tokenizer_operator.TokenizerCall(
                    receiver.backend_tokenizer.to_str(), tuple(result), keywords
                )

            return capture_call(
                capture, "tokenizer", call, args, kwargs, factory=factory
            )

        wrapped = functools.wraps(original)(intercept(original, lower))
        wrapped._leapp_tokenizer_original = original
        return wrapped

    def restore(self):
        self.deactivate()
        self._registry.restore()
        if self._owns_lock:
            self._owns_lock = False
            _CAPTURE_LOCK.release()
