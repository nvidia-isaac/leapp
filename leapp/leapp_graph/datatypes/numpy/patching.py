#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Deferred patches for numpy functions used during LEAPP tracing."""

import functools

from ..primitives.traced_int import find_recording_int

import numpy as np
import torch

from leapp.utils.logging import _get_logger
from .._attribute_patching import AttributePatchRegistry
from leapp.utils.shape_values import trace_numpy_factory
from ..traced_data import TracedData
from .aten_adapter import _failed_numpy_capture
from .traced_np_array import TracedNpArray, _torch_dtype_for


def _nested_array(original, data, args, kwargs):
    """Record rectangular numeric construction without converting leaves to lists."""
    active = []
    TracedData._map_structure(
        data,
        lambda x: active.append(x) if isinstance(x, TracedData) and x.is_tracing else x,
    )
    if not active:
        return original(TracedData.unwrap_traced_data(data), *args, **kwargs)
    source = active[0]
    source.validate_status((data,), kwargs)
    # NumPy owns constructor validation, promotion, and eager allocation/layout.
    result = original(TracedData.unwrap_traced_data(data), *args, **kwargs)
    dtype = _torch_dtype_for(result.dtype)
    tracer = source._context.tracer
    if dtype is None:
        message = (
            f"NumPy {original.__name__}: unsupported constructor dtype {result.dtype}"
        )
        _get_logger().error(message)
        proxy = tracer.create_proxy(
            "call_function",
            _failed_numpy_capture,
            (message, *(x.proxy for x in active)),
            {},
        )
        proxy.node.meta["leapp_capture_error"] = message
    else:

        def stack(value):
            if isinstance(value, (list, tuple)) and value:
                children = [stack(x) for x in value]
                return tracer.create_proxy(
                    "call_function", torch.stack, (tuple(x[0] for x in children),), {}
                ), children[0][1] + 1
            if isinstance(value, TracedData) and value.is_tracing:
                return tracer.create_proxy(
                    "call_method", "to", (value.proxy,), {"dtype": dtype}
                ), value.data.ndim
            value = TracedData.unwrap_traced_data(value)
            constant = torch.from_numpy(np.array(value, dtype=result.dtype, copy=True))
            return constant, constant.ndim

        proxy, ndim = stack(data)
        for _ in range(result.ndim - ndim):
            proxy = tracer.create_proxy("call_method", "unsqueeze", (proxy, 0), {})
    return TracedNpArray(result, source._name, source._context, proxy)


class NumpyPatchBackend:
    """Apply and restore numpy conversion patches for a tracing session."""

    _FUNCTIONS = [
        (np, "array"),
        (np, "asarray"),
    ]

    def __init__(self) -> None:
        self._patches = AttributePatchRegistry()
        self._installed = False

    @property
    def installed(self) -> bool:
        return self._installed

    def install(self) -> None:
        if self._installed:
            return
        try:
            for module, name in self._FUNCTIONS:
                original = getattr(module, name)
                # np.array copies by default; np.asarray copies only when needed.
                patched = self._create_patch(
                    original,
                    copy_default=True if name == "array" else None,
                )
                self._patches.install(module, name, original, patched)
            for name in ("zeros", "ones", "full", "arange"):
                original = getattr(np, name)
                self._patches.install(np, name, original, self._shape_patch(original))
        except Exception:
            self._patches.restore()
            raise
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
            return
        self._patches.restore()
        self._installed = False

    @staticmethod
    def _create_patch(original_func, *, copy_default):
        """Create a patched numpy array function that preserves tracing."""

        @functools.wraps(original_func)
        def patched(data, *args, **kwargs):
            from leapp.leapp_graph.datatypes import is_traced_type

            if isinstance(data, (list, tuple)):
                return _nested_array(original_func, data, args, kwargs)
            if not is_traced_type(data):
                return original_func(data, *args, **kwargs)

            # dtype is the only positional argument np.array and np.asarray share.
            dtype = args[0] if args else kwargs.get("dtype")
            result = data.__array__(dtype=dtype, copy=kwargs.get("copy", copy_default))
            if copy_default is True and "ndmin" in kwargs:
                # Let NumPy validate the rank and determine the shape without
                # making another data copy. Only np.array accepts ndmin.
                shape = original_func(
                    result.view(np.ndarray), copy=False, ndmin=kwargs["ndmin"]
                ).shape
                if shape != result.shape:
                    result = result.reshape(shape)
            return result

        return patched

    @staticmethod
    def _shape_patch(original):
        @functools.wraps(original)
        def patched(*args, **kwargs):
            if (shape := find_recording_int((args, kwargs))) is not None:
                return trace_numpy_factory(original, args, kwargs, shape=shape)
            return original(*args, **kwargs)

        return patched
