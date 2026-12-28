#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Deferred patches for Torch conversions and indexing during LEAPP tracing."""

import functools
import operator
import threading
from contextlib import ExitStack

from ..primitives.traced_int import find_recording_int
from ..primitives.traced_scalar import TracedScalar, find_recording_scalar, graph_sizes

import torch
from torch.overrides import (
    TorchFunctionMode,
    _get_current_function_mode,
    _pop_mode_temporarily,
)

from leapp.utils.dtype import dtype_to_name

from .._attribute_patching import AttributePatchRegistry
from ..proxy import conversion_proxy
from leapp.utils.shape_contracts import has_variable_inputs
from leapp.utils.shape_values import suppress_dynamic_shape_tracing, trace_tensor_call


# Tensor methods consume Python number subclasses before their reflected
# operators run. Use the corresponding operators in FX for plain tensors.
_TENSOR_ARITHMETIC = {
    getattr(owner, name): getattr(torch, name)
    for name in (
        "add",
        "sub",
        "mul",
        "div",
        "pow",
        "remainder",
        "floor_divide",
    )
    for owner in (torch, torch.Tensor)
}
_TENSOR_ARITHMETIC.update(
    {
        # Torch 2.7 ONNX requires the canonical div overload.
        torch.true_divide: torch.div,
        torch.Tensor.true_divide: torch.div,
        torch.Tensor.__pow__: torch.pow,
        torch.Tensor.__floordiv__: operator.floordiv,
    }
)
_REFLECTED_ARITHMETIC = {
    torch.Tensor.__rsub__: operator.sub,
    torch.Tensor.__rdiv__: operator.truediv,
    torch.Tensor.__rpow__: torch.pow,
    torch.Tensor.__rmod__: operator.mod,
    torch.Tensor.__rfloordiv__: operator.floordiv,
}


def _trace_arithmetic(operation, args, scalar):
    if not scalar.is_recording:
        return operation(*graph_sizes(args))
    return trace_tensor_call(operation, args, {}, scalar=scalar)


class TorchPatchBackend:
    """Apply and restore Torch boundary patches for a tracing session."""

    _FUNCTIONS = [
        (torch, "from_numpy"),
        (torch, "as_tensor"),
        (torch, "tensor"),
    ]

    # Called without a traced tensor, so ``__torch_function__`` never sees
    # their size arguments. Random and uninitialized factories are excluded:
    # recording them would replace the captured values.
    _SHAPE_FUNCTIONS = (
        "zeros",
        "ones",
        "full",
        "arange",
        "eye",
    )
    # torch.export cannot take a traced step count. A variable node records it
    # so that the export fails; a static node keeps the captured count.
    _VARIABLE_NODE_SHAPE_FUNCTIONS = ("linspace", "logspace")

    def __init__(self) -> None:
        self._patches = AttributePatchRegistry()
        self._indexing = None

    @property
    def installed(self) -> bool:
        return self._indexing is not None

    def install(self) -> None:
        if self.installed:
            self._check_indexing_thread()
            return
        try:
            for module, name in self._FUNCTIONS:
                original = getattr(module, name)
                patched = self._create_patch(original)
                self._patches.install(module, name, original, patched)
            for name in self._SHAPE_FUNCTIONS + self._VARIABLE_NODE_SHAPE_FUNCTIONS:
                original = getattr(torch, name)
                patched = self._shape_patch(
                    original, name in self._VARIABLE_NODE_SHAPE_FUNCTIONS
                )
                self._patches.install(torch, name, original, patched)
            self._jit_enabled = bool(torch.jit._state._enabled)
            self._indexing = self._IndexingMode().__enter__()
            torch.jit._state.disable()
        except BaseException:
            if self.installed:
                self.uninstall()
            else:
                self._patches.restore()
            raise

    def uninstall(self) -> None:
        if not self.installed:
            return
        self._check_indexing_thread()
        try:
            # Callers can enter their own observers after start(). Remove only
            # ours, then restore every observer above it in its original order.
            with ExitStack() as stack:
                while _get_current_function_mode() is not self._indexing:
                    stack.enter_context(_pop_mode_temporarily())
                self._indexing.__exit__(None, None, None)
        finally:
            self._indexing = None
            self._patches.restore()
            if self._jit_enabled:
                torch.jit._state.enable()

    def _check_indexing_thread(self):
        if self._indexing.owner is not threading.current_thread():
            raise RuntimeError(
                "Torch indexing capture must run in the same Python thread "
                "as TorchPatchBackend.install()."
            )

    class _IndexingMode(TorchFunctionMode):
        """Observe plain tensor indexing and arithmetic with traced scalars."""

        def __init__(self):
            super().__init__()
            self.owner = threading.current_thread()

        def __torch_function__(self, function, types, args=(), kwargs=None):
            if len(args) == 2 and not kwargs:
                tensor, scalar = args if type(args[0]) is torch.Tensor else args[::-1]
                if type(tensor) is torch.Tensor and isinstance(scalar, TracedScalar):
                    if function in _REFLECTED_ARITHMETIC:
                        return _trace_arithmetic(
                            _REFLECTED_ARITHMETIC[function], args[::-1], scalar
                        )
                    if function in _TENSOR_ARITHMETIC:
                        return _trace_arithmetic(
                            _TENSOR_ARITHMETIC[function], args, scalar
                        )
            result = function(*args, **(kwargs or {}))
            if function is not torch.Tensor.__getitem__:
                return result

            # Remember basic slice views even when inference tensors lack a _base.
            target, key = args
            if (
                type(target) is torch.Tensor
                and type(result) is torch.Tensor
                and result.ndim == target.ndim
            ):
                items = key if isinstance(key, tuple) else (key,)
                if all(
                    item is Ellipsis
                    or (
                        isinstance(item, slice)
                        and all(
                            bound is None or type(bound) is int
                            for bound in (item.start, item.stop, item.step)
                        )
                    )
                    for item in items
                ):
                    parent = getattr(target, "_leapp_plain_view_parent", None)
                    if parent is None:
                        parent = target._base
                        if parent is None:
                            parent = target
                        # Raw views of captured tensors keep the alias guard.
                        if type(parent) is not torch.Tensor:
                            return result
                    # This is an observed basic view, never a pointer-based guess.
                    result._leapp_plain_view_parent = parent
            return result

    @staticmethod
    def _create_patch(original_func):
        """Create a patched version of a torch function that preserves tracing."""

        @functools.wraps(original_func)
        @suppress_dynamic_shape_tracing
        def patched(data, *args, **kwargs):
            from leapp.leapp_graph.datatypes import (
                TracedData,
                TracedTensor,
                as_traced,
                is_traced_type,
            )

            # A tensor built from traced scalars, e.g. torch.tensor(x.shape),
            # must read them at run time, so the call itself is recorded.
            size = find_recording_scalar(data)
            if size is not None and size.validate_status((data,)):
                result = original_func(
                    TracedData.unwrap_traced_data(data), *args, **kwargs
                )
                proxy = _record_tensor_from_scalars(
                    size.context_obj.tracer, data, result.dtype, result.device
                )
                traced = TracedTensor(
                    result, TracedData._name_from_proxy(proxy), size.context_obj, proxy
                )
                # Only integers can later serve as sizes.
                traced._data_dependent_shape = find_recording_int(data) is not None
                return traced
            # An integer that no longer records is a plain value, unless it is
            # a size of a finished variable node, which is rejected.
            data = graph_sizes(data)

            is_traced = is_traced_type(data)

            if is_traced:
                name, context = data.name, data.context_obj
                raw_data = data.native
            else:
                raw_data = data

            result = original_func(raw_data, *args, **kwargs)

            if is_traced:
                if result is raw_data:
                    return data
                if data.is_tracing and data.get_dtype_name() != dtype_to_name(
                    result.dtype
                ):
                    proxy = context.tracer.create_proxy(
                        "call_method", "to", (data.proxy,), {"dtype": result.dtype}
                    )
                else:
                    proxy = conversion_proxy(data, result)
                if isinstance(data, TracedTensor):
                    result = data._new(result, proxy, name=name)
                else:
                    result = as_traced(result, name, context, proxy)
                # A conversion that keeps shape and dtype presents the same
                # data, so it also presents the source's boundary identity.
                if (
                    tuple(result.shape) == tuple(data.shape)
                    and result.get_dtype_name() == data.get_dtype_name()
                ):
                    return data.preserve_port(result)

            return result

        return patched

    @staticmethod
    def _shape_patch(original, variable_node_only=False):
        @functools.wraps(original)
        def patched(*args, **kwargs):
            shape = find_recording_scalar((args, kwargs))
            if shape is not None and (
                not variable_node_only or has_variable_inputs(shape.context_obj)
            ):
                from .traced_tensor import TracedTensor

                result = trace_tensor_call(original, args, kwargs, scalar=shape)
                TracedTensor._mark_data_dependent_shape(result)
                return result
            # Rejects a size of a finished variable node.
            args, kwargs = graph_sizes((args, kwargs))
            return original(*args, **kwargs)

        return patched


def _record_tensor_from_scalars(tracer, data, dtype, device):
    """Record ``torch.tensor(data)`` for nested traced scalars.

    Exporters that trace the FX graph (TorchScript) keep ``torch.tensor`` of
    traced scalars as a constant, but they do trace ``scalar_tensor`` and
    ``stack``; the tensor is rebuilt from those.
    """
    from leapp.leapp_graph.datatypes.primitives.traced_scalar import graph_value

    if isinstance(data, (list, tuple)):
        items = [
            _record_tensor_from_scalars(tracer, item, dtype, device) for item in data
        ]
        return tracer.create_proxy("call_function", torch.stack, (items,), {})
    return tracer.create_proxy(
        "call_function",
        torch.scalar_tensor,
        (graph_value(data),),
        {"dtype": dtype, "device": device},
    )
