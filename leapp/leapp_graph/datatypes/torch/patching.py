#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Deferred patches for Torch conversions and indexing during LEAPP tracing."""

import functools
import threading
from contextlib import ExitStack

from ..primitives.traced_int import find_recording_int, graph_sizes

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
from leapp.utils.shape_values import suppress_dynamic_shape_tracing, trace_factory


class _IndexingMode(TorchFunctionMode):
    """Observe indexing without changing Tensor's CPython sequence slots."""

    def __init__(self, getitem, setitem):
        super().__init__()
        self.owner_thread_id = threading.get_ident()
        self.handlers = {
            torch.Tensor.__getitem__: getitem,
            torch.Tensor.__setitem__: setitem,
        }

    def __torch_function__(self, function, types, args=(), kwargs=None):
        return self.handlers.get(function, function)(*args, **(kwargs or {}))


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
        self._installed = False
        self._indexing = None

    @property
    def installed(self) -> bool:
        return self._installed

    def install(self) -> None:
        if self._installed:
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
            indexing = _IndexingMode(
                self._create_getitem_patch(torch.Tensor.__getitem__),
                self._create_setitem_patch(torch.Tensor.__setitem__),
            )
            indexing.__enter__()
            self._indexing = indexing
            torch.jit._state.disable()
        except Exception:
            self._patches.restore()
            raise
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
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
            torch.jit._state.enable()
            self._installed = False

    def _check_indexing_thread(self):
        if self._indexing.owner_thread_id != threading.get_ident():
            raise RuntimeError(
                "Torch indexing capture must run in the same Python thread "
                "as TorchPatchBackend.install()."
            )

    @staticmethod
    def _create_getitem_patch(original_func):
        """Retain observed basic-slice lineage, including inference tensors."""

        @functools.wraps(original_func)
        def patched(target, key):
            result = original_func(target, key)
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

        return patched

    @staticmethod
    def _create_setitem_patch(original_func):
        """Route active NumPy boolean indices through Torch assignment dispatch."""

        @functools.wraps(original_func)
        def patched(target, key, value):
            # Datatype imports are deferred to avoid the initialization cycle.
            from leapp.leapp_graph.datatypes import TracedData, TracedNpArray

            def convert(item):
                if (
                    isinstance(item, TracedNpArray)
                    and item.dtype.kind == "b"
                    and item.is_tracing
                    and not item.describes_replaced_graph()
                ):
                    return torch.from_numpy(item)
                return item

            return original_func(target, TracedData._map_structure(key, convert), value)

        return patched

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

            # A tensor built from traced integers, e.g. torch.tensor(x.shape),
            # must read them at run time, so the call itself is recorded.
            size = find_recording_int(data)
            if size is not None and size.validate_status((data,)):
                result = original_func(
                    TracedData.unwrap_traced_data(data), *args, **kwargs
                )
                proxy = _record_tensor_from_ints(
                    size.context_obj.tracer, data, result.dtype, result.device
                )
                traced = TracedTensor(
                    result, TracedData._name_from_proxy(proxy), size.context_obj, proxy
                )
                traced._data_dependent_shape = True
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
            shape = find_recording_int((args, kwargs))
            if shape is not None and (
                not variable_node_only or has_variable_inputs(shape.context_obj)
            ):
                return trace_factory(original, args, kwargs, shape=shape)
            # Rejects a size of a finished variable node.
            args, kwargs = graph_sizes((args, kwargs))
            return original(*args, **kwargs)

        return patched


def _record_tensor_from_ints(tracer, data, dtype, device):
    """Record ``torch.tensor(data)`` for nested traced integers.

    Exporters that trace the FX graph (TorchScript) keep ``torch.tensor`` of
    traced integers as a constant, but they do trace ``scalar_tensor`` and
    ``stack``; the tensor is rebuilt from those.
    """
    from leapp.leapp_graph.datatypes.primitives.traced_int import graph_value

    if isinstance(data, (list, tuple)):
        items = [_record_tensor_from_ints(tracer, item, dtype, device) for item in data]
        return tracer.create_proxy("call_function", torch.stack, (items,), {})
    return tracer.create_proxy(
        "call_function",
        torch.scalar_tensor,
        (graph_value(data),),
        {"dtype": dtype, "device": device},
    )
