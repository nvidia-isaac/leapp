#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Shared recording behavior for traced Python numbers.

A traced scalar holds the value seen during capture and the FX expression that
computes it at run time. Each carrier also subclasses its Python number type,
which comes first in its bases so the number's own protocols win over
TracedData's array-oriented ones. Operators therefore stay on each carrier and
call the shared methods here.
"""

import operator

import numpy as np
import torch
from torch.fx.proxy import Proxy

from leapp.utils.logging import _get_logger
from leapp.utils.shape_contracts import has_variable_inputs

from ..traced_data import TracedData

# Exact operand types arithmetic combines with a traced scalar. Subclasses such
# as NumPy scalars keep their own arithmetic and stay untraced.
_NUMBER_TYPES = (int, float, bool)

# Exporters lower these only for integers: PT2 cannot serialize float floor
# division, and modern ONNX computes float modulo differently from Python.
_INTEGER_ONLY_OPS = {operator.floordiv: "//", operator.mod: "%"}


class TracedScalar(TracedData):
    """Base for traced numbers; ``python_type`` registers a carrier."""

    _carriers: dict[type, type["TracedScalar"]] = {}

    def __init_subclass__(cls, python_type=None, **kwargs):
        super().__init_subclass__(**kwargs)
        if python_type is not None:
            TracedScalar._carriers[python_type] = cls

    @staticmethod
    def wrap(value, name: str, context, proxy: Proxy) -> "TracedScalar":
        """Carrier for ``value`` chosen by the Python type of its result."""
        return TracedScalar._carriers[type(value)](value, name, context, proxy)

    @property
    def is_recording(self) -> bool:
        """Whether operations on this value are recorded into a live graph."""
        return self.is_tracing and not self.describes_replaced_graph()

    # =========================================================================
    # Arithmetic
    # =========================================================================

    def _record(self, op, *operands):
        """Return ``op(*operands)``, recorded if any operand is recording.

        Python decides the result type, so ``n / 2`` on a traced integer
        yields a traced float.
        """
        if not all(
            isinstance(operand, TracedScalar) or type(operand) in _NUMBER_TYPES
            for operand in operands
        ):
            return NotImplemented
        value = op(*(_number(operand) for operand in operands))
        if isinstance(value, complex):
            if find_recording_scalar(operands) is not None:
                raise ValueError("traced powers cannot produce complex values")
            return value
        if op in _INTEGER_ONLY_OPS and type(value) is not int:
            self._host_value(f"float {_INTEGER_ONLY_OPS[op]}")
            return value
        anchor = find_recording_scalar(operands)
        if anchor is None:
            # Keep the origin of a variable size, so that a node recording
            # the result later rejects it.
            origin = next((v for v in operands if _is_variable_size(v)), None)
            if origin is None:
                return value
            return self.wrap(
                value,
                origin._name_from_proxy(origin.proxy),
                origin._context,
                origin.proxy,
            )
        # Fails when operands belong to different tracing nodes.
        anchor.validate_status(operands)
        proxy = anchor._context.tracer.create_proxy(
            "call_function", op, tuple(graph_value(v) for v in operands), {}
        )
        return self.wrap(value, anchor._name_from_proxy(proxy), anchor._context, proxy)

    # =========================================================================
    # Python protocols
    # =========================================================================

    def _host_value(self, operation):
        """The captured value, warning when a recording graph loses it."""
        from leapp.utils.shape_values import _DYNAMIC_SHAPE_TRACING_SUPPRESSED

        if self.is_recording and not _DYNAMIC_SHAPE_TRACING_SUPPRESSED.get():
            _get_logger().warning(
                f"{self.context}: traced value used by Python {operation}; "
                "the captured value will be fixed in the exported graph. "
                "Use tensor/shape operations or fixed configuration instead."
            )
        return self.native

    def _compare(self, other, operation):
        value = self._host_value("comparison/conditional")
        return operation(value, _number(other))

    def __copy__(self) -> "TracedScalar":
        return self

    def __deepcopy__(self, memo) -> "TracedScalar":
        return self

    def __reduce_ex__(self, protocol):
        # Serialize the value only; the tracer and graph are not picklable.
        return (type(self.native), (self.native,))

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.native, dtype=dtype)

    def __fx_create_arg__(self, tracer):
        # Record the expression rather than the scalar's example value.
        return tracer.create_arg(graph_value(self))


def _number(value):
    """The plain number held by ``value``, without escape diagnostics."""
    return value.native if isinstance(value, TracedScalar) else value


def find_recording_scalar(obj):
    """Return the first recording :class:`TracedScalar` in ``obj``, else None."""
    found = None

    def visit(item):
        nonlocal found
        if found is None and isinstance(item, TracedScalar) and item.is_recording:
            found = item
        return item

    TracedData._map_structure(obj, visit)
    return found


def graph_value(value):
    """FX argument for ``value``.

    A recording :class:`TracedScalar` contributes its proxy. One that stopped
    recording, because its node finished or replaced its graph, has no node in
    the graph being built and is used as the plain number it holds.
    """
    if isinstance(value, TracedScalar):
        return value.proxy if value.is_recording else settled_value(value)
    return value


def _is_variable_size(value) -> bool:
    return (
        isinstance(value, TracedScalar)
        and value.context_obj is not None
        and has_variable_inputs(value.context_obj)
    )


def settled_value(value: TracedScalar):
    """Return the number held by a traced scalar that stopped recording.

    A value read in a node with variable dimensions changes at run time. While
    a node is recording, that node would store the captured value, so the use
    is rejected. With no node recording, nothing is exported.
    """
    if _is_variable_size(value):
        from leapp.export_manager import ExportManager

        for node in ExportManager().nodes.values():
            if node.is_tracing and node.has_ports:
                _get_logger().fatal(
                    f"A traced value read in node '{value.context}' is used while "
                    f"node '{node.name}' is recording, which would store it there "
                    f"as the constant {value.native}. Read it from a tensor of node "
                    f"'{node.name}'",
                    error_type=ValueError,
                )
    return value.native


def _contains_traced_scalar(obj) -> bool:
    found = False

    def visit(item):
        nonlocal found
        found = found or isinstance(item, TracedScalar)
        return item

    TracedData._map_structure(obj, visit)
    return found


def graph_sizes(obj):
    """Prepare arguments holding traced scalars for FX recording.

    FX records a size as a proxy, which ``torch.Size`` cannot hold, so sizes
    become tuples. A traced scalar whose node stopped recording has no node in
    the graph being built and becomes the plain number it holds.
    """
    if not _contains_traced_scalar(obj):
        return obj

    def convert(item):
        if isinstance(item, TracedScalar):
            return item if item.is_recording else settled_value(item)
        if isinstance(item, torch.Size):
            return tuple(convert(size) for size in item)
        if isinstance(item, slice):
            return slice(convert(item.start), convert(item.stop), convert(item.step))
        if isinstance(item, (list, tuple)) and not hasattr(item, "_fields"):
            return type(item)(convert(value) for value in item)
        if isinstance(item, dict):
            return {name: convert(value) for name, value in item.items()}
        return item

    return convert(obj)
