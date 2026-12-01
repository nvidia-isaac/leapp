#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Traced integers for sizes that are only known at run time.

Size reads carry their concrete example and FX proxy. This is deliberately
not an int subclass: Python range() bypasses __index__ on int subclasses,
which would silently specialize a loop to the example size.
NumPy's int64 remains accepted by Torch scalar arguments and permits that guard.
"""

import operator

import numpy as np
import torch
import yaml
from torch.fx.proxy import Proxy

from leapp.utils.logging import _get_logger
from leapp.utils.shape_contracts import has_variable_inputs

from ..traced_data import TracedData


class TracedInt(np.int64, TracedData):
    """A concrete integer and FX size expression with diagnosed Python escapes."""

    def __new__(cls, value: int, name: str, context, proxy: Proxy):
        return np.int64.__new__(cls, value)

    def __init__(self, value: int, name: str, context, proxy: Proxy):
        TracedData.__init__(self, np.int64.__int__(self), name, context, proxy)

    # =========================================================================
    # TracedData interface
    # =========================================================================

    @property
    def tensor(self) -> torch.Tensor:
        """The value as a 0-d ``int64`` tensor."""
        return torch.tensor(self.data, dtype=torch.int64)

    @property
    def data(self) -> int:
        """The value as a plain ``int``."""
        return np.int64.__int__(self)

    def get_dtype_name(self) -> str:
        return "int64"

    def _new(self, value: int, proxy: Proxy = None) -> "TracedInt":
        return TracedInt(value, self._name_from_proxy(proxy), self._context, proxy)

    @property
    def is_recording(self) -> bool:
        """Whether operations on this value are recorded into a live graph."""
        return self.is_tracing and not self.describes_replaced_graph()

    # =========================================================================
    # Arithmetic
    # =========================================================================

    def _record(self, op, lhs, rhs):
        """Return ``op(lhs, rhs)``, recorded if any operand is recording."""
        if not isinstance(lhs, (int, TracedInt)) or not isinstance(
            rhs, (int, TracedInt)
        ):
            if isinstance(lhs, (int, float, TracedInt)) and isinstance(
                rhs, (int, float, TracedInt)
            ):
                return op(
                    lhs.data if isinstance(lhs, TracedInt) else lhs,
                    rhs.data if isinstance(rhs, TracedInt) else rhs,
                )
            return NotImplemented
        value = op(
            lhs.data if isinstance(lhs, TracedInt) else lhs,
            rhs.data if isinstance(rhs, TracedInt) else rhs,
        )
        anchor = find_recording_int((lhs, rhs))
        if anchor is None:
            # Keep the origin of a variable size, so that a node recording
            # the result later rejects it.
            origin = next((v for v in (lhs, rhs) if _is_variable_size(v)), None)
            return value if origin is None else origin._new(value, origin.proxy)
        # Fails when operands belong to different tracing nodes.
        anchor.validate_status((lhs, rhs))
        proxy = anchor._context.tracer.create_proxy(
            "call_function", op, (graph_value(lhs), graph_value(rhs)), {}
        )
        return anchor._new(value, proxy)

    def __add__(self, other):
        return self._record(operator.add, self, other)

    def __radd__(self, other):
        return self._record(operator.add, other, self)

    def __sub__(self, other):
        return self._record(operator.sub, self, other)

    def __rsub__(self, other):
        return self._record(operator.sub, other, self)

    def __mul__(self, other):
        return self._record(operator.mul, self, other)

    def __rmul__(self, other):
        return self._record(operator.mul, other, self)

    def __floordiv__(self, other):
        return self._record(operator.floordiv, self, other)

    def __rfloordiv__(self, other):
        return self._record(operator.floordiv, other, self)

    def __mod__(self, other):
        return self._record(operator.mod, self, other)

    def __rmod__(self, other):
        return self._record(operator.mod, other, self)

    def __neg__(self):
        return self._record(operator.sub, 0, self)

    # =========================================================================
    # Python protocols
    # =========================================================================

    def _host_value(self, operation):
        from leapp.utils.shape_values import _DYNAMIC_SHAPE_TRACING_SUPPRESSED

        if self.is_recording and not _DYNAMIC_SHAPE_TRACING_SUPPRESSED.get():
            _get_logger().warning(
                f"{self.context}: traced size used by Python {operation}; "
                "the captured value will be fixed in the exported graph. "
                "Use tensor/shape operations or fixed configuration instead."
            )
        return self.data

    def __int__(self):
        return self._host_value("int conversion")

    def __index__(self):
        return self._host_value("integer indexing or range()")

    def __bool__(self):
        return bool(self._host_value("conditional"))

    def _compare(self, other, operation):
        value = self._host_value("comparison/conditional")
        return operation(value, other.data if isinstance(other, TracedInt) else other)

    def __eq__(self, other):
        return self._compare(other, operator.eq)

    def __ne__(self, other):
        return self._compare(other, operator.ne)

    def __lt__(self, other):
        return self._compare(other, operator.lt)

    def __le__(self, other):
        return self._compare(other, operator.le)

    def __gt__(self, other):
        return self._compare(other, operator.gt)

    def __ge__(self, other):
        return self._compare(other, operator.ge)

    def __hash__(self):
        return hash(self.data)

    def __float__(self):
        return float(self._host_value("float conversion"))

    def __truediv__(self, other):
        return self.data / (other.data if isinstance(other, TracedInt) else other)

    def __rtruediv__(self, other):
        return other / self.data

    def __format__(self, specification):
        return format(self.data, specification)

    def __copy__(self) -> "TracedInt":
        return self

    def __deepcopy__(self, memo) -> "TracedInt":
        return self

    def __reduce_ex__(self, protocol):
        # Serialize the value only; the tracer and graph are not picklable.
        return (int, (self.data,))

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.data, dtype=dtype)

    def __fx_create_arg__(self, tracer):
        # Record the size expression rather than the scalar's example value.
        return tracer.create_arg(graph_value(self))

    def __repr__(self) -> str:
        return f"TracedInt({self.data})"

    def __str__(self) -> str:
        return str(self.data)


# YAML looks representers up by exact type, so a TracedInt would otherwise be
# rejected by ``safe_dump`` and written as a Python object by ``dump``.
for _representer in (yaml.SafeDumper, yaml.Dumper):
    _representer.add_representer(
        TracedInt, lambda dumper, value: dumper.represent_int(value.data)
    )


def find_recording_int(obj):
    """Return the first recording :class:`TracedInt` in ``obj``, else None."""
    found = None

    def visit(item):
        nonlocal found
        if found is None and isinstance(item, TracedInt) and item.is_recording:
            found = item
        return item

    TracedData._map_structure(obj, visit)
    return found


def graph_value(value):
    """FX argument for ``value``.

    A recording :class:`TracedInt` contributes its proxy. One that stopped
    recording, because its node finished or replaced its graph, has no node in
    the graph being built and is used as the plain integer it holds.
    """
    if isinstance(value, TracedInt):
        return value.proxy if value.is_recording else settled_value(value)
    return value


def _is_variable_size(value) -> bool:
    return (
        isinstance(value, TracedInt)
        and value.context_obj is not None
        and has_variable_inputs(value.context_obj)
    )


def settled_value(value: TracedInt) -> int:
    """Return the integer held by a traced integer that stopped recording.

    A size read in a node with variable dimensions changes at run time. While
    a node is recording, that node would store the captured value, so the use
    is rejected. With no node recording, nothing is exported.
    """
    if _is_variable_size(value):
        from leapp.export_manager import ExportManager

        for node in ExportManager().nodes.values():
            if node.is_tracing:
                _get_logger().fatal(
                    f"A size read in node '{value.context}' is used while node "
                    f"'{node.name}' is recording, which would store it there "
                    f"as the constant {value.data}. Read the size from a tensor "
                    f"of node '{node.name}'",
                    error_type=ValueError,
                )
    return value.data


def _contains_traced_int(obj) -> bool:
    found = False

    def visit(item):
        nonlocal found
        found = found or isinstance(item, TracedInt)
        return item

    TracedData._map_structure(obj, visit)
    return found


def graph_sizes(obj):
    """Prepare arguments holding traced integers for FX recording.

    FX records a size as a proxy, which ``torch.Size`` cannot hold, so sizes
    become tuples. A traced integer whose node stopped recording has no node in
    the graph being built and becomes the plain integer it holds.
    """
    if not _contains_traced_int(obj):
        return obj

    def convert(item):
        if isinstance(item, TracedInt):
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
