#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Traced integers for sizes and values that are only known at run time.

Size reads and integer ``.item()`` results carry their concrete example and FX
proxy while preserving Python integer behavior. Python range() bypasses
__index__ overrides on int subclasses, so a loop over a traced integer uses the
captured count without a warning.
"""

import operator

import torch
import yaml
from torch.fx.proxy import Proxy

from ..traced_data import TracedData
from .traced_scalar import TracedScalar


class TracedInt(int, TracedScalar, python_type=int):
    """A concrete integer and FX expression with diagnosed Python escapes."""

    def __new__(cls, value: int, name: str, context, proxy: Proxy):
        return int.__new__(cls, value)

    def __init__(self, value: int, name: str, context, proxy: Proxy):
        TracedData.__init__(self, int.__int__(self), name, context, proxy)

    # =========================================================================
    # TracedData interface
    # =========================================================================

    @property
    def tensor(self) -> torch.Tensor:
        """The value as a 0-d ``int64`` tensor."""
        return torch.tensor(self.native, dtype=torch.int64)

    @property
    def native(self) -> int:
        """The value as a plain ``int``."""
        return int.__int__(self)

    def get_dtype_name(self) -> str:
        return "int64"

    def _new(self, value: int, proxy: Proxy = None) -> "TracedInt":
        return TracedInt(value, self._name_from_proxy(proxy), self._context, proxy)

    # =========================================================================
    # Arithmetic
    # =========================================================================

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

    def __truediv__(self, other):
        return self._record(operator.truediv, self, other)

    def __rtruediv__(self, other):
        return self._record(operator.truediv, other, self)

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

    def __pos__(self):
        return self

    # =========================================================================
    # Python protocols
    # =========================================================================

    def __int__(self):
        return self._host_value("int conversion")

    def __abs__(self):
        # PT2 cannot serialize the builtin abs a recording would need.
        return abs(self._host_value("abs()"))

    def __bool__(self):
        return bool(self._host_value("conditional"))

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
        return hash(self.native)

    def __float__(self):
        return float(self._host_value("float conversion"))

    def __repr__(self) -> str:
        return f"TracedInt({self.native})"

    def __str__(self) -> str:
        return str(self.native)


# YAML looks representers up by exact type, so a TracedInt would otherwise be
# rejected by ``safe_dump`` and written as a Python object by ``dump``.
for _representer in (yaml.SafeDumper, yaml.Dumper):
    _representer.add_representer(
        TracedInt, lambda dumper, value: dumper.represent_int(value.native)
    )


def find_recording_int(obj):
    """Return the first recording :class:`TracedInt` in ``obj``, else None.

    Sizes and factory shapes are integral, so only integers select them.
    """
    found = None

    def visit(item):
        nonlocal found
        if found is None and isinstance(item, TracedInt) and item.is_recording:
            found = item
        return item

    TracedData._map_structure(obj, visit)
    return found
