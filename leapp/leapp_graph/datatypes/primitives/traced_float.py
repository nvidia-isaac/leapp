#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Traced floats computed from traced integers or floating ``.item()`` reads.

Arithmetic keeps the runtime expression. A plain float on the left of an
operator with a TracedInt, as in ``0.5 * n``, is handled by ``float`` itself and
never reaches the traced operand; write ``n * 0.5`` instead. Python and C code
that reads the value directly, such as ``math.sin``, uses the captured value.
"""

import math
import operator

import torch
import yaml
from torch.fx.proxy import Proxy

from ..traced_data import TracedData
from .traced_scalar import TracedScalar


def _abs_float(value: float) -> float:
    if torch.jit.is_scripting():
        return abs(value)
    if torch.compiler.is_compiling():
        return torch.scalar_tensor(value, dtype=torch.float64).abs().item()
    return abs(value)


def _round_to_int(value: float) -> int:
    # PT2 and ONNX cannot export Python round on a symbolic float.
    if torch.jit.is_scripting():
        return int(round(value))
    if isinstance(value, torch.Tensor):
        # Legacy tracing supplies a scalar tensor for a runtime size.
        return value.round().long()
    if torch.compiler.is_compiling():
        return torch.scalar_tensor(value, dtype=torch.float64).round().long().item()
    return round(value)


class TracedFloat(float, TracedScalar, python_type=float):
    """A concrete float and FX expression with diagnosed Python escapes."""

    def __new__(cls, value: float, name: str, context, proxy: Proxy):
        return float.__new__(cls, value)

    def __init__(self, value: float, name: str, context, proxy: Proxy):
        TracedData.__init__(self, float.__float__(self), name, context, proxy)

    # =========================================================================
    # TracedData interface
    # =========================================================================

    @property
    def tensor(self) -> torch.Tensor:
        """The value as a 0-d ``float64`` tensor, Python's float precision."""
        return torch.tensor(self.native, dtype=torch.float64)

    @property
    def native(self) -> float:
        """The value as a plain ``float``."""
        return float.__float__(self)

    def get_dtype_name(self) -> str:
        return "float64"

    def _new(self, value: float, proxy: Proxy = None) -> "TracedFloat":
        return TracedFloat(value, self._name_from_proxy(proxy), self._context, proxy)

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

    def __pow__(self, other, modulo=None):
        if modulo is not None:
            return NotImplemented
        return self._record(operator.pow, self, other)

    def __rpow__(self, other):
        return self._record(operator.pow, other, self)

    def __neg__(self):
        # Unlike TracedInt's ``0 - n``, ``0.0 - x`` would lose the sign of -0.0.
        return self._record(operator.neg, self)

    def __pos__(self):
        return self

    # =========================================================================
    # Python protocols
    # =========================================================================

    def __float__(self):
        return self._host_value("float conversion")

    def __int__(self):
        return int(self._host_value("int conversion"))

    def __abs__(self):
        return self._record(_abs_float, self)

    def __bool__(self):
        return bool(self._host_value("conditional"))

    def __trunc__(self):
        return math.trunc(self._host_value("trunc()"))

    def __floor__(self):
        return math.floor(self._host_value("floor()"))

    def __ceil__(self):
        return math.ceil(self._host_value("ceil()"))

    def __round__(self, ndigits=None):
        if ndigits is None:
            return self._record(_round_to_int, self)
        return round(self._host_value("round()"), ndigits)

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

    def __repr__(self) -> str:
        return f"TracedFloat({self.native!r})"

    def __str__(self) -> str:
        return str(self.native)


for _representer in (yaml.SafeDumper, yaml.Dumper):
    _representer.add_representer(
        TracedFloat, lambda dumper, value: dumper.represent_float(value.native)
    )
