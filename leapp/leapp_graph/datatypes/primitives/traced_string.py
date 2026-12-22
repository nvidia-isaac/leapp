# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A traced Python string with a concrete sample and an FX proxy."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
import operator

import numpy as np
import torch

from leapp.utils.shape_contracts import build_declared_shape_contract
from leapp.utils.tensor_description import flatten_io_structure

from ..traced_data import TracedData


ACTIVE = ContextVar("leapp_string_capture", default=None)
BUSY = ContextVar("leapp_string_patch_busy", default=False)


class StringCaptureError(RuntimeError):
    """An operation cannot be captured without changing its behavior."""


class TracedString(str, TracedData):
    def __new__(cls, value, capture, proxy):
        return str.__new__(cls, value)

    def __init__(self, value, capture, proxy):
        TracedData.__init__(
            self, value, self._name_from_proxy(proxy), capture.node, proxy
        )
        self.capture = capture
        self.capture_token = capture.token

    @classmethod
    def from_packed(cls, value, capture, tensor):
        from .utf8 import unpack

        proxy = capture.node.tracer.create_proxy(
            "call_function", unpack, (tensor.proxy, True), {}
        )
        return cls(value, capture, proxy)

    @property
    def native(self):
        return self._value

    @property
    def tensor(self):
        """A packed sample; export capacity is chosen at the output boundary."""
        from .utf8 import pack

        return torch.from_numpy(
            pack(self.native, max(1, len(self.native.encode("utf-8"))))
        )

    def get_dtype_name(self):
        return "uint8"

    def _new(self, value, proxy=None):
        result = type(self)(value, self.capture, proxy)
        result.capture_token = self.capture_token
        return result

    def _control(self, *args):
        self.capture.node.check_capture_thread()
        self.capture.error = (
            "Input-dependent string control, indexing, or iteration is unsupported"
        )
        raise StringCaptureError(self.capture.error)

    __bool__ = __len__ = __iter__ = __getitem__ = __contains__ = _control
    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _control
    __mul__ = __rmul__ = __mod__ = __format__ = _control
    __str__ = _control
    __hash__ = _control

    def __repr__(self):
        # CPython's %r/ascii formatting can consume repr's Unicode payload
        # without invoking our methods, even if repr returns a TracedString.
        if BUSY.get():
            return repr(self._value)
        return self._control()

    def _add(self, left, right):
        self.capture.node.check_capture_thread()
        from .string_patching import capture_method, plain

        if BUSY.get():
            return operator.add(plain(left), plain(right))
        capture = self.capture
        if ACTIVE.get() is not capture or self.capture_token is not capture.token:
            raise StringCaptureError("Declare a new input before reusing captured text")
        token = BUSY.set(True)
        try:
            return capture_method(capture, "add", operator.add, (left, right), {})
        finally:
            BUSY.reset(token)

    def __add__(self, other):
        return self._add(self, other)

    def __radd__(self, other):
        return self._add(other, self)


def plain_boundary_values(payload):
    from .string_patching import plain

    if (
        type(payload) is not dict
        or not payload
        or any(type(k) is not str for k in payload)
    ):
        raise StringCaptureError(
            "String boundaries require a nonempty dictionary of named values"
        )
    return plain(payload)


def interface(payload):
    """Compare captures with their first owned sample, without another schema."""
    result = {}
    for name, value in payload.items():
        if type(value) is str:
            result[name] = str
        elif isinstance(value, (torch.Tensor, np.ndarray)):
            kind = torch.Tensor if isinstance(value, torch.Tensor) else np.ndarray
            result[name] = (kind, value.dtype, value.ndim)
        else:
            raise StringCaptureError("String inputs require scalar strings or tensors")
    return result


class StringCapture:
    """Adapt logical string inputs to one ordinary tensor node's ports."""

    def __init__(self, node):
        self.node = node
        self.capacities = {}
        self.is_open = False
        self.token = None
        self.error = None
        self.input_schema = {}

    def open(self, payload, metadata, patcher):
        """Add one call's inputs; a node may take them across several calls."""
        raw = plain_boundary_values(payload)
        schema = interface(raw)
        capacities = self._check_capacities(raw, metadata)
        self.node.prepare_warp_capture()
        if self.node.captured:
            # Strings must keep their first capture's names and types.
            if any(
                self.input_schema.get(name, None if kind is str else kind) != kind
                for name, kind in schema.items()
            ):
                raise StringCaptureError(
                    f"String node {self.node.name!r} changed its input schema"
                )
            if any(self.capacities[name] != size for name, size in capacities.items()):
                raise StringCaptureError("UTF-8 capacity cannot change across captures")
            self._reentry_input_semantics(self._packed_semantics(metadata, capacities))
            self.node.reentry_validate_inputs(self._pack_inputs(payload))
            tensors = {
                name: value for name, value in payload.items() if name not in capacities
            }
            self.is_open = True
            return {**raw, **self.node._create_io_helper(tensors, "", to="traced")}

        if not self.is_open:
            self.error, self.token = None, object()
            self.node.graph.owning_module = self.node.tracer.root
        self.input_schema.update(schema)
        self.capacities.update(capacities)
        self.node.string_inputs.update(capacities)
        packed_metadata = self._packed_semantics(metadata, capacities)
        inputs = {
            name: self.node.create_input(
                tensor, name, semantics=packed_metadata.get(name)
            )
            for name, tensor in self._pack_inputs(payload).items()
        }
        for name in capacities:
            inputs[name] = TracedString.from_packed(raw[name], self, inputs[name])
        if not self.is_open:
            patcher.activate_strings(self)
            self.is_open = True
        return inputs

    def close(self, patcher):
        patcher.deactivate_strings(self)
        self.token = None
        self.is_open = False

    def _reentry_input_semantics(self, metadata):
        # Aliases of one port share an entry; the last declaration wins.
        updates = {}
        for name, semantics in metadata.items():
            if name not in self.node.trimmed_inputs:
                port = self.node.get_io_description_by_name(name, self.node.inputs)
                updates[port.declared_name if port else name] = semantics
        self.node.set_semantics(inputs=list(updates.values()))

    def _check_capacities(self, raw, metadata):
        from .utf8 import DEFAULT_CAPACITY, declared_capacity

        capacities = {}
        for name, value in raw.items():
            if not isinstance(value, str):
                continue
            port = f"{self.node.name}/{name}"
            declaration = metadata.get(name)
            if getattr(declaration, "axes", None) is None:
                declaration = self.node._semantics["inputs"].get(name)
            capacity = (
                declared_capacity(declaration, port)
                if getattr(declaration, "axes", None) is not None
                else self.capacities.get(name, DEFAULT_CAPACITY)
            )
            size = len(value.encode("utf-8"))
            if size > capacity:
                raise StringCaptureError(
                    f"{port}: string has {size} UTF-8 bytes; its capacity is "
                    f"{capacity}. Set max_bytes with leapp.string()"
                )
            capacities[name] = capacity
        return capacities

    def _pack_inputs(self, payload):
        from .string_patching import plain
        from .utf8 import pack

        return {
            name: torch.from_numpy(pack(plain(value), self.capacities[name]))
            if name in self.capacities
            else value
            for name, value in payload.items()
        }

    def _packed_semantics(self, metadata, capacities):
        # A logical byte capacity is not an axis of the packed tensor.
        from leapp.utils.enums import Kind
        from leapp.utils.semantics import TensorSemantics

        packed = {}
        for name in capacities:
            declared = (
                metadata.get(name)
                or self.node._semantics["inputs"].get(name)
                or TensorSemantics(name)
            )
            # Keep a declared kind so compile_graph() can reject a mismatch.
            kind = declared.kind or Kind.STRING
            packed[name] = replace(declared, ref=None, axes=None, kind=kind)
        return {**metadata, **packed}

    @contextmanager
    def output_boundary(self, payload, static_outputs, options, patcher):
        try:
            if static_outputs is not None or options.keys() - {
                "export_with",
                "backend_params",
            }:
                raise ValueError(
                    "String outputs accept only export_with and backend_params"
                )
            if not self.is_open:
                raise StringCaptureError(
                    f"Mismatched String output boundary: {self.node.name}"
                )
            # The tokenizer's registry hooks check the backend after pruning.
            export_with = options.get("export_with") or "onnx"
            parameters = dict(options.get("backend_params") or {})
            if "utf8_capacity" in parameters:
                raise StringCaptureError(
                    "utf8_capacity was removed; declare each string input with leapp.string"
                    "(name, value, max_bytes=...)"
                )
            if parameters:
                raise StringCaptureError("String nodes accept no backend_params")
            first_capture = self.node.is_tracing
            if first_capture and self.error:
                raise StringCaptureError(self.error)
            raw = plain_boundary_values(payload)
            if first_capture:
                leaves = []
                TracedData._map_structure(raw, leaves.append)
                if any(
                    not isinstance(value, (torch.Tensor, np.ndarray))
                    for value in leaves
                ):
                    raise StringCaptureError("String graph outputs must be tensors")
            # Name nested outputs as ordinary tensor outputs do.
            payload = flatten_io_structure(payload, "")
            raw = flatten_io_structure(raw, "")
            if first_capture:
                if self.capacities.keys() & raw.keys():
                    raise StringCaptureError(
                        "String input and output names must be distinct"
                    )
                self._output_schema = interface(raw)
            elif interface(raw) != self._output_schema:
                raise StringCaptureError(
                    f"String node {self.node.name!r} changed its output schema"
                )
            yield (payload if first_capture else raw), export_with, parameters
            if first_capture:
                for port in self.node.outputs:
                    port.shape_contract = build_declared_shape_contract(
                        port, self.node.name
                    )
        finally:
            self.close(patcher)

    def republish_outputs(self, tensors):
        from .. import promote_in_place

        return {
            name: self.node.publish_output_port(
                promote_in_place(value, name, self.node, None), name
            )
            for name, value in tensors.items()
        }
