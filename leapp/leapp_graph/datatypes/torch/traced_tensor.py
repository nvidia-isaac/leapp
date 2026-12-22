#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""TracedTensor - A tensor subclass that records operations using torch.fx.

This class inherits from both TracedData (for tracing infrastructure) and
torch.Tensor (for tensor operations), enabling seamless operation interception
and graph recording.
"""

import functools
import operator
from abc import ABCMeta

import torch
from torch.fx.proxy import Proxy
import io as _io
from torch._export.converter import TS2EPConverter

from leapp.utils.logging import _get_logger
from leapp.utils.dtype import DtypeCodec, register_dtype_codec
from ..proxy import (
    STORAGE_LAYOUT_META_KEY,
    bind_proxy,
    is_same_value,
    layout_key,
    update_proxy,
    conversion_proxy,
)
from ..traced_data import TracedData
from ..primitives.traced_int import TracedInt, find_recording_int
from ..primitives.traced_scalar import TracedScalar, graph_sizes, settled_value
from leapp.utils.caller_identity import get_caller_location
from leapp.utils.shape_contracts import has_variable_inputs
from leapp.utils.shape_values import (
    dimension,
    enabled,
    numel,
    suppress_dynamic_shape_tracing,
)


_SIZE_READS = (
    torch.numel,
    torch._C.TensorBase.numel,
    torch._C.TensorBase.nelement,
    torch._C.TensorBase.size,
)

# torch dtype object -> common name string. Lives with the torch node library
# so the backend's dtype knowledge is unified with its implementation; the
# registry lets leapp core resolve dtypes without importing torch directly.
_TORCH_DTYPE_TO_NAME = {
    torch.float64: "float64",
    torch.float32: "float32",
    torch.float16: "float16",
    torch.int16: "int16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.uint8: "uint8",
    torch.int8: "int8",
    torch.bool: "bool",
    torch.bfloat16: "bfloat16",
}

register_dtype_codec(
    DtypeCodec(
        backend="torch",
        matches=lambda v: isinstance(v, torch.Tensor),
        value_dtype=lambda v: v.dtype,
        dtype_to_name=_TORCH_DTYPE_TO_NAME,
    )
)


# Combined metaclass to resolve conflict between ABCMeta (from TracedData)
# and torch.Tensor's metaclass. In the future if this breaks, we need to convert
# the TracedTensor class to not inherit from tracedData and reimplement all the common functions
class _TracedTensorMeta(ABCMeta, type(torch.Tensor)):
    """Metaclass combining ABCMeta and torch.Tensor's metaclass."""

    pass


class TracedTensor(TracedData, torch.Tensor, metaclass=_TracedTensorMeta):
    """A tensor subclass that records operations using torch.fx.

    This class inherits from both TracedData (for tracing infrastructure)
    and torch.Tensor (for native tensor behavior). It records all operations
    performed on it by maintaining a computation graph via torch.fx.Proxy.

    TracedTensors must be created via TraceContext.create_input().
    """

    # Torch ops whose result holds the same values, shape, and dtype as their
    # source, so a finished boundary value survives them intact. ``to`` is
    # handled separately because device moves and dtype casts share one method.
    _EQUIVALENT_COPY_NAMES = frozenset({"clone", "detach", "contiguous", "cpu", "cuda"})
    # These pure conversions may return their receiver when nothing changes.
    _NON_MUTATING_CONVERSION_NAMES = _EQUIVALENT_COPY_NAMES | frozenset(
        {
            "to",
            "type",
            "type_as",
            "float",
            "double",
            "half",
            "bfloat16",
            "long",
            "int",
            "short",
            "char",
            "byte",
            "bool",
            "cfloat",
            "cdouble",
            "chalf",
        }
    )
    _NATIVE_TYPE = torch.Tensor
    # Ops whose output size depends on input values. Their results, and every
    # tensor computed from them, answer size queries with TracedInt so the
    # exported graph reads those sizes at run time instead of baking them in.
    _DATA_DEPENDENT_SHAPE_NAMES = frozenset(
        {
            "nonzero",
            "argwhere",
            "masked_select",
            "unique",
            "unique_consecutive",
        }
    )
    _data_dependent_shape = False

    @staticmethod
    def __new__(cls, tensor: torch.Tensor, name: str, context, proxy: Proxy):
        """Create a new TracedTensor instance.

        Args:
            tensor: The actual torch.Tensor data to wrap
            name: Name for the tensor (used in ONNX export and graph)
            context: The TraceContext that owns this tensor
            proxy: The fx.Proxy for graph recording

        Returns:
            A new TracedTensor instance sharing storage with the input tensor
        """
        # Create a tensor subclass that shares storage with the input tensor
        instance = torch.Tensor._make_subclass(cls, tensor)
        return instance

    def __init__(self, tensor: torch.Tensor, name: str, context, proxy: Proxy):
        """Initialize a TracedTensor.

        Note: We don't call TracedData.__init__ because:
        1. We inherit from torch.Tensor, so 'self' IS the tensor data
        2. TracedData expects _value, but we use the tensor data directly

        Args:
            tensor: The actual torch.Tensor (data is shared via __new__)
            name: Name for the tensor (used in ONNX export and graph)
            context: The TraceContext that owns this tensor
            proxy: The fx.Proxy for graph recording
        """
        bind_proxy(self, name, context, proxy)

    # =========================================================================
    # Properties
    # =========================================================================

    @property
    def tensor(self) -> torch.Tensor:
        """Get the underlying torch.Tensor (for compatibility with original API)."""
        return self.as_subclass(torch.Tensor)

    @property
    def native(self) -> torch.Tensor:
        """Return a plain tensor alias without LEAPP tracing."""
        return self.tensor

    @property
    def T(self):
        """Transpose property (for 2D tensors)."""
        return torch.transpose(self, 0, 1)

    # =========================================================================
    # Abstract method implementations from TracedData
    # =========================================================================

    def _new(self, tensor: torch.Tensor, proxy: Proxy = None) -> "TracedTensor":
        """Create a new TracedTensor in the same context.

        Intermediate tensors get auto-generated names based on the operation.
        When not tracing, proxy can be None.
        """
        intermediate_name = self._name_from_proxy(proxy)
        return TracedTensor(tensor, intermediate_name, self._context, proxy)

    def _new_alias(self, tensor: torch.Tensor) -> "TracedTensor":
        """Wrap an identical-layout alias over this stable FX tensor handle."""
        return TracedTensor(tensor, self.name, self.context_obj, self.proxy)

    # =========================================================================
    # Static Methods
    # =========================================================================

    @staticmethod
    def _schema_arguments_match(inplace_arg, functional_arg) -> bool:
        """Whether two schema arguments expose the same Python call contract."""
        if (
            inplace_arg.name != functional_arg.name
            or str(inplace_arg.type) != str(functional_arg.type)
            or inplace_arg.kwarg_only != functional_arg.kwarg_only
            or inplace_arg.has_default_value() != functional_arg.has_default_value()
        ):
            return False
        if not inplace_arg.has_default_value():
            return True
        return inplace_arg.default_value == functional_arg.default_value

    @classmethod
    def _schemas_are_functional_twins(cls, inplace_schema, functional_schema) -> bool:
        """Check that a functional schema describes one receiver-only write."""
        if (
            not inplace_schema.is_mutable
            or functional_schema.is_mutable
            or len(inplace_schema.arguments) != len(functional_schema.arguments)
            or len(inplace_schema.returns) != 1
            or len(functional_schema.returns) != 1
            or str(inplace_schema.returns[0].type) != "Tensor"
            or str(functional_schema.returns[0].type) != "Tensor"
        ):
            return False

        if not all(
            cls._schema_arguments_match(inplace_arg, functional_arg)
            for inplace_arg, functional_arg in zip(
                inplace_schema.arguments, functional_schema.arguments
            )
        ):
            return False

        writes = [
            index
            for index, argument in enumerate(inplace_schema.arguments)
            if argument.alias_info is not None and argument.alias_info.is_write
        ]
        if writes != [0] or any(
            argument.alias_info is not None and argument.alias_info.is_write
            for argument in functional_schema.arguments
        ):
            return False

        receiver_alias = inplace_schema.arguments[0].alias_info
        return_alias = inplace_schema.returns[0].alias_info
        if receiver_alias is None or return_alias is None:
            return False
        return bool(
            receiver_alias.after_set & return_alias.after_set
            or receiver_alias.before_set & return_alias.before_set
        )

    @staticmethod
    def _schema_tags(packet, overload_name):
        overload = getattr(packet, overload_name or "default")
        return set(overload.tags)

    @classmethod
    @functools.lru_cache(maxsize=None)
    def _functional_inplace_spec(cls, func_name):
        """Return ``(torch functional, mutates metadata)`` when schemas prove it."""
        if (
            not func_name.endswith("_")
            or func_name.startswith("_")
            or len(func_name) == 1
        ):
            return None

        functional_name = func_name[:-1]
        functional = getattr(torch, functional_name, None)
        if not callable(functional):
            return None

        try:
            inplace_packet = getattr(torch.ops.aten, func_name)
            functional_packet = getattr(torch.ops.aten, functional_name)
            inplace_schemas = inplace_packet._schemas
            functional_schemas = functional_packet._schemas
            inplace_view_tag = torch.Tag.inplace_view
            nondeterministic_tags = {
                torch.Tag.nondeterministic_bitwise,
                torch.Tag.nondeterministic_seeded,
            }
        except (AttributeError, RuntimeError):
            return None

        tensor_inplace_schemas = [
            (overload_name, schema)
            for overload_name, schema in inplace_schemas.items()
            if schema.arguments
            and str(schema.arguments[0].type) == "Tensor"
            and len(schema.returns) == 1
            and str(schema.returns[0].type) == "Tensor"
        ]
        metadata_flags = []
        for overload_name, inplace_schema in tensor_inplace_schemas:
            try:
                inplace_tags = cls._schema_tags(inplace_packet, overload_name)
            except AttributeError:
                return None
            if inplace_tags & nondeterministic_tags:
                return None

            matched = False
            for functional_overload, functional_schema in functional_schemas.items():
                try:
                    functional_tags = cls._schema_tags(
                        functional_packet, functional_overload
                    )
                except AttributeError:
                    continue
                if functional_tags & nondeterministic_tags:
                    continue
                if cls._schemas_are_functional_twins(inplace_schema, functional_schema):
                    matched = True
                    break
            if not matched:
                return None
            metadata_flags.append(inplace_view_tag in inplace_tags)

        if not metadata_flags or len(set(metadata_flags)) != 1:
            return None
        return functional, metadata_flags[0]

    @staticmethod
    def _convert_method_descriptor(func, context=None):
        """Convert torch.Tensor method descriptors to torch.* function equivalents.

        Method descriptors (like torch.Tensor.div) can't be used with TorchScript
        because they don't support weak references. This converts them to their
        equivalent torch.* functions (like torch.div).
        A common situation where this is needed is when the source coded uses
        normalTensor + tracedTensor(normal tensor is first)
        """
        # Check if it's a method descriptor on torch.Tensor
        func_type = type(func).__name__
        if func_type in ("method_descriptor", "builtin_function_or_method"):
            # Try to get the method name
            func_name = getattr(func, "__name__", None)
            if func_name:
                # Look for equivalent in torch module
                torch_func = getattr(torch, func_name, None)
                if torch_func is not None and callable(torch_func):
                    return torch_func

                if context is not None:
                    _get_logger().debug(
                        f"while tracing for {context} detected method_descriptor or builtin_function_or_method {func_name} "
                        f"but failed to find equivalent torch function. "
                        f"downstream _rewrite_method_descriptors should handle this by converting to call_method"
                    )
        return func

    @staticmethod
    def _safe_tensor_version(tensor: torch.Tensor | None) -> int | None:
        # Used to detect in-place mutations.
        if tensor is None:
            return None
        try:
            return tensor._version
        except RuntimeError:
            # Inference tensors may not expose version counters.
            return None

    @staticmethod
    def find_traced_tensor(obj):
        """Find the first TracedTensor in a supported nested structure."""
        found = None

        def visit(item):
            nonlocal found
            if found is None and isinstance(item, TracedTensor):
                found = item
            return item

        TracedData._map_structure(obj, visit)
        return found

    @staticmethod
    def unwrap_traced_tensor(obj):
        """Recursively unwrap TracedTensors to get raw tensors."""
        return TracedData._map_structure(
            obj,
            lambda item: (
                item.tensor
                if isinstance(item, TracedTensor)
                else (item.native if isinstance(item, TracedScalar) else item)
            ),
        )

    @staticmethod
    def find_all_contexts(obj, contexts=None):
        """Recursively find all unique context names."""
        return TracedData.find_all_contexts(obj, contexts)

    @staticmethod
    def _handle_TS_decomposition(func, real_args, real_kwargs):
        """Handle TorchScript decomposition."""
        # Decompose the TorchScript module into individual aten ops via
        # TS2EPConverter, then replay with TracedTensors so each op gets
        # recorded in our FX graph transparently.

        _get_logger().info(
            f"Detected TorchScript call to {type(func).__name__}. "
            f"Decomposing via TS2EPConverter for transparent tracing."
        )

        try:
            # Obtain a fully-initialized RecursiveScriptModule from the
            # ScriptMethod.  func.owner returns the C++ ScriptModule
            # (not an nn.Module).  Save → reload via BytesIO so
            # torch.jit.load performs full Python-level init.
            script_module = getattr(func, "__self__", None)
            if not isinstance(script_module, torch.nn.Module):
                cpp_module = getattr(func, "owner", None)
                if cpp_module is not None:
                    _buf = _io.BytesIO()
                    _tmp = torch.jit.RecursiveScriptModule._construct(
                        cpp_module, lambda self: None
                    )
                    torch.jit.save(_tmp, _buf)
                    _buf.seek(0)
                    _dev = next(
                        (a.device for a in real_args if isinstance(a, torch.Tensor)),
                        torch.device("cpu"),
                    )
                    script_module = torch.jit.load(_buf, map_location=_dev)

            # validate the script_module
            if not isinstance(script_module, torch.nn.Module):
                _get_logger().fatal(
                    f"Could not obtain nn.Module from {type(func).__name__}. "
                    f"func.__self__={type(getattr(func, '__self__', None))}, "
                    f"func.owner={type(getattr(func, 'owner', None))}",
                    error_type=RuntimeError,
                )

            # Clone+detach real_args so they are plain tensors with no
            # shared storage back to TracedTensors.  Without this,
            # as_subclass views can trigger __torch_function__ inside
            # torch.export internals.
            _clean = tuple(
                a.clone().detach() if isinstance(a, torch.Tensor) else a
                for a in real_args
            )
            _clean_kw = {
                k: v.clone().detach() if isinstance(v, torch.Tensor) else v
                for k, v in (real_kwargs or {}).items()
            }
            ep = TS2EPConverter(script_module, _clean, _clean_kw).convert()
            fx_module = ep.module()

        except Exception as e:
            _get_logger().warning(
                f"Failed to decompose TorchScript {type(func).__name__} via "
                f"TS2EPConverter: {e}\n"
                f"To resolve, consider one of:\n"
                f"  1. Use the regular (non-scripted) nn.Module instead "
                f"during tracing\n"
                f"  2. Extract and call the underlying operations "
                f"directly\n"
                f"  3. Break the chain by calling output_tensors() first "
                f"then annotate the scripted module usage with other "
                f"LEAPP API"
            )
            fx_module = None

        # Replay the decomposed FX module with TracedTensors.
        # Each aten op triggers __torch_function__, recording it in our graph.
        return fx_module

    # =========================================================================
    # Torch Function Interception
    # =========================================================================

    @staticmethod
    def _close_warp_segment():
        # Lazy to avoid the patching -> datatypes -> TracedTensor import cycle.
        from ..patching import get_warp_backend

        backend = get_warp_backend()
        if backend is not None:
            backend.close_warp_segment()

    @classmethod
    def _promote_plain_tensor(cls, target, name, context, proxy):
        """Attach tracing state to an existing plain tensor object."""
        target.__class__ = cls
        bind_proxy(target, name, context, proxy)
        return target

    @classmethod
    def _assign_data(cls, target, value):
        """Rebind eager storage, deferring any unsupported source dependency."""
        active = [
            item
            for item in (target, value)
            if isinstance(item, TracedTensor) and item.is_tracing
        ]
        source = active[0] if active else None
        if source is not None:
            source.validate_status((target, value))
        inputs = [item.proxy for item in active]
        native_value = TracedData.unwrap_traced_data(value)
        old_declaration = None
        if source is not None and isinstance(target, TracedTensor):
            key = layout_key(target)
            if source.context_obj._layout_index.get(key) is target:
                old_declaration = (key, target._new_alias(target.native))
        proxy = None
        error = None
        data_dependent_shape = getattr(value, "_data_dependent_shape", False)
        if source is not None and isinstance(native_value, torch.Tensor):
            if isinstance(value, TracedTensor) and value.is_tracing:
                proxy = value.proxy
            elif native_value.dtype not in _TORCH_DTYPE_TO_NAME:
                error = f"unsupported donor dtype {native_value.dtype}"
            elif type(value) is torch.Tensor or isinstance(value, TracedTensor):
                try:
                    parent = native_value._base
                    if isinstance(parent, TracedTensor) and parent.is_tracing:
                        if parent.context_obj is not source.context_obj:
                            raise RuntimeError("donor aliases a different active node")
                        native_parent = parent.native
                        if (
                            native_value.untyped_storage()._cdata
                            == native_parent.untyped_storage()._cdata
                            and native_value.storage_offset()
                            == native_parent.storage_offset()
                            and native_value.shape == native_parent.shape
                            and native_value.stride() == native_parent.stride()
                            and native_value.dtype == native_parent.dtype
                        ):
                            proxy = parent.proxy
                    if proxy is None:
                        proxy = cls._plain_view_proxy(native_value, source)
                    if proxy is None:
                        proxy = cls._plain_destination_proxy(native_value, source)
                    data_dependent_shape = proxy is not None
                    if proxy is None:
                        if isinstance(parent, TracedTensor) and parent.is_tracing:
                            raise RuntimeError("donor has an uncaptured traced view")
                        proxy = source._register_setitem_tensor(
                            native_value, "_data_source"
                        )
                except (RuntimeError, KeyError, ValueError, NotImplementedError) as exc:
                    error = str(exc)
            else:
                error = f"cannot capture storage aliases of {type(value).__name__}"
        # Rebinding an as_subclass alias would leave the receiver unchanged.
        # Let native validation run before logging or recording any failure.
        with torch._C.DisableTorchFunction():
            torch.Tensor.data.__set__(target, native_value)
        if old_declaration is not None:
            key, alias = old_declaration
            source.context_obj._layout_index[key] = alias
        if source is None:
            if isinstance(target, TracedTensor):
                target.output_port = None
            return None

        if error is not None:
            message = (
                f"Torch Tensor.data assignment in node '{source.context}': {error}"
            )
            _get_logger().error(
                f"{message}. Continuing eager execution; export requires the "
                "post-assignment value to be independent of the declared outputs."
            )
            proxy = source.create_failed_proxy(message, *inputs)
        elif type(value) is torch.Tensor:
            # Later uses of a raw donor must see writes through the rebound
            # receiver instead of freezing the donor's post-write sample.
            cls._promote_plain_tensor(value, "data_source", source.context_obj, proxy)
            value._data_dependent_shape = data_dependent_shape
        elif isinstance(value, TracedTensor) and not value.is_tracing:
            bind_proxy(value, value.name, source.context_obj, proxy)
        name = target.name if isinstance(target, TracedTensor) else "data_assignment"
        if isinstance(target, TracedTensor):
            # Storage rebinding changes this object, not its old storage aliases.
            # The proxy setter records copy_, which would mutate those aliases.
            bind_proxy(target, name, source.context_obj, proxy)
        else:
            cls._promote_plain_tensor(target, name, source.context_obj, proxy)
        target._data_dependent_shape = data_dependent_shape
        return None

    def clear_tracing_state(self) -> torch.Tensor:
        """Undo :meth:`_promote_plain_tensor`, returning a plain ``torch.Tensor``.

        The proxy points at one graph, so a tensor that outlives
        the pass that promoted it has to shed that provenance before the next
        pass can describe it.
        """
        for attribute in ("_name", "_context", "_proxy", "_output_port"):
            self.__dict__.pop(attribute, None)
        self.__class__ = torch.Tensor
        return self

    def _shed_replaced_graph(self) -> bool:
        """Drop stale provenance so the caller can re-enter as a plain tensor.

        Torch reaches its in-place writes through methods on this class rather
        than through ``__torch_function__``, so each one has to notice a carrier
        left over from a replaced graph itself. Re-entering after the swap sends
        the call to ``torch.Tensor``, whose dispatch reaches
        ``_handle_plain_assignment`` and re-promotes the buffer against the graph
        being built now.
        """
        if not self.describes_replaced_graph():
            return False
        self.clear_tracing_state()
        return True

    def _record_assignment(self, key, value, real_value):
        """Record one functional assignment and update this object's proxy."""
        # Full replacement of an actual alias already describes the same storage.
        if (
            isinstance(value, TracedTensor)
            and self.proxy is value.proxy
            and self._is_full_assignment_key(key)
        ):
            return True

        if has_variable_inputs(self._context):
            site = get_caller_location()
            if site not in self._context.assignment_sites:
                self._context.assignment_sites.append(site)

        if isinstance(value, TracedScalar):
            if not value.is_recording:
                value = real_value = settled_value(value)
            else:
                # The assignment source must be a tensor in the graph, but a
                # traced scalar's proxy is a Python number there.
                value = self._context.tracer.create_proxy(
                    "call_function", torch.scalar_tensor, (value.proxy,), {}
                )
        value_proxy = value.proxy if isinstance(value, TracedTensor) else value
        return self._update_setitem_proxy(key, value_proxy, real_value=real_value)

    @classmethod
    def _plain_view_proxy(cls, target, source):
        """Capture a plain parent's basic slice before its first traced write."""
        if not source.is_tracing:
            return None
        parent = target._base
        if parent is None:
            parent = getattr(target, "_leapp_plain_view_parent", None)
        if isinstance(parent, cls):
            if (
                getattr(target, "_leapp_plain_view_parent", None) is not parent
                or not parent.is_tracing
                or parent.context_obj is not source.context_obj
            ):
                return None
            raw_parent = parent.tensor
        elif type(parent) is torch.Tensor:
            raw_parent = parent
        else:
            return None
        if (
            raw_parent.ndim != target.ndim
            or raw_parent.dtype != target.dtype
            or not raw_parent.is_contiguous()
            or raw_parent.storage_offset() != 0
            or raw_parent.numel() == 0
            or any(stride <= 0 for stride in raw_parent.stride())
            or raw_parent.numel() * raw_parent.element_size()
            != raw_parent.untyped_storage().nbytes()
            or tuple(target.stride()) != tuple(raw_parent.stride())
            or target.untyped_storage()._cdata != raw_parent.untyped_storage()._cdata
        ):
            return None

        offset = target.storage_offset()
        key = []
        for size, stride, extent in zip(
            raw_parent.shape, raw_parent.stride(), target.shape
        ):
            start, offset = divmod(offset, stride)
            if start + extent > size:
                return None
            key.append(slice(start, start + extent))
        if offset:
            return None
        if type(parent) is torch.Tensor:
            # Existing captured aliases retain their stricter provenance checks.
            if cls._plain_destination_proxy(parent, source) is not None:
                return None
            # The captured buffer must also be mutable after inference mode ends.
            with torch.inference_mode(False):
                proxy = source._register_setitem_tensor(
                    parent.clone().detach(), "_view_destination"
                )
            cls._promote_plain_tensor(parent, source.name, source.context_obj, proxy)
        # Native slicing keeps the existing copy_/functionalization lowering;
        # as_strided would introduce unsupported ONNX scatter operations.
        return parent[tuple(key)].proxy

    @classmethod
    def _plain_destination_proxy(cls, target, source):
        """Resolve exact aliases; reject shared storage with an uncaptured view."""
        if not source.is_tracing or target.numel() == 0:
            return None
        context = source.context_obj
        key = layout_key(target)
        if key is not None and key == layout_key(source):
            return source.proxy
        declared = context.find_declared_alias(target)
        if declared is not None:
            return declared.proxy

        destination = target.untyped_storage()

        def overlaps(storage):
            if storage.device != destination.device:
                return False
            start, other_start = destination.data_ptr(), storage.data_ptr()
            return (
                destination.nbytes() > 0
                and storage.nbytes() > 0
                and start < other_start + storage.nbytes()
                and other_start < start + destination.nbytes()
            )

        # Allocation snapshots are weak: expired allocations cannot match a
        # reused address. Compare byte spans as separate storage wrappers can
        # expose the same physical memory, including Torch/NumPy round trips.
        for node in context.graph.nodes:
            layout = node.meta.get(STORAGE_LAYOUT_META_KEY)
            if layout is None:
                continue
            storage = torch.UntypedStorage._new_with_weak_ptr(layout.identity.cdata)
            if storage is None or not overlaps(storage):
                continue
            if (
                target.data_ptr() == storage.data_ptr()
                and tuple(target.shape) == layout.shape
                and tuple(target.stride()) == layout.strides
                and target.dtype == layout.dtype
            ):
                return Proxy(node, context.tracer)
            raise RuntimeError(
                "Plain destination has shared storage with a captured tensor "
                "but no captured view relationship; use the traced destination view"
            )
        if overlaps(source.tensor.untyped_storage()):
            raise RuntimeError(
                "Plain destination has shared storage with its source but no "
                "captured view relationship; use the traced destination view"
            )
        return None

    @classmethod
    def _handle_plain_assignment(cls, func, args=(), kwargs=None):
        """Promote a plain destination, then re-enter assignment or copy.

        Full replacement preserves independent graph storage for independent
        buffers. Partial writes register the pre-write destination as a graph
        constant and use it as the promoted proxy.
        """
        kwargs = kwargs or {}
        func_name = getattr(func, "__name__", "")
        is_setitem = func_name == "__setitem__" and len(args) >= 3
        is_copy = func_name == "copy_" and len(args) >= 2
        if not (is_setitem or is_copy):
            return False, None

        target = args[0]
        if type(target) is not torch.Tensor:
            return False, None

        key = args[1] if is_setitem else Ellipsis
        value = args[2] if is_setitem else args[1]
        anchor = TracedTensor.find_traced_tensor((key, value))
        if anchor is None or not cls._is_supported_index_key(key):
            return False, None
        anchor.validate_status((key, value))

        full_replacement = (
            isinstance(value, TracedTensor)
            and cls._is_full_assignment_key(key)
            and tuple(target.shape) == tuple(value.shape)
            and target.dtype == value.dtype
        )
        existing_proxy = cls._plain_view_proxy(target, anchor)
        if existing_proxy is None:
            existing_proxy = cls._plain_destination_proxy(target, anchor)
        if existing_proxy is not None:
            dest_proxy = existing_proxy
        elif full_replacement:
            if value.is_tracing:
                dest_proxy = anchor.context_obj.tracer.create_proxy(
                    "call_function",
                    torch.empty_strided,
                    (tuple(target.shape), tuple(target.stride())),
                    {"dtype": target.dtype, "device": target.device},
                )
            else:
                dest_proxy = value.proxy
        else:
            dest_proxy = anchor._register_setitem_tensor(
                target.clone().detach(), "_setitem_destination"
            )
        cls._promote_plain_tensor(target, anchor.name, anchor.context_obj, dest_proxy)
        if full_replacement:
            # Initialize independent storage through a real graph copy, keeping
            # the destination layout for subsequent views and mutations.
            if is_copy:
                target.tensor.copy_(
                    value.tensor, non_blocking=kwargs.get("non_blocking", False)
                )
            else:
                target.tensor[key] = value.tensor
            target.proxy = value.proxy
            target.output_port = value.output_port
            return True, target if is_copy else None
        if is_copy:
            return True, target.copy_(
                value, non_blocking=kwargs.get("non_blocking", False)
            )
        target[key] = value
        return True, None

    @classmethod
    def _handle_functional_inplace(cls, func, args=(), kwargs=None):
        """Record a supported Tensor method while preserving its receiver.

        A plain receiver is first promoted with its pre-write value registered
        as a graph constant. Already-traced receivers use the same lowering,
        avoiding method-descriptor conversion into an allocating operation.
        """
        kwargs = kwargs or {}
        func_name = getattr(func, "__name__", "")
        if not args:
            return False, None

        target = args[0]
        if type(target) is not torch.Tensor and not isinstance(target, cls):
            return False, None

        spec = cls._functional_inplace_spec(func_name)
        if spec is None:
            exact_inplace = getattr(torch, func_name, None)
            functional = getattr(torch, func_name[:-1], None)
            if callable(exact_inplace) and not callable(functional):
                return False, None
            if func_name.endswith("_") and not func_name.startswith("__"):
                _get_logger().fatal(
                    f"TracedTensor cannot safely lower in-place method "
                    f"{func_name}: no deterministic functional ATen schema "
                    f"with the same call contract was found.",
                    error_type=NotImplementedError,
                )
            return False, None

        functional, mutates_metadata = spec
        operands = args[1:]
        if type(target) is torch.Tensor:
            anchor = cls.find_traced_tensor((operands, kwargs))
            if anchor is None:
                return False, None
            anchor.validate_status(operands, kwargs)
            dest_proxy = cls._plain_view_proxy(target, anchor)
            if dest_proxy is None:
                dest_proxy = anchor._register_setitem_tensor(
                    target.clone().detach(), "_inplace_destination"
                )
            cls._promote_plain_tensor(
                target, anchor.name, anchor.context_obj, dest_proxy
            )

        return True, target._apply_inplace(
            functional,
            func_name,
            *operands,
            _mutates_metadata=mutates_metadata,
            **kwargs,
        )

    @classmethod
    def _handle_scripted_call(
        cls,
        func,
        traced_tensor,
        real_args,
        real_kwargs,
        tensor_out,
        args=(),
        kwargs=None,
    ):
        """Handle TorchScript calls by decomposing or rewrapping outputs.

        Returns:
            tuple[bool, object]: (handled, result). When handled is True, result
            should be returned directly from __torch_function__.
        """
        if kwargs is None:
            kwargs = {}

        func_type_name = type(func).__name__
        func_module = type(func).__module__ if hasattr(type(func), "__module__") else ""

        is_scripted = (
            "ScriptMethod" in func_type_name or "ScriptModule" in func_type_name
        )

        if not is_scripted:
            if func_module.startswith("torch.jit") or func_module.startswith(
                "torch._C"
            ):
                if hasattr(func, "__self__") and hasattr(func.__self__, "__class__"):
                    self_class_name = func.__self__.__class__.__name__
                    is_scripted = "Script" in self_class_name

        if not is_scripted:
            return False, None

        fx_module = TracedTensor._handle_TS_decomposition(func, real_args, real_kwargs)
        if fx_module is not None:
            return True, fx_module(*args, **kwargs)

        if isinstance(tensor_out, (tuple, list)):
            result = []
            for t in tensor_out:
                if isinstance(t, torch.Tensor):
                    result.append(traced_tensor._new(t, traced_tensor.proxy))
                else:
                    result.append(t)
            return True, type(tensor_out)(result)
        if isinstance(tensor_out, torch.Tensor):
            return True, traced_tensor._new(tensor_out, traced_tensor.proxy)
        return True, tensor_out

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        """Intercept torch operations to record them in the graph.

        Size queries on tensors with data-dependent shapes are answered with
        traced sizes; every other call is recorded by ``_record_torch_function``.
        """
        if kwargs is None:
            kwargs = {}
        sizes = cls._variable_size_query(func, args, kwargs)
        if sizes is not None:
            return sizes
        return cls._traced_torch_function(func, types, args, kwargs)

    @classmethod
    def _variable_size_query(cls, func, args, kwargs):
        """Answer function-form size reads in a node with variable inputs.

        ``x.shape``, ``x.size()`` and ``x.numel()`` are answered by the
        overrides below. ``torch.numel(x)``, ``x.nelement()`` and unbound calls
        such as ``torch.Tensor.size(x, 1)`` arrive here instead.
        """
        is_shape = getattr(func, "__self__", None) is torch._C.TensorBase.shape
        if not is_shape and func not in _SIZE_READS:
            return None
        receiver = args[0] if args else kwargs.get("input")
        if not isinstance(receiver, TracedTensor) or not enabled(receiver):
            return None
        if is_shape:
            return receiver.shape
        if func is torch._C.TensorBase.size:
            return receiver.size(args[1] if len(args) > 1 else kwargs.get("dim"))
        return receiver.numel()

    @classmethod
    @suppress_dynamic_shape_tracing
    def _traced_torch_function(cls, func, types, args, kwargs):
        sizes = cls._traced_size_query(func, args, kwargs)
        if sizes is not None:
            return sizes
        args, kwargs = graph_sizes(args), graph_sizes(kwargs)
        result = cls._record_torch_function(func, types, args, kwargs)
        if cls._makes_data_dependent_shape(func, args, kwargs):
            cls._mark_data_dependent_shape(result)
        return result

    @classmethod
    def _record_torch_function(cls, func, types, args=(), kwargs=None):
        """Execute ``func`` on the real tensors and record it in the graph.

        This method is called by PyTorch whenever a torch function is applied
        to this object. We execute the operation on the real tensor and record
        it in the FX graph.
        """
        if kwargs is None:
            kwargs = {}

        # The inherited data descriptor dispatches bound __get__/__set__
        # wrappers, which cannot be recorded directly in an FX graph.
        is_data_assignment = (
            getattr(func, "__self__", None) is torch.Tensor.data
            and func.__name__ == "__set__"
        )
        if getattr(func, "__self__", None) is torch.Tensor.data:
            if func.__name__ == "__get__":
                func = torch.detach

        stale = False

        def shed_replaced_graph(value):
            nonlocal stale
            if isinstance(value, TracedTensor) and value.describes_replaced_graph():
                value.clear_tracing_state()
                stale = True
            return value

        TracedData._map_structure((args, kwargs), shed_replaced_graph)
        if stale and not is_data_assignment:
            return func(*args, **kwargs)

        # TODO: revise numpy code when implementing numpy side of tracing
        if func is torch.from_numpy:
            if len(args) == 1 and isinstance(args[0], TracedTensor):
                return args[0]  # Already a TracedTensor, no conversion needed

        traced_tensor = TracedTensor.find_traced_tensor((args, kwargs))

        # Finalize shared output proxies before executing Torch or reading its
        # arguments' proxies, including the mutation handlers below. Graph
        # insertion is too late, and view-only ops emit no CUDA callback.
        if traced_tensor is not None:
            cls._close_warp_segment()

        if is_data_assignment:
            return cls._assign_data(*args, **kwargs)

        # A carrier is an alias, which Torch refuses to detach in place, and the
        # autograd state detach_ edits is never read while tracing.
        if (
            getattr(func, "__name__", "") == "detach_"
            and args
            and isinstance(args[0], TracedTensor)
        ):
            return args[0]

        # A plain receiver must be promoted before method-descriptor conversion
        # turns an in-place method into an allocating function.
        handled, result = cls._handle_plain_assignment(func, args, kwargs)
        if handled:
            return result

        handled, result = cls._handle_functional_inplace(func, args, kwargs)
        if handled:
            return result

        # Convert method descriptors to function equivalents for TorchScript compatibility
        # Pass context if we have a traced_tensor for better error messages
        context_name = traced_tensor.context if traced_tensor is not None else None
        func = cls._convert_method_descriptor(func, context_name)

        if traced_tensor is None:
            # Fallback to default behavior if no TracedTensor found
            return NotImplemented

        # Extract real tensors for actual computation
        real_args = tuple(TracedTensor.unwrap_traced_tensor(arg) for arg in args)
        real_kwargs = {
            k: TracedTensor.unwrap_traced_tensor(v) for k, v in kwargs.items()
        }
        # Only args[0]: donor/mutation tracking is receiver-only; out=/foreach stay as today.
        receiver = args[0] if args and isinstance(args[0], TracedTensor) else None
        real_receiver = real_args[0] if receiver is not None else None
        receiver_version = cls._safe_tensor_version(real_receiver)

        # ================== EXECUTE THE ACTUAL OPERATION ==================
        tensor_out = func(*real_args, **real_kwargs)
        # ================== END OF EXECUTE THE ACTUAL OPERATION ===========
        receiver_was_mutated = (
            receiver_version is not None
            and cls._safe_tensor_version(real_receiver) != receiver_version
        )
        # Inference tensors do not expose version counters. Conservatively
        # record an operation that returns its exact receiver so a possible
        # mutation is not silently discarded as an unchanged alias.
        receiver_requires_proxy_update = receiver_was_mutated or (
            receiver_version is None
            and isinstance(tensor_out, torch.Tensor)
            and tensor_out is real_receiver
            and getattr(func, "__name__", "") not in cls._NON_MUTATING_CONVERSION_NAMES
        )

        # Inactive contexts execute eagerly. A mutated receiver is returned as
        # itself so in-place calls keep their identity; derived results are new
        # data and stay native.
        if not traced_tensor.validate_status(args, kwargs):
            # Confirmed mutations invalidate provenance first; known equivalent
            # copies preserve it before the conservative inference-tensor fallback,
            # since no-op contiguous()/cpu() calls can also return their receiver.
            if receiver_was_mutated and receiver is not None:
                receiver.output_port = None
                return receiver
            if cls._is_equivalent_copy(func, traced_tensor, tensor_out, args):
                return traced_tensor.preserve_port(tensor_out)
            if receiver_requires_proxy_update and receiver is not None:
                receiver.output_port = None
                return receiver
            return tensor_out

        # ================== SPECIAL CASES IN HANDLING ==================
        handled, result = cls._handle_scripted_call(
            func,
            traced_tensor,
            real_args,
            real_kwargs,
            tensor_out,
            args,
            kwargs,
        )
        if handled:
            return result

        # ================== SPECIAL CASES IN HANDLING ==================

        # Sample-layout equality proves identity only for static shapes.
        # Only an unmodified receiver may donate its proxy; adopting an out=
        # destination would discard the operation that wrote it.
        variable = has_variable_inputs(traced_tensor.context_obj)
        if (
            receiver is not None
            and not receiver_requires_proxy_update
            and not variable
            and is_same_value(receiver, tensor_out)
        ):
            return receiver._new_alias(tensor_out)

        def extract_proxy_leaf(item):
            if isinstance(item, (TracedTensor, TracedScalar)):
                return item.proxy
            if isinstance(item, torch.nn.Parameter):
                # Inline parameters as constants for ONNX/JIT freezing.
                return traced_tensor._context._get_parameter_constant(item)
            return item

        # Extract proxies for graph recording.
        proxy_args = TracedData._map_structure(args, extract_proxy_leaf)
        proxy_kwargs = TracedData._map_structure(kwargs, extract_proxy_leaf)

        # Record the operation in the graph
        proxy_out = traced_tensor._context.tracer.create_proxy(
            "call_function", func, proxy_args, proxy_kwargs
        )

        if (
            receiver_requires_proxy_update
            and isinstance(tensor_out, torch.Tensor)
            and tensor_out is real_receiver
        ):
            update_proxy(
                receiver,
                receiver._name_from_proxy(proxy_out),
                receiver.context_obj,
                proxy_out,
            )
            return receiver

        # Handle multiple outputs (e.g., torch.split returns a tuple)
        if isinstance(tensor_out, (tuple, list)):
            # For operations that return tuples, we need to index the proxy for each output
            result = []
            for i, t in enumerate(tensor_out):
                if isinstance(t, torch.Tensor):
                    # Create a proxy for this specific output by indexing
                    item_proxy = traced_tensor._context.tracer.create_proxy(
                        "call_function", operator.getitem, (proxy_out, i), {}
                    )
                    result.append(traced_tensor._new(t, item_proxy))
                else:
                    result.append(t)
            return type(tensor_out)(result)
        elif isinstance(tensor_out, torch.Tensor):
            return traced_tensor._new(tensor_out, proxy_out)
        elif func is torch.Tensor.item and type(tensor_out) in (int, float):
            # A numeric ``.item()`` keeps its runtime value. A bool result
            # stays plain: Python cannot subclass bool to carry a proxy.
            return TracedScalar.wrap(
                tensor_out,
                traced_tensor._name_from_proxy(proxy_out),
                traced_tensor._context,
                proxy_out,
            )
        else:
            # Other non-tensor returns (e.g., .tolist()) leave the graph.
            return tensor_out

    # =========================================================================
    # Data-Dependent Shapes
    # =========================================================================

    @classmethod
    def _makes_data_dependent_shape(cls, func, args, kwargs) -> bool:
        """Whether ``func``'s result has a size that depends on input values."""
        name = getattr(func, "__name__", "")
        if name in cls._DATA_DEPENDENT_SHAPE_NAMES:
            return True
        if name == "where" and len(args) == 1 and not kwargs:
            return True
        found = False

        def visit(item):
            nonlocal found
            if isinstance(item, TracedInt) or (
                isinstance(item, TracedTensor) and item._data_dependent_shape
            ):
                found = True
            return item

        TracedData._map_structure((args, kwargs), visit)
        return found

    @staticmethod
    def _mark_data_dependent_shape(result):
        def mark(item):
            if isinstance(item, TracedTensor):
                item._data_dependent_shape = True
            return item

        TracedData._map_structure(result, mark)

    @classmethod
    def _traced_size_query(cls, func, args, kwargs):
        """Answer ``shape``/``size()``/``numel()`` with traced sizes, else None."""
        receiver = args[0] if args else kwargs.get("input")
        if not isinstance(receiver, TracedTensor):
            return None
        if not receiver._data_dependent_shape or receiver.describes_replaced_graph():
            return None
        is_shape = getattr(func, "__self__", None) is torch._C.TensorBase.shape
        is_numel = func in (torch._C.TensorBase.numel, torch.numel)
        if not (is_shape or func is torch._C.TensorBase.size or is_numel):
            return None
        if not receiver.validate_status(args[1:], kwargs):
            return None
        if is_numel:
            proxy = receiver._context.tracer.create_proxy(
                "call_method", "numel", (receiver.proxy,), {}
            )
            return receiver._new_int(receiver.tensor.numel(), proxy)
        dim = None if is_shape else (args[1] if len(args) > 1 else kwargs.get("dim"))
        if dim is not None:
            return receiver._traced_dim(dim)
        return tuple(receiver._traced_dim(d) for d in range(receiver.tensor.dim()))

    def _traced_dim(self, dim: int) -> TracedInt:
        proxy = self._context.tracer.create_proxy(
            "call_method", "size", (self.proxy, dim), {}
        )
        return self._new_int(self.tensor.shape[dim], proxy)

    def _new_int(self, value: int, proxy: Proxy) -> TracedInt:
        """Wrap an integer graph value read from this tensor in its node."""
        return TracedInt(value, self._name_from_proxy(proxy), self._context, proxy)

    # =========================================================================
    # Attribute Access
    # =========================================================================

    def __getattr__(self, name: str):
        """Forward unknown attributes to torch functions or tensor methods.

        This allows tensor methods like x.sum() to automatically work by
        forwarding to torch.sum(x), which then gets intercepted by
        __torch_function__ for graph recording.

        For attributes that don't have corresponding torch functions,
        we forward to the underlying tensor's attribute.
        """
        # Check __dict__ first for instance attributes such as the tracing state.
        # This is needed because torch.Tensor subclasses may not follow normal
        # attribute lookup for custom attributes
        if name in self.__dict__:
            return self.__dict__[name]

        # Handle in-place operations (methods ending with _)
        if name.endswith("_") and not name.startswith("_") and len(name) > 1:
            base_name = name[:-1]  # Remove trailing underscore
            torch_func = getattr(torch, base_name, None)

            if torch_func is not None and callable(torch_func):

                def inplace_method(*args, **kwargs):
                    if not self.is_tracing:
                        # Just call the in-place method on the tensor and return raw tensor
                        underlying = self.as_subclass(torch.Tensor)
                        method = getattr(underlying, name, None)
                        if method is not None:
                            method(
                                *TracedData.unwrap_traced_data(args),
                                **TracedData.unwrap_traced_data(kwargs),
                            )
                        self._output_port = None
                        return self

                    # Record as functional operation
                    result = torch_func(self, *args, **kwargs)

                    # Update internal state to maintain in-place semantics
                    if isinstance(result, TracedTensor):
                        with torch.no_grad():
                            self.copy_(result.tensor)
                        self.proxy = result.proxy

                    return self

                return inplace_method

        # Try to find a torch function with this name
        torch_func = getattr(torch, name, None)
        if torch_func is not None and callable(torch_func):
            # Return a wrapper that calls the torch function with self as first arg
            def method(*args, **kwargs):
                return torch_func(self, *args, **kwargs)

            return method

        # Fall back to the underlying tensor's attribute via parent class
        try:
            attr = super().__getattr__(name)
        except AttributeError:
            attr = None

        if attr is not None:
            # If it's a callable method, wrap it to ensure it goes through __torch_function__
            if callable(attr):

                def wrapped_method(*args, **kwargs):
                    # Call the method on the underlying tensor
                    result = attr(*args, **kwargs)
                    # If result is a tensor, wrap it in TracedTensor
                    if isinstance(result, torch.Tensor):
                        if not self.validate_status():
                            return result
                        # Create a proxy node for this operation
                        self_proxy = self.proxy
                        proxy = self_proxy._tracer.create_proxy(
                            "call_method", name, (self_proxy,) + args, kwargs
                        )
                        return self._new(result, proxy)
                    return result

                return wrapped_method
            return attr

        # Attribute not found
        raise AttributeError(f"'TracedTensor' object has no attribute '{name}'")

    # =========================================================================
    # Special Methods: reshape and permute need custom handling
    # =========================================================================

    @property
    def shape(self):
        if enabled(self):
            return tuple(dimension(self, i) for i in range(self.tensor.ndim))
        return torch.Tensor.shape.__get__(self)

    def size(self, dim=None):
        if enabled(self):
            return self.shape if dim is None else dimension(self, dim)
        return torch.Tensor.size(self) if dim is None else torch.Tensor.size(self, dim)

    def numel(self):
        return numel(self) if enabled(self) else torch.Tensor.numel(self)

    @staticmethod
    def _normalize_shape_args(args):
        """Normalize Tensor method shape/dim args for torch function calls."""
        if len(args) == 1 and isinstance(args[0], (tuple, list)):
            return tuple(args[0])
        return args

    def reshape(self, *shape):
        """Reshape the tensor.

        Note: torch.reshape expects (tensor, shape) but tensor.reshape
        allows both reshape(shape) and reshape(*shape), so we handle both.
        """
        shape = self._normalize_shape_args(shape)
        return torch.reshape(self, shape)

    def permute(self, *dims):
        """Permute dimensions.

        Note: torch.permute expects (tensor, dims) but tensor.permute
        allows both permute(dims) and permute(*dims), so we handle both.
        """
        dims = self._normalize_shape_args(dims)
        return torch.permute(self, dims)

    # =========================================================================
    # Arithmetic Operators
    # =========================================================================

    def __add__(self, other):
        """Addition operator."""
        return torch.add(self, other)

    def __radd__(self, other):
        """Reverse addition operator."""
        # Keep commutative reverse ops tensor-first for exporter compatibility.
        return torch.add(self, other)

    def __sub__(self, other):
        """Subtraction operator."""
        return torch.sub(self, other)

    def __rsub__(self, other):
        """Reverse subtraction operator."""
        return torch.sub(other, self)

    def __mul__(self, other):
        """Multiplication operator."""
        return torch.mul(self, other)

    def __rmul__(self, other):
        """Reverse multiplication operator."""
        # Keep commutative reverse ops tensor-first for exporter compatibility.
        return torch.mul(self, other)

    def __truediv__(self, other):
        """Division operator."""
        return torch.div(self, other)

    def __rtruediv__(self, other):
        """Reverse division operator."""
        return torch.div(other, self)

    def __pow__(self, other):
        """Power operator."""
        return torch.pow(self, other)

    def __rpow__(self, other):
        """Reverse power operator."""
        return torch.pow(other, self)

    def __neg__(self):
        """Negation operator."""
        return torch.neg(self)

    def __matmul__(self, other):
        """Matrix multiplication operator (@)."""
        return torch.matmul(self, other)

    def __rmatmul__(self, other):
        """Reverse matrix multiplication operator (@)."""
        return torch.matmul(other, self)

    # =========================================================================
    # In-place Arithmetic Operators (for +=, -=, etc.)
    # =========================================================================

    def _apply_inplace(
        self,
        functional,
        inplace_name,
        *operands,
        _mutates_metadata=False,
        **kwargs,
    ):
        """Mutate this tensor in place, recording the operation functionally.

        Native eager execution preserves PyTorch's identity, casting, and error
        semantics. While tracing, the same operation is also evaluated from a
        pre-write snapshot so normal ``__torch_function__`` dispatch records
        its allocating form and the receiver can adopt that result's proxy.
        ``inplace_name`` is ``None`` for operations with no in-place form.
        """
        if self._shed_replaced_graph():
            if inplace_name is None:
                return self.copy_(functional(self, *operands, **kwargs))
            return getattr(self, inplace_name)(*operands, **kwargs)

        should_trace = self.validate_status(operands, kwargs)
        underlying = self.as_subclass(torch.Tensor)
        real_operands = TracedData.unwrap_traced_data(operands)
        real_kwargs = TracedData.unwrap_traced_data(kwargs)
        before = underlying.clone() if should_trace else None

        if inplace_name is None:
            underlying.copy_(functional(underlying, *real_operands, **real_kwargs))
        elif _mutates_metadata:
            # Shape/view mutations change the receiver's tensor metadata, not
            # its storage, so mutating an ``as_subclass`` alias is insufficient.
            with torch._C.DisableTorchFunction():
                getattr(torch.Tensor, inplace_name)(self, *real_operands, **real_kwargs)
        else:
            getattr(underlying, inplace_name)(*real_operands, **real_kwargs)

        if not should_trace:
            self._output_port = None
            return self

        source = self._new(before, self.proxy)
        result = functional(source, *operands, **kwargs)
        if isinstance(result, TracedTensor) and result.dtype != self.dtype:
            result = result.to(dtype=self.dtype)
        if isinstance(result, TracedTensor):
            if _mutates_metadata:
                bind_proxy(self, self.name, self._context, result.proxy)
            else:
                self.proxy = result.proxy
        self._output_port = None
        return self

    def __iadd__(self, other):
        """In-place addition (+=)."""
        return self._apply_inplace(torch.add, "add_", other)

    def __isub__(self, other):
        """In-place subtraction (-=)."""
        return self._apply_inplace(torch.sub, "sub_", other)

    def __imul__(self, other):
        """In-place multiplication (*=)."""
        return self._apply_inplace(torch.mul, "mul_", other)

    def __itruediv__(self, other):
        """In-place division (/=)."""
        return self._apply_inplace(torch.div, "div_", other)

    def __ipow__(self, other):
        """In-place power (**=)."""
        return self._apply_inplace(torch.pow, "pow_", other)

    def __imatmul__(self, other):
        """In-place matrix multiplication (@=)."""
        return self._apply_inplace(torch.matmul, None, other)

    # =========================================================================
    # In-place Methods (add_, mul_, etc.) - Must override since inherited from torch.Tensor
    # =========================================================================

    def add_(self, other, *, alpha=1):
        """In-place addition method."""
        return self._apply_inplace(torch.add, "add_", other, alpha=alpha)

    def sub_(self, other, *, alpha=1):
        """In-place subtraction method."""
        return self._apply_inplace(torch.sub, "sub_", other, alpha=alpha)

    def mul_(self, other):
        """In-place multiplication method."""
        return self._apply_inplace(torch.mul, "mul_", other)

    def div_(self, other, *, rounding_mode=None):
        """In-place division method."""
        return self._apply_inplace(
            torch.div, "div_", other, rounding_mode=rounding_mode
        )

    def pow_(self, exponent):
        """In-place power method."""
        return self._apply_inplace(torch.pow, "pow_", exponent)

    def index_add_(self, dim, index, source, *, alpha=1):
        """Accumulate into this receiver while recording a functional update."""
        if not self.is_tracing:
            self.tensor.index_add_(
                dim,
                TracedTensor.unwrap_traced_tensor(index),
                TracedTensor.unwrap_traced_tensor(source),
                alpha=alpha,
            )
            self._output_port = None
            return self

        # Descriptor conversion would otherwise discard the receiver mutation.
        return self.copy_(torch.index_add(self, dim, index, source, alpha=alpha))

    def polygamma_(self, n):
        """Handle the functional form's reversed ``n, input`` arguments."""
        return self._apply_inplace(
            lambda tensor, order: torch.polygamma(order, tensor),
            "polygamma_",
            n,
        )

    def copy_(self, src, non_blocking=False):
        """Copy ``src`` into this tensor and record a full functional write."""
        self._close_warp_segment()
        if self._shed_replaced_graph():
            return self.copy_(src, non_blocking=non_blocking)
        real_value = TracedTensor.unwrap_traced_tensor(src)
        self.tensor.copy_(real_value, non_blocking=non_blocking)

        if not self.validate_status((Ellipsis, src)):
            self.overwrite_port(Ellipsis, src)
            return self

        if not self._record_assignment(Ellipsis, src, real_value):
            _get_logger().warning(
                "TracedTensor.copy_ cannot be lowered functionally; "
                "recording raw __setitem__, which may not export."
            )
            value_proxy = src.proxy if isinstance(src, TracedTensor) else src
            self.proxy = self._context.tracer.create_proxy(
                "call_method",
                "__setitem__",
                (self.proxy, Ellipsis, value_proxy),
                {},
            )
        return self

    # =========================================================================
    # Comparison Operators
    # =========================================================================

    def __gt__(self, other):
        """Greater than operator."""
        return torch.gt(self, other)

    def __lt__(self, other):
        """Less than operator."""
        return torch.lt(self, other)

    def __ge__(self, other):
        """Greater than or equal operator."""
        return torch.ge(self, other)

    def __le__(self, other):
        """Less than or equal operator."""
        return torch.le(self, other)

    def __eq__(self, other):
        """Equal operator."""
        return torch.eq(self, other)

    def __ne__(self, other):
        """Not equal operator."""
        return torch.ne(self, other)

    # Elementwise __eq__ nulls the inherited hash, which breaks any identity
    # set a carrier lands in, including nn.Module's own member traversal.
    __hash__ = torch.Tensor.__hash__

    # =========================================================================
    # Indexing Operations
    # =========================================================================

    def __getitem__(self, key):
        """Indexing operator; see ``_traced_getitem``.

        Boolean masks, data-dependent operands, and traced sizes in the key
        give a result whose size depends on input values.
        """
        result = self._traced_getitem(key)
        dependent = self._data_dependent_shape

        def visit(item):
            nonlocal dependent
            if isinstance(item, TracedInt) or (
                isinstance(item, TracedTensor)
                and (item._data_dependent_shape or item.tensor.dtype == torch.bool)
            ):
                dependent = True
            return item

        TracedData._map_structure(key, visit)
        if dependent:
            self._mark_data_dependent_shape(result)
        return result

    def _traced_getitem(self, key):
        """Indexing operator for TracedTensor.

        Supports all Python indexing operations: slicing, integer indexing,
        tensor indexing, etc. The operation is recorded in the computation graph.

        Whole-key traced masks/indices retain their specialized lowerings.
        Tuple/mixed traced indices are converted to FX proxies and recorded as
        operator.getitem so augmented assignment can write the result back.
        """
        self._close_warp_segment()

        # Check for boolean mask indexing with TracedTensor
        if isinstance(key, TracedTensor):
            result_tensor = self.tensor[key.tensor]

            if not self.validate_status(args=(key,)):
                return result_tensor

            # Check if it's a boolean tensor (mask)
            if key.dtype == torch.bool:
                proxy_out = self._context.tracer.create_proxy(
                    "call_function", torch.masked_select, (self.proxy, key.proxy), {}
                )
                return self._new(result_tensor, proxy_out)

            if key.dtype not in (torch.int32, torch.int64):
                raise NotImplementedError(
                    "Advanced indexing with TracedTensor indices is only auto-lowered "
                    "for integer index tensors. "
                    f"Received dtype {key.dtype}."
                )

            flat_index_proxy = self._context.tracer.create_proxy(
                "call_method", "reshape", (key.proxy, (-1,)), {}
            )
            proxy_out = self._context.tracer.create_proxy(
                "call_function",
                torch.index_select,
                (self.proxy, 0, flat_index_proxy),
                {},
            )

            if key.ndim > 1:
                output_shape = tuple(key.shape) + tuple(self.shape[1:])
                proxy_out = self._context.tracer.create_proxy(
                    "call_method", "reshape", (proxy_out, output_shape), {}
                )
            return self._new(result_tensor, proxy_out)

        # Traced integers are plain graph values that operator.getitem accepts
        # directly, including as slice bounds and steps, so only traced
        # tensors and arrays need the mixed-index lowering.
        if _find_traced_array(key) is not None:
            if not self._is_supported_index_key(key):
                _get_logger().fatal(
                    "Mixed traced indexing supports boolean and integer "
                    "tensor indices combined with basic Python indices.",
                    error_type=NotImplementedError,
                )
            real_key = TracedData.unwrap_traced_data(key)
            result_tensor = self.tensor[real_key]
            if not self.validate_status(args=(key,)):
                return result_tensor
            proxy_out = self._create_getitem_proxy(key)
            return self._new(result_tensor, proxy_out)

        key = graph_sizes(key)
        result_tensor = self.tensor[key]

        if not self.validate_status(args=(key,)):
            return result_tensor

        # A key covering the whole tensor, such as ``[:]``, selects nothing and
        # yields the same value. A narrowing key does not and keeps its node.

        variable = has_variable_inputs(self.context_obj)
        components = key if isinstance(key, tuple) else (key,)
        identity = all(
            k is Ellipsis
            or (
                isinstance(k, slice)
                and k.start is None
                and k.stop is None
                and k.step in (None, 1)
            )
            for k in components
        )
        if (
            find_recording_int(key) is None
            and (not variable or identity)
            and is_same_value(self, result_tensor)
        ):
            return self._new_alias(result_tensor)

        proxy_out = self._context.tracer.create_proxy(
            "call_function",
            operator.getitem,
            (self.proxy, TracedData.extract_proxy(key)),
            {},
        )
        if isinstance(result_tensor, torch.Tensor):
            return self._new(result_tensor, proxy_out)
        return result_tensor

    def __setitem__(self, key, value):
        """Indexed assignment with functional ``index_put`` lowering.

        Plain destinations may re-enter here after
        ``_handle_plain_assignment`` promotes them and installs a destination
        constant as this tensor's proxy.
        """
        self._close_warp_segment()
        if self._shed_replaced_graph():
            self[key] = value
            return
        key = graph_sizes(key)
        real_key = TracedData.unwrap_traced_data(key)
        real_value = TracedTensor.unwrap_traced_tensor(value)
        self.tensor[real_key] = real_value

        if not self.validate_status((key, value)):
            self.overwrite_port(key, value)
            return

        if not self._record_assignment(key, value, real_value):
            _get_logger().warning(
                f"TracedTensor assignment with key {key!r} cannot be lowered "
                "functionally; recording raw __setitem__, which may not export."
            )
            value_proxy = value.proxy if isinstance(value, TracedTensor) else value
            self.proxy = self._context.tracer.create_proxy(
                "call_method", "__setitem__", (self.proxy, key, value_proxy), {}
            )

    # =========================================================================
    # Magic Methods
    # =========================================================================

    def __len__(self) -> int:
        """Length operator for TracedTensor."""
        return self.tensor.__len__()

    def __str__(self) -> str:
        """String representation of TracedTensor."""
        return f"TracedTensor({self.tensor})"

    def __repr__(self) -> str:
        """String representation of TracedTensor."""
        return f"TracedTensor({self.tensor})"

    def __format__(self, format_spec: str) -> str:
        """Format the TracedTensor by delegating to the underlying tensor."""
        return self.tensor.__format__(format_spec)

    # =========================================================================
    # Type Conversion Methods
    # =========================================================================

    def to(self, *args, **kwargs):
        """Convert tensor to different dtype or device.

        Note: This requires special handling because .to() is a tensor method,
        not a torch.* function, so __torch_function__ doesn't intercept it.
        """
        result_tensor = self.tensor.to(*args, **kwargs)

        if not self.validate_status():
            # A device or memory-format move keeps the values; a cast does not.
            if result_tensor.dtype == self.dtype:
                return self.preserve_port(result_tensor)
            return result_tensor

        # A no-op conversion hands back this exact buffer, so it is the same
        # value rather than a new one. A cast or a device move allocates.
        if is_same_value(self, result_tensor):
            return self._new_alias(result_tensor)

        # For type conversions, we track it as an operation
        proxy_out = self._context.tracer.create_proxy(
            "call_method", "to", (self.proxy,) + args, kwargs
        )
        return self._new(result_tensor, proxy_out)

    def numpy(self):
        """Convert to numpy array, preserving tracing as TracedNpArray.

        If tracing is active, returns a TracedNpArray that shares the proxy
        and context, allowing the trace to continue across the conversion.

        If not tracing, returns a regular numpy array.

        Returns:
            TracedNpArray if tracing, else np.ndarray
        """
        np_data = self.as_subclass(torch.Tensor).detach().cpu().numpy()

        # A CPU tensor's ``.numpy()`` hands back its own bytes, so the result is
        # a second carrier over the same FX handle. A CUDA source is
        # copied by the ``cpu()`` above and keeps an independent root, which the
        # pointer comparison establishes without a device test here.
        #
        # Conversion is representation-only, so both active and inactive
        # sources forward their complete tracing state.
        from leapp.leapp_graph.datatypes import as_traced

        return self.preserve_port(
            as_traced(
                np_data, self.name, self.context_obj, conversion_proxy(self, np_data)
            )
        )

    def __array__(self, dtype=None, copy=None):
        """NumPy array protocol - called by np.array(), np.asarray(), etc.

        This allows seamless conversion to numpy while preserving tracing.

        Args:
            dtype: Optional dtype for the resulting array
            copy: Optional copy flag (NumPy 2.0+)
                - None: Copy only if necessary (default)
                - True: Always copy
                - False: Never copy; raise ValueError if copy required

        Returns:
            TracedNpArray if tracing, else np.ndarray
        """
        result = self.numpy()

        # Check if dtype change requires a copy
        needs_dtype_copy = dtype is not None and dtype != result.dtype

        # copy=False but copy is required → raise error (NumPy 2.0 semantics)
        if copy is False and needs_dtype_copy:
            _get_logger().fatal(
                f"Unable to avoid copy while creating an array with dtype {dtype} "
                f"from array with dtype {result.dtype}.",
                error_type=ValueError,
            )

        if needs_dtype_copy:
            result = result.astype(dtype)

        if copy is True:
            result = result.copy()

        return result


# =============================================================================
# Traced integer arguments
# =============================================================================


def _find_traced_array(obj):
    """First traced value in ``obj`` other than a traced scalar, else None."""
    found = None

    def visit(item):
        nonlocal found
        if (
            found is None
            and isinstance(item, TracedData)
            and not isinstance(item, TracedScalar)
        ):
            found = item
        return item

    TracedData._map_structure(obj, visit)
    return found
