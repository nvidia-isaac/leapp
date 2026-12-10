# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Route native Warp dispatch and array/lifecycle hooks into APIC segments.

Saved module aliases are redirected for the tracing session and restored at stop.
TracedWpArray owns array provenance and mutation; WarpOp closes the segment and
publishes its runner outputs, including aliases created before closure.
"""

from typing import Any, Callable
from types import ModuleType
import contextlib
import functools
import sys

import torch
from torch.fx.proxy import Proxy
from torch.multiprocessing.reductions import StorageWeakRef
import warp as wp
from warp._src import function_dispatch as warp_function_dispatch

from leapp.utils.caller_identity import (
    caller_identity_has_same_anchor,
    get_caller_stack_identity,
)
from leapp.utils.logging import _get_logger

from .._attribute_patching import AttributePatchRegistry
from ..proxy import STORAGE_LAYOUT_META_KEY, conversion_proxy
from .cupti_oracle import WarpCudaOracle
from .session import WarpTraceSession, inside_native_warp_call
from .traced_wp_array import TracedWpArray, unwrap_non_warp_traced_data
from .warp_segment import WarpSegment


class WarpPatchBackend:
    """Warp monkeypatch backend and per-session trace routing.

    Patches loaded ``warp`` callables during :meth:`install` and records calls
    into the active :class:`~leapp.leapp_graph.datatypes.warp.warp_segment.WarpSegment`
    while a :class:`~leapp.leapp_graph.warp_op.WarpOp` block is open.
    """

    def __init__(self, *, source_recovery: str = "auto") -> None:
        self._source_recovery = source_recovery
        self._patches = AttributePatchRegistry()
        self._previous_overrides_enabled: bool | None = None
        self._wrappers_by_original_id: dict[int, Any] = {}
        self._session: Any | None = None
        self._installed = False
        self._boundary_function_ids: set[int] = set()
        self._sync_boundary_function_ids: set[int] = set()
        self._readback_boundary_function_ids: set[int] = set()
        self._boundary_array_init_id: int | None = None
        self._full_copy_function_id: int | None = None
        self._cuda_oracle: WarpCudaOracle | None = None

    #########################################################
    # Properties
    #########################################################
    @property
    def patched_count(self) -> int:
        return len(self._patches)

    #########################################################
    # Public methods
    #########################################################
    @property
    def installed(self) -> bool:
        return self._installed

    def install(self) -> "WarpPatchBackend":
        """Enable native dispatch and install the remaining array/lifecycle hooks."""

        if self._installed:
            return self

        try:
            if torch.cuda.is_available():
                torch.cuda.init()
                torch.cuda.memory.caching_allocator_enable(False)

            self._cuda_oracle = WarpCudaOracle(self.close_warp_segment)
            self._session = WarpTraceSession()
            self._cuda_oracle.set_session(self._session)
            self._cuda_oracle.start()
            # Activate before recording boundary identities: covered public
            # names now resolve to the wrappers Warp passes to the hook.
            self._enable_native_dispatch()
            self._register_boundary_functions()
            self._install_hooks()
            self._patch_loaded_aliases()
        except Exception:
            self.uninstall()
            raise

        self._installed = True
        return self

    def call_stack_matches_segment(
        self,
        segment: WarpSegment,
        call_stack: Any,
    ) -> bool:
        return caller_identity_has_same_anchor(segment.open_call_stack, call_stack)

    def create_warp_op(self, node_ref: Any):
        """Create a WarpOp owned by this patch backend."""
        if not self.installed or self._session is None:
            _get_logger().fatal(
                "LEAPP: the warp backend is not installed. "
                "Install LEAPP with the matching warp-cu12 or warp-cu13 extra, "
                "run leapp-build-operators warp, and initialize Warp before "
                "leapp.start(..., global_patching=True).",
                error_type=ImportError,
            )
        from leapp.leapp_graph.warp_op import WarpOp

        return WarpOp(
            node_ref,
            session=self._session,
            capture=node_ref.is_warp_capture_active,
            source_recovery=self._source_recovery,
        )

    def close_warp_segment(self, *_args: Any, **_kwargs: Any) -> None:
        """Request closure of the active unowned Warp segment."""
        if self._session is None or self._session.active_warp_op is None:
            return
        if self._session.paused:
            return
        closed = self._session.close_warp_segment(
            close_call_stack=get_caller_stack_identity(),
        )
        if not closed:
            _get_logger().warning(
                "Boundary requested closure of an explicit active WarpOp; "
                "leaving it open because it is protected by its owner token."
            )

    def pause_context(self):
        if self._session is None:
            return contextlib.nullcontext()
        return self._session.pause()

    @property
    def paused(self) -> bool:
        return self._session is not None and self._session.paused

    def is_boundary_function(self, func: Callable) -> bool:
        return id(func) in self._boundary_function_ids

    def is_readback_boundary(self, func: Callable) -> bool:
        return id(func) in self._readback_boundary_function_ids

    def is_full_copy_function(self, func: Callable) -> bool:
        return id(func) == self._full_copy_function_id

    def uninstall(self) -> None:
        """Restore every attribute patched by this detector."""

        if self._cuda_oracle is not None:
            self._cuda_oracle.stop()
            self._cuda_oracle = None

        # Restore LEAPP patches (including repointed aliases) before Warp
        # switches its registered bindings back to the native functions.
        self._patches.restore(suppress_errors=True)
        self._disable_native_dispatch()
        self._wrappers_by_original_id.clear()
        self._boundary_function_ids.clear()
        self._sync_boundary_function_ids.clear()
        self._readback_boundary_function_ids.clear()
        self._boundary_array_init_id = None
        if self._session is not None:
            self._session.reset()
        self._session = None
        self._installed = False

    #########################################################
    # Native dispatch activation
    #########################################################
    def _enable_native_dispatch(self) -> None:
        """Turn on Warp's ``__warp_function__`` dispatch for this session.

        The flag is process-wide and switches Warp's registered bindings, so
        it is changed only at session start/stop, as Warp requires.
        """
        self._previous_overrides_enabled = bool(
            wp.config.enable_array_function_overrides
        )
        wp.config.enable_array_function_overrides = True
        # Suppression-only registrations (e.g. array.__init__) need LEAPP hooks.
        self._wrappers_by_original_id.update(
            (id(native), wrapper)
            for wrapper, native in warp_function_dispatch.WARP_FUNCTIONS.items()
            if wrapper.__code__.co_name == "dispatch"
        )

    def _disable_native_dispatch(self) -> None:
        if self._previous_overrides_enabled is not None:
            wp.config.enable_array_function_overrides = self._previous_overrides_enabled
        self._previous_overrides_enabled = None

    #########################################################
    # Module patching
    #########################################################
    def _patch_loaded_aliases(self) -> None:
        """Redirect module aliases; locals, closures and defaults stay untouched."""
        for module_name, module in list(sys.modules.items()):
            if not isinstance(module, ModuleType):
                continue
            if module_name == "warp" or module_name.startswith("warp."):
                continue
            for attr_name, value in list(vars(module).items()):
                wrapper = self._wrappers_by_original_id.get(id(value))
                if wrapper is not None and not self._patches.contains(
                    module, attr_name
                ):
                    self._patches.install(module, attr_name, value, wrapper)

    def _install_hooks(self) -> None:
        for owner, names in (
            (
                wp.array,
                (
                    "__init__",
                    "numpy",
                    "list",
                    "zero_",
                    "fill_",
                    "assign",
                    "to",
                    "flatten",
                    "reshape",
                    "view",
                    "contiguous",
                    "transpose",
                ),
            ),
            (wp.Launch, ("launch",)),
            (
                wp,
                (
                    "synchronize",
                    "synchronize_device",
                    "synchronize_event",
                    "synchronize_stream",
                ),
            ),
        ):
            for name in names:
                original = getattr(owner, name)
                wrapper = self._make_wrapper(original)
                self._wrappers_by_original_id[id(original)] = wrapper
                self._patches.install(owner, name, original, wrapper)

    def _make_wrapper(self, original: Callable) -> Callable:
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            if self.paused or inside_native_warp_call():
                return original(*args, **kwargs)

            if id(original) in self._sync_boundary_function_ids:
                self.close_warp_segment()
                return original(*args, **kwargs)

            if id(original) == self._boundary_array_init_id:
                handled, result = self._handle_array_init(original, args, kwargs)
                if handled:
                    return result

            return TracedWpArray.__warp_function__(
                original,
                (TracedWpArray,),
                args,
                kwargs,
            )

        return wrapped

    #########################################################
    # Boundary tracing (torch/numpy <-> warp)
    #########################################################

    def _register_boundary_functions(self) -> None:
        self._boundary_array_init_id = id(wp.array.__init__)
        self._full_copy_function_id = id(wp.copy)
        self._readback_boundary_function_ids = {id(wp.to_torch), id(wp.array.numpy)}
        self._boundary_function_ids = {
            self._boundary_array_init_id,
            id(wp.from_torch),
            id(wp.from_numpy),
            *self._readback_boundary_function_ids,
        }
        self._sync_boundary_function_ids = {
            id(wp.synchronize),
            id(wp.synchronize_device),
            id(wp.synchronize_event),
            id(wp.synchronize_stream),
        }

    def _handle_array_init(
        self, original: Callable, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[bool, Any]:
        if not args:
            return False, None

        src = TracedWpArray._find_single_traced_data(args[1:], kwargs)
        if src is None:
            with self.pause_context():
                original(*args, **kwargs)
            return True, None

        call_args = unwrap_non_warp_traced_data(args)
        call_kwargs = unwrap_non_warp_traced_data(kwargs)
        with self.pause_context():
            original(*call_args, **call_kwargs)

        TracedWpArray.make_traced_in_place(
            args[0], src.name, src.context_obj, conversion_proxy(src, args[0])
        )
        return True, None

    def resolve_or_begin_warp_segment(
        self,
        trace_source: Any | None,
    ) -> Any | None:
        active_segment = None if self._session is None else self._session.active_segment
        if active_segment is not None:
            if trace_source is None:
                return active_segment
            incoming_node_name = getattr(trace_source.context_obj, "name", None)
            if incoming_node_name == active_segment.node_name:
                return active_segment
            self.close_warp_segment()
            warp_op = self._begin_boundary_closeable_warp_op(trace_source)
            return None if warp_op is None else warp_op.segment
        if trace_source is None:
            return None
        warp_op = self._begin_boundary_closeable_warp_op(trace_source)
        return None if warp_op is None else warp_op.segment

    def _begin_boundary_closeable_warp_op(
        self,
        trace_source: Any,
    ) -> Any | None:
        node_ref = trace_source.context_obj
        if node_ref is None or not getattr(node_ref, "is_tracing", False):
            return None
        warp_op = self.create_warp_op(node_ref)
        return warp_op.begin(
            call_stack=get_caller_stack_identity(),
        )

    def record_segment_inputs(
        self,
        segment: Any,
        qualname: str,
        traced_inputs: list[TracedWpArray],
    ) -> None:
        segment.add_event({"kind": "warp_call", "qualname": qualname})

        for array in traced_inputs:
            if not segment.knows_array(array):
                segment.add_input_ref(array)

    def resolve_storage_array(self, array: TracedWpArray) -> TracedWpArray:
        """Bind a Torch-backed view to APIC's whole-allocation graph value.

        Kernel offsets and strides remain in the APIC capture. Both segment
        inputs and outputs must expose the allocation, so a later Torch read
        or write observes the same storage, including bytes outside the view.
        """
        owner = getattr(array, "_tensor", None)
        if not isinstance(owner, torch.Tensor):
            return array
        allocation_bytes = array._storage_nbytes
        owner = owner.as_subclass(torch.Tensor)
        storage = owner.untyped_storage()
        if (
            owner.storage_offset() == 0
            and owner.is_contiguous()
            and owner.numel() * owner.element_size() == storage.nbytes()
        ):
            return array
        if (
            allocation_bytes != storage.nbytes()
            or array._storage_base_ptr != storage.data_ptr()
        ):
            raise RuntimeError("Warp view allocation does not match its Torch storage")

        proxy = getattr(array, "proxy", None)
        identity = StorageWeakRef(storage)
        pending, seen = ([proxy.node] if proxy is not None else []), set()
        while pending:
            node = pending.pop()
            if node in seen:
                continue
            seen.add(node)
            layout = node.meta.get(STORAGE_LAYOUT_META_KEY)
            if layout is not None and layout.identity == identity:
                if layout.dtype != owner.dtype:
                    raise RuntimeError(
                        "Warp views cannot reinterpret Torch storage dtype"
                    )
                # Reconstruct a zero-copy native alias; do not trace allocation
                # plumbing or add a second conversion operation to the graph.
                with self.pause_context():
                    full = torch.empty(0, device=owner.device, dtype=layout.dtype)
                    full.set_(storage, 0, layout.shape, layout.strides)
                    raw = wp.from_torch(full)
                return TracedWpArray.make_traced_in_place(
                    raw,
                    array.name,
                    array.context_obj,
                    proxy=Proxy(node, proxy.tracer),
                )
            pending.extend(node.all_input_nodes)
        # Only follow this view's graph ancestry. A separately declared parent
        # is not evidence of an alias relationship in the exported program.
        raise RuntimeError(
            "Warp view has no full storage value in this node's graph; "
            "declare the covering Torch tensor before creating the view"
        )
