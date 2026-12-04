"""Warp call detection and Torch/NumPy boundary propagation.

Tracing model
-------------
LEAPP does not decompose Warp kernels into Torch operations.  During
``annotate.warp_op(node_name)`` this module intercepts public ``warp.*`` calls,
propagates the active LEAPP trace through ``wp.array`` values, and records the
arrays read or written by the segment.  ``WarpOp.__exit__`` then saves the APIC
capture and inserts one ``leapp::warp_runner`` FX node whose ``getitem`` nodes
represent the segment outputs.

Interception
------------
Warp (1.20+) dispatches its covered host APIs (``wp.launch``, ``wp.copy``,
``wp.clone``, ``*_like``, conversions, and the ``wp.utils`` scan/reduce/sort
helpers) to ``__warp_function__`` on participating operand types once
``wp.config.enable_array_function_overrides`` is set.  :meth:`install` enables
that flag and leaves those APIs to Warp's own dispatch.  Two compatibility
measures remain:

* Aliases saved before activation (``from warp import launch``) keep Warp's
  native entrypoint.  :meth:`_patch_loaded_aliases` repoints them to Warp's
  dispatching wrapper for the session; it does not wrap them itself.
* Public APIs outside Warp's coverage (``wp.map``, array methods such as
  ``.numpy()`` and ``.zero_()``, ``wp.array.__init__``, synchronization) keep
  LEAPP wrappers. A wrapper passes straight through while Warp is executing
  a covered API's native implementation, so helpers Warp calls internally
  never record region events. ``wp.map`` stays wrapped because its body is
  not such an implementation: its first, compiling call would otherwise
  record helper calls that a later call skips.

Torch-facing custom autograd wrappers are not inherently opaque to this
mechanism.  ``torch.autograd.Function.forward`` still executes eagerly with a
``TracedTensor``, so calls such as ``wp.from_torch``, ``wp.launch``, and
``wp.to_torch`` reach these wrappers.  Patched calls can run inside an explicit
``annotate.warp_op`` context or trigger automatic ``WarpOp`` placement when
they first touch actively traced Warp data.

``wp.to_torch`` inside an open segment
---------------------------------------
A zero-copy conversion directly keeps the source's FX tensor handle.
New Warp outputs temporarily borrow provenance through their own FX Proxy.
At segment close, publication resolves that proxy to the runner output, so
aliases created before close follow it without a graph allocation or copy.
Writes to existing buffers still use stable handles and PyTorch functionalization.
Copying conversions continue to record independent graph storage.

Regression coverage lives in ``tests/functional_tests/test_shared_memory_arrays.py``
and ``tests/unit_tests/test_warp_torch_boundaries.py``.
"""

from typing import Any, Callable
from types import ModuleType
import contextlib
import functools
import inspect
import sys

import torch
from torch.fx.proxy import Proxy
from torch.multiprocessing.reductions import StorageWeakRef
import warp as wp
from warp._src import function_dispatch as warp_function_dispatch
from warp._src.context import Function as WarpKernelLanguageFunction

from leapp.utils.caller_identity import (
    caller_identity_has_same_anchor,
    get_caller_stack_identity,
)
from leapp.utils.logging import _get_logger

from .._attribute_patching import AttributePatchRegistry
from ..proxy import STORAGE_LAYOUT_META_KEY, conversion_proxy
from .cupti_oracle import WarpCudaOracle
from .session import WarpTraceSession, inside_native_warp_call
from .traced_wp_array import TracedWpArray
from .warp_segment import WarpSegment

_WRAPPER_MARKER = "__leapp_warp_detector_wrapper__"
_ALLOWED_DUNDER_METHODS = {"__init__"}
_MAX_CLASS_SCAN_DEPTH = 1


def _native_dispatch_wrappers() -> dict[int, Callable]:
    """Map each dispatch-covered native Warp function to Warp's wrapper.

    ``WARP_FUNCTIONS`` also registers suppression-only wrappers (such as
    ``wp.array.__init__``) that never call ``__warp_function__``; those remain
    LEAPP-patched and are excluded here.
    """
    return {
        id(native): wrapper
        for wrapper, native in warp_function_dispatch.WARP_FUNCTIONS.items()
        if getattr(getattr(wrapper, "__code__", None), "co_name", None) == "dispatch"
    }


class WarpPatchBackend:
    """Warp monkeypatch backend and per-session trace routing.

    Patches loaded ``warp`` callables during :meth:`install` and records calls
    into the active :class:`~leapp.leapp_graph.datatypes.warp.warp_segment.WarpSegment`
    while a :class:`~leapp.leapp_graph.warp_op.WarpOp` block is open.
    """

    def __init__(self, *, source_recovery: str = "auto") -> None:
        self._source_recovery = source_recovery
        self._patches = AttributePatchRegistry()
        # Native-dispatch state: previous flag value (None while inactive),
        # covered natives mapped to Warp's wrappers, and ids LEAPP must not wrap.
        self._previous_overrides_enabled: bool | None = None
        self._dispatch_wrappers_by_native_id: dict[int, Callable] = {}
        self._natively_dispatched_ids: set[int] = set()
        self._wrappers_by_original_id: dict[int, Any] = {}
        self._qualnames_by_original_id: dict[int, str] = {}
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
        """Patch currently loaded Warp module functions and class methods."""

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
            self._patch_warp_modules()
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
                "run leapp-build-warp-runtime, and initialize Warp before "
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

    def function_qualname(self, func: Callable) -> str:
        return self._qualnames_by_original_id.get(id(func), f"warp.{func.__qualname__}")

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
        self._qualnames_by_original_id.clear()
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
        self._dispatch_wrappers_by_native_id = _native_dispatch_wrappers()
        self._natively_dispatched_ids = {
            *self._dispatch_wrappers_by_native_id,
            *(id(wrapper) for wrapper in self._dispatch_wrappers_by_native_id.values()),
        }

    def _disable_native_dispatch(self) -> None:
        if self._previous_overrides_enabled is not None:
            wp.config.enable_array_function_overrides = self._previous_overrides_enabled
        self._previous_overrides_enabled = None
        self._dispatch_wrappers_by_native_id.clear()
        self._natively_dispatched_ids.clear()

    #########################################################
    # Module patching
    #########################################################
    def _patch_loaded_aliases(self) -> None:
        """Patch already-imported aliases such as ``from warp import launch``.

        Only updates bindings outside public ``warp`` modules. Warp's
        activation switches its own namespaces but not aliases saved earlier
        in application modules. For a natively dispatched API this pass
        repoints such an alias to Warp's dispatching wrapper; other aliases
        receive the LEAPP wrapper installed on the ``warp`` namespace.
        Locals, closures, containers, and default arguments are not repaired.
        """

        if (
            not self._wrappers_by_original_id
            and not self._dispatch_wrappers_by_native_id
        ):
            return

        for module_name, module in list(sys.modules.items()):
            if not isinstance(module, ModuleType):
                continue
            if self._is_warp_module(module_name, module):
                continue

            try:
                attrs = list(vars(module).items())
            except Exception:
                continue

            for attr_name, value in attrs:
                if not self._is_warp_owned_callable(value):
                    continue
                dispatch_wrapper = self._dispatch_wrappers_by_native_id.get(id(value))
                if dispatch_wrapper is not None:
                    if not self._patches.contains(module, attr_name):
                        self._patches.install(
                            module, attr_name, value, dispatch_wrapper
                        )
                    continue
                wrapper = self._wrappers_by_original_id.get(id(value))
                if wrapper is None:
                    continue
                if getattr(value, _WRAPPER_MARKER, False):
                    continue
                self._patch_attr(
                    module,
                    attr_name,
                    value,
                    value,
                    f"{module.__name__}.{attr_name}",
                )

    def _patch_warp_modules(self) -> None:
        modules = [
            module
            for module_name, module in sys.modules.items()
            if self._is_warp_module(module_name, module)
        ]
        modules.sort(key=lambda module: (module.__name__.count("."), module.__name__))

        # recursive scan to patch modules
        for module in modules:
            self._patch_namespace(
                module,
                module.__name__,
                owner_module_name=module.__name__,
                class_depth=0,
            )

    def _patch_namespace(
        self,
        owner: Any,
        qualname: str,
        *,
        owner_module_name: str,
        class_depth: int,
    ) -> None:
        for attr_name, value in list(vars(owner).items()):
            attr_qualname = f"{qualname}.{attr_name}"
            if self._should_scan_class(value, owner_module_name, class_depth):
                self._patch_namespace(
                    value,
                    attr_qualname,
                    owner_module_name=owner_module_name,
                    class_depth=class_depth + 1,
                )
            else:
                # this is not a namespace; maybe it is a callable we should wrap, otherwise ignore it.
                self._patch_callable_attr(owner, attr_name, value, attr_qualname)

    def _should_scan_class(
        self, cls: Any, owner_module_name: str, class_depth: int
    ) -> bool:
        # Class scan criteria:
        # - The depth is not too deep.
        # - Only scan actual class objects.
        # - Only scan classes defined by Warp (`warp` or `warp.*`).
        # - Only scan classes exposed through public Warp modules.
        # - Skip classes reached only through private modules (`warp._*`).
        # - Descend only one level to patch class methods.
        # - Avoid patching arbitrary user classes or private Warp internals.
        if class_depth >= _MAX_CLASS_SCAN_DEPTH:
            return False
        if not inspect.isclass(cls):
            return False
        if not isinstance(owner_module_name, str):
            return False

        class_module = self._definition_module_name(cls)
        if class_module != "warp" and not class_module.startswith("warp."):
            return False

        if owner_module_name.startswith("warp._"):
            return False

        return True

    def _patch_callable_attr(
        self, owner: Any, attr_name: str, raw_value: Any, qualname: str
    ) -> None:
        # Patch only safe callable attributes:
        # - Preserve staticmethod/classmethod binding by unwrapping, wrapping, then
        #   restoring the original descriptor type.
        # - Skip unsupported dunders, existing wrappers, classes, properties, Warp kernel
        #   language functions, and non-callables.
        # - Patch normal callables directly.
        descriptor_type = None
        callable_original = raw_value
        if isinstance(raw_value, staticmethod):
            descriptor_type = staticmethod
            callable_original = raw_value.__func__
        elif isinstance(raw_value, classmethod):
            descriptor_type = classmethod
            callable_original = raw_value.__func__

        if attr_name.startswith("__") and attr_name not in _ALLOWED_DUNDER_METHODS:
            return
        if callable_original is None or getattr(
            callable_original, _WRAPPER_MARKER, False
        ):
            return
        if inspect.isclass(callable_original) or isinstance(
            callable_original, property
        ):
            return
        if isinstance(callable_original, WarpKernelLanguageFunction):
            """In Warp, symbols like these often look callable from Python:
                wp.dot
                wp.sin
                wp.frac
                etc.
                this function contains logic to filter them out.
            """
            return
        if not callable(callable_original):
            return
        if not self._is_warp_owned_callable(callable_original):
            return
        if id(callable_original) in self._natively_dispatched_ids:
            # Warp's own dispatch calls ``TracedWpArray.__warp_function__``.
            return

        self._patch_attr(
            owner,
            attr_name,
            raw_value,
            callable_original,
            qualname,
            descriptor_type=descriptor_type,
        )

    def _patch_attr(
        self,
        owner: Any,
        attr_name: str,
        raw_original: Any,
        callable_original: Callable,
        qualname: str,
        *,
        descriptor_type: type[staticmethod] | type[classmethod] | None = None,
    ) -> None:
        if getattr(callable_original, _WRAPPER_MARKER, False):
            return

        if self._patches.contains(owner, attr_name):
            return

        wrapper_func = self._get_or_make_wrapper(qualname, callable_original)
        wrapper = (
            descriptor_type(wrapper_func)
            if descriptor_type is not None
            else wrapper_func
        )

        try:
            self._patches.install(
                owner,
                attr_name,
                raw_original,
                wrapper,
            )
        except Exception:
            return

    #########################################################
    # Wrapper creation and execution
    #########################################################

    def _get_or_make_wrapper(self, qualname: str, original: Callable) -> Callable:
        wrapper = self._wrappers_by_original_id.get(id(original))
        if wrapper is None:
            wrapper = self._make_wrapper(qualname, original)
            self._wrappers_by_original_id[id(original)] = wrapper
            self._qualnames_by_original_id[id(original)] = qualname
        return wrapper

    def _make_wrapper(self, qualname: str, original: Callable) -> Callable:
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            if (
                self._session is not None and self._session.paused
            ) or inside_native_warp_call():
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

        setattr(wrapped, _WRAPPER_MARKER, True)
        return wrapped

    #########################################################
    # Boundary tracing (torch/numpy <-> warp)
    #########################################################

    def _register_boundary_functions(self) -> None:
        """Record original boundary callables before patching replaces them."""
        self._boundary_function_ids = set()
        self._sync_boundary_function_ids = set()
        self._readback_boundary_function_ids = set()
        self._boundary_array_init_id = None

        full_copy = getattr(wp, "copy", None)
        self._full_copy_function_id = id(full_copy) if callable(full_copy) else None

        array_init = getattr(wp.array, "__init__", None)
        to_torch = getattr(wp, "to_torch", None)
        array_numpy = getattr(wp.array, "numpy", None)
        candidates = [
            array_init,
            getattr(wp, "from_torch", None),
            to_torch,
            getattr(wp, "from_numpy", None),
            array_numpy,
        ]
        for fn in candidates:
            if fn is None or not callable(fn):
                continue
            fn_id = id(fn)
            self._boundary_function_ids.add(fn_id)
            if fn is array_init:
                self._boundary_array_init_id = fn_id
            if fn is to_torch or fn is array_numpy:
                self._readback_boundary_function_ids.add(fn_id)

        for sync_name in (
            "synchronize",
            "synchronize_device",
            "synchronize_event",
            "synchronize_stream",
        ):
            sync_fn = getattr(wp, sync_name, None)
            if sync_fn is not None and callable(sync_fn):
                self._sync_boundary_function_ids.add(id(sync_fn))

    def _handle_array_init(
        self, original: Callable, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[bool, Any]:
        from leapp.leapp_graph.datatypes.traced_data import TracedData

        if not args:
            return False, None

        src = TracedWpArray._find_single_traced_data(args[1:], kwargs)
        if src is None:
            with self.pause_context():
                original(*args, **kwargs)
            return True, None

        call_args = TracedData.unwrap_traced_data(args)
        call_kwargs = TracedData.unwrap_traced_data(kwargs)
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

    #########################################################
    # static Helper functions
    #########################################################

    @staticmethod
    def _is_warp_module(module_name: str, module: Any) -> bool:
        if not isinstance(module, ModuleType):
            return False
        if not isinstance(module_name, str):
            return False
        if module_name == "warp":
            return True
        if not module_name.startswith("warp."):
            return False
        return not module_name.startswith("warp._")

    @staticmethod
    def _definition_module_name(obj: Any) -> str:
        """Return ``obj.__module__`` when it is a real string (not a descriptor).

        The alias scan reads this from arbitrary third-party objects, and a lazy
        import placeholder standing in for a missing optional dependency answers
        every attribute with the ImportError it represents. ``getattr``'s default
        only absorbs ``AttributeError``, so that would escape and take
        ``leapp.start`` with it. An object unwilling to say where it came from is
        not a Warp callable, which makes the refusal a miss.
        """
        try:
            module = getattr(obj, "__module__", None)
        except Exception:
            return ""
        return module if isinstance(module, str) else ""

    @staticmethod
    def _is_warp_owned_callable(obj: Any) -> bool:
        """True when ``obj`` is a callable defined by warp-lang, not a re-export."""
        if not callable(obj):
            return False
        owner_module = WarpPatchBackend._definition_module_name(obj)
        return owner_module == "warp" or owner_module.startswith("warp.")
