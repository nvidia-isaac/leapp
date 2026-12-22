#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Coordinate tracing-session patches across torch, numpy, and warp backends."""

from __future__ import annotations

import functools
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Callable, Sequence

import torch

from leapp.utils.logging import _get_logger
from leapp.warp_runtime import WARP_RUNTIME_ENVIRONMENTS, warp_runtime_artifact_paths

from ._attribute_patching import AttributePatchRegistry
from .numpy.patching import NumpyPatchBackend
from .torch.patching import TorchPatchBackend
from .traced_data import TracedData

if TYPE_CHECKING:
    from .warp.patching import WarpPatchBackend

# ``leapp.start(warp_source_recovery=...)`` choices; see ``warp_op``.
WARP_SOURCE_RECOVERY_MODES = ("auto", "required", "off")


@dataclass(frozen=True)
class FunctionPatch:
    """Define a traceable replacement for one module-level function."""

    module: ModuleType
    function_name: str
    replacement: Callable[..., Any]


def _create_user_patch(original, replacement):
    @functools.wraps(original)
    def patched(*args, **kwargs):
        active = False

        def find_active(item):
            nonlocal active
            if isinstance(item, TracedData) and item.is_tracing:
                active = True
            return item

        TracedData._map_structure((args, kwargs), find_active)
        if active:
            return replacement(*args, **kwargs)
        return original(*args, **kwargs)

    return patched


def _validate_user_patches(
    patching: Sequence[FunctionPatch] | None,
) -> tuple[FunctionPatch, ...]:
    definitions = () if patching is None else tuple(patching)
    targets: set[tuple[int, str]] = set()

    for definition in definitions:
        if not isinstance(definition, FunctionPatch):
            raise TypeError("patching entries must be FunctionPatch instances")
        if not isinstance(definition.module, ModuleType):
            raise TypeError("FunctionPatch.module must be a Python module")
        if (
            not isinstance(definition.function_name, str)
            or not definition.function_name
        ):
            raise ValueError("FunctionPatch.function_name must be a non-empty string")
        try:
            target = getattr(definition.module, definition.function_name)
        except AttributeError:
            raise ValueError(
                f"module {definition.module.__name__!r} has no attribute "
                f"{definition.function_name!r}"
            ) from None
        if not callable(target):
            raise TypeError(
                f"{definition.module.__name__}."
                f"{definition.function_name} is not callable"
            )
        if not callable(definition.replacement):
            raise TypeError("FunctionPatch.replacement must be callable")

        key = (id(definition.module), definition.function_name)
        if key in targets:
            raise ValueError(
                f"duplicate patch target "
                f"{definition.module.__name__}.{definition.function_name}"
            )
        targets.add(key)

    return definitions


def _try_create_warp_backend(source_recovery: str) -> WarpPatchBackend | None:
    # warp-lang alone, as installed by Isaac Sim, must not enable patching.
    try:
        import warp
    except ImportError:
        return None
    if not hasattr(warp.config, "enable_array_function_overrides"):
        _get_logger().warning(
            f"LEAPP Warp tracing requires warp-lang>=1.20; found {warp.__version__}. "
            "Warp calls will not be traced."
        )
        return None
    try:
        from warp._src import context as warp_context

        from .warp.cupti_oracle import CUPTI_AVAILABLE
        from .warp.patching import WarpPatchBackend
    except ImportError:
        return None

    cached_paths = warp_runtime_artifact_paths()
    runtime_library_available = any(
        Path(os.environ.get(env_name) or cached_paths[backend]).expanduser().is_file()
        for backend, env_name in WARP_RUNTIME_ENVIRONMENTS.items()
    )
    if (
        not runtime_library_available
        or warp_context.runtime is None
        or not CUPTI_AVAILABLE
    ):
        return None

    return WarpPatchBackend(source_recovery=source_recovery)


class TracingPatcher:
    """Install and restore all tracing-session monkeypatches."""

    def __init__(self) -> None:
        self.torch = TorchPatchBackend()
        self.numpy = NumpyPatchBackend()

        self.warp = None
        self.strings = None
        self._user_patches = AttributePatchRegistry()
        self._installed = False

    @property
    def installed(self) -> bool:
        return self._installed

    def install(
        self,
        *,
        patching: Sequence[FunctionPatch] | None = None,
        warp_source_recovery: str = "auto",
    ) -> None:
        """Apply all available backends."""
        if self._installed:
            return

        definitions = _validate_user_patches(patching)
        self.warp = _try_create_warp_backend(warp_source_recovery)
        try:
            # String hooks go first, so later patches that wrap them come off first.
            self._install_strings()
            if self.torch is not None:
                self.torch.install()
            if self.numpy is not None:
                self.numpy.install()
            if self.warp is not None:
                self.warp.install()
            for definition in definitions:
                original = getattr(
                    definition.module,
                    definition.function_name,
                )
                patched = _create_user_patch(
                    original,
                    definition.replacement,
                )
                self._user_patches.install(
                    definition.module,
                    definition.function_name,
                    original,
                    patched,
                )
            self._installed = True
        except BaseException:
            self._user_patches.restore()
            self._uninstall_defaults()
            raise

    def uninstall(self) -> None:
        """Restore every backend that is still installed."""
        if self._installed:
            self._user_patches.restore()
            self._installed = False
        self._uninstall_defaults()

    def activate_strings(self, capture) -> None:
        """Trace string operations on ``capture``'s inputs."""
        # Without global patching, the first string input installs the hooks.
        self._install_strings().activate(capture)

    def deactivate_strings(self, capture=None) -> None:
        if self.strings is not None:
            self.strings.deactivate(capture)

    def _install_strings(self):
        if self.strings is None:
            from .primitives.string_patching import Patches

            self.strings = Patches()
            self.strings.install()
        return self.strings

    def _uninstall_defaults(self) -> None:
        if self.warp is not None and self.warp.installed:
            self.warp.uninstall()
        if self.numpy.installed:
            self.numpy.uninstall()
        if self.torch.installed:
            self.torch.uninstall()
        if self.strings is not None:
            self.strings.restore()
            self.strings = None


def get_warp_backend() -> WarpPatchBackend | None:
    """Return the active session's Warp backend, if it was enabled."""
    from leapp.export_manager import ExportManager

    ExportManager.check_capture_thread()
    return ExportManager().patcher.warp


def warn_if_script_functions_in_scope():
    """Warn when TorchScript ScriptFunctions in scope may break tracing."""
    frame = sys._getframe(2)
    suspects = []

    for name, val in frame.f_locals.items():
        if isinstance(val, torch._C.ScriptFunction):
            suspects.append(f"{name} (local)")

    local_names = set(frame.f_locals.keys())
    for name, val in frame.f_globals.items():
        if name not in local_names and isinstance(val, torch._C.ScriptFunction):
            suspects.append(f"{name} (global)")

    if suspects:
        _get_logger().warning(
            f"Detected pre-compiled TorchScript ScriptFunction(s) in scope: {suspects}\n"
            "ScriptFunction.__call__ bypasses TracedTensor tracing — outputs will be "
            "plain torch.Tensors, breaking the trace chain.\n"
            "To fix this, either:\n"
            "  1. Call torch.jit._state.disable() before the @torch.jit.script "
            "decorators run (e.g. before importing the module that defines them)\n"
            "  2. Run the scripting code between leapp.start() and leapp.stop() signals"
            "(leapp disables JIT during tracing automatically)"
        )
