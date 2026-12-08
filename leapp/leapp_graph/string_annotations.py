# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapt string annotations to the export manager's tensor entry points."""

from .datatypes.primitives.traced_string import StringCapture, StringCaptureError
from .leapp_node import LeappNode


class StringAnnotations:
    """Own logical text declarations and dispatch to standard tensor tracing."""

    def __init__(self, manager):
        self.manager = manager
        self._captures = {}
        self._patches = None

    def reset(self):
        self.restore_strings()
        self._captures.clear()

    def activate_strings(self, capture):
        from .datatypes.primitives.string_patching import Patches

        if self._patches is None:
            self._patches = Patches()
        self._patches.activate(capture)

    def deactivate_strings(self, capture):
        if self._patches is not None:
            self._patches.deactivate(capture)

    def restore_strings(self):
        if self._patches is not None:
            self._patches.restore()
            self._patches = None

    def __contains__(self, name):
        return name in self._captures

    @staticmethod
    def uses_strings(inputs):
        # Tensor-only calls, including those for a string node, stay on the tensor path.
        return any(isinstance(value, str) for value in inputs.values())

    def _capture(self, name):
        if name in self:
            return self._captures[name]
        node = self.manager.nodes.get(name) or self.manager._setup_new_node(name)
        if node.node_index != LeappNode.UNSET_NODE_INDEX:
            raise StringCaptureError(f"Node {name!r} belongs to another annotation")
        capture = StringCapture(node)
        self._captures[name] = capture
        return capture

    def open(self, name, inputs, metadata):
        captured = self._capture(name).open(inputs, metadata, self)
        return self.manager._passthrough_dict_values(captured)

    def publish(self, name, tensors, metadata, static_outputs, options):
        capture = self._captures[name]
        node = capture.node
        first_capture = node.is_tracing
        with capture.output_boundary(tensors, static_outputs, options, self) as (
            tensors,
            export_with,
            backend_params,
        ):
            published = self.manager._publish_outputs(
                node,
                name,
                tensors,
                metadata,
                static_outputs,
                {"export_with": export_with, "backend_params": backend_params},
            )
            if first_capture:
                from .custom_operator_registry import tokenizer_operator

                tokenizer_operator.keep_lazy_tokenizer(node.graph)
                node.m.recompile()
                return published
            return self.manager._passthrough_dict_values(
                capture.republish_outputs(tensors)
            )

    def shape_options(self, node):
        if node.name not in self:
            return {}
        from .custom_operator_registry import tokenizer_operator

        return {"value_dependent": tokenizer_operator.module_uses_tokenizer(node.m)}
