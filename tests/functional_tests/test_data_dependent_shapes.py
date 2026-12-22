#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Sizes of data-dependent tensors stay symbolic in exported graphs.

``torch.nonzero``, boolean masks and similar ops return tensors whose size
depends on input values. Reading such a size (``.shape``, ``.size()``,
``numel()``, or ``torch.tensor(x.shape)``) must not bake the traced value into
the export: a later input with a different count would fail. ``len()`` always
returns a plain int in Python and cannot stay symbolic.
"""

import torch

import leapp
from leapp import Axis, InferenceManager, TensorSemantics
from leapp.leapp import _MANAGER as annotate
from leapp.leapp_graph.datatypes import TracedInt
from tests.functional_tests.base import LEAPPFunctionalTestBase

# Two positives, then three: the traced count differs between samples.
SAMPLES = [torch.tensor([[1.0, -1.0, 2.0]]), torch.tensor([[1.0, 3.0, 2.0]])]
UNSEEN = torch.tensor([[-1.0, -2.0, 5.0]])  # one positive


def _shape_index(x):
    idx = torch.nonzero(x > 0)
    picked = x[idx[:, 0], idx[:, 1]]
    picked = picked.reshape(idx.shape[0], 1)
    viewed = picked.view(idx.shape[0], 1)
    return torch.cat(
        [
            (picked * 2).sum(dim=0, keepdim=True),
            picked.sum(dim=0, keepdim=True) / picked.shape[0],
            (x.sum() * 0 + viewed.size(0)).reshape(1, 1),
        ],
        dim=1,
    )


def _size_arithmetic(x):
    idx = torch.nonzero(x > 0)
    n = idx.size(0)
    # Integer arithmetic on traced sizes is recorded too.
    picked = x[idx[:, 0], idx[:, 1]].reshape(idx.numel() // 2, (n + 1) - n)
    return picked.sum(dim=0, keepdim=True) / idx.shape[0]


def _boolean_mask(x):
    selected = x[x > 0]
    return selected.reshape(1, selected.shape[0]).sum(dim=-1, keepdim=True)


def _item_values(x):
    # An integer count bounds a slice and a float total scales it.
    count = (x > 0).sum().item()
    total = x.sum().item()
    return (x[:, :count] * (total / 2)).sum(dim=1, keepdim=True)


def _shape_tensor(x):
    idx = torch.nonzero(x > 0)
    count = torch.tensor(idx.shape)[0:1].to(x.dtype)
    filled = torch.ones(idx.shape)[:, 0] + torch.arange(idx.shape[0])
    factory_count = (x.sum() * 0 + filled.sum() + filled.shape[0]).reshape(1, 1)
    return torch.cat([count.reshape(1, 1), factory_count], dim=1)


class TestDataDependentShapes(LEAPPFunctionalTestBase):
    def _export_and_check(self, fn, **export):
        export = export or {
            "export_with": "onnx-torchscript",
            "backend_params": {"opset_version": 17},
        }
        leapp.start(self.TEST_GRAPH_NAME, max_cached_io=len(SAMPLES))
        for sample in SAMPLES:
            x = annotate.input_tensors("node", [TensorSemantics("x", sample)])
            annotate.output_tensors("node", [TensorSemantics("y", fn(x))], **export)
        leapp.stop()
        # Validation replays every cached sample, so a baked count fails here.
        leapp.compile_graph(visualize=False, validate=True, strict=True)

        manager = InferenceManager(
            f"{self.TEST_GRAPH_NAME}/{self.TEST_GRAPH_NAME}.yaml"
        )
        device = manager.nodes["node"].device
        for value in (*SAMPLES, UNSEEN):
            actual = manager.run_policy({"node/x": value.to(device)})["node/y"]
            actual = torch.as_tensor(actual).cpu()
            torch.testing.assert_close(actual.float(), fn(value).float())

    def test_reshape_with_nonzero_count(self):
        self._export_and_check(_shape_index)

    def test_size_numel_and_arithmetic(self):
        self._export_and_check(_size_arithmetic)

    def test_boolean_mask_count(self):
        self._export_and_check(_boolean_mask)

    def test_tensor_built_from_shape(self):
        self._export_and_check(_shape_tensor)

    def test_item_values_replay_from_saved_bundle(self):
        """Integer and float ``.item()`` results stay runtime values after export.

        Unit tests replay the FX graph only; this covers the saved PT2 and
        modern ONNX models, whose exporters turn ``item`` into runtime scalars.
        """
        for backend in ("pt2", "onnx-dynamo"):
            with self.subTest(backend=backend):
                self._export_and_check(_item_values, export_with=backend)

    def test_declared_axis_bounds_data_dependent_output(self):
        """A declared output axis bounds a size the exporter cannot bound.

        Shape inference has no upper bound for a value-driven repeat count, so
        the declaration must reach the bundle and accept counts not captured.
        """

        def repeat(x):
            flat = x.reshape(-1)
            return torch.repeat_interleave(flat, (flat > 0).long() * 2)[None]

        leapp.start(self.TEST_GRAPH_NAME, max_cached_io=len(SAMPLES))
        for sample in SAMPLES:
            x = annotate.input_tensors("node", [TensorSemantics("x", sample)])
            y = TensorSemantics("y", repeat(x), axes=[None, Axis(size=(1, 8))])
            annotate.output_tensors("node", [y], export_with="pt2")
        leapp.stop()
        leapp.compile_graph(visualize=False, validate=True, strict=True)

        manager = InferenceManager(
            f"{self.TEST_GRAPH_NAME}/{self.TEST_GRAPH_NAME}.yaml"
        )
        device = manager.nodes["node"].device
        for value in (*SAMPLES, UNSEEN):
            actual = manager.run_policy({"node/x": value.to(device)})["node/y"]
            torch.testing.assert_close(actual.cpu(), repeat(value))

    def test_linspace_count_stays_captured_in_static_node(self):
        """``torch.export`` cannot take a traced step count, so it is not recorded.

        Recording it would fail the export of a node that has no variable axis.
        """
        leapp.start(self.TEST_GRAPH_NAME)
        x = annotate.input_tensors("node", [TensorSemantics("x", SAMPLES[0])])
        steps = torch.linspace(0, 1, torch.nonzero(x > 0).shape[0] + 1)
        annotate.output_tensors(
            "node", [TensorSemantics("y", x.sum() + steps.sum())], export_with="pt2"
        )
        leapp.stop()
        leapp.compile_graph(visualize=False, validate=True, strict=True)

    def test_static_shapes_stay_plain_ints(self):
        leapp.start(self.TEST_GRAPH_NAME)
        x = annotate.input_tensors("node", [TensorSemantics("x", torch.zeros(2, 3))])
        self.assertNotIsInstance(x.shape[0], TracedInt)
        self.assertNotIsInstance(x.size(1), TracedInt)
        idx = torch.nonzero(x >= 0)
        self.assertIsInstance(idx.shape[0], TracedInt)
        leapp.stop()
