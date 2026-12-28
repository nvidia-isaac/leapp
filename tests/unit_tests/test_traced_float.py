#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Unit tests for TracedFloat and numeric ``.item()`` reads.

TracedFloat is a separate carrier with its own Python protocols, so it gets a
module alongside ``test_traced_int.py`` rather than extending that one.
"""

import copy
import json
import math
import operator
import pickle
import tempfile
import unittest

import numpy as np
import torch
import yaml

from leapp.leapp_graph.datatypes import (
    TracedData,
    TracedFloat,
    TracedInt,
    TracedScalar,
)
from leapp.leapp_graph.traced_node import TracedTensorNode
from leapp.utils.logging import _get_logger

SAMPLE = torch.tensor([1.0, -1.0, 2.0, 4.0])
# A different total and positive count, so a frozen capture value shows.
FRESH = torch.tensor([3.0, 5.0, -2.0, 6.0])


def _traced_total(name="test"):
    """A node and the traced float total of its input."""
    ctx = TracedTensorNode(name=name, node_index=0)
    x = ctx.create_input(SAMPLE.clone(), name="x")
    return ctx, x, x.sum().item()


def _replay(fn):
    """Capture ``fn`` once and return its replay on FRESH and the reference."""
    ctx = TracedTensorNode(name="replay", node_index=0)
    x = ctx.create_input(SAMPLE.clone(), name="x")
    ctx.compile_trace({"y": fn(x)})
    return ctx.m(FRESH.clone()), fn(FRESH.clone())


class TestTracedFloatType(unittest.TestCase):
    def test_float_protocol_and_traced_data(self):
        ctx, _, total = _traced_total()
        self.assertIsInstance(total, TracedFloat)
        self.assertIsInstance(total, float)
        self.assertIsInstance(total, TracedScalar)
        self.assertIsInstance(total, TracedData)
        self.assertIs(type(total.native), float)
        self.assertEqual(total.native, 6.0)
        self.assertEqual(total.tensor.dtype, torch.float64)
        self.assertEqual(total.get_dtype_name(), "float64")
        self.assertIs(total.context_obj, ctx)
        self.assertEqual(f"{total:.2f}", "6.00")
        self.assertEqual(repr(total), "TracedFloat(6.0)")

    def test_serialization_writes_plain_floats(self):
        _, _, total = _traced_total()
        self.assertIs(copy.deepcopy(total), total)
        restored = pickle.loads(pickle.dumps(total))
        self.assertIs(type(restored), float)
        self.assertEqual(json.dumps({"t": total}), '{"t": 6.0}')
        self.assertEqual(yaml.safe_dump({"t": total}), "t: 6.0\n")


class TestItemReads(unittest.TestCase):
    def test_numeric_item_returns_traced_scalars(self):
        _, x, total = _traced_total()
        count = (x > 0).sum().item()
        self.assertIsInstance(total, TracedFloat)
        self.assertIsInstance(count, TracedInt)
        self.assertEqual(count, 3)

    def test_bool_item_stays_plain(self):
        """Python cannot subclass bool, so a predicate cannot carry a proxy."""
        _, x, _ = _traced_total()
        self.assertIs((x > 0).any().item(), True)

    def test_item_after_capture_is_plain(self):
        ctx, x, _ = _traced_total()
        ctx.compile_trace({"y": x * 2})
        self.assertIs(type(x.sum().item()), float)


class TestTracedFloatArithmetic(unittest.TestCase):
    def test_arithmetic_is_recorded(self):
        ctx, _, t = _traced_total()
        n = torch.nonzero(ctx.create_input(SAMPLE.clone(), name="z") > 0).shape[0]
        cases = [
            (t + 1, 7.0, operator.add),
            (1 + t, 7.0, operator.add),
            (t - 0.5, 5.5, operator.sub),
            (0.5 - t, -5.5, operator.sub),
            (t * 2, 12.0, operator.mul),
            (2 * t, 12.0, operator.mul),
            (t / 4, 1.5, operator.truediv),
            (3 / t, 0.5, operator.truediv),
            (-t, -6.0, operator.neg),
            (t + n, 9.0, operator.add),
            (n - t, -3.0, operator.sub),
            (n / 2, 1.5, operator.truediv),
            (t**2, 36.0, operator.pow),
        ]
        for result, expected, op in cases:
            with self.subTest(op=op.__name__, expected=expected):
                self.assertIsInstance(result, TracedFloat)
                self.assertEqual(result, expected)
                self.assertEqual(result.proxy.node.target, op)
        self.assertIs(+t, t)
        self.assertIsInstance(round(t), TracedInt)
        for exponent in (-1, 0.5):
            result = n**exponent
            self.assertIsInstance(result, TracedFloat)
            self.assertEqual(result.native, 3**exponent)
        with self.assertRaisesRegex(ValueError, "complex"):
            (-n) ** 0.5

    def test_numpy_scalar_operands_keep_numpy_arithmetic(self):
        ctx, _, t = _traced_total()
        before = len(list(ctx.graph.nodes))
        result = t + np.float64(0.5)
        self.assertIs(type(result), np.float64)
        self.assertEqual(result, 6.5)
        self.assertEqual(len(list(ctx.graph.nodes)), before)

    def test_tensor_consumers_replay_new_values(self):
        """Each consumer must read the scalar at run time, not the capture value."""

        def scale(x):
            return x * (x.sum().item() / 2)

        def reflected(x):
            return (x.mean().item() * 0.5) * x

        def item_count_slice(x):
            return x[: (x > 0).sum().item()] * 2

        def size_ratio(x):
            return x * (torch.nonzero(x > 0).shape[0] / 4)

        def assign(x):
            out = x * 0
            out[0] = x.max().item() - 1
            return out

        for fn in (scale, reflected, item_count_slice, size_ratio, assign):
            with self.subTest(fn=fn.__name__):
                replay, expected = _replay(fn)
                torch.testing.assert_close(replay, expected)

    def test_item_assignment_preserves_scalar_precision(self):
        for dtype in (torch.int64, torch.float64):
            with self.subTest(dtype=dtype):
                ctx = TracedTensorNode(name="assign", node_index=0)
                x = ctx.create_input(torch.arange(3, dtype=dtype), name="x")
                y = x * 0
                y[0] = x.max().item()
                ctx.compile_trace({"y": y})
                # This value cannot make a round trip through float32.
                fresh = torch.tensor([0, 1, 2**24 + 1], dtype=dtype)
                self.assertEqual(ctx.m(fresh)[0].item(), 2**24 + 1)


class TestTracedFloatEscapes(unittest.TestCase):
    def test_python_escapes_warn_and_use_the_captured_value(self):
        ctx, _, t = _traced_total()
        before = len(list(ctx.graph.nodes))
        escapes = [
            (lambda: t > 1, True),
            (lambda: t == 6.0, True),
            (lambda: bool(t), True),
            (lambda: int(t), 6),
            (lambda: float(t), 6.0),
            (lambda: round(t / 4, 1), 1.5),
            (lambda: math.floor(t / 4), 1),
            (lambda: math.ceil(t / 4), 2),
            # Exporters lower floor division and modulo only for integers.
            (lambda: t // 4, 1.0),
            (lambda: t % 4, 2.0),
            (lambda: 13 // t, 2.0),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            # LEAPP drops messages until its logger is configured.
            _get_logger().configure(tmpdir, verbose=False)
            for operation, expected in escapes:
                with self.subTest(expected=expected):
                    with self.assertLogs("leapp", level="WARNING") as logs:
                        self.assertEqual(operation(), expected)
                    self.assertIn("traced value used by Python", "\n".join(logs.output))
        # Only the arithmetic inside the lambdas records; escapes add no node.
        recorded = len(list(ctx.graph.nodes)) - before
        self.assertEqual(recorded, 3)  # / 4 three times

    def test_arithmetic_after_capture_is_plain(self):
        ctx, x, t = _traced_total()
        ctx.compile_trace({"y": x * 2})
        for result in (t + 1, t / 2, -t):
            self.assertIs(type(result), float)

    def test_arithmetic_after_graph_replacement_is_plain(self):
        ctx, _, t = _traced_total()
        ctx.reset_trace_state()
        self.assertTrue(t.describes_replaced_graph())
        result = t + 1
        self.assertIs(type(result), float)
        self.assertEqual(result, 7.0)

    def test_operands_from_other_active_nodes_are_rejected(self):
        _, _, a = _traced_total(name="a")
        _, _, b = _traced_total(name="b")
        with self.assertRaisesRegex(Exception, "multiple"):
            a + b


if __name__ == "__main__":
    unittest.main()
