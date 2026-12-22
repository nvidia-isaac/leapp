#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Tests for conversion between TracedTensor, TracedNpArray, and TracedWpArray.

These tests verify that:
1. Conversions produce the correct traced type
2. Data values are preserved correctly
3. FX graphs compile and execute correctly with torch tensor I/O
"""

import gc
import subprocess
import sys
import textwrap
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
import weakref
from unittest import mock
import numpy as np
import pytest
import torch
import warp as wp
import leapp

from leapp.leapp_graph.traced_node import TracedTensorNode
from leapp.leapp_graph.datatypes import TracedTensor, TracedNpArray, TracedWpArray
from leapp.leapp_graph.datatypes import patching as patching_module
from leapp.export_manager import ExportManager
from leapp.leapp_graph.datatypes.warp.patching import WarpPatchBackend
from leapp.leapp_graph.datatypes.warp.traced_wp_array import _to_torch_dlpack
from leapp.leapp_graph.datatypes.torch.patching import TorchPatchBackend


def _install_patches():
    ExportManager().patcher.install()


def _install_warp_patches():
    """Bypass availability checks in conversion-only unit tests."""
    with mock.patch.object(
        patching_module,
        "_try_create_warp_backend",
        return_value=WarpPatchBackend(),
    ):
        _install_patches()


def _uninstall_patches():
    ExportManager().patcher.uninstall()


class TestTracedTensorToNumpy(unittest.TestCase):
    """Test conversions from TracedTensor to numpy/TracedNpArray."""

    def setUp(self):
        """Apply patches before each test."""
        _install_patches()

    def tearDown(self):
        """Remove patches after each test."""
        _uninstall_patches()

    def test_numpy_method_returns_traced_np_array(self):
        """Test TracedTensor.numpy() returns TracedNpArray when tracing."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        y = x.numpy()

        self.assertIsInstance(y, TracedNpArray)
        np.testing.assert_array_almost_equal(y, np.array([1.0, 2.0, 3.0]))

    def test_numpy_method_preserves_traced_array_after_compile(self):
        """Test TracedTensor.numpy() preserves an inactive traced carrier."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        ctx.compile_trace({"output": x * 2})

        y = x.numpy()

        self.assertIsInstance(y, TracedNpArray)
        self.assertFalse(y.is_tracing)
        self.assertIs(y.context_obj, ctx)

    def test_np_array_returns_traced_np_array(self):
        """Test np.array(TracedTensor) returns TracedNpArray when patched."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        y = np.array(x)

        self.assertIsInstance(y, TracedNpArray)
        np.testing.assert_array_almost_equal(y, np.array([1.0, 2.0, 3.0]))

    def test_np_asarray_returns_traced_np_array(self):
        """Test np.asarray(TracedTensor) returns TracedNpArray when patched."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        y = np.asarray(x)

        self.assertIsInstance(y, TracedNpArray)
        np.testing.assert_array_almost_equal(y, np.array([1.0, 2.0, 3.0]))

    def test_np_array_with_dtype(self):
        """Test np.array(TracedTensor, dtype=...) preserves tracing when patched."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(
            torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64), name="x"
        )

        y = np.array(x, dtype=np.float32)

        self.assertIsInstance(y, TracedNpArray)
        self.assertEqual(y.dtype, np.float32)


class TestNumpyToTracedTensor(unittest.TestCase):
    """Test conversions from TracedNpArray to TracedTensor."""

    def setUp(self):
        """Apply patches before each test."""
        _install_patches()

    def tearDown(self):
        """Remove patches after each test."""
        _uninstall_patches()

    def test_torch_from_numpy_returns_traced_tensor(self):
        """Test torch.from_numpy(TracedNpArray) returns TracedTensor when tracing."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(np.array([1.0, 2.0, 3.0], dtype=np.float32), name="x")

        y = torch.from_numpy(x)

        self.assertIsInstance(y, TracedTensor)
        self.assertTrue(torch.allclose(y.tensor, torch.tensor([1.0, 2.0, 3.0])))

    def test_torch_tensor_returns_traced_tensor(self):
        """Test torch.tensor(TracedNpArray) returns TracedTensor when tracing."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(np.array([1.0, 2.0, 3.0], dtype=np.float32), name="x")

        y = torch.tensor(x)

        self.assertIsInstance(y, TracedTensor)
        self.assertTrue(torch.allclose(y.tensor, torch.tensor([1.0, 2.0, 3.0])))

    def test_torch_as_tensor_returns_traced_tensor(self):
        """Test torch.as_tensor(TracedNpArray) returns TracedTensor when tracing."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(np.array([1.0, 2.0, 3.0], dtype=np.float32), name="x")

        y = torch.as_tensor(x)

        self.assertIsInstance(y, TracedTensor)
        self.assertTrue(torch.allclose(y.tensor, torch.tensor([1.0, 2.0, 3.0])))

    def test_torch_from_numpy_preserves_traced_tensor_after_compile(self):
        """Test torch.from_numpy preserves an inactive traced carrier."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(np.array([1.0, 2.0, 3.0], dtype=np.float32), name="x")
        ctx.compile_trace({"output": x * 2})

        # After compile, x is inactive but still carries its source context.
        y = torch.from_numpy(x)

        self.assertIsInstance(y, TracedTensor)
        self.assertFalse(y.is_tracing)
        self.assertIs(y.context_obj, ctx)


class TestConversionFXGraphCompilation(unittest.TestCase):
    """Test that conversions work correctly in compiled FX graphs.

    All tests use torch.Tensor as input and output for the compiled graph.
    """

    def setUp(self):
        """Apply patches before each test."""
        _install_patches()

    def tearDown(self):
        """Remove patches after each test."""
        _uninstall_patches()

    def test_tensor_to_numpy_and_back(self):
        """Test: tensor → numpy → operations → tensor → output.

        Verifies that converting to numpy and back preserves tracing.
        """
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        # Convert to numpy, do operation, convert back
        np_x = x.numpy()
        np_y = np_x * 2
        y = torch.from_numpy(np_y)

        # Compile
        ctx.compile_trace({"output": y})
        graph_module = ctx.m

        # Test with torch tensor input
        input_tensor = torch.tensor([4.0, 5.0, 6.0])
        expected = input_tensor * 2
        output = graph_module(input_tensor)

        self.assertIsInstance(output, torch.Tensor)
        self.assertTrue(torch.allclose(output, expected))

    def test_numpy_operations_in_trace(self):
        """Test: tensor → numpy → numpy ops → tensor → output.

        Verifies numpy operations are recorded correctly.
        Note: Use keepdims=True for reductions to preserve TracedNpArray
        (scalar reductions return numpy scalars, losing tracing).
        """
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0, 4.0]), name="x")

        # Convert to numpy and do numpy-specific operations
        np_x = x.numpy()
        np_y = np.sum(np_x, keepdims=True)  # Reduction with keepdims to preserve array
        y = torch.as_tensor(np_y)

        # Compile
        ctx.compile_trace({"output": y})
        graph_module = ctx.m

        # Test
        input_tensor = torch.tensor([1.0, 2.0, 3.0, 4.0])
        expected = torch.tensor([10.0])  # sum with keepdims
        output = graph_module(input_tensor)

        self.assertTrue(torch.allclose(output, expected))

    def test_numpy_input_to_tensor_output(self):
        """Test: numpy input → operations → tensor output.

        Graph takes torch tensor, internally uses numpy ops.
        """
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(np.array([1.0, 2.0, 3.0]), name="x")

        # Do numpy operation then convert to tensor
        np_y = x + 10
        y = torch.from_numpy(np_y)

        # Compile
        ctx.compile_trace({"output": y})
        graph_module = ctx.m

        # Test with torch tensor input
        input_tensor = torch.tensor([4.0, 5.0, 6.0])
        expected = input_tensor + 10
        output = graph_module(input_tensor)

        self.assertIsInstance(output, torch.Tensor)
        self.assertTrue(torch.allclose(output, expected))

    def test_chained_conversions(self):
        """Test: tensor → numpy → tensor → numpy → tensor.

        Multiple conversions should preserve tracing throughout.
        """
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        # Chain: tensor → numpy → tensor → numpy → tensor
        np1 = x.numpy()
        t1 = torch.from_numpy(np1 * 2)
        np2 = t1.numpy()
        y = torch.as_tensor(np2 + 1)

        # Compile
        ctx.compile_trace({"output": y})
        graph_module = ctx.m

        # Test
        input_tensor = torch.tensor([4.0, 5.0, 6.0])
        expected = (input_tensor * 2) + 1
        output = graph_module(input_tensor)

        self.assertTrue(torch.allclose(output, expected))

    def test_np_array_conversion_in_trace(self):
        """Test np.array() conversion within a trace (with patching)."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        # Use np.array() for conversion (patched to preserve tracing)
        np_x = np.array(x)
        np_y = np_x * 3
        y = torch.from_numpy(np_y)

        # Compile
        ctx.compile_trace({"output": y})
        graph_module = ctx.m

        # Test
        input_tensor = torch.tensor([2.0, 3.0, 4.0])
        expected = input_tensor * 3
        output = graph_module(input_tensor)

        self.assertTrue(torch.allclose(output, expected))


class TestConversionWithDtype(unittest.TestCase):
    """Test conversions with dtype changes."""

    def setUp(self):
        """Apply patches before each test."""
        _install_patches()

    def tearDown(self):
        """Remove patches after each test."""
        _uninstall_patches()

    def test_numpy_with_dtype_change(self):
        """Test conversion with dtype change preserves tracing."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(
            torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64), name="x"
        )

        # Convert to float32 numpy using np.array with patching
        np_x = np.array(x, dtype=np.float32)

        self.assertIsInstance(np_x, TracedNpArray)
        self.assertEqual(np_x.dtype, np.float32)

    def test_torch_tensor_with_dtype(self):
        """Constructor casts replay at the requested dtype with independent storage."""
        for constructor in (torch.tensor, torch.as_tensor):
            for numpy_input in (False, True):
                with self.subTest(
                    constructor=constructor.__name__, numpy_input=numpy_input
                ):
                    ctx = TracedTensorNode("cast")
                    sample = torch.tensor([1.25, -2.0, 3.5], dtype=torch.float64)
                    x = ctx.create_input(sample.numpy() if numpy_input else sample, "x")
                    y = constructor(x, dtype=torch.float32)
                    self.assertIsInstance(y, TracedTensor)
                    self.assertEqual(y.dtype, torch.float32)
                    y.add_(0.25)
                    ctx.compile_trace({"source": x, "converted": y})
                    fresh = torch.tensor([-1.75, 4.5, 2.25], dtype=torch.float64)
                    source, converted = ctx.m(fresh)
                    torch.testing.assert_close(source, fresh)
                    torch.testing.assert_close(converted, fresh.float() + 0.25)

    def test_numpy_array_ndmin_preserves_copy_semantics(self):
        """Adding leading axes must retain array's copy-versus-view behavior."""
        for copy_array, ndmin, numpy_input in (
            (False, 2, False),
            (True, 2, True),
            (False, 0, True),
            (True, 3, False),
        ):
            with self.subTest(copy=copy_array, ndmin=ndmin, numpy_input=numpy_input):
                ctx = TracedTensorNode("ndmin")
                sample = torch.tensor([1.25, -2.0, 3.5])
                x = ctx.create_input(sample.numpy() if numpy_input else sample, "x")
                y = np.array(x, ndmin=ndmin, copy=copy_array)
                shape = (1,) * max(0, ndmin - 1) + (3,)
                self.assertEqual(y.shape, shape)
                y += 1
                ctx.compile_trace({"source": x, "converted": y})
                fresh = torch.tensor([-1.75, 4.5, 2.25])
                source, converted = ctx.m(fresh)
                torch.testing.assert_close(source, fresh if copy_array else fresh + 1)
                torch.testing.assert_close(converted, (fresh + 1).reshape(shape))


class TestTracedTensorIdentityPreservation(unittest.TestCase):
    """Test that torch functions preserve TracedTensor identity/type correctly.

    Tests verify that:
    - torch.as_tensor returns same TracedTensor (no copy)
    - torch.tensor returns an independent traced copy
    """

    def setUp(self):
        """Apply patches before each test."""
        _install_patches()

    def tearDown(self):
        """Remove patches after each test."""
        _uninstall_patches()

    def test_torch_as_tensor_preserves_identity(self):
        """Test torch.as_tensor returns same TracedTensor object."""
        ctx = TracedTensorNode(name="test", node_index=0)
        traced = ctx.create_input(torch.randn(2, 3), name="x")

        result = torch.as_tensor(traced)

        self.assertIsInstance(result, TracedTensor)
        self.assertIs(result, traced)  # Same object (no copy)

    def test_torch_tensor_creates_new_traced_tensor(self):
        """A copied conversion remains independent when the copy is mutated."""
        ctx = TracedTensorNode(name="test", node_index=0)
        traced = ctx.create_input(torch.randn(2, 3), name="x")

        result = torch.tensor(traced)

        self.assertIsInstance(result, TracedTensor)
        self.assertIsNot(result, traced)  # Different object (copy semantics)
        self.assertTrue(torch.allclose(result.tensor, traced.tensor))
        result += 1
        ctx.compile_trace({"original": traced, "copy": result})
        fresh = torch.randn(2, 3)
        original, copied = ctx.m(fresh)
        torch.testing.assert_close(original, fresh)
        torch.testing.assert_close(copied, fresh + 1)


class TestTracedTensorToWarp(unittest.TestCase):
    """Test conversions from TracedTensor to TracedWpArray."""

    def setUp(self):
        """Apply patches before each test."""
        _install_warp_patches()

    def tearDown(self):
        """Remove patches after each test."""
        _uninstall_patches()

    def test_wp_from_torch_returns_traced_wp_array(self):
        """Test wp.from_torch(TracedTensor) returns TracedWpArray when tracing."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0], device="cuda"), name="x")

        y = wp.from_torch(x)

        self.assertIsInstance(y, TracedWpArray)
        self.assertIs(y.proxy, x.proxy)
        self.assertTrue(torch.allclose(wp.to_torch(y), x.tensor))

    def test_wp_array_returns_traced_wp_array(self):
        """Test wp.array(TracedTensor, dtype=...) returns TracedWpArray when patched."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0], device="cuda"), name="x")

        y = wp.array(x, dtype=wp.float32)

        self.assertIsInstance(y, TracedWpArray)
        self.assertIs(y.proxy, x.proxy)
        self.assertTrue(torch.allclose(wp.to_torch(y), x.tensor))


@pytest.mark.parametrize(
    "dtype, strided, source_grad, requires_grad",
    [
        pytest.param(wp.float32, False, False, None, id="contiguous"),
        pytest.param(wp.float32, True, False, None, id="strided"),
        pytest.param(wp.vec3, False, False, None, id="compound"),
        pytest.param(wp.float64, False, True, None, id="shared_gradient"),
        pytest.param(wp.float32, False, True, False, id="disable_gradient"),
        pytest.param(wp.float32, False, False, True, id="enable_gradient"),
    ],
)
def test_cuda_warp_to_torch_storage_and_gradients(
    dtype, strided, source_grad, requires_grad
):
    array = wp.ones(6, dtype=dtype, device="cuda", requires_grad=source_grad)
    if strided:
        array = array[1::2]
    expected = wp.to_torch(array, requires_grad=requires_grad)
    result = _to_torch_dlpack(array, requires_grad=requires_grad)

    assert result.data_ptr() == array.ptr
    assert result.shape == expected.shape
    assert result.stride() == expected.stride()
    assert result.dtype == expected.dtype
    assert result.device == expected.device
    assert result.requires_grad == expected.requires_grad
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    if expected.grad is None:
        assert result.grad is None
    else:
        assert result.grad.data_ptr() == array.grad.ptr
    with torch.no_grad():
        result.add_(3)
    torch.testing.assert_close(wp.to_torch(array), result, rtol=0, atol=0)


def test_cuda_warp_to_torch_keeps_allocation_alive():
    array = wp.ones(3, device="cuda")
    owner = weakref.ref(array)
    result = _to_torch_dlpack(array)
    del array
    gc.collect()
    assert owner() is not None
    torch.testing.assert_close(result, torch.ones_like(result), rtol=0, atol=0)
    del result
    gc.collect()
    assert owner() is None


class TestWarpToTracedTensor(unittest.TestCase):
    """Test conversions from TracedWpArray to TracedTensor."""

    def setUp(self):
        """Apply patches before each test."""
        _install_warp_patches()

    def tearDown(self):
        """Remove patches after each test."""
        _uninstall_patches()

    def test_wp_to_torch_returns_traced_tensor(self):
        """Test wp.to_torch(TracedWpArray) returns TracedTensor when tracing."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x_torch = ctx.create_input(
            torch.tensor([1.0, 2.0, 3.0], device="cuda"), name="x"
        )
        x = wp.from_torch(x_torch)

        y = wp.to_torch(x)

        self.assertIsInstance(y, TracedTensor)
        self.assertIs(y.proxy, x.proxy)
        self.assertTrue(torch.allclose(y.tensor, x_torch.tensor))


class TestTracedNumpyToWarp(unittest.TestCase):
    """Test conversions from TracedNpArray to TracedWpArray."""

    def setUp(self):
        """Apply patches before each test."""
        _install_warp_patches()

    def tearDown(self):
        """Remove patches after each test."""
        _uninstall_patches()

    def test_wp_from_numpy_returns_traced_wp_array(self):
        """Test wp.from_numpy(TracedNpArray) returns TracedWpArray when tracing."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(np.array([1.0, 2.0, 3.0], dtype=np.float32), name="x")

        y = wp.from_numpy(x)

        self.assertIsInstance(y, TracedWpArray)
        self.assertEqual(y.shape, x.shape)
        self.assertEqual(y.dtype, wp.float32)
        # The default CUDA conversion copies host data. A later write must
        # not change the NumPy source in the captured graph either.
        converted = wp.to_torch(y)
        converted.add_(1)
        ctx.compile_trace({"source": x, "converted": converted})
        runtime = torch.tensor([10.0, 20.0, 30.0])
        source, copied = ctx.m(runtime)
        torch.testing.assert_close(source, runtime)
        torch.testing.assert_close(copied, runtime + 1)

    def test_wp_array_copy_preserves_independent_storage(self):
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(np.arange(6, dtype=np.float32), name="x")
        array = wp.array(x, dtype=wp.float32, device="cpu", copy=True)
        copied = wp.to_torch(array)
        copied.add_(7)
        ctx.compile_trace({"source": x, "copy": copied})
        runtime = torch.arange(100.0, 106.0)
        source, result = ctx.m(runtime)
        torch.testing.assert_close(source, runtime)
        torch.testing.assert_close(result, runtime + 7)


class TestWarpToTracedNumpy(unittest.TestCase):
    """Test conversions from TracedWpArray to TracedNpArray."""

    def setUp(self):
        """Apply patches before each test."""
        _install_warp_patches()

    def tearDown(self):
        """Remove patches after each test."""
        _uninstall_patches()

    def test_wp_array_numpy_returns_traced_np_array(self):
        """Test TracedWpArray.numpy() returns TracedNpArray when tracing."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x_torch = ctx.create_input(
            torch.tensor([1.0, 2.0, 3.0], device="cuda"), name="x"
        )
        x = wp.from_torch(x_torch)

        y = x.numpy()

        self.assertIsInstance(y, TracedNpArray)
        np.testing.assert_array_almost_equal(
            y, np.array([1.0, 2.0, 3.0], dtype=np.float32)
        )
        y += 1
        ctx.compile_trace({"source": x_torch, "converted": y})
        runtime = torch.tensor([10.0, 20.0, 30.0], device="cuda")
        source, copied = ctx.m(runtime)
        torch.testing.assert_close(source, runtime)
        torch.testing.assert_close(copied, runtime + 1)


class TestPatchingBehavior(unittest.TestCase):
    """Test the patching mechanism itself."""

    def tearDown(self):
        """Ensure patches are removed after each test."""
        _uninstall_patches()

    def test_cross_thread_capture_rejects_and_preserves_owner_cleanup(self):
        """Workers cannot silently lose view writes or tear down the owner's mode."""
        with (
            tempfile.TemporaryDirectory() as directory,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            leapp.start("threaded", save_path=directory)
            try:
                value, array = leapp.annotate.input_tensors(
                    "node", {"value": torch.ones(2), "array": np.array([1.0, 2.0])}
                )

                mask = array > 1
                target = torch.ones(2)

                def masked_write():
                    target[mask] = 9.0

                def write():
                    with torch.inference_mode():
                        root = torch.zeros(4)
                        view = root[1:3]
                        view.copy_(value)
                        return root

                for name, operation in (
                    (
                        "input",
                        lambda: leapp.annotate.input_tensors(
                            "node", {"value": torch.ones(2)}
                        ),
                    ),
                    (
                        "output",
                        lambda: leapp.annotate.output_tensors("node", {"y": value}),
                    ),
                    ("compute", lambda: value + 1),
                    ("numpy_write", lambda: array.__setitem__(0, 99.0)),
                    ("numpy_inplace", lambda: array.__iadd__(3.0)),
                    ("mask_write", masked_write),
                    ("tuple_mask_write", lambda: target.__setitem__((mask,), 9.0)),
                    ("view_write", write),
                    ("stop", leapp.stop),
                    ("compile", lambda: leapp.compile_graph(visualize=False)),
                    ("start", lambda: leapp.start("other", save_path=directory)),
                ):
                    with (
                        self.subTest(operation=name),
                        self.assertRaisesRegex(RuntimeError, "same Python thread"),
                    ):
                        pool.submit(operation).result()
                    self.assertTrue(ExportManager.is_interpret_graph_enabled())
                    self.assertEqual(ExportManager().get_graph_name(), "threaded")
                    np.testing.assert_array_equal(array.native, [1.0, 2.0])
                    torch.testing.assert_close(target, torch.ones(2))
                masked_write()
                torch.testing.assert_close(target.native, torch.tensor([1.0, 9.0]))
                leapp.annotate.output_tensors("node", {"y": value + 1})
            finally:
                leapp.stop()

            def worker_session():
                leapp.start("worker", save_path=directory)
                try:
                    x = leapp.annotate.input_tensors("node", {"x": torch.ones(2)})
                    leapp.annotate.output_tensors("node", {"y": x + 1})
                finally:
                    leapp.stop()
                self.assertIsNone(torch.overrides._get_current_function_mode())
                return torch.tensor([torch.tensor(7)])

            torch.testing.assert_close(
                pool.submit(worker_session).result(), torch.tensor([7])
            )
        self.assertIsNone(torch.overrides._get_current_function_mode())

    def test_start_claims_session_before_mutating_manager(self):
        """A competing start cannot reset the graph while the owner is setting up."""
        with (
            tempfile.TemporaryDirectory() as directory,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):

            def competing_start():
                self.assertEqual(ExportManager().get_graph_name(), "owner")
                with self.assertRaisesRegex(RuntimeError, "same Python thread"):
                    pool.submit(leapp.start, "other", save_path=directory).result()
                raise OSError("setup failed")

            with mock.patch.object(
                ExportManager(), "ensure_save_path_exists", side_effect=competing_start
            ):
                with self.assertRaisesRegex(OSError, "setup failed"):
                    leapp.start("owner", save_path=directory)
            self.assertEqual(ExportManager().get_graph_name(), "owner")
            self.assertFalse(ExportManager.is_interpret_graph_enabled())

    def test_stop_preserves_other_function_modes(self):
        """Removing LEAPP's mode preserves observers entered before and after it."""

        class Observer(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                return func(*args, **(kwargs or {}))

        with tempfile.TemporaryDirectory() as directory, Observer() as outer:
            leapp.start("modes", save_path=directory)
            with Observer() as inner:
                leapp.stop()
                self.assertIs(torch.overrides._get_current_function_mode(), inner)
            self.assertIs(torch.overrides._get_current_function_mode(), outer)
        self.assertIsNone(torch.overrides._get_current_function_mode())

    def test_indexing_backend_rejects_wrong_thread_teardown(self):
        patcher = TorchPatchBackend()
        patcher.install()
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                for operation in (patcher.install, patcher.uninstall):
                    with self.assertRaisesRegex(RuntimeError, "same Python thread"):
                        pool.submit(operation).result()
                    self.assertTrue(patcher.installed)
        finally:
            patcher.uninstall()
        self.assertIsNone(torch.overrides._get_current_function_mode())

    def test_indexing_preserves_native_sequences_and_session_cleanup(self):
        """A fresh process detects slot damage that restoring descriptors hides."""
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                textwrap.dedent("""
                import tempfile
                from unittest import mock
                import torch
                import leapp
                from leapp.leapp import _MANAGER
                from leapp.leapp_graph.datatypes.torch.patching import _IndexingMode

                original = torch.Tensor.__getitem__, torch.Tensor.__setitem__

                def check():
                    values = [torch.tensor(1), torch.tensor(-2)]
                    torch.testing.assert_close(torch.tensor(values), torch.tensor([1, -2]))
                    assert [int(value) for value in torch.arange(3)] == [0, 1, 2]
                    assert (torch.Tensor.__getitem__, torch.Tensor.__setitem__) == original

                check()
                for interrupted in (False, True):
                    with tempfile.TemporaryDirectory() as directory:
                        try:
                            leapp.start('slots', save_path=directory)
                            try:
                                check()
                                if interrupted:
                                    raise RuntimeError('capture interrupted')
                            finally:
                                leapp.stop()
                        except RuntimeError as error:
                            assert str(error) == 'capture interrupted'
                        check()
                        assert torch.overrides._get_current_function_mode() is None

                        jit_enabled = bool(torch.jit._state._enabled)
                        for target, name in (
                            (_MANAGER.patcher.numpy, 'install'),
                            (_IndexingMode, '__enter__'),
                            (torch.jit._state, 'disable'),
                        ):
                            with mock.patch.object(target, name, side_effect=RuntimeError('failed')):
                                try:
                                    leapp.start('failed', save_path=directory)
                                except RuntimeError as error:
                                    assert str(error) == 'failed'
                                else:
                                    raise AssertionError('installation should fail')
                            check()
                            assert not _MANAGER.is_interpret_graph_enabled()
                            assert bool(torch.jit._state._enabled) == jit_enabled
                            assert torch.overrides._get_current_function_mode() is None
            """),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_numpy_mask_assignment_is_session_scoped(self):
        """Strided NumPy masks retain graph values; inactive/native indices stay native."""
        original = torch.Tensor.__setitem__
        patcher = TorchPatchBackend()
        patcher.install()
        try:
            ctx = TracedTensorNode("mask")
            mask = ctx.create_input(np.zeros(8, dtype=bool), "mask")
            target = torch.ones(4, 2, dtype=torch.bool)
            with self.assertRaises(TypeError):
                target[:] = mask
            target[mask[::2], :] = False
            self.assertIsInstance(target, TracedTensor)
            ctx.compile_trace({"target": target})
            for index in (mask, np.array([0, 2], dtype=np.int16)):
                native = torch.ones(8, 2)
                native[index, :] = 0
                self.assertIs(type(native), torch.Tensor)
        finally:
            patcher.uninstall()
        self.assertIs(torch.Tensor.__setitem__, original)
        for replay in (ctx.m, torch.jit.script(ctx.m)):
            for fresh in (
                torch.zeros(8, dtype=torch.bool),
                torch.ones(8, dtype=torch.bool),
                torch.tensor([True, False, False, True, True, False, True, False]),
            ):
                expected = torch.ones(4, 2, dtype=torch.bool)
                expected[fresh[::2], :] = False
                torch.testing.assert_close(replay(fresh), expected)

    def test_numpy_index_with_traced_torch_source(self):
        """Mixed dispatch must preserve both the index and the source on replay."""
        _install_patches()
        node = TracedTensorNode("mixed")
        index = node.create_input(np.array([0, 1], dtype=np.int64), "index")
        value = node.create_input(torch.tensor([3.0, 4.0]), "value")
        target = torch.ones(2)
        target[index] = value
        node.compile_trace({"target": target})
        actual = node.m(torch.tensor([1, 0]), torch.tensor([5.0, 6.0]))
        torch.testing.assert_close(actual, torch.tensor([6.0, 5.0]))

    def test_inference_slice_patch_is_session_scoped(self):
        original = torch.Tensor.__getitem__
        patcher = TorchPatchBackend()
        patcher.install()
        try:
            with torch.inference_mode():
                root = torch.arange(8.0)
                basic = root[1:5]
                copied = root[[1, 2, 3, 4]]
                basic.add_(10)
                torch.testing.assert_close(root[1:5], torch.arange(1.0, 5.0) + 10)
                torch.testing.assert_close(copied, torch.arange(1.0, 5.0))
        finally:
            patcher.uninstall()
        self.assertIs(torch.Tensor.__getitem__, original)

    def test_patches_can_be_toggled(self):
        """Test that patches can be applied and removed."""
        patcher = ExportManager().patcher

        # Start clean
        _uninstall_patches()
        self.assertFalse(patcher.installed)

        # Apply patches
        _install_patches()
        self.assertTrue(patcher.installed)

        # Remove patches
        _uninstall_patches()
        self.assertFalse(patcher.installed)


if __name__ == "__main__":
    unittest.main()
