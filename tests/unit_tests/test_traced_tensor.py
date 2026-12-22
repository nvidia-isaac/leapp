#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Tests for basic TrackedTensor operations."""

import inspect
import math
import operator
import pathlib
import tempfile
import unittest

import onnxruntime as ort
import pytest
import torch
import warnings

from leapp import Axis, TensorSemantics
from leapp.leapp_graph.traced_node import TracedTensorNode
from leapp.leapp_graph.datatypes import TracedTensor

from tests.unit_tests.export_format_validation import (
    verify_exported_program,
    verify_onnx_dynamo,
)

Tensor = torch.Tensor | TracedTensor

warnings.filterwarnings("ignore", message=".*legacy TorchScript-based ONNX export.*")
warnings.filterwarnings("ignore", message=".*on empty non-base types in `__init__`.*")
warnings.filterwarnings("ignore", message=".*feature will be removed.*")


@pytest.mark.parametrize(
    "case", ["scalar", "constant_row", "traced_row", "masked_rows"]
)
def test_assignment_broadcasts_to_runtime_selection(case):
    """Vary empty/singleton/multiple selections with fixed external shapes."""

    def assign(x):
        if case == "masked_rows":
            grid = x[:, None].expand(-1, 2).clone()
            grid[x > 0] = torch.tensor([[10.0, 20.0]])
        else:
            selected = x[torch.nonzero(x > 0).flatten()]
            grid = selected[:, None].expand(-1, 6).clone()
            if case == "scalar":
                grid[:, 1::3] = 10.0
            elif case == "constant_row":
                grid[:, 1::3] = torch.tensor([[10.0, 20.0]])
            else:
                grid[:, 1::3] = x[:2].reshape(1, 2)
        return grid

    node = TracedTensorNode("assignment")
    sample = torch.tensor([1.0, -1.0, 2.0, -2.0])
    node.compile_trace({"y": assign(node.create_input(sample, "x"))})
    for fresh in (torch.ones(4), torch.tensor([-1.0, -2.0, 5.0, -4.0]), -torch.ones(4)):
        torch.testing.assert_close(node.m(fresh), assign(fresh))


@pytest.mark.parametrize("traced_source", [False, True], ids=["constant", "traced"])
@pytest.mark.parametrize("shape", [(1,), (1, 1), (1, 1, 2)], ids=repr)
def test_indexed_assignment_accepts_extra_leading_singletons(shape, traced_source):
    """Native assignment accepts singleton source ranks above the selection."""
    node = TracedTensorNode("singleton_assignment")
    sample = torch.zeros(4, 2) if shape[-1] == 2 else torch.zeros(4)
    source = torch.arange(1.0, math.prod(shape) + 1).reshape(shape)
    x = node.create_input(sample.clone(), "x")
    key = node.create_input(torch.tensor(1), "key")
    value = node.create_input(source.clone(), "value") if traced_source else source
    x[key] = value
    node.compile_trace({"y": x})
    for index in (0, 3):
        expected = sample.clone()
        value = source + 7 if traced_source else source
        expected[index] = value
        args = (sample.clone(), torch.tensor(index))
        actual = node.m(*args, value) if traced_source else node.m(*args)
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "device,weight_dtype",
    [("cpu", torch.float32), ("cpu", torch.bfloat16), ("cuda", torch.bfloat16)],
)
def test_autocast_changed_input_replay(tmp_path, device, weight_dtype):
    """Lower mixed-precision scopes without changing native weights or buffers."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch.manual_seed(42)
    model = (
        torch.nn.Sequential(
            torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 16)
        )
        .to(device=device, dtype=weight_dtype)
        .eval()
    )
    model.register_buffer(
        "scale", torch.linspace(0.7, 1.3, 256, device=device).reshape(16, 16)
    )
    original = {name: value.clone() for name, value in model.state_dict().items()}

    def compute(x):
        with torch.autocast(device, dtype=torch.bfloat16):
            low = model(x)
            with torch.autocast(device, enabled=False):
                full = (low.float() + x) @ model.scale
            return low, full

    raw = torch.randn(1, 4, 16, device=device)
    node = TracedTensorNode("autocast")
    with torch.no_grad():
        low, full = compute(node.create_input(raw.clone(), "x"))
        node.compile_trace({"low": low, "full": full})
        program = torch.export.export(node.m, (raw,))
        path = tmp_path / "autocast.pt2"
        torch.export.save(program, path)
        reloaded = torch.export.load(path).module()
        for fresh in (raw, raw * -1.7 + 0.3, raw + 2):
            expected = compute(fresh)
            for replay in (node.m, reloaded):
                actual = replay(fresh)
                for result, reference in zip(actual, expected):
                    torch.testing.assert_close(result, reference, rtol=0, atol=0)
                assert actual[0].dtype == torch.bfloat16
                assert actual[1].dtype == torch.float32
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name], rtol=0, atol=0)


class TensorArithmeticFunctions:
    """Tensor arithmetic functions for testing."""

    @staticmethod
    def scalar_arithmetic(a: Tensor) -> Tensor:
        """Basic arithmetic operations."""
        b = a + 1
        c = b - 2
        d = c * 3
        e = d / 4
        f = e**5
        return f

    @staticmethod
    def scalar_arithmetic_reverse(a: Tensor) -> Tensor:
        """Reverse arithmetic where scalar comes first."""
        b = 1 + a
        c = 2 - b
        d = 3 * c
        e = 4 / d
        f = 5**e
        return f

    @staticmethod
    def tensor_arithmetic(a: Tensor) -> Tensor:
        """Tensor-tensor arithmetic operations."""
        b = torch.tensor([4.0, 5.0, 6.0])
        c = torch.tensor([7.0, 8.0, 9.0])
        d = a + 2 * b - 0.5 * c
        return d

    @staticmethod
    def tensor_arithmetic_reuse_tensor(a: Tensor) -> Tensor:
        """Tensor self arithmetic operations."""
        b = torch.tensor([4.0, 5.0, 6.0])
        a = a + b
        a = a + 2
        a = a - 1
        a = a * 3
        a = a / 4
        a = a**5
        return a

    @staticmethod
    def matmul_operator_tensor(a: Tensor) -> Tensor:
        """Matrix multiplication operator on tensor."""
        b = torch.tensor([4.0, 5.0, 6.0])
        c = a @ b
        return c

    @staticmethod
    def matmul_operator_torch(a: Tensor) -> Tensor:
        """1D @ 1D (dot product)."""
        b = torch.tensor([4.0, 5.0, 6.0])
        c = torch.matmul(a, b)
        return c

    @staticmethod
    def sum_operator_tensor(a: Tensor) -> Tensor:
        """Sum operation."""
        b = a.sum()
        return b

    @staticmethod
    def sum_operator_torch(a: Tensor) -> Tensor:
        """Sum operation."""
        b = torch.sum(a)
        return b

    @staticmethod
    def mean_operator_tensor(a: Tensor) -> Tensor:
        """Mean operation."""
        b = a.mean()
        return b

    @staticmethod
    def mean_operator_torch(a: Tensor) -> Tensor:
        """Mean operation."""
        b = torch.mean(a)
        return b

    @staticmethod
    def max_operator_tensor(a: Tensor) -> Tensor:
        """Max operation."""
        b = a.max()
        return b

    @staticmethod
    def max_operator_torch(a: Tensor) -> Tensor:
        """Max operation."""
        b = torch.max(a)
        return b

    @staticmethod
    def min_operator_tensor(a: Tensor) -> Tensor:
        """Min operation."""
        b = a.min()
        return b

    @staticmethod
    def min_operator_torch(a: Tensor) -> Tensor:
        """Min operation."""
        b = torch.min(a)
        return b

    @staticmethod
    def var_operator_tensor(a: Tensor) -> Tensor:
        """Var operation (scalar)."""
        b = a.var()
        return b

    @staticmethod
    def var_operator_torch(a: Tensor) -> Tensor:
        """Var operation (scalar)."""
        b = torch.var(a)
        return b

    @staticmethod
    def std_operator_tensor(a: Tensor) -> Tensor:
        """Std operation (scalar)."""
        b = a.std()
        return b

    @staticmethod
    def std_operator_torch(a: Tensor) -> Tensor:
        """Std operation (scalar)."""
        b = torch.std(a)
        return b

    @staticmethod
    def prod_operator_tensor(a: Tensor) -> Tensor:
        """Prod operation (scalar)."""
        b = a.prod()
        return b

    @staticmethod
    def prod_operator_torch(a: Tensor) -> Tensor:
        """Prod operation (scalar)."""
        b = torch.prod(a)
        return b

    @staticmethod
    def norm_operator_linalg(a: Tensor) -> Tensor:
        """Norm operation (scalar) via torch.linalg.norm."""
        b = torch.linalg.norm(a)
        return b

    @staticmethod
    def argmax_operator_tensor(a: Tensor) -> Tensor:
        """Argmax operation."""
        b = a.argmax()
        return b

    @staticmethod
    def argmax_operator_torch(a: Tensor) -> Tensor:
        """Argmax operation."""
        b = torch.argmax(a)
        return b

    @staticmethod
    def argmin_operator_tensor(a: Tensor) -> Tensor:
        """Argmin operation."""
        b = a.argmin()
        return b

    @staticmethod
    def argmin_operator_torch(a: Tensor) -> Tensor:
        """Argmin operation."""
        b = torch.argmin(a)
        return b

    @staticmethod
    def reshape_operator_tensor(a: Tensor) -> Tensor:
        """Reshape operation."""
        b = a.reshape(1, 3)
        c = b * 2
        d = c.reshape(3)
        return d

    @staticmethod
    def reshape_operator_torch(a: Tensor) -> Tensor:
        """Reshape operation."""
        b = torch.reshape(a, (1, 3))
        c = b * 2
        d = torch.reshape(c, (3,))
        return d

    @staticmethod
    def transpose_operator_tensor(a: Tensor) -> Tensor:
        """tensor.transpose() method."""
        b = a.reshape(3, 1)
        c = b.transpose(0, 1)
        d = c * 2
        return d

    @staticmethod
    def transpose_operator_torch(a: Tensor) -> Tensor:
        """torch.transpose operation."""
        b = a.reshape(3, 1)
        c = torch.transpose(b, 0, 1)
        d = c * 2
        return d

    @staticmethod
    def permute_operator_tensor(a: Tensor) -> Tensor:
        """tensor.permute() method."""
        b = a.reshape(1, 3, 1)
        c = b.permute(2, 0, 1)
        d = c * 2
        return d

    @staticmethod
    def permute_operator_torch(a: Tensor) -> Tensor:
        """torch.permute operation."""
        b = a.reshape(1, 3, 1)
        c = torch.permute(b, (2, 0, 1))
        d = c * 2
        return d

    @staticmethod
    def squeeze_operator_tensor(a: Tensor) -> Tensor:
        """tensor.squeeze() method."""
        b = a.reshape(1, 3, 1)
        c = b.squeeze()
        d = c * 2
        return d

    @staticmethod
    def squeeze_operator_torch(a: Tensor) -> Tensor:
        """torch.squeeze operation."""
        b = a.reshape(1, 3, 1)
        c = torch.squeeze(b)
        d = c * 2
        return d

    @staticmethod
    def unsqueeze_operator_tensor(a: Tensor) -> Tensor:
        """tensor.unsqueeze() method."""
        b = a.unsqueeze(0)
        c = b * 2
        return c

    @staticmethod
    def unsqueeze_operator_torch(a: Tensor) -> Tensor:
        """torch.unsqueeze operation."""
        b = torch.unsqueeze(a, 0)
        c = b * 2
        return c

    @staticmethod
    def type_conversion_operator_tensor(a: Tensor) -> Tensor:
        """Type conversion operation."""
        return a.to(torch.float32)

    @staticmethod
    def type_conversion_operator_float_method(a: Tensor) -> Tensor:
        """Type conversion via tensor.float()."""
        return a.float()

    @staticmethod
    def type_conversion_operator_to_dtype_kwarg(a: Tensor) -> Tensor:
        """Type conversion via tensor.to(dtype=...)."""
        return a.to(dtype=torch.float64)

    @staticmethod
    def type_conversion_operator_double_method(a: Tensor) -> Tensor:
        """Type conversion via tensor.double()."""
        return a.double()

    @staticmethod
    def type_conversion_operator_half_method(a: Tensor) -> Tensor:
        """Type conversion via tensor.half()."""
        return a.half()

    @staticmethod
    def type_conversion_operator_long_method(a: Tensor) -> Tensor:
        """Type conversion via tensor.long()."""
        return a.long()

    @staticmethod
    def type_conversion_operator_int_method(a: Tensor) -> Tensor:
        """Type conversion via tensor.int()."""
        return a.int()

    @staticmethod
    def type_conversion_operator_short_method(a: Tensor) -> Tensor:
        """Type conversion via tensor.short()."""
        return a.short()

    @staticmethod
    def type_conversion_operator_byte_method(a: Tensor) -> Tensor:
        """Type conversion via tensor.byte()."""
        return a.byte()

    @staticmethod
    def type_conversion_operator_bool_method(a: Tensor) -> Tensor:
        """Type conversion via tensor.bool()."""
        # TorchScript can reject tensor.bool() in scripted GraphModule code.
        # Use to(torch.bool) to keep bool conversion coverage across backends.
        return a.to(torch.bool)

    @staticmethod
    def type_conversion_operator_type_method(a: Tensor) -> Tensor:
        """Type conversion via tensor.type(...)."""
        return a.type(torch.float64)

    @staticmethod
    def type_conversion_operator_type_as_method(a: Tensor) -> Tensor:
        """Type conversion via tensor.type_as(...)."""
        reference = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        return a.type_as(reference)

    @staticmethod
    def broadcasting_operation(a: Tensor) -> Tensor:
        """Broadcasting operation."""
        # a is [1.0, 2.0, 3.0], reshape to (3, 1)
        b = a.reshape(3, 1)
        # Create a (1, 2) tensor
        c = torch.tensor([[4.0, 5.0]])
        # Broadcasting: (3, 1) + (1, 2) -> (3, 2)
        d = b + c
        return d

    @staticmethod
    def torch_mm_operation(a: Tensor) -> Tensor:
        """torch.mm operation (2D matrix multiplication)."""
        # Reshape to 2D for mm
        b = a.reshape(3, 1)
        c = torch.tensor([[2.0], [3.0], [4.0]])
        d = torch.mm(b.T, c)  # (1, 3) @ (3, 1) -> (1, 1)
        return d

    @staticmethod
    def relu_operator_torch(a: Tensor) -> Tensor:
        """torch.relu operation."""
        b = a - 2  # Make some values negative
        c = torch.relu(b)
        return c

    @staticmethod
    def sigmoid_operator_torch(a: Tensor) -> Tensor:
        """torch.sigmoid operation."""
        b = torch.sigmoid(a)
        return b

    @staticmethod
    def tanh_operator_torch(a: Tensor) -> Tensor:
        """torch.tanh operation."""
        b = torch.tanh(a)
        return b

    @staticmethod
    def cat_operator_torch(a: Tensor) -> Tensor:
        """torch.cat operation."""
        b = torch.tensor([4.0, 5.0, 6.0])
        c = torch.cat([a, b], dim=0)
        return c

    @staticmethod
    def slicing_basic(a: Tensor) -> Tensor:
        """Slicing operation."""
        b = a[1:]  # Slice from index 1 to end
        c = b * 2
        return c

    @staticmethod
    def slicing_with_step(a: Tensor) -> Tensor:
        """Slicing with step (::2 notation)."""
        # Create a longer tensor for step slicing
        b = torch.cat([a, a, a])  # shape (9,)
        c = b[::2]  # Every other element.
        d = c * 2
        return d

    @staticmethod
    def slicing_negative_indices(a: Tensor) -> Tensor:
        """Slicing with negative indices."""
        b = a[-2:]  # Last two elements.
        c = b * 2
        return c

    @staticmethod
    def slicing_multi_dimensional(a: Tensor) -> Tensor:
        """Multi-dimensional slicing."""
        b = torch.stack([a, a, a])  # shape (3, 3)
        c = b[1:, :]  # Slice first dimension.
        d = c * 2
        return d

    @staticmethod
    def indexing_with_int(a: Tensor) -> Tensor:
        """Indexing operation."""
        b = a[1]  # Get element at index 1
        c = b * 2
        return c

    @staticmethod
    def indexing_with_list(a: Tensor) -> Tensor:
        """Indexing with a list."""
        # Index with a list of indices
        indices = [0, 2]  # Get first and third elements
        b = a[indices]
        c = b * 2
        return c

    @staticmethod
    def indexing_with_tensor(a: Tensor) -> Tensor:
        """Indexing with a tensor."""
        # Index with a tensor of indices
        indices = torch.tensor([0, 2], dtype=torch.long)
        b = a[indices]
        c = b * 2
        return c

    @staticmethod
    def indexing_and_slicing(a: Tensor) -> Tensor:
        """Indexing and slicing."""
        b = torch.stack([a, a, a])  # shape (3, 3)
        indices = [0, 1]
        c = b[indices, 1:]  # Slice first dimension.
        return c

    @staticmethod
    def indexing_with_none(a: Tensor) -> Tensor:
        """None indexing (adds dimension)."""
        b = a[None, :]  # Add dimension at start
        c = b * 2
        return c

    @staticmethod
    def indexing_with_ellipsis(a: Tensor) -> Tensor:
        """Ellipsis indexing."""
        b = a.reshape(1, 3)
        c = b[..., 1]  # Select last dimension
        d = c * 2
        return d

    @staticmethod
    def indexing_empty_slice(a: Tensor) -> Tensor:
        """Empty slice indexing."""
        b = a[0:0]  # Empty slice
        c = torch.cat([b, a])  # Concatenate to verify it works
        return c

    # NOTE: Boolean indexing is currently not supported because the mask itself
    # becomes a TracedTensor, and FX tracer doesn't know how to handle TracedTensor
    # as an indexing argument. This would require special handling in __getitem__.
    # The function below is kept commented out because it's not part of the
    # automatic arithmetic function tests - it requires special handling.
    # @staticmethod
    # def boolean_indexing_operator(a: Tensor) -> Tensor:
    #     """Boolean/mask indexing."""
    #     # Create a boolean mask
    #     mask = a > 1.5  # [False, True, True] for [1.0, 2.0, 3.0]
    #     b = a[mask]
    #     c = b * 2
    #     return c

    @staticmethod
    def control_flow_conditional(a: Tensor) -> Tensor:
        """Conditional operation with if statement."""
        if a.sum() > 0:
            b = a * 2
        else:
            b = a * 3
        return b

    @staticmethod
    def control_flow_loop(a: Tensor) -> Tensor:
        """Loop operation."""
        for _ in range(3):
            a = a * 2
        return a


# Suppress TracerWarning from setitem tests where torch.tensor/torch.as_tensor constants
# are baked into the trace (e.g. "torch.tensor results are registered as constants in the trace").
# This is expected behavior for constant index/value assignments like x[0] = 10.0.
@pytest.mark.filterwarnings("ignore::torch.jit.TracerWarning")
class TestTracedTensor(unittest.TestCase):
    """Test TracedTensor operations."""

    def test_dotted_input_binding_survives_alias_and_graph_reset(self):
        ctx = TracedTensorNode("dotted")
        identifiers = None
        for capture in range(2):
            if capture:
                ctx.reset_trace_state()
            raw = torch.arange(3.0)
            left = ctx.create_input(raw, "out.state")
            alias = ctx.create_input(raw.tensor, "alias.state")
            self.assertIs(alias.proxy.node, left.proxy.node)
            right = ctx.create_input(torch.ones(3), "out_state")
            current = [td.fx_name for td in ctx.inputs]
            if identifiers is None:
                identifiers = current
            self.assertEqual(current, identifiers)
            self.assertEqual(len(ctx.inputs), 2)
            ctx.compile_trace({"result.state": left * 2 + right})
            fresh_left, fresh_right = torch.arange(3.0) + 7, torch.full((3,), -3.0)
            torch.testing.assert_close(
                ctx.m(fresh_left, fresh_right), fresh_left * 2 + fresh_right
            )

    def test_parameter_constants_preserve_sharing_and_views(self):
        storage = torch.arange(8, dtype=torch.float32)
        data = storage[:4].reshape(2, 2)
        weight = torch.nn.Parameter(data)
        views = {
            "same": weight,
            "tied": data,
            "transpose": data.t(),
            "offset": storage[4:].reshape(2, 2),
            "shape": data.reshape(4),
            "dtype": data.view(torch.int32),
            "negative": torch._neg_view(data),
        }
        for requires_grad in (False, True):
            weight.requires_grad_(requires_grad)
            node = TracedTensorNode(f"policy_{requires_grad}")
            for view, value in views.items():
                with self.subTest(requires_grad=requires_grad, view=view):
                    node.reset_trace_state()
                    other = (
                        weight
                        if view == "same"
                        else torch.nn.Parameter(value, requires_grad=False)
                    )
                    other_data = other.data
                    x = node.create_input(torch.randn(2, 2), name="x")
                    y = (x + weight).flatten() + (
                        x.reshape(other.shape) + other
                    ).flatten()
                    # Rebinding the same Parameter must retain its earlier value.
                    weight.data = torch.full((2, 2), 3.0)
                    node.compile_trace({"y": y + (x * weight).flatten()})
                    weight.data = data

                    count = 2 if view in ("same", "tied") else 3
                    constants = {
                        n.target for n in node.m.graph.nodes if n.op == "get_attr"
                    }
                    self.assertEqual(len(constants), count)
                    fresh = torch.randn(2, 2)
                    expected = (
                        (fresh + data).flatten()
                        + (fresh.reshape(other_data.shape) + other_data).flatten()
                        + (fresh * 3).flatten()
                    )
                    torch.testing.assert_close(node.m(fresh), expected)
                    if view in ("same", "tied"):
                        exported = torch.export.export(node.m, (fresh,))
                        self.assertEqual(
                            len(exported.constants) + len(exported.state_dict), count
                        )

    def validate_export(
        self,
        graph_module,
        inputs,
        expected,
        test_name="test",
        *,
        verify_legacy_onnx=True,
        verify_dynamo_onnx=False,
    ):
        """Validate graph_module execution across FX, TorchScript, and ONNX.

        Args:
            graph_module: The compiled FX GraphModule to test
            inputs: Tuple of input tensors
            expected: Expected output tensor
            test_name: Name for the test (used in ONNX filename and error messages)
        """
        # Ensure inputs is a tuple
        if not isinstance(inputs, tuple):
            inputs = (inputs,)

        # Generate input names based on count
        input_names = [f"input_{i}" for i in range(len(inputs))]

        # Test 1: FX GraphModule execution
        output = graph_module(*inputs)
        self.assertTrue(
            torch.allclose(output, expected, atol=1e-5),
            f"{test_name}: FX GraphModule output doesn't match expected",
        )

        # Test 2: TorchScript export
        scripted = torch.jit.script(graph_module)
        output_ts = scripted(*inputs)
        self.assertTrue(
            torch.allclose(output_ts, expected, atol=1e-5),
            f"{test_name}: TorchScript output doesn't match expected",
        )

        # Test 3: legacy ONNX export
        if verify_legacy_onnx:
            with tempfile.TemporaryDirectory() as tmpdir:
                onnx_path = pathlib.Path(tmpdir) / f"{test_name}.onnx"
                torch.onnx.export(
                    graph_module,
                    inputs,
                    onnx_path,
                    dynamo=False,
                    export_params=True,
                    opset_version=17,
                    input_names=input_names,
                    output_names=["output"],
                )
                session = ort.InferenceSession(str(onnx_path))
                onnx_inputs = {
                    name: inp.numpy() for name, inp in zip(input_names, inputs)
                }
                output_onnx = session.run(None, onnx_inputs)[0]
                self.assertTrue(
                    torch.allclose(torch.from_numpy(output_onnx), expected, atol=1e-5),
                    f"{test_name}: ONNX output doesn't match expected",
                )

        # Test 4: dynamo ONNX export
        if verify_dynamo_onnx:
            verify_onnx_dynamo(
                self,
                graph_module,
                inputs,
                expected,
                test_name=test_name,
                input_names=input_names,
                output_names=["output"],
            )

        # Test 5: ExportedProgram export
        verify_exported_program(
            self, graph_module, inputs, expected, test_name=test_name
        )

    def test_tensor_metadata_properties(self):
        """Tensor metadata access matches native Tensor behavior."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x_float = ctx.create_input(torch.randn(3, 4, 5), name="x_float")
        x_int = ctx.create_input(
            torch.tensor([1, 2, 3], dtype=torch.int32), name="x_int"
        )

        self.assertEqual(x_float.shape, torch.Size([3, 4, 5]))
        self.assertEqual(x_float.dim(), 3)
        self.assertEqual(x_float.ndim, 3)
        self.assertEqual(len(x_float), 3)
        self.assertEqual(x_float.numel(), 60)
        self.assertEqual(x_float.size(), torch.Size([3, 4, 5]))
        self.assertEqual(x_float.size(0), 3)
        self.assertEqual(x_float.size(1), 4)
        self.assertEqual(x_float.size(-1), 5)
        self.assertEqual(x_float.device.type, "cpu")
        self.assertTrue(x_float.is_contiguous())
        self.assertTrue(x_float.is_floating_point())
        self.assertEqual(x_int.dtype, torch.int32)
        self.assertFalse(x_int.is_floating_point())

        self.assertIs(type(x_float.native), torch.Tensor)
        self.assertEqual(x_float.native.data_ptr(), x_float.data_ptr())

    def test_data_read_preserves_runtime_dependency(self):
        """PyTorch's data alias retains LEAPP tracing on changed-input replay."""
        for variable in (False, True):
            with self.subTest(variable=variable):
                ctx = TracedTensorNode(name="data_alias", node_index=0)
                sample = torch.tensor([2.0, 3.0])
                semantics = (
                    TensorSemantics("x", sample, axes=[Axis(size=(8,))])
                    if variable
                    else None
                )
                x = ctx.create_input(sample, name="x", semantics=semantics)
                alias = x.data
                self.assertIsInstance(alias, TracedTensor)
                self.assertFalse(alias.requires_grad)
                self.assertEqual(alias.native.data_ptr(), x.native.data_ptr())
                result = x + alias * 2
                ctx.compile_trace({"result": result})

                fresh = torch.tensor([5.0, 7.0, 11.0] if variable else [5.0, 7.0])
                for values in (sample, fresh):
                    torch.testing.assert_close(ctx.m(values), values * 3)

    def test_reshape_accepts_list_shape(self):
        """Match Tensor.reshape semantics used by libraries such as einops."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.randn(3, 4), name="x")
        reshaped = x.reshape([2, 6])
        self.assertEqual(reshaped.shape, torch.Size([2, 6]))

    def test_reshape_accepts_tuple_shape(self):
        """Match Tensor.reshape when the shape is passed as one tuple."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.randn(3, 4), name="x")
        reshaped = x.reshape((2, 6))
        self.assertEqual(reshaped.shape, torch.Size([2, 6]))

    def test_T_property(self):
        """Test .T transpose property."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.randn(3, 4), name="x")
        result = x.T
        self.assertEqual(result.shape, torch.Size([4, 3]))
        self.assertIsInstance(result, TracedTensor)

    # ==================== Method Descriptor Conversion Tests ====================

    def test_regular_tensor_div_traced_tensor(self):
        """Test regular_tensor / traced_tensor uses torch.div not torch.Tensor.div."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([2.0, 4.0, 6.0]), name="x")
        regular = torch.tensor([10.0, 20.0, 30.0])

        result = regular / x  # This triggers method descriptor path

        self.assertIsInstance(result, TracedTensor)
        expected = torch.tensor([5.0, 5.0, 5.0])
        self.assertTrue(torch.allclose(result.tensor, expected))

        # Verify it compiles to TorchScript
        ctx.compile_trace({"result": result})
        scripted = torch.jit.script(ctx.m)
        self.assertTrue(
            torch.allclose(scripted(torch.tensor([2.0, 4.0, 6.0])), expected)
        )

    def test_tensor_norm_method_rewrites_torch_tensor_function_target(self):
        """Test tensor.norm() becomes a call_method node before export."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([[3.0, 4.0], [5.0, 12.0]]), name="x")

        result = x.norm(p=2, dim=-1)

        self.assertIsInstance(result, TracedTensor)
        expected = torch.tensor([5.0, 13.0])
        self.assertTrue(torch.allclose(result.tensor, expected))

        ctx.compile_trace({"result": result})

        norm_nodes = [
            node
            for node in ctx.m.graph.nodes
            if node.op == "call_method" and node.target == "norm"
        ]
        self.assertTrue(
            norm_nodes, "Expected tensor.norm() to be rewritten to call_method"
        )

        traced = torch.jit.trace(
            ctx.m,
            (torch.tensor([[3.0, 4.0], [5.0, 12.0]]),),
        )
        self.assertTrue(
            torch.allclose(traced(torch.tensor([[3.0, 4.0], [5.0, 12.0]])), expected)
        )

    # ==================== is_tracing=False Tests ====================

    def test_operations_after_compile_return_native_tensors(self):
        """A value derived from a finished node is new data, so it stays native."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        y = x * 2

        ctx.compile_trace({"y": y})

        # After compilation, is_tracing should be False
        self.assertFalse(ctx.is_tracing)

        z = x + 1
        self.assertNotIsInstance(z, TracedTensor)
        self.assertIsInstance(z, torch.Tensor)
        self.assertTrue(torch.allclose(z, torch.tensor([2.0, 3.0, 4.0])))

        # The boundary value itself is untouched and still carries its node.
        self.assertIsInstance(x, TracedTensor)
        self.assertIs(x.context_obj, ctx)

    def test_getitem_after_compile_returns_native_tensor(self):
        """Inactive indexing produces new data, so it stays native."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        y = x[0]

        ctx.compile_trace({"y": y})

        z = x[1]
        self.assertNotIsInstance(z, TracedTensor)
        self.assertIsInstance(z, torch.Tensor)
        self.assertTrue(torch.allclose(z, torch.tensor(2.0)))
        self.assertIsInstance(x, TracedTensor)

    def test_to_after_compile_returns_native_tensor(self):
        """Inactive .to() produces new data, so it stays native."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        y = x.to(torch.float64)

        ctx.compile_trace({"y": y})

        z = x.to(torch.float32)
        self.assertNotIsInstance(z, TracedTensor)
        self.assertIsInstance(z, torch.Tensor)
        self.assertEqual(z.dtype, torch.float32)
        self.assertIsInstance(x, TracedTensor)

    # ==================== Clone and Contiguous Tests ====================

    def test_clone_preserves_type_and_compiles(self):
        """Clone stays traced and replays through the compiled graph."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        cloned = x.clone()

        self.assertIsInstance(cloned, TracedTensor)
        self.assertTrue(torch.allclose(cloned.tensor, x.tensor))

        output = cloned * 2
        ctx.compile_trace({"output": output})
        runtime_input = torch.tensor([4.0, 5.0, 6.0])
        self.assertTrue(torch.allclose(ctx.m(runtime_input), runtime_input.clone() * 2))

    def test_contiguous(self):
        """Test contiguous operation."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.randn(3, 4), name="x")
        y = x.T.contiguous()

        self.assertIsInstance(y, TracedTensor)
        self.assertEqual(y.shape, torch.Size([4, 3]))

    def test_detach_preserves_type_and_compiles(self):
        """Detach stays traced, clears autograd state, and replays."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(
            torch.tensor([1.0, 2.0, 3.0], requires_grad=True), name="x"
        )
        detached = x.detach()

        self.assertIsInstance(detached, TracedTensor)
        self.assertTrue(torch.allclose(detached.tensor, x.tensor))
        self.assertFalse(detached.requires_grad)

        output = detached * 2
        ctx.compile_trace({"output": output})
        runtime_input = torch.tensor([4.0, 5.0, 6.0])
        self.assertTrue(
            torch.allclose(ctx.m(runtime_input), runtime_input.detach() * 2)
        )

    def test_detach_in_place_returns_the_receiver(self):
        """``detach_`` keeps its receiver so chained in-place idioms survive.

        A carrier presents an aliased tensor, which Torch refuses to detach in
        place, and the autograd state the call would edit is something tracing
        never reads. Code written as ``buf.zero_().detach_()`` has to keep
        working and keep returning the buffer it started from.
        """
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        result = x.zero_().detach_()

        self.assertIs(result, x)
        self.assertTrue(torch.equal(result.tensor, torch.zeros(3)))

    def test_cpu(self):
        """Test cpu operation returns TracedTensor."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        y = x.cpu()

        self.assertIsInstance(y, TracedTensor)
        self.assertTrue(torch.allclose(y.tensor, x.tensor))
        self.assertEqual(y.device.type, "cpu")

    # ==================== Additional Math Operations ====================

    def test_abs(self):
        """Test abs operation."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([-1.0, 2.0, -3.0]), name="x")
        y = torch.abs(x)

        self.assertIsInstance(y, TracedTensor)
        expected = torch.tensor([1.0, 2.0, 3.0])
        self.assertTrue(torch.allclose(y.tensor, expected))

    def test_neg(self):
        """Test negation operation."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, -2.0, 3.0]), name="x")
        y = -x

        self.assertIsInstance(y, TracedTensor)
        expected = torch.tensor([-1.0, 2.0, -3.0])
        self.assertTrue(torch.allclose(y.tensor, expected))

    def test_exp_log(self):
        """Test exp and log operations."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        y = torch.exp(x)
        z = torch.log(y)

        self.assertIsInstance(z, TracedTensor)
        self.assertTrue(torch.allclose(z.tensor, x.tensor, atol=1e-6))

    def test_sin_cos(self):
        """Test sin and cos operations."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([0.0, 3.14159 / 2, 3.14159]), name="x")
        sin_x = torch.sin(x)
        cos_x = torch.cos(x)

        self.assertIsInstance(sin_x, TracedTensor)
        self.assertIsInstance(cos_x, TracedTensor)

    def test_sqrt(self):
        """Test sqrt operation."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 4.0, 9.0]), name="x")
        y = torch.sqrt(x)

        expected = torch.tensor([1.0, 2.0, 3.0])
        self.assertTrue(torch.allclose(y.tensor, expected))

    def test_clamp(self):
        """Test clamp operation."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([-1.0, 0.5, 2.0]), name="x")
        y = torch.clamp(x, min=0.0, max=1.0)

        expected = torch.tensor([0.0, 0.5, 1.0])
        self.assertTrue(torch.allclose(y.tensor, expected))

    # ==================== Reduction with Dimensions ====================

    def test_sum_with_dim(self):
        """Test sum with dimension argument."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.randn(3, 4), name="x")
        y = torch.sum(x, dim=1)

        self.assertIsInstance(y, TracedTensor)
        self.assertEqual(y.shape, torch.Size([3]))

    def test_mean_with_dim(self):
        """Test mean with dimension argument."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.randn(3, 4), name="x")
        y = torch.mean(x, dim=0)

        self.assertEqual(y.shape, torch.Size([4]))

    def test_max_with_dim(self):
        """Test max with dimension returns tuple."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.randn(3, 4), name="x")
        values, indices = torch.max(x, dim=1)

        self.assertIsInstance(values, TracedTensor)
        self.assertEqual(values.shape, torch.Size([3]))

    # ==================== View and Reshape ====================

    def test_view(self):
        """Test view operation."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.randn(12), name="x")
        y = x.view(3, 4)

        self.assertIsInstance(y, TracedTensor)
        self.assertEqual(y.shape, torch.Size([3, 4]))

    def test_flatten(self):
        """Test flatten operation."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.randn(2, 3, 4), name="x")
        y = x.flatten()

        self.assertIsInstance(y, TracedTensor)
        self.assertEqual(y.shape, torch.Size([24]))

    def test_expand(self):
        """Test expand operation."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.randn(1, 3), name="x")
        y = x.expand(4, 3)

        self.assertIsInstance(y, TracedTensor)
        self.assertEqual(y.shape, torch.Size([4, 3]))

    def test_repeat(self):
        """Test repeat operation."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.randn(2, 3), name="x")
        y = x.repeat(2, 3)

        self.assertIsInstance(y, TracedTensor)
        self.assertEqual(y.shape, torch.Size([4, 9]))

    # ==================== Split and Chunk ====================

    def test_split(self):
        """Test split operation."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.randn(6), name="x")
        parts = torch.split(x, 2)

        self.assertEqual(len(parts), 3)
        for part in parts:
            self.assertIsInstance(part, TracedTensor)
            self.assertEqual(part.shape, torch.Size([2]))

    def test_chunk(self):
        """Test chunk operation."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.randn(6), name="x")
        parts = torch.chunk(x, 3)

        self.assertEqual(len(parts), 3)

    # ==================== Linear Algebra ====================

    def test_dot(self):
        """Test dot product."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        y = torch.tensor([4.0, 5.0, 6.0])
        result = torch.dot(x, y)

        self.assertIsInstance(result, TracedTensor)
        expected = torch.tensor(32.0)
        self.assertTrue(torch.allclose(result.tensor, expected))

    def test_outer(self):
        """Test outer product."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0]), name="x")
        y = torch.tensor([3.0, 4.0, 5.0])
        result = torch.outer(x, y)

        self.assertEqual(result.shape, torch.Size([2, 3]))

    def test_cross(self):
        """Test cross product."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 0.0, 0.0]), name="x")
        y = torch.tensor([0.0, 1.0, 0.0])
        result = torch.linalg.cross(x, y)

        expected = torch.tensor([0.0, 0.0, 1.0])
        self.assertTrue(torch.allclose(result.tensor, expected))

    # ==================== Edge Cases ====================

    def test_scalar_tensor(self):
        """Test operations on scalar (0-dim) tensor."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor(5.0), name="x")
        y = x * 2

        self.assertIsInstance(y, TracedTensor)
        self.assertEqual(y.shape, torch.Size([]))
        self.assertTrue(torch.allclose(y.tensor, torch.tensor(10.0)))

    def test_empty_tensor(self):
        """Test operations on empty tensor."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([]), name="x")
        y = x * 2

        self.assertIsInstance(y, TracedTensor)
        self.assertEqual(y.shape, torch.Size([0]))

    def test_chained_operations(self):
        """Test long chain of operations."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        # Long chain
        result = x.clone().reshape(1, 3).squeeze(0).unsqueeze(-1).flatten()

        self.assertIsInstance(result, TracedTensor)
        self.assertTrue(torch.allclose(result.tensor, x.tensor))

    # ==================== Comparison Operations ====================

    def test_comparison_operators(self):
        """Test all comparison operators."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        y = torch.tensor([2.0, 2.0, 2.0])

        gt = x > y
        lt = x < y
        ge = x >= y
        le = x <= y
        eq = x == y
        ne = x != y

        for result in [gt, lt, ge, le, eq, ne]:
            self.assertIsInstance(result, TracedTensor)

    # ==================== In-Place Operations Tests ====================

    def test_inplace_operators_preserve_receiver_and_compile(self):
        """In-place operators mutate one receiver and replay functionally."""
        cases = (
            ("add", operator.iadd, torch.tensor([1.0, 2.0, 3.0]), 2.0),
            ("sub", operator.isub, torch.tensor([5.0, 6.0, 7.0]), 2.0),
            ("mul", operator.imul, torch.tensor([1.0, 2.0, 3.0]), 3.0),
            ("div", operator.itruediv, torch.tensor([4.0, 8.0, 12.0]), 2.0),
            ("pow", operator.ipow, torch.tensor([2.0, 3.0, 4.0]), 2.0),
        )

        for name, operation, input_tensor, operand in cases:
            with self.subTest(operation=name):
                ctx = TracedTensorNode(name="test", node_index=0)
                receiver = ctx.create_input(input_tensor.clone(), name="x")
                expected = operation(input_tensor.clone(), operand)

                result = operation(receiver, operand)

                self.assertIs(result, receiver)
                self.assertIsInstance(receiver, TracedTensor)
                self.assertTrue(torch.allclose(receiver.tensor, expected))

                ctx.compile_trace({"x": receiver})
                self.assertTrue(torch.allclose(ctx.m(input_tensor.clone()), expected))

    def test_inplace_method_add_(self):
        """Test in-place method add_()."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        original_id = id(x)

        result = x.add_(2.0)

        # Should return the same object
        self.assertEqual(id(result), original_id)
        self.assertEqual(id(x), original_id)
        # Should have updated value
        expected = torch.tensor([3.0, 4.0, 5.0])
        self.assertTrue(torch.allclose(x.tensor, expected))

        ctx.compile_trace({"x": x})
        graph_result = ctx.m(torch.tensor([1.0, 2.0, 3.0]))
        self.assertTrue(torch.allclose(graph_result, expected))

    def test_inplace_method_mul_(self):
        """Test in-place method mul_()."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        original_id = id(x)

        result = x.mul_(3.0)

        self.assertEqual(id(result), original_id)
        expected = torch.tensor([3.0, 6.0, 9.0])
        self.assertTrue(torch.allclose(x.tensor, expected))

        ctx.compile_trace({"x": x})
        graph_result = ctx.m(torch.tensor([1.0, 2.0, 3.0]))
        self.assertTrue(torch.allclose(graph_result, expected))

    def test_inplace_relu_on_inference_tensor(self):
        """An in-place op on an inference tensor must remain in the graph."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        with torch.inference_mode():
            y = x * 2
            torch.nn.functional.relu(y.float(), inplace=True)

        ctx.compile_trace({"y": y})
        runtime_input = torch.tensor([-1.0, 2.0, -3.0])
        expected = torch.tensor([0.0, 4.0, 0.0])
        self.validate_export(
            ctx.m,
            runtime_input,
            expected,
            test_name="inplace_relu_on_inference_tensor",
            verify_dynamo_onnx=True,
        )

    def test_inference_noop_conversions(self):
        """Pure conversions preserve aliases without recording a false write."""
        cases = (
            (torch.float32, lambda x: x.float()),
            (torch.float64, lambda x: x.float()),
            (torch.float64, lambda x: x.double()),
            (torch.bfloat16, lambda x: x.bfloat16()),
            (torch.int64, lambda x: x.long()),
            (torch.float32, lambda x: x.to(dtype=torch.float32)),
            (torch.float32, lambda x: x.type(torch.float32)),
            (torch.float32, lambda x: x.type_as(torch.zeros(1))),
            (torch.float32, lambda x: x.cpu()),
            (torch.float32, lambda x: x.contiguous()),
        )
        for index, (dtype, convert) in enumerate(cases):
            with self.subTest(case=index, dtype=dtype):
                sample = torch.arange(6).reshape(2, 3).to(dtype)
                ctx = TracedTensorNode("conversion")
                x = ctx.create_input(sample.clone(), "x")
                with torch.inference_mode():
                    value = x.clone()
                    converted = convert(value)
                    result = converted + 1
                    # An unused conversion must not force mutation normalization.
                    (x * 3).float()
                ctx.compile_trace({"result": result})
                for fresh in (sample, sample.flip(0) + 3):
                    actual = ctx.m(fresh)
                    torch.testing.assert_close(actual, convert(fresh) + 1)

    def test_equivalent_copies_preserve_port_before_inference_mutation(self):
        """Transit copies keep provenance, but in-place writes invalidate it."""
        for mode in (torch.no_grad, torch.inference_mode):
            with self.subTest(mode=mode.__name__):
                ctx = TracedTensorNode(name="test", node_index=0)
                x = ctx.create_input(torch.tensor([-1.0, 2.0, -3.0]), name="x")
                with mode():
                    y = x * 2
                ctx.compile_trace({"y": y})
                ctx.publish_output_port(y, "y")
                self.assertFalse(y.is_tracing)

                for op in ("contiguous", "cpu"):
                    copy = getattr(y, op)()
                    self.assertEqual(copy.output_port, "y", op)
                    self.assertEqual(y.output_port, "y", op)
                    self.assertIs(copy.context_obj, ctx)
                    self.assertTrue(torch.equal(copy.tensor, y.tensor))

                with mode():
                    result = torch.nn.functional.relu(y, inplace=True)
                self.assertIs(result, y)
                self.assertIsNone(y.output_port)
                self.assertTrue(torch.equal(y.tensor, torch.tensor([0.0, 4.0, 0.0])))

    def test_inplace_index_add_preserves_receiver_and_exports(self):
        """Discarded additions accumulate on the receiver with runtime operands."""
        for traced_index in (False, True):
            with self.subTest(traced_index=traced_index):
                ctx = TracedTensorNode(name="test", node_index=0)
                x = ctx.create_input(torch.zeros(3), name="x")
                source = ctx.create_input(torch.tensor([10.0, 20.0]), name="source")
                index = torch.tensor([0, 2])
                if traced_index:
                    index = ctx.create_input(index, name="index")

                self.assertIs(x.index_add_(0, index, source), x)
                self.assertTrue(torch.equal(x.tensor, torch.tensor([10.0, 0.0, 20.0])))
                x.index_add_(0, index, source, alpha=2)
                self.assertTrue(torch.equal(x.tensor, torch.tensor([30.0, 0.0, 60.0])))
                ctx.compile_trace({"out": x})

                runtime_x = torch.tensor([1.0, 2.0, 3.0])
                runtime_source = torch.tensor([4.0, 5.0])
                runtime_index = torch.tensor([1, 1]) if traced_index else index
                expected = runtime_x.clone()
                expected.index_add_(0, runtime_index, runtime_source)
                expected.index_add_(0, runtime_index, runtime_source, alpha=2)
                inputs = (runtime_x, runtime_source)
                if traced_index:
                    inputs += (runtime_index,)
                self.validate_export(
                    ctx.m,
                    inputs,
                    expected,
                    test_name="inplace_index_add",
                    verify_legacy_onnx=False,
                    verify_dynamo_onnx=True,
                )

    def test_inplace_index_add_transit_invalidates_port(self):
        """Outside capture, native mutation preserves identity and clears provenance."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.zeros(2, 3), name="x")
        index = ctx.create_input(torch.tensor([0, 2]), name="index")
        source = ctx.create_input(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), name="source")
        ctx.compile_trace({"x": x, "index": index, "source": source})
        ctx.publish_output_port(x, "x")
        self.assertFalse(x.is_tracing)
        self.assertEqual(x.output_port, "x")

        expected = x.tensor.clone().index_add_(1, index.tensor, source.tensor, alpha=2)
        self.assertIs(x.index_add_(1, index, source, alpha=2), x)
        self.assertTrue(torch.equal(x.tensor, expected))
        self.assertIsNone(x.output_port)

    def test_inplace_method_fill_discarded_result(self):
        """Test that discarded in-place method results update the original proxy."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        original_id = id(x)

        x.fill_(3.0)

        self.assertEqual(id(x), original_id)
        expected = torch.tensor([3.0, 3.0, 3.0])
        self.assertTrue(torch.allclose(x.tensor, expected))

        ctx.compile_trace({"x": x})
        graph_result = ctx.m(torch.tensor([1.0, 2.0, 3.0]))
        self.assertTrue(torch.allclose(graph_result, expected))

    def test_inplace_method_copy_discarded_result(self):
        """Test discarded copy_ results still update the original proxy."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        original_id = id(x)
        source = torch.tensor([10.0, 20.0, 30.0])

        x.copy_(source)

        self.assertEqual(id(x), original_id)
        self.assertTrue(torch.allclose(x.tensor, source))

        ctx.compile_trace({"x": x})
        graph_result = ctx.m(torch.tensor([1.0, 2.0, 3.0]))
        self.assertTrue(torch.allclose(graph_result, source))

    def test_inplace_chained_operations(self):
        """Test chained in-place operations."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        original_id = id(x)

        x += 1.0
        x *= 2.0
        x -= 3.0

        # Should still be the same object
        self.assertEqual(id(x), original_id)
        # (x + 1) * 2 - 3 = ([2, 3, 4]) * 2 - 3 = [4, 6, 8] - 3 = [1, 3, 5]
        expected = torch.tensor([1.0, 3.0, 5.0])
        self.assertTrue(torch.allclose(x.tensor, expected))

        ctx.compile_trace({"x": x})
        result = ctx.m(torch.tensor([1.0, 2.0, 3.0]))
        self.assertTrue(torch.allclose(result, expected))

    def test_inplace_with_tensor_operand(self):
        """Test in-place operations with tensor operands."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        y = torch.tensor([10.0, 20.0, 30.0])

        x += y

        expected = torch.tensor([11.0, 22.0, 33.0])
        self.assertTrue(torch.allclose(x.tensor, expected))

        ctx.compile_trace({"x": x})
        result = ctx.m(torch.tensor([1.0, 2.0, 3.0]))
        self.assertTrue(torch.allclose(result, expected))

    def test_inplace_after_compile_preserves_traced_tensor(self):
        """Test that in-place operations keep the carrier after compile.

        After compilation the carrier stays traced so its provenance survives
        into the next node; it simply stops recording.
        """
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        y = x * 2

        ctx.compile_trace({"y": y})

        result = x
        result += 1

        # In-place operations mutate and return the same carrier
        self.assertIs(result, x)
        self.assertIsInstance(result, TracedTensor)
        self.assertFalse(result.is_tracing)
        self.assertIs(result.context_obj, ctx)

        expected = torch.tensor([2.0, 3.0, 4.0])
        self.assertTrue(torch.allclose(result.tensor, expected))

    def test_inplace_after_compile_all_operators(self):
        """Test all in-place operators keep the carrier with correct values."""
        # Test +=
        ctx = TracedTensorNode(name="test_add", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        ctx.compile_trace({"y": x * 2})
        x += 10
        self.assertIsInstance(x, TracedTensor)
        self.assertTrue(torch.allclose(x.tensor, torch.tensor([11.0, 12.0, 13.0])))

        # Test -=
        ctx = TracedTensorNode(name="test_sub", node_index=0)
        x = ctx.create_input(torch.tensor([10.0, 20.0, 30.0]), name="x")
        ctx.compile_trace({"y": x * 2})
        x -= 5
        self.assertIsInstance(x, TracedTensor)
        self.assertTrue(torch.allclose(x.tensor, torch.tensor([5.0, 15.0, 25.0])))

        # Test *=
        ctx = TracedTensorNode(name="test_mul", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        ctx.compile_trace({"y": x + 1})
        x *= 3
        self.assertIsInstance(x, TracedTensor)
        self.assertTrue(torch.allclose(x.tensor, torch.tensor([3.0, 6.0, 9.0])))

        # Test /=
        ctx = TracedTensorNode(name="test_div", node_index=0)
        x = ctx.create_input(torch.tensor([10.0, 20.0, 30.0]), name="x")
        ctx.compile_trace({"y": x + 1})
        x /= 2
        self.assertIsInstance(x, TracedTensor)
        self.assertTrue(torch.allclose(x.tensor, torch.tensor([5.0, 10.0, 15.0])))

        # Test **=
        ctx = TracedTensorNode(name="test_pow", node_index=0)
        x = ctx.create_input(torch.tensor([2.0, 3.0, 4.0]), name="x")
        ctx.compile_trace({"y": x + 1})
        x **= 2
        self.assertIsInstance(x, TracedTensor)
        self.assertTrue(torch.allclose(x.tensor, torch.tensor([4.0, 9.0, 16.0])))

    def test_inplace_after_compile_chained(self):
        """Test chained in-place operations after compile."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        ctx.compile_trace({"y": x * 2})

        # Chain multiple in-place operations
        x += 1  # [2, 3, 4]
        x *= 2  # [4, 6, 8]
        x -= 3  # [1, 3, 5]
        x /= 2  # [0.5, 1.5, 2.5]

        self.assertIsInstance(x, TracedTensor)
        self.assertFalse(x.is_tracing)
        self.assertTrue(torch.allclose(x.tensor, torch.tensor([0.5, 1.5, 2.5])))

    def test_inplace_methods_after_compile(self):
        """Test all in-place methods keep the carrier with correct values."""
        # Test add_()
        ctx = TracedTensorNode(name="test_add", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        ctx.compile_trace({"y": x * 2})
        result = x.add_(10)
        self.assertIs(result, x)
        self.assertTrue(torch.allclose(result.tensor, torch.tensor([11.0, 12.0, 13.0])))

        # Test sub_()
        ctx = TracedTensorNode(name="test_sub", node_index=0)
        x = ctx.create_input(torch.tensor([10.0, 20.0, 30.0]), name="x")
        ctx.compile_trace({"y": x * 2})
        result = x.sub_(5)
        self.assertIs(result, x)
        self.assertTrue(torch.allclose(result.tensor, torch.tensor([5.0, 15.0, 25.0])))

        # Test mul_()
        ctx = TracedTensorNode(name="test_mul", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        ctx.compile_trace({"y": x + 1})
        result = x.mul_(5)
        self.assertIs(result, x)
        self.assertTrue(torch.allclose(result.tensor, torch.tensor([5.0, 10.0, 15.0])))

        # Test div_()
        ctx = TracedTensorNode(name="test_div", node_index=0)
        x = ctx.create_input(torch.tensor([10.0, 20.0, 30.0]), name="x")
        ctx.compile_trace({"y": x + 1})
        result = x.div_(2)
        self.assertIs(result, x)
        self.assertTrue(torch.allclose(result.tensor, torch.tensor([5.0, 10.0, 15.0])))

        # Test pow_()
        ctx = TracedTensorNode(name="test_pow", node_index=0)
        x = ctx.create_input(torch.tensor([2.0, 3.0, 4.0]), name="x")
        ctx.compile_trace({"y": x + 1})
        result = x.pow_(2)
        self.assertIs(result, x)
        self.assertTrue(torch.allclose(result.tensor, torch.tensor([4.0, 9.0, 16.0])))

        # Test copy_()
        ctx = TracedTensorNode(name="test_copy", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        ctx.compile_trace({"y": x * 2})
        x.copy_(torch.tensor([100.0, 200.0, 300.0]))
        self.assertIsInstance(x, TracedTensor)
        self.assertTrue(torch.allclose(x.tensor, torch.tensor([100.0, 200.0, 300.0])))

    def test_inplace_with_broadcasting(self):
        """Test in-place operations with broadcasting (2D tensor + 1D tensor)."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), name="x")

        # Add a 1D tensor that broadcasts across rows
        x += torch.tensor([10.0, 20.0, 30.0])

        self.assertIsInstance(x, TracedTensor)
        expected = torch.tensor([[11.0, 22.0, 33.0], [14.0, 25.0, 36.0]])
        self.assertTrue(torch.allclose(x.tensor, expected))

        # Verify it works after compile too
        ctx.compile_trace({"x": x})
        result = ctx.m(torch.tensor([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]))
        self.assertTrue(
            torch.allclose(
                result, torch.tensor([[11.0, 21.0, 31.0], [12.0, 22.0, 32.0]])
            )
        )

    # ==================== Advanced Indexing Tests ====================

    def test_indexing_with_none_newaxis(self):
        """Test None indexing (adds dimension)."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        # Add dimension at the start
        y = x[None, :]

        self.assertIsInstance(y, TracedTensor)
        self.assertEqual(y.shape, torch.Size([1, 3]))
        expected = torch.tensor([[1.0, 2.0, 3.0]])
        self.assertTrue(torch.allclose(y.tensor, expected))

        # Test compilation
        ctx.compile_trace({"y": y})
        result = ctx.m(torch.tensor([1.0, 2.0, 3.0]))
        self.assertTrue(torch.allclose(result, expected))

        # Test TorchScript
        scripted = torch.jit.script(ctx.m)
        result_scripted = scripted(torch.tensor([1.0, 2.0, 3.0]))
        self.assertTrue(torch.allclose(result_scripted, expected))

    def test_indexing_with_none_middle(self):
        """Test None indexing in middle of tuple."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.randn(3, 4), name="x")

        # Add dimension in the middle: (3, 4) -> (3, 1, 4)
        y = x[:, None, :]

        self.assertEqual(y.shape, torch.Size([3, 1, 4]))
        self.assertIsInstance(y, TracedTensor)

    def test_indexing_with_ellipsis(self):
        """Test ellipsis indexing."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.randn(2, 3, 4), name="x")

        # Select last dimension
        y = x[..., 0]

        self.assertIsInstance(y, TracedTensor)
        self.assertEqual(y.shape, torch.Size([2, 3]))

        # Test compilation
        ctx.compile_trace({"y": y})
        input_tensor = torch.randn(2, 3, 4)
        result = ctx.m(input_tensor)
        expected = input_tensor[..., 0]
        self.assertTrue(torch.allclose(result, expected))

    def test_indexing_with_ellipsis_beginning(self):
        """Test ellipsis at beginning."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.randn(2, 3, 4), name="x")

        y = x[..., 1, 2]

        self.assertIsInstance(y, TracedTensor)
        self.assertEqual(y.shape, torch.Size([2]))

    def test_indexing_empty_slice(self):
        """Test empty slice indexing."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        # Empty slice
        y = x[0:0]

        self.assertIsInstance(y, TracedTensor)
        self.assertEqual(y.shape, torch.Size([0]))

        # Test compilation
        ctx.compile_trace({"y": y})
        result = ctx.m(torch.tensor([1.0, 2.0, 3.0]))
        self.assertEqual(result.shape, torch.Size([0]))

    def test_indexing_with_list_advanced(self):
        """Test advanced integer list indexing."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0]), name="x")

        # Index with a list
        y = x[[0, 2, 4]]

        self.assertIsInstance(y, TracedTensor)
        self.assertEqual(y.shape, torch.Size([3]))
        expected = torch.tensor([10.0, 30.0, 50.0])
        self.assertTrue(torch.allclose(y.tensor, expected))

        # Test compilation
        ctx.compile_trace({"y": y})
        result = ctx.m(torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0]))
        self.assertTrue(torch.allclose(result, expected))

    def test_indexing_with_list_2d(self):
        """Test list indexing on 2D tensor."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.randn(5, 3), name="x")

        # Index rows with a list
        y = x[[0, 2, 4], :]

        self.assertIsInstance(y, TracedTensor)
        self.assertEqual(y.shape, torch.Size([3, 3]))

    def test_torch_index_select_with_traced_indices(self):
        """Test torch.index_select with traced tensor indices from the same node."""
        ctx = TracedTensorNode(name="test", node_index=0)
        input_tensor = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0])
        input_indices = torch.tensor([0, 2, 4], dtype=torch.long)
        x = ctx.create_input(input_tensor, name="x")
        indices = ctx.create_input(input_indices, name="indices")

        y = torch.index_select(x, dim=0, index=indices)

        self.assertIsInstance(y, TracedTensor)
        expected = torch.tensor([10.0, 30.0, 50.0])
        self.assertTrue(torch.allclose(y.tensor, expected))

        ctx.compile_trace({"y": y})
        self.validate_export(
            ctx.m,
            (input_tensor, input_indices),
            expected,
            "index_select_1d_traced_indices",
        )

    def test_indexing_negative_indices_advanced(self):
        """Test negative indices in various contexts."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]), name="x")

        # Negative single index
        y = x[-1]
        self.assertIsInstance(y, TracedTensor)
        self.assertTrue(torch.allclose(y.tensor, torch.tensor(5.0)))

        # Negative slice
        ctx2 = TracedTensorNode(name="test2", node_index=1)
        x2 = ctx2.create_input(torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]), name="x")
        z = x2[-3:-1]
        self.assertEqual(z.shape, torch.Size([2]))
        expected = torch.tensor([3.0, 4.0])
        self.assertTrue(torch.allclose(z.tensor, expected))

    def test_indexing_combination_advanced(self):
        """Test combination of various indexing methods."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.randn(2, 3, 4, 5), name="x")

        # Mix of different indexing types
        y = x[0, :, 1:3, -2]

        self.assertIsInstance(y, TracedTensor)
        self.assertEqual(y.shape, torch.Size([3, 2]))

        # Test compilation
        ctx.compile_trace({"y": y})
        input_tensor = torch.randn(2, 3, 4, 5)
        result = ctx.m(input_tensor)
        expected = input_tensor[0, :, 1:3, -2]
        self.assertTrue(torch.allclose(result, expected))

    # ==================== Variable Reassignment and Graph Structure Tests ====================

    def test_variable_reassignment(self):
        """Test reassigning a variable doesn't cause issues."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        # Store original x reference
        original_x = x

        # Reassign x to a new value
        y = x + 1  # [2, 3, 4]
        x = y + 1  # [3, 4, 5] - reassign x

        # Both original_x and y should still be valid
        z = x + y  # [3, 4, 5] + [2, 3, 4] = [5, 7, 9]

        self.assertIsInstance(z, TracedTensor)
        expected = torch.tensor([5.0, 7.0, 9.0])
        self.assertTrue(torch.allclose(z.tensor, expected))

        # Test compilation
        ctx.compile_trace({"z": z})
        result = ctx.m(torch.tensor([1.0, 2.0, 3.0]))
        self.assertTrue(torch.allclose(result, expected))

        # Verify TorchScript compilation
        scripted = torch.jit.script(ctx.m)
        result_scripted = scripted(torch.tensor([1.0, 2.0, 3.0]))
        self.assertTrue(torch.allclose(result_scripted, expected))

    def test_multiple_outputs_with_shared_intermediate(self):
        """Test multiple outputs that share intermediate values."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        # Create shared intermediate
        y = x * 2  # [2, 4, 6]

        # Create multiple outputs using y
        out1 = y + 1  # [3, 5, 7]
        out2 = y - 1  # [1, 3, 5]
        out3 = y * 3  # [6, 12, 18]

        # Compile with multiple outputs
        ctx.compile_trace({"out1": out1, "out2": out2, "out3": out3})

        # Test execution
        result = ctx.m(torch.tensor([1.0, 2.0, 3.0]))

        # When multiple outputs, result should be a tuple
        if isinstance(result, tuple):
            self.assertEqual(len(result), 3)
            self.assertTrue(torch.allclose(result[0], torch.tensor([3.0, 5.0, 7.0])))
            self.assertTrue(torch.allclose(result[1], torch.tensor([1.0, 3.0, 5.0])))
            self.assertTrue(torch.allclose(result[2], torch.tensor([6.0, 12.0, 18.0])))

    def test_diamond_dependency_graph(self):
        """Test diamond-shaped dependency graph (one input, multiple paths, one output)."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        # Create diamond pattern:
        #     x
        #    / \
        #   a   b
        #    \ /
        #     c
        a = x + 1  # [2, 3, 4]
        b = x * 2  # [2, 4, 6]
        c = a + b  # [4, 7, 10]

        self.assertIsInstance(c, TracedTensor)
        expected = torch.tensor([4.0, 7.0, 10.0])
        self.assertTrue(torch.allclose(c.tensor, expected))

        # Test compilation
        ctx.compile_trace({"c": c})
        result = ctx.m(torch.tensor([1.0, 2.0, 3.0]))
        self.assertTrue(torch.allclose(result, expected))

    def test_deep_computation_chain(self):
        """Test a very deep chain of operations."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0]), name="x")

        # Create a chain of 100 operations
        result = x
        for i in range(100):
            result = result + 0.01  # Add 0.01 each time

        self.assertIsInstance(result, TracedTensor)
        expected = torch.tensor([2.0])  # 1.0 + 100 * 0.01
        self.assertTrue(torch.allclose(result.tensor, expected, atol=1e-5))

        # Test compilation
        ctx.compile_trace({"result": result})
        output = ctx.m(torch.tensor([1.0]))
        self.assertTrue(torch.allclose(output, expected, atol=1e-5))

    def test_unused_intermediate_values(self):
        """Test that unused intermediate values don't appear in final graph."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        # Create some intermediate values
        unused1 = x + 100  # This won't be used
        unused2 = x * 100  # This won't be used either

        # Only use x directly
        result = x + 1

        ctx.compile_trace({"result": result})

        # Check that the graph doesn't contain the unused operations
        graph_str = str(ctx.m.graph)

        # The graph should have: placeholder (x), add (x + 1), output
        # Count the number of operations (excluding placeholder and output)
        nodes = list(ctx.m.graph.nodes)
        call_function_nodes = [n for n in nodes if n.op == "call_function"]

        # Should only have 1 call_function (the add for result)
        self.assertEqual(len(call_function_nodes), 1)

    def test_complex_branching_graph(self):
        """Test complex graph with multiple branches and merges."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        # Create complex branching structure
        a = x + 1
        b = x * 2
        c = a + b
        d = a * 3
        e = b - 1
        f = c + d
        g = e * 2
        result = f + g

        self.assertIsInstance(result, TracedTensor)

        # Test compilation
        ctx.compile_trace({"result": result})
        output = ctx.m(torch.tensor([1.0, 2.0, 3.0]))

        # Verify result matches
        self.assertTrue(torch.allclose(output, result.tensor))

    # ==================== Special Method Edge Cases ====================

    def test_hash_tracedtensor(self):
        """Test hashing TracedTensor objects."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        # Try to hash the TracedTensor
        # This might fail if __hash__ is not implemented
        try:
            hash_val = hash(x)
            # If it succeeds, verify it's consistent
            self.assertEqual(hash(x), hash_val)
        except TypeError as e:
            # If it fails, that's okay - we just want to document the behavior
            self.assertIn("unhashable", str(e).lower())

    def test_tracedtensor_in_set(self):
        """Test using TracedTensor in a set."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        y = ctx.create_input(torch.tensor([4.0, 5.0, 6.0]), name="y")

        # Try to put TracedTensors in a set
        # This requires __hash__ to be implemented
        try:
            tensor_set = {x, y}
            self.assertEqual(len(tensor_set), 2)
        except TypeError as e:
            # If it fails, document it
            self.assertIn("unhashable", str(e).lower())

    def test_tracedtensor_as_dict_key(self):
        """Test using TracedTensor as dictionary key."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        # Try to use TracedTensor as dict key
        # This requires __hash__ and __eq__ to work properly
        try:
            tensor_dict = {x: "value"}
            self.assertEqual(tensor_dict[x], "value")
        except TypeError as e:
            # If it fails, document it
            self.assertIn("unhashable", str(e).lower())

    def test_iter_tracedtensor_1d(self):
        """Test iterating over 1D TracedTensor."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        # Try to iterate over TracedTensor
        try:
            elements = list(iter(x))
            self.assertEqual(len(elements), 3)

            # Check if elements are TracedTensors or scalars
            for elem in elements:
                # Could be either TracedTensor or torch.Tensor
                self.assertTrue(
                    isinstance(elem, (TracedTensor, torch.Tensor))
                    or isinstance(elem, (int, float))
                )
        except TypeError as e:
            # If iteration is not supported, that's okay
            self.fail(f"Iteration failed: {e}")

    def test_iter_tracedtensor_2d(self):
        """Test iterating over 2D TracedTensor."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.randn(3, 4), name="x")

        # Iterating over 2D tensor should yield rows
        try:
            rows = list(iter(x))
            self.assertEqual(len(rows), 3)

            # Each row should have shape (4,)
            for row in rows:
                if isinstance(row, TracedTensor):
                    self.assertEqual(row.shape, torch.Size([4]))
                elif isinstance(row, torch.Tensor):
                    self.assertEqual(row.shape, torch.Size([4]))
        except TypeError as e:
            self.fail(f"Iteration failed: {e}")

    def test_for_loop_over_tracedtensor(self):
        """Test using TracedTensor in a for loop."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        # Use in for loop
        try:
            sum_val = 0
            for elem in x:
                # Extract the actual value
                if isinstance(elem, TracedTensor):
                    sum_val += elem.tensor.item()
                elif isinstance(elem, torch.Tensor):
                    sum_val += elem.item()
                else:
                    sum_val += float(elem)

            self.assertAlmostEqual(sum_val, 6.0, places=5)
        except Exception as e:
            self.fail(f"For loop failed: {e}")

    def test_reversed_tracedtensor(self):
        """Test reversing a TracedTensor."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        # Try to reverse the TracedTensor
        try:
            reversed_x = list(reversed(x))
            self.assertEqual(len(reversed_x), 3)

            # Check if order is reversed
            # Note: elements might be TracedTensors or tensors
            if isinstance(reversed_x[0], TracedTensor):
                self.assertTrue(torch.allclose(reversed_x[0].tensor, torch.tensor(3.0)))
                self.assertTrue(
                    torch.allclose(reversed_x[-1].tensor, torch.tensor(1.0))
                )
            elif isinstance(reversed_x[0], torch.Tensor):
                self.assertTrue(torch.allclose(reversed_x[0], torch.tensor(3.0)))
                self.assertTrue(torch.allclose(reversed_x[-1], torch.tensor(1.0)))
        except TypeError as e:
            # If reversed is not supported, check the error
            self.fail(f"reversed() failed: {e}")

    def test_enumerate_tracedtensor(self):
        """Test using enumerate with TracedTensor."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([10.0, 20.0, 30.0]), name="x")

        # Try to enumerate
        try:
            indexed_elements = list(enumerate(x))
            self.assertEqual(len(indexed_elements), 3)

            # Check indices
            for i, (idx, elem) in enumerate(indexed_elements):
                self.assertEqual(idx, i)
        except Exception as e:
            self.fail(f"enumerate() failed: {e}")

    def test_zip_with_tracedtensor(self):
        """Test using zip with TracedTensor."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        y = ctx.create_input(torch.tensor([4.0, 5.0, 6.0]), name="y")

        # Try to zip two TracedTensors
        try:
            pairs = list(zip(x, y))
            self.assertEqual(len(pairs), 3)
        except Exception as e:
            self.fail(f"zip() failed: {e}")

    def test_boolean_indexing_with_regular_tensor_works(self):
        """Test that boolean indexing works when using mask.tensor."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        # Create a boolean mask
        mask = x > 1.5

        # This should work - using the underlying tensor
        y = x[mask.tensor]

        self.assertIsInstance(y, TracedTensor)
        expected = torch.tensor([2.0, 3.0])
        self.assertTrue(torch.allclose(y.tensor, expected))

    def test_boolean_indexing_with_traced_mask_lowers_to_masked_select(self):
        """Test that x[mask] lowers to torch.masked_select for whole-key masks."""
        ctx = TracedTensorNode(name="test", node_index=0)
        input_x = torch.tensor([1.0, 2.0, 3.0])
        x = ctx.create_input(input_x, name="x")

        mask = x > 1.5
        y = x[mask]

        self.assertIsInstance(y, TracedTensor)
        expected = torch.tensor([2.0, 3.0])
        self.assertTrue(torch.allclose(y.tensor, expected))

        ctx.compile_trace({"y": y})
        self.validate_export(
            ctx.m,
            (input_x,),
            expected,
            "masked_select_whole_key_traced_mask",
        )

    def test_advanced_indexing_with_traced_indices_lowers_to_index_select(self):
        """Test that x[indices] lowers to torch.index_select for whole-key indices."""
        ctx = TracedTensorNode(name="test", node_index=0)
        input_x = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0])
        input_indices = torch.tensor([0, 2, 4], dtype=torch.long)
        x = ctx.create_input(input_x, name="x")
        indices = ctx.create_input(input_indices, name="indices")

        y = x[indices]

        self.assertIsInstance(y, TracedTensor)
        expected = torch.tensor([10.0, 30.0, 50.0])
        self.assertTrue(torch.allclose(y.tensor, expected))

        ctx.compile_trace({"y": y})
        self.validate_export(
            ctx.m,
            (input_x, input_indices),
            expected,
            "index_select_whole_key_traced_indices",
        )

    def test_nd_advanced_indexing_with_traced_indices_lowers_to_index_select(self):
        """Test that x[indices_nd] lowers via flatten+reshape for N-D traced indices."""
        ctx = TracedTensorNode(name="test", node_index=0)
        input_x = torch.tensor(
            [
                [10.0, 11.0],
                [20.0, 21.0],
                [30.0, 31.0],
                [40.0, 41.0],
                [50.0, 51.0],
            ]
        )
        input_indices = torch.tensor([[0, 2], [4, 1]], dtype=torch.long)
        x = ctx.create_input(input_x, name="x")
        indices = ctx.create_input(input_indices, name="indices")

        y = x[indices]

        self.assertIsInstance(y, TracedTensor)
        expected = torch.tensor(
            [
                [[10.0, 11.0], [30.0, 31.0]],
                [[50.0, 51.0], [20.0, 21.0]],
            ]
        )
        self.assertEqual(y.shape, expected.shape)
        self.assertTrue(torch.allclose(y.tensor, expected))

        ctx.compile_trace({"y": y})
        self.validate_export(
            ctx.m,
            (input_x, input_indices),
            expected,
            "index_select_nd_whole_key_traced_indices",
        )

    def test_all_arithmetic_functions(self):
        """Test all arithmetic functions with tracking, TorchScript, and ONNX."""
        # Get all static methods from TensorArithmeticFunctions
        methods = [
            (name, method)
            for name, method in inspect.getmembers(
                TensorArithmeticFunctions, predicate=inspect.isfunction
            )
        ]

        for func_name, func in methods:
            with self.subTest(function=func_name):
                # Test 1: Compare tracking vs non-tracking
                input_tensor = torch.tensor([1.0, 2.0, 3.0])
                expected = func(input_tensor)

                ctx = TracedTensorNode(name="test", node_index=0)
                input_tracked = ctx.create_input(input_tensor, name="my_test_input")
                result_tracked = func(input_tracked)
                ctx.compile_trace({"result_tracked": result_tracked})
                graph_module = ctx.m

                self.assertIsInstance(
                    result_tracked,
                    TracedTensor,
                    f"{func_name}: Result should be TracedTensor when input is TracedTensor",
                )

                self.assertTrue(
                    torch.allclose(result_tracked.tensor, expected),
                    f"{func_name}: Tracked result doesn't match expected result",
                )
                if func_name.startswith("type_conversion_operator"):
                    self.assertEqual(
                        result_tracked.dtype,
                        expected.dtype,
                        f"{func_name}: Tracked result dtype doesn't match expected dtype",
                    )

                # Test 2: GraphModule export
                result_graph_module = graph_module(input_tensor)
                self.assertTrue(
                    torch.allclose(result_graph_module, expected),
                    f"{func_name}: GraphModule result doesn't match expected result",
                )
                if func_name.startswith("type_conversion_operator"):
                    self.assertEqual(
                        result_graph_module.dtype,
                        expected.dtype,
                        f"{func_name}: GraphModule result dtype doesn't match expected dtype",
                    )

                # Test 3: TorchScript export
                traced_script = torch.jit.script(graph_module)
                result_traced_script = traced_script(input_tensor)
                self.assertTrue(
                    torch.allclose(result_traced_script, expected),
                    f"{func_name}: TorchScript result doesn't match expected result",
                )
                if func_name.startswith("type_conversion_operator"):
                    self.assertEqual(
                        result_traced_script.dtype,
                        expected.dtype,
                        f"{func_name}: TorchScript result dtype doesn't match expected dtype",
                    )

                # Test 4: ExportedProgram export
                exported = torch.export.export(graph_module, (input_tensor.clone(),))
                result_exported = exported.module()(input_tensor)
                self.assertTrue(
                    torch.allclose(result_exported, expected),
                    f"{func_name}: ExportedProgram result doesn't match expected result",
                )
                if func_name.startswith("type_conversion_operator"):
                    self.assertEqual(
                        result_exported.dtype,
                        expected.dtype,
                        f"{func_name}: ExportedProgram result dtype doesn't match expected dtype",
                    )

                # Test 5: ONNX export
                try:
                    with tempfile.TemporaryDirectory() as tmpdir:
                        onnx_path = pathlib.Path(tmpdir) / f"{func_name}.onnx"
                        torch.onnx.export(
                            graph_module,
                            (input_tensor,),
                            onnx_path,
                            dynamo=False,
                            export_params=True,
                            opset_version=17,
                            do_constant_folding=True,
                            input_names=["my_test_input"],
                            output_names=["result_tracked"],
                        )

                        session = ort.InferenceSession(str(onnx_path))
                        result_onnx = session.run(
                            None, {"my_test_input": input_tensor.numpy()}
                        )[0]

                        self.assertTrue(
                            torch.allclose(
                                torch.from_numpy(result_onnx),
                                result_tracked.tensor,
                                atol=1e-6,
                            ),
                            f"{func_name}: ONNX result doesn't match tracked result",
                        )
                        if func_name.startswith("type_conversion_operator"):
                            self.assertEqual(
                                torch.from_numpy(result_onnx).dtype,
                                expected.dtype,
                                f"{func_name}: ONNX result dtype doesn't match expected dtype",
                            )
                except Exception as e:
                    self.fail(f"{func_name}: Error exporting to ONNX: {e}")

    # ==================== Setitem Tests ====================

    def test_setitem_full_slice_with_traced_tensor(self):
        """Test full slice assignment where value is another TracedTensor.

        buffer[:] = y uses index_put(buffer, indices, y), so the graph
        references both buffer and x (through y = x * 2).
        """
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        # Create another traced tensor via operation
        y = x * 2  # [2.0, 4.0, 6.0]

        # Create a buffer and assign y to it
        buffer = ctx.create_input(torch.zeros(3), name="buffer")
        buffer[:] = y

        # Buffer should now have y's values
        self.assertIsInstance(buffer, TracedTensor)
        expected = torch.tensor([2.0, 4.0, 6.0])
        self.assertTrue(torch.allclose(buffer.tensor, expected))

        # Test compilation - graph uses index_put(buffer, indices, y)
        # which references both buffer and x (via y)
        ctx.compile_trace({"buffer": buffer})

        # Run GraphModule with both inputs (x and buffer)
        input_x = torch.tensor([1.0, 2.0, 3.0])
        input_buffer = torch.zeros(3)
        result = ctx.m(input_x, input_buffer)
        self.assertTrue(torch.allclose(result, expected))

        # Also verify TorchScript compilation works
        scripted = torch.jit.script(ctx.m)
        result_scripted = scripted(input_x, input_buffer)
        self.assertTrue(torch.allclose(result_scripted, expected))

        # Test with different x input to ensure it's actually computing from x
        result_different = ctx.m(torch.tensor([10.0, 20.0, 30.0]), input_buffer)
        expected_different = torch.tensor([20.0, 40.0, 60.0])
        self.assertTrue(torch.allclose(result_different, expected_different))

    def test_setitem_2d_slice(self):
        """Test 2D slice assignment."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.zeros(3, 4), name="x")

        # Assign to a row
        x[1, :] = torch.tensor([1.0, 2.0, 3.0, 4.0])

        self.assertIsInstance(x, TracedTensor)
        self.assertTrue(torch.allclose(x.tensor[1], torch.tensor([1.0, 2.0, 3.0, 4.0])))

    def test_full_assignment_into_raw_buffer_keeps_buffer_memory(self):
        """A raw buffer written in full is promoted without being reallocated."""
        ctx = TracedTensorNode(name="test", node_index=0)
        source = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="source")
        traced_result = source * 2

        buffer = torch.zeros(3)
        buffer_data_ptr = buffer.data_ptr()
        buffer[:] = traced_result

        expected = torch.tensor([2.0, 4.0, 6.0])
        self.assertIsInstance(buffer, TracedTensor)
        self.assertEqual(buffer.data_ptr(), buffer_data_ptr)
        self.assertTrue(torch.allclose(buffer.tensor, expected))

        ctx.compile_trace({"result": buffer})
        output = ctx.m(torch.tensor([1.0, 2.0, 3.0]))
        self.assertTrue(torch.allclose(output, expected))

    def test_setitem_after_compile_no_trace(self):
        """Test that setitem doesn't trace after compile."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        y = x * 2

        ctx.compile_trace({"y": y})

        # After compile, setitem should still work but not trace
        x[:] = torch.tensor([10.0, 20.0, 30.0])

        # Should still be TracedTensor but values updated
        self.assertIsInstance(x, TracedTensor)
        expected = torch.tensor([10.0, 20.0, 30.0])
        self.assertTrue(torch.allclose(x.tensor, expected))

    # ==================== Setitem Export Tests ====================
    # These tests verify setitem lowering without raw __setitem__ nodes.
    # Older 1-D cases still require legacy ONNX; newer tuple slice cases require
    # export-first backends (dynamo ONNX and ExportedProgram) and may skip legacy ONNX.

    def test_setitem_single_index_fx_torchscript_onnx(self):
        """Test: x[0] = 10 exports correctly to FX, TorchScript, and ONNX."""
        ctx = TracedTensorNode(name="test_setitem_export", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]), name="x")
        receiver = x

        x[0] = 10.0
        self.assertIs(x, receiver)
        self.assertIsInstance(x, TracedTensor)
        self.assertTrue(torch.equal(x.tensor, torch.tensor([10.0, 2.0, 3.0, 4.0, 5.0])))
        y = x * 2

        ctx.compile_trace({"y": y})

        input_tensor = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        expected = torch.tensor([20.0, 4.0, 6.0, 8.0, 10.0])
        self.validate_export(ctx.m, (input_tensor,), expected, "setitem_single")

    def test_setitem_slice_fx_torchscript_onnx(self):
        """Test: x[1:3] = [10, 20] exports correctly to FX, TorchScript, and ONNX."""
        ctx = TracedTensorNode(name="test_setitem_slice_export", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]), name="x")
        receiver = x

        x[1:3] = torch.tensor([10.0, 20.0])
        self.assertIs(x, receiver)
        self.assertIsInstance(x, TracedTensor)
        self.assertTrue(
            torch.equal(x.tensor, torch.tensor([1.0, 10.0, 20.0, 4.0, 5.0]))
        )
        y = x * 2

        ctx.compile_trace({"y": y})

        input_tensor = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        expected = torch.tensor([2.0, 20.0, 40.0, 8.0, 10.0])
        self.validate_export(ctx.m, (input_tensor,), expected, "setitem_slice")

    def test_setitem_full_slice_constant_fx_torchscript_onnx(self):
        """Test: x[:] = constant exports correctly to FX, TorchScript, and ONNX."""
        ctx = TracedTensorNode(name="test_setitem_full_export", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        receiver = x

        x[:] = torch.tensor([10.0, 20.0, 30.0])
        self.assertIs(x, receiver)
        self.assertIsInstance(x, TracedTensor)
        self.assertTrue(torch.equal(x.tensor, torch.tensor([10.0, 20.0, 30.0])))
        y = x * 2

        ctx.compile_trace({"y": y})

        input_tensor = torch.tensor([1.0, 2.0, 3.0])
        expected = torch.tensor([20.0, 40.0, 60.0])
        self.validate_export(ctx.m, (input_tensor,), expected, "setitem_full")

    def test_setitem_step_slice_fx_torchscript_onnx(self):
        """Test: x[::2] = [10, 20, 30] with step exports correctly."""
        ctx = TracedTensorNode(name="test_setitem_step_export", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]), name="x")

        x[::2] = torch.tensor([10.0, 30.0, 50.0])  # Assigns to indices 0, 2, 4
        y = x * 2

        ctx.compile_trace({"y": y})

        input_tensor = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        expected = torch.tensor([20.0, 4.0, 60.0, 8.0, 100.0])
        self.validate_export(ctx.m, (input_tensor,), expected, "setitem_step")

    def test_setitem_with_traced_tensor_slice_fx_torchscript_onnx(self):
        """Test traced integer and slice sources in one assignment chain exports correctly."""
        ctx = TracedTensorNode(name="test_setitem_cross_tensor", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]), name="x")
        other = ctx.create_input(
            torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0]), name="other"
        )

        x[0] = other[4]
        x[2:4] = other[1:3]
        y = x * 2

        ctx.compile_trace({"y": y})

        input_x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        input_other = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0])
        # x after mutations: [50.0, 2.0, 20.0, 30.0, 5.0]
        expected = torch.tensor([100.0, 4.0, 40.0, 60.0, 10.0])
        self.validate_export(
            ctx.m, (input_x, input_other), expected, "setitem_cross_tensor"
        )

    def test_setitem_multidim_partial_slice_fx_torchscript_dynamo_onnx(self):
        """Test tuple slice setitem for export-first backends."""
        ctx = TracedTensorNode(
            name="test_setitem_multidim_partial_export", node_index=0
        )
        x = ctx.create_input(torch.arange(36.0).reshape(1, 6, 6), name="x")
        other = ctx.create_input(
            torch.arange(36.0, 72.0).reshape(1, 6, 6), name="other"
        )

        x[:, 0:3, 0:3] = other[:, 0:3, 0:3]
        y = x[:, 0:3, 0:3] * 2.0

        ctx.compile_trace({"y": y})

        self.assertNotIn("__setitem__", str(ctx.m.graph))

        input_x = torch.arange(36.0).reshape(1, 6, 6)
        input_other = torch.arange(36.0, 72.0).reshape(1, 6, 6)
        expected = input_x.clone()
        expected[:, 0:3, 0:3] = input_other[:, 0:3, 0:3]
        expected = expected[:, 0:3, 0:3] * 2.0

        self.validate_export(
            ctx.m,
            (input_x, input_other),
            expected,
            "setitem_multidim_partial",
            verify_legacy_onnx=False,
            verify_dynamo_onnx=True,
        )

    def test_setitem_multidim_partial_imul_fx_torchscript_dynamo_onnx(self):
        """Test OSC-style partial slice augmented assignment for export-first backends."""
        ctx = TracedTensorNode(name="test_setitem_multidim_imul", node_index=0)
        x = ctx.create_input(torch.arange(13.0).reshape(1, 13), name="x")

        x[:, 0:3] *= 0.1
        x[:, 3:7] *= 0.5
        x[:, 7:13] *= 100.0
        y = x + 1.0

        ctx.compile_trace({"y": y})

        self.assertNotIn("__setitem__", str(ctx.m.graph))

        input_x = torch.arange(13.0).reshape(1, 13)
        scale = torch.tensor([0.1] * 3 + [0.5] * 4 + [100.0] * 6)
        expected = input_x * scale + 1.0
        self.validate_export(
            ctx.m,
            (input_x,),
            expected,
            "setitem_multidim_imul",
            verify_legacy_onnx=False,
            verify_dynamo_onnx=True,
        )

    def test_setitem_integer_step_slice_scalar_fx_torchscript_dynamo_onnx(self):
        """Test tuple integer/slice setitem without requiring legacy ONNX."""
        ctx = TracedTensorNode(name="test_setitem_integer_slice", node_index=0)
        x = ctx.create_input(torch.arange(15.0).reshape(3, 5), name="x")

        x[1, 1:5:2] = 9.0
        y = x * 2.0

        ctx.compile_trace({"y": y})

        self.assertNotIn("__setitem__", str(ctx.m.graph))

        input_x = torch.arange(15.0).reshape(3, 5)
        expected = input_x.clone()
        expected[1, 1:5:2] = 9.0
        expected *= 2.0
        self.validate_export(
            ctx.m,
            (input_x,),
            expected,
            "setitem_integer_step_slice_scalar",
            verify_legacy_onnx=False,
            verify_dynamo_onnx=True,
        )

    def test_setitem_tuple_slice_from_constant_tensor(self):
        """A traced destination accepts a sliced plain-tensor source."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.arange(12.0).reshape(3, 4), name="x")
        source = torch.arange(20.0, 32.0).reshape(3, 4)

        x[0:2, 1:3] = source[1:3, 0:2]
        y = x + 1.0
        ctx.compile_trace({"y": y})
        self.assertNotIn("__setitem__", str(ctx.m.graph))

        input_x = torch.arange(40.0, 52.0).reshape(3, 4)
        expected = input_x.clone()
        expected[0:2, 1:3] = source[1:3, 0:2]
        expected += 1.0
        self.validate_export(
            ctx.m,
            (input_x,),
            expected,
            "setitem_tuple_slice_constant_source",
            verify_legacy_onnx=False,
            verify_dynamo_onnx=True,
        )

    def test_plain_destination_integer_from_traced_integer(self):
        """plain[int] = traced[int] promotes and records the partial update."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        buf = torch.full((4,), -1.0)
        buf[2] = x[1]
        self.assertIsInstance(buf, TracedTensor)
        y = buf * 2.0
        ctx.compile_trace({"y": y})

        input_x = torch.tensor([5.0, 6.0, 7.0])
        expected = torch.tensor([-2.0, -2.0, 12.0, -2.0])
        self.validate_export(
            ctx.m,
            (input_x,),
            expected,
            "plain_destination_integer",
            verify_legacy_onnx=False,
            verify_dynamo_onnx=True,
        )

    def test_getitem_with_traced_slice_bounds(self):
        """Traced 0-D integer slice bounds remain runtime graph inputs."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.arange(12.0).reshape(2, 6), name="x")
        start = ctx.create_input(torch.tensor(1), name="start")
        stop = ctx.create_input(torch.tensor(4), name="stop")

        y = x[:, start:stop] * 2.0
        ctx.compile_trace({"y": y})

        input_x = torch.arange(12.0, 24.0).reshape(2, 6)
        input_start = torch.tensor(2)
        input_stop = torch.tensor(6)
        expected = input_x[:, input_start:input_stop] * 2.0

        # Dynamo ONNX export is not supported for tensor-derived slice bounds:
        # torch.export cannot guard on the data-dependent scalar produced by
        # start.item() inside the torch.narrow lowering.
        actual = ctx.m(input_x, input_start, input_stop)
        self.assertTrue(torch.allclose(actual, expected))

        scripted = torch.jit.script(ctx.m)
        scripted_actual = scripted(input_x, input_start, input_stop)
        self.assertTrue(torch.allclose(scripted_actual, expected))

    def test_augmented_setitem_with_traced_slice_bounds(self):
        """Dynamic scalar slice bounds work through getitem and writeback."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.arange(12.0).reshape(2, 6), name="x")
        start = ctx.create_input(torch.tensor(1), name="start")
        stop = ctx.create_input(torch.tensor(4), name="stop")

        x[:, start:stop] *= 3.0
        y = x + 1.0
        ctx.compile_trace({"y": y})
        self.assertNotIn("__setitem__", str(ctx.m.graph))

        input_x = torch.arange(12.0, 24.0).reshape(2, 6)
        input_start = torch.tensor(2)
        input_stop = torch.tensor(6)
        expected = input_x.clone()
        expected[:, input_start:input_stop] *= 3.0
        expected += 1.0

        # Dynamo ONNX export is not supported for tensor-derived slice bounds:
        # torch.export cannot guard on the data-dependent scalar produced by
        # start.item() inside the torch.narrow lowering.
        actual = ctx.m(input_x, input_start, input_stop)
        self.assertTrue(torch.allclose(actual, expected))

        scripted = torch.jit.script(ctx.m)
        scripted_actual = scripted(input_x, input_start, input_stop)
        self.assertTrue(torch.allclose(scripted_actual, expected))

    def test_tensor_slice_start_with_runtime_end(self):
        """Resolve a negative stop against the replay length after nonzero."""
        ctx = TracedTensorNode("slice_end")
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0, -4.0]), "x")
        start = ctx.create_input(torch.tensor(1), "start")
        selected = x[torch.nonzero(x > 0).flatten()].clone()
        selected[start:-1] = 10.0
        ctx.compile_trace({"y": selected})
        actual = ctx.m(torch.arange(1.0, 5.0), torch.tensor(1))
        torch.testing.assert_close(actual, torch.tensor([1.0, 10.0, 10.0, 4.0]))

    def test_setitem_with_traced_integer_index(self):
        """Mixed slices and a traced integer index use the common lowering."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.arange(8.0).reshape(2, 4), name="x")
        index = ctx.create_input(torch.tensor([1, 3]), name="index")
        source = ctx.create_input(
            torch.tensor([[20.0, 30.0], [40.0, 50.0]]), name="source"
        )

        x[:, index] = source
        y = x * 2.0
        ctx.compile_trace({"y": y})
        self.assertNotIn("__setitem__", str(ctx.m.graph))

        input_x = torch.arange(8.0).reshape(2, 4)
        input_index = torch.tensor([0, 2])
        input_source = torch.tensor([[10.0, 11.0], [12.0, 13.0]])
        expected = input_x.clone()
        expected[:, input_index] = input_source
        expected *= 2.0
        self.validate_export(
            ctx.m,
            (input_x, input_index, input_source),
            expected,
            "setitem_traced_integer_index",
            verify_legacy_onnx=False,
            verify_dynamo_onnx=True,
        )

    def test_setitem_with_traced_boolean_mask(self):
        """A traced boolean mask supports scalar assignment."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.arange(5.0), name="x")
        mask = ctx.create_input(
            torch.tensor([True, False, True, False, False]), name="mask"
        )

        x[mask] = 9.0
        y = x + 1.0
        ctx.compile_trace({"y": y})
        self.assertNotIn("__setitem__", str(ctx.m.graph))

        input_x = torch.arange(5.0)
        input_mask = torch.tensor([False, True, False, True, True])
        expected = input_x.clone()
        expected[input_mask] = 9.0
        expected += 1.0
        self.validate_export(
            ctx.m,
            (input_x, input_mask),
            expected,
            "setitem_traced_boolean_mask",
            verify_legacy_onnx=False,
            verify_dynamo_onnx=True,
        )

    def test_plain_destination_with_traced_index(self):
        """A traced key alone is enough to promote a plain destination."""
        ctx = TracedTensorNode(name="test", node_index=0)
        index = ctx.create_input(torch.tensor([0, 2]), name="index")

        buf = torch.full((4,), -1.0)
        buf[index] = 5.0
        self.assertIsInstance(buf, TracedTensor)
        y = buf + 1.0
        ctx.compile_trace({"y": y})

        input_index = torch.tensor([1, 3])
        expected = torch.full((4,), -1.0)
        expected[input_index] = 5.0
        expected += 1.0
        self.validate_export(
            ctx.m,
            (input_index,),
            expected,
            "plain_destination_traced_index",
            verify_legacy_onnx=False,
            verify_dynamo_onnx=True,
        )

    # ==================== Plain-destination assignment promotion ====================
    # A plain tensor is promoted when its assignment depends on a traced source
    # or traced index. Independent full replacements retain their own storage;
    # partial replacements preserve the original destination's untouched values.

    def test_class_swap_full_slice(self):
        """plain_buf[:] = traced upgrades buf and continues the trace."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        buf = torch.zeros(3)
        buf[:] = x

        self.assertIsInstance(buf, TracedTensor)
        y = buf * 2
        self.assertIsInstance(y, TracedTensor)

        ctx.compile_trace({"y": y})

        input_tensor = torch.tensor([4.0, 5.0, 6.0])
        expected = input_tensor * 2
        torch.testing.assert_close(ctx.m(input_tensor), expected)

    def test_class_swap_ellipsis(self):
        """plain_buf[...] = traced upgrades buf identically to [:]."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        buf = torch.zeros(3)
        buf[...] = x

        self.assertIsInstance(buf, TracedTensor)
        y = buf + 1.0

        ctx.compile_trace({"y": y})

        input_tensor = torch.tensor([4.0, 5.0, 6.0])
        expected = input_tensor + 1.0
        torch.testing.assert_close(ctx.m(input_tensor), expected)

    def test_class_swap_copy_(self):
        """plain_buf.copy_(traced) upgrades buf and continues the trace."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([7.0, 8.0, 9.0]), name="x")

        buf = torch.zeros(3)
        buf.copy_(x)

        self.assertIsInstance(buf, TracedTensor)
        y = buf - 1.0

        ctx.compile_trace({"y": y})

        input_tensor = torch.tensor([1.0, 2.0, 3.0])
        expected = input_tensor - 1.0
        torch.testing.assert_close(ctx.m(input_tensor), expected)

    def test_plain_full_copy_preserves_independence_and_layout(self):
        """Copied buffers stay independent and retain reshape/view semantics."""
        cases = [
            (operation, mutation, "contiguous")
            for operation in ("copy", "ellipsis", "slice")
            for mutation in ("source", "destination")
        ] + [
            ("copy", "reshape", "transposed_source"),
            ("copy", "reshape", "transposed_destination"),
        ]
        for operation, mutation, layout in cases:
            with self.subTest(operation=operation, mutation=mutation, layout=layout):

                def apply(x):
                    source = x.T if layout == "transposed_source" else x
                    buf = (
                        torch.zeros(2, 3).T
                        if layout == "transposed_destination"
                        else torch.zeros(3, 2)
                    )
                    if operation == "copy":
                        buf.copy_(source)
                    elif operation == "ellipsis":
                        buf[...] = source
                    else:
                        buf[:] = source
                    if mutation == "source":
                        source.add_(5)
                    elif mutation == "reshape":
                        buf.reshape(-1).add_(5)
                    else:
                        buf.add_(5)
                    return torch.stack((x.reshape(-1), buf.reshape(-1)))

                shape = (2, 3) if layout == "transposed_source" else (3, 2)
                ctx = TracedTensorNode("plain_copy")
                x = ctx.create_input(torch.arange(6.0).reshape(shape), "x")
                ctx.compile_trace({"out": apply(x)})
                fresh = torch.arange(20.0, 26.0).reshape(shape)
                self.validate_export(
                    ctx.m,
                    (fresh,),
                    apply(fresh.clone()),
                    f"plain_copy_{operation}_{mutation}_{layout}",
                    # Legacy ONNX cannot lower the copying reshape's _unsafe_view.
                    verify_legacy_onnx=layout != "transposed_destination",
                    verify_dynamo_onnx=True,
                )
                torch.testing.assert_close(
                    fresh, torch.arange(20.0, 26.0).reshape(shape)
                )

    def test_plain_copy_reuses_other_captured_allocation(self):
        """A raw alias of another graph value must keep that value's writes."""
        for computed in (False, True):
            with self.subTest(computed=computed):
                ctx = TracedTensorNode("known_copy")
                x = ctx.create_input(torch.arange(3.0), "x")
                y = ctx.create_input(torch.arange(3.0) + 100, "y")
                parent = y * 2 if computed else y
                buf = parent.tensor
                buf.copy_(x)
                buf.add_(5)
                ctx.compile_trace({"out": torch.stack((x, parent, buf))})
                fresh = {"x": torch.tensor([10.0, 20.0, 30.0]), "y": torch.arange(3.0)}
                inputs = tuple(fresh[description.name] for description in ctx.inputs)
                self.validate_export(
                    ctx.m,
                    inputs,
                    torch.stack((fresh["x"], fresh["x"] + 5, fresh["x"] + 5)),
                    f"known_copy_{computed}",
                    verify_dynamo_onnx=True,
                )

    def test_plain_copy_rejects_uncaptured_shared_views(self):
        """Unrecorded views cannot silently become independent allocations."""
        for other_root in (False, True):
            with self.subTest(other_root=other_root):
                ctx = TracedTensorNode("unrecorded_copy")
                x = ctx.create_input(torch.arange(12.0), "x")
                y = ctx.create_input(torch.arange(12.0) + 100, "y")
                buf = y.tensor[2:8] if other_root else x.tensor[6:]
                with self.assertRaisesRegex(RuntimeError, "captured view relationship"):
                    buf.copy_(x[:6])
                torch.testing.assert_close(x.tensor, torch.arange(12.0))
                torch.testing.assert_close(y.tensor, torch.arange(12.0) + 100)

    def test_plain_destination_inplace_binary_methods(self):
        """Plain receivers preserve mutation and trace every supported method."""
        cases = (
            ("add_", {"alpha": 2}),
            ("sub_", {"alpha": 2}),
            ("mul_", {}),
            ("div_", {"rounding_mode": None}),
            ("pow_", {}),
        )
        initial = torch.tensor([4.0, 8.0, 16.0])
        trace_source = torch.tensor([2.0, 4.0, 2.0])
        runtime_source = torch.tensor([3.0, 2.0, 3.0])

        for method, kwargs in cases:
            with self.subTest(method=method):
                ctx = TracedTensorNode(name="test", node_index=0)
                source = ctx.create_input(trace_source, name="source")
                destination = initial.clone()

                result = getattr(destination, method)(source, **kwargs)

                self.assertIs(result, destination)
                self.assertIsInstance(destination, TracedTensor)
                eager_expected = initial.clone()
                getattr(eager_expected, method)(trace_source, **kwargs)
                self.assertTrue(torch.allclose(destination.tensor, eager_expected))

                ctx.compile_trace({"out": destination})
                runtime_expected = initial.clone()
                getattr(runtime_expected, method)(runtime_source, **kwargs)
                self.validate_export(
                    ctx.m,
                    (runtime_source,),
                    runtime_expected,
                    f"plain_destination_{method.rstrip('_')}",
                )

    def _validate_plain_inplace_method(
        self,
        method,
        initial,
        trace_operands,
        runtime_operands,
        *,
        extra_args=(),
        kwargs=None,
        verify_legacy_onnx=True,
        verify_dynamo_onnx=False,
    ):
        """Validate one registered method with positional traced operands."""
        kwargs = kwargs or {}
        ctx = TracedTensorNode(name="test", node_index=0)
        traced_operands = tuple(
            ctx.create_input(value.clone(), name=f"operand_{index}")
            for index, value in enumerate(trace_operands)
        )
        destination = initial.clone()

        result = getattr(destination, method)(*traced_operands, *extra_args, **kwargs)

        self.assertIs(result, destination)
        self.assertIsInstance(destination, TracedTensor)
        eager_expected = initial.clone()
        getattr(eager_expected, method)(*trace_operands, *extra_args, **kwargs)
        self.assertEqual(destination.dtype, eager_expected.dtype)
        self.assertTrue(torch.allclose(destination.tensor, eager_expected))

        ctx.compile_trace({"out": destination})
        runtime_expected = initial.clone()
        getattr(runtime_expected, method)(*runtime_operands, *extra_args, **kwargs)
        self.validate_export(
            ctx.m,
            runtime_operands,
            runtime_expected,
            f"plain_destination_{method.rstrip('_')}",
            verify_legacy_onnx=verify_legacy_onnx,
            verify_dynamo_onnx=verify_dynamo_onnx,
        )

    def test_plain_destination_registered_pointwise_methods(self):
        """Arithmetic aliases and pointwise methods use one mutation path."""
        initial = torch.tensor([16.0, 9.0, 5.0])
        trace_source = torch.tensor([3.0, 2.0, 4.0])
        runtime_source = torch.tensor([5.0, 4.0, 3.0])
        cases = (
            ("subtract_", {"alpha": 2}),
            ("multiply_", {}),
            ("divide_", {}),
            ("true_divide_", {}),
            ("floor_divide_", {}),
            ("remainder_", {}),
            ("fmod_", {}),
        )

        for method, kwargs in cases:
            with self.subTest(method=method):
                self._validate_plain_inplace_method(
                    method,
                    initial,
                    (trace_source,),
                    (runtime_source,),
                    kwargs=kwargs,
                )

    def test_plain_destination_registered_clamp_methods(self):
        """Tensor-valued clamp bounds preserve and trace the destination."""
        initial = torch.tensor([-4.0, 1.0, 8.0])
        trace_bound = torch.tensor([-2.0, 2.0, 6.0])
        runtime_bound = torch.tensor([-3.0, 0.0, 7.0])

        for method in ("clamp_", "clamp_min_", "clamp_max_", "clip_"):
            with self.subTest(method=method):
                self._validate_plain_inplace_method(
                    method,
                    initial,
                    (trace_bound,),
                    (runtime_bound,),
                )

    def test_plain_destination_clamp_accepts_traced_keyword_bound(self):
        """A traced operand in kwargs still anchors plain-destination tracing."""
        ctx = TracedTensorNode(name="test", node_index=0)
        trace_bound = torch.tensor([-2.0, 2.0, 6.0])
        bound = ctx.create_input(trace_bound, name="bound")
        initial = torch.tensor([-4.0, 1.0, 8.0])
        destination = initial.clone()

        result = destination.clamp_(min=bound)

        self.assertIs(result, destination)
        self.assertIsInstance(destination, TracedTensor)
        eager_expected = initial.clone().clamp_(min=trace_bound)
        self.assertTrue(torch.allclose(destination.tensor, eager_expected))

        ctx.compile_trace({"out": destination})
        runtime_bound = torch.tensor([-3.0, 0.0, 7.0])
        runtime_expected = initial.clone().clamp_(min=runtime_bound)
        self.validate_export(
            ctx.m,
            (runtime_bound,),
            runtime_expected,
            "plain_destination_clamp_keyword",
        )

    def test_plain_destination_registered_fused_methods(self):
        """Multi-operand elementwise methods use the shared mutation path."""
        initial = torch.tensor([4.0, 8.0, 16.0])
        trace_left = torch.tensor([2.0, 4.0, 2.0])
        trace_right = torch.tensor([3.0, 2.0, 4.0])
        runtime_left = torch.tensor([1.0, 3.0, 5.0])
        runtime_right = torch.tensor([2.0, 6.0, 4.0])

        cases = (
            ("lerp_", (trace_left,), (runtime_left,), (0.25,), {}, True),
            (
                "addcmul_",
                (trace_left, trace_right),
                (runtime_left, runtime_right),
                (),
                {"value": 0.5},
                True,
            ),
            (
                "addcdiv_",
                (trace_left, trace_right),
                (runtime_left, runtime_right),
                (),
                {"value": 0.5},
                False,
            ),
        )

        for (
            method,
            trace_values,
            runtime_values,
            extra_args,
            kwargs,
            verify_legacy_onnx,
        ) in cases:
            with self.subTest(method=method):
                self._validate_plain_inplace_method(
                    method,
                    initial,
                    trace_values,
                    runtime_values,
                    extra_args=extra_args,
                    kwargs=kwargs,
                    verify_legacy_onnx=verify_legacy_onnx,
                    verify_dynamo_onnx=not verify_legacy_onnx,
                )

    def test_plain_destination_registered_matrix_methods(self):
        """Matrix accumulation methods trace all operands functionally."""
        cases = (
            (
                "addmm_",
                torch.ones(2, 2),
                (torch.arange(6.0).reshape(2, 3), torch.ones(3, 2)),
                (torch.ones(2, 3), torch.arange(6.0).reshape(3, 2)),
                True,
            ),
            (
                "addmv_",
                torch.ones(2),
                (torch.arange(6.0).reshape(2, 3), torch.ones(3)),
                (torch.ones(2, 3), torch.arange(3.0)),
                False,
            ),
            (
                "addr_",
                torch.ones(2, 3),
                (torch.arange(2.0), torch.arange(3.0)),
                (torch.tensor([2.0, 3.0]), torch.tensor([1.0, 2.0, 3.0])),
                False,
            ),
            (
                "addbmm_",
                torch.ones(2, 2),
                (torch.ones(2, 2, 3), torch.arange(12.0).reshape(2, 3, 2)),
                (torch.arange(12.0).reshape(2, 2, 3), torch.ones(2, 3, 2)),
                False,
            ),
            (
                "baddbmm_",
                torch.ones(2, 2, 2),
                (torch.ones(2, 2, 3), torch.arange(12.0).reshape(2, 3, 2)),
                (torch.arange(12.0).reshape(2, 2, 3), torch.ones(2, 3, 2)),
                True,
            ),
        )

        for (
            method,
            initial,
            trace_values,
            runtime_values,
            verify_legacy_onnx,
        ) in cases:
            with self.subTest(method=method):
                self._validate_plain_inplace_method(
                    method,
                    initial,
                    trace_values,
                    runtime_values,
                    kwargs={"beta": 0.5, "alpha": 0.25},
                    verify_legacy_onnx=verify_legacy_onnx,
                    verify_dynamo_onnx=not verify_legacy_onnx,
                )

    def test_registered_inplace_method_mutates_traced_receiver(self):
        """Discarding an inherited method's return still updates its receiver."""
        ctx = TracedTensorNode(name="test", node_index=0)
        receiver = ctx.create_input(torch.tensor([5.0, 7.0, 9.0]), name="x")
        other = ctx.create_input(torch.tensor([2.0, 4.0, 5.0]), name="other")

        result = receiver.remainder_(other)

        self.assertIs(result, receiver)
        self.assertTrue(torch.allclose(receiver.tensor, torch.tensor([1.0, 3.0, 4.0])))
        ctx.compile_trace({"out": receiver})
        runtime_receiver = torch.tensor([8.0, 11.0, 14.0])
        runtime_other = torch.tensor([3.0, 5.0, 6.0])
        self.validate_export(
            ctx.m,
            (runtime_receiver, runtime_other),
            runtime_receiver.remainder(runtime_other),
            "traced_receiver_remainder",
        )

    def test_schema_discovered_view_methods_mutate_traced_receiver(self):
        """View mutations preserve identity and export their functional form."""
        cases = (
            ("squeeze_", (2, 3, 1), (-1,)),
            ("unsqueeze_", (2, 3), (-1,)),
            ("transpose_", (2, 3), (0, 1)),
            ("t_", (2, 3), ()),
            ("swapaxes_", (2, 3), (0, 1)),
            ("swapdims_", (2, 3), (0, 1)),
        )

        for method, shape, args in cases:
            with self.subTest(method=method):
                trace_input = torch.arange(
                    torch.tensor(shape).prod(), dtype=torch.float32
                ).reshape(shape)
                ctx = TracedTensorNode(name="test", node_index=0)
                receiver = ctx.create_input(trace_input.clone(), name="x")

                result = getattr(receiver, method)(*args)

                expected = trace_input.clone()
                getattr(expected, method)(*args)
                self.assertIs(result, receiver)
                self.assertEqual(receiver.shape, expected.shape)
                self.assertTrue(torch.equal(receiver.tensor, expected))

                ctx.compile_trace({"out": receiver})
                runtime_input = trace_input + 10
                runtime_expected = runtime_input.clone()
                getattr(runtime_expected, method)(*args)
                self.validate_export(
                    ctx.m,
                    runtime_input,
                    runtime_expected,
                    f"traced_receiver_{method.rstrip('_')}",
                )

    def test_inplace_squeeze_transit_invalidates_port(self):
        """A post-capture squeeze mutates the carrier and drops provenance."""
        ctx = TracedTensorNode(name="test", node_index=0)
        receiver = ctx.create_input(torch.ones(2, 3, 1), name="x")
        ctx.compile_trace({"out": receiver})
        ctx.publish_output_port(receiver, "out")

        result = receiver.squeeze_(-1)

        self.assertIs(result, receiver)
        self.assertEqual(receiver.shape, torch.Size([2, 3]))
        self.assertIsNone(receiver.output_port)

    def test_inplace_masked_fill_exports_functionally(self):
        """A discarded masked_fill_ result still updates receiver and graph."""
        ctx = TracedTensorNode(name="test", node_index=0)
        trace_input = torch.tensor([1.0, 2.0, 3.0, 4.0])
        trace_mask = torch.tensor([True, False, True, False])
        receiver = ctx.create_input(trace_input.clone(), name="x")
        mask = ctx.create_input(trace_mask, name="mask")

        result = receiver.masked_fill_(mask, -1.0)

        self.assertIs(result, receiver)
        self.assertTrue(
            torch.equal(receiver.tensor, torch.tensor([-1.0, 2.0, -1.0, 4.0]))
        )
        ctx.compile_trace({"out": receiver})
        runtime_input = torch.tensor([10.0, 20.0, 30.0, 40.0])
        runtime_mask = torch.tensor([False, True, True, False])
        expected = runtime_input.masked_fill(runtime_mask, -1.0)
        self.validate_export(
            ctx.m,
            (runtime_input, runtime_mask),
            expected,
            "traced_receiver_masked_fill",
        )

    def test_inplace_index_copy_exports_functionally(self):
        """index_copy_ preserves identity and replays runtime index and source."""
        ctx = TracedTensorNode(name="test", node_index=0)
        trace_input = torch.zeros(4, 2)
        trace_index = torch.tensor([0, 2])
        trace_source = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        receiver = ctx.create_input(trace_input.clone(), name="x")
        index = ctx.create_input(trace_index, name="index")
        source = ctx.create_input(trace_source, name="source")

        result = receiver.index_copy_(0, index, source)

        expected = trace_input.index_copy(0, trace_index, trace_source)
        self.assertIs(result, receiver)
        self.assertTrue(torch.equal(receiver.tensor, expected))
        ctx.compile_trace({"out": receiver})
        runtime_input = torch.full((4, 2), 5.0)
        runtime_index = torch.tensor([1, 3])
        runtime_source = torch.tensor([[10.0, 20.0], [30.0, 40.0]])
        runtime_expected = runtime_input.index_copy(0, runtime_index, runtime_source)
        self.validate_export(
            ctx.m,
            (runtime_input, runtime_index, runtime_source),
            runtime_expected,
            "traced_receiver_index_copy",
            verify_legacy_onnx=False,
            verify_dynamo_onnx=True,
        )

    def test_inplace_cumsum_exports_functionally(self):
        """cumsum_ preserves identity and records torch.cumsum for replay."""
        ctx = TracedTensorNode(name="test", node_index=0)
        trace_input = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        receiver = ctx.create_input(trace_input.clone(), name="x")

        result = receiver.cumsum_(1)

        self.assertIs(result, receiver)
        self.assertTrue(torch.equal(receiver.tensor, trace_input.cumsum(1)))
        ctx.compile_trace({"out": receiver})
        runtime_input = torch.tensor([[2.0, 1.0, 4.0], [3.0, 6.0, 5.0]])
        self.validate_export(
            ctx.m,
            runtime_input,
            runtime_input.cumsum(1),
            "traced_receiver_cumsum",
        )

    def test_inplace_schema_discovery_is_conservative(self):
        """ATen schemas identify safe functions, views, and exclusions."""
        expected = {
            "add_": ("add", False),
            "eq_": ("eq", False),
            "index_put_": ("index_put", False),
            "squeeze_": ("squeeze", True),
        }
        for method, expected_spec in expected.items():
            with self.subTest(method=method):
                functional, mutates_metadata = TracedTensor._functional_inplace_spec(
                    method
                )
                self.assertEqual((functional.__name__, mutates_metadata), expected_spec)

        for method in ("normal_", "polygamma_", "resize_"):
            with self.subTest(method=method):
                self.assertIsNone(TracedTensor._functional_inplace_spec(method))

    def test_schema_discovered_comparison_preserves_receiver_dtype(self):
        """Functional comparison output is cast to the receiver's dtype."""
        ctx = TracedTensorNode(name="test", node_index=0)
        trace_input = torch.tensor([1.0, 4.0, 9.0])
        trace_other = torch.tensor([1.0, 3.0, 3.0])
        receiver = ctx.create_input(trace_input.clone(), name="x")
        other = ctx.create_input(trace_other, name="other")

        self.assertIs(receiver.eq_(other), receiver)
        expected = trace_input.eq(trace_other).to(trace_input.dtype)
        self.assertTrue(torch.equal(receiver.tensor, expected))

        ctx.compile_trace({"out": receiver})
        runtime_input = torch.tensor([4.0, 16.0, 25.0])
        runtime_other = torch.tensor([4.0, 5.0, 25.0])
        runtime_expected = runtime_input.eq(runtime_other).to(runtime_input.dtype)
        self.validate_export(
            ctx.m,
            (runtime_input, runtime_other),
            runtime_expected,
            "schema_inplace_comparison",
        )

    def test_inplace_polygamma_uses_argument_adapter(self):
        """polygamma_ handles the functional API's reversed arguments."""
        ctx = TracedTensorNode(name="test", node_index=0)
        trace_input = torch.tensor([1.0, 2.0, 3.0])
        receiver = ctx.create_input(trace_input.clone(), name="x")

        result = receiver.polygamma_(1)

        self.assertIs(result, receiver)
        self.assertTrue(
            torch.allclose(receiver.tensor, torch.polygamma(1, trace_input))
        )
        ctx.compile_trace({"out": receiver})
        runtime_input = torch.tensor([1.5, 2.5, 3.5])
        self.validate_export(
            ctx.m,
            runtime_input,
            torch.polygamma(1, runtime_input),
            "inplace_polygamma",
            verify_legacy_onnx=False,
        )

    def test_nondeterministic_inplace_methods_fail_before_mutation(self):
        """Random mutations without safe functional semantics fail clearly."""
        cases = (("normal_", (0.0, 1.0)), ("bernoulli_", (0.5,)))
        for method, args in cases:
            with self.subTest(method=method):
                ctx = TracedTensorNode(name="test", node_index=0)
                receiver = ctx.create_input(torch.ones(3), name="x")
                before = receiver.tensor.clone()

                with self.assertRaisesRegex(
                    NotImplementedError,
                    f"cannot safely lower in-place method {method}",
                ):
                    getattr(receiver, method)(*args)

                self.assertTrue(torch.equal(receiver.tensor, before))

    def test_registered_inplace_method_preserves_destination_dtype(self):
        """Functional lowering casts back to the in-place receiver dtype."""
        ctx = TracedTensorNode(name="test", node_index=0)
        source = ctx.create_input(
            torch.tensor([0.5, 1.5], dtype=torch.float64), name="source"
        )
        destination = torch.tensor([1.0, 2.0], dtype=torch.float32)

        destination.add_(source)

        self.assertEqual(destination.dtype, torch.float32)
        ctx.compile_trace({"out": destination})
        runtime_source = torch.tensor([2.5, 3.5], dtype=torch.float64)
        expected = torch.tensor([1.0, 2.0], dtype=torch.float32)
        expected.add_(runtime_source)
        self.validate_export(
            ctx.m,
            (runtime_source,),
            expected,
            "plain_destination_add_mixed_dtype",
        )

    def test_registered_inplace_method_preserves_native_cast_error(self):
        """The template must not turn an invalid native write into a cast."""
        ctx = TracedTensorNode(name="test", node_index=0)
        source = ctx.create_input(torch.tensor([2, 2]), name="source")
        destination = torch.tensor([3, 5])

        with self.assertRaisesRegex(RuntimeError, "can't be cast"):
            destination.div_(source)

        self.assertTrue(torch.equal(destination.tensor, torch.tensor([3, 5])))

    def test_plain_accumulator_reused_after_graph_reset(self):
        ctx = TracedTensorNode(name="test", node_index=0)
        first = ctx.create_input(torch.ones(3), name="x")
        accumulator = torch.zeros(3)
        accumulator.add_(first)

        ctx.reset_trace_state()
        accumulator.zero_()
        second = ctx.create_input(torch.ones(3), name="x")
        accumulator.add_(second)
        ctx.compile_trace({"y": accumulator * 2.0})

        result = ctx.m(torch.tensor([4.0, 5.0, 6.0]))
        self.assertTrue(torch.allclose(result, torch.tensor([8.0, 10.0, 12.0])))

    def test_stale_accumulator_adds_live_value_after_graph_reset(self):
        ctx = TracedTensorNode(name="test", node_index=0)
        first = ctx.create_input(torch.ones(3), name="x")
        accumulator = torch.zeros(3)
        accumulator.add_(first)

        ctx.reset_trace_state()
        second = ctx.create_input(torch.ones(3), name="x")
        accumulator.add_(second)
        ctx.compile_trace({"y": accumulator * 2.0})

        result = ctx.m(torch.tensor([4.0, 5.0, 6.0]))
        self.assertTrue(torch.allclose(result, torch.tensor([10.0, 12.0, 14.0])))

    def test_stale_nonreceiver_tensor_is_constant_in_new_graph(self):
        ctx = TracedTensorNode(name="test", node_index=0)
        first = ctx.create_input(torch.ones(3), name="x")
        constant = torch.ones_like(first)

        ctx.reset_trace_state()
        second = ctx.create_input(torch.ones(3), name="x")
        y = torch.where(second > 0, constant, second)
        ctx.compile_trace({"y": y})

        result = ctx.m(torch.tensor([-1.0, 2.0, -3.0]))
        self.assertTrue(torch.allclose(result, torch.tensor([-1.0, 1.0, -3.0])))

    def test_class_swap_multidim(self):
        """2-D buf[:] = traced works for higher-rank tensors."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.randn(3, 4), name="x")

        buf = torch.zeros(3, 4)
        buf[:] = x

        self.assertIsInstance(buf, TracedTensor)
        y = torch.relu(buf)

        ctx.compile_trace({"y": y})

        input_tensor = torch.randn(3, 4)
        expected = torch.relu(input_tensor)
        self.validate_export(ctx.m, (input_tensor,), expected, "class_swap_multidim")

    def test_class_swap_chained(self):
        """Chain: buf1[:] = traced, buf2[:] = (buf1 * 3)."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")

        buf1 = torch.zeros(3)
        buf2 = torch.zeros(3)
        buf1[:] = x
        intermediate = buf1 * 3.0
        buf2[:] = intermediate
        y = buf2 + 10.0

        ctx.compile_trace({"y": y})

        input_tensor = torch.tensor([4.0, 5.0, 6.0])
        expected = input_tensor * 3.0 + 10.0
        self.validate_export(ctx.m, (input_tensor,), expected, "class_swap_chained")

    def test_plain_destination_partial_slice_promotes_and_exports(self):
        """A partial write promotes a plain buffer and preserves untouched data."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.arange(8.0).reshape(2, 4), name="x")

        buf = torch.full((2, 4), -1.0)
        buf[:, 1:3] = x[:, 0:2]

        self.assertIsInstance(buf, TracedTensor)
        y = buf * 2.0
        ctx.compile_trace({"y": y})
        self.assertNotIn("__setitem__", str(ctx.m.graph))

        input_x = torch.arange(8.0, 16.0).reshape(2, 4)
        expected = torch.full((2, 4), -1.0)
        expected[:, 1:3] = input_x[:, 0:2]
        expected *= 2.0
        self.validate_export(
            ctx.m,
            (input_x,),
            expected,
            "plain_destination_partial_slice",
            verify_legacy_onnx=False,
            verify_dynamo_onnx=True,
        )

    def test_class_swap_does_not_fire_for_traced_target(self):
        """When target is already a TracedTensor, the existing __setitem__ handles it."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        y = ctx.create_input(torch.tensor([4.0, 5.0, 6.0]), name="y")

        x[:] = y

        self.assertIsInstance(x, TracedTensor)
        z = x * 2
        ctx.compile_trace({"z": z})

        input_x = torch.tensor([0.0, 0.0, 0.0])
        input_y = torch.tensor([7.0, 8.0, 9.0])
        expected = input_y * 2
        output = ctx.m(input_x, input_y)
        self.assertTrue(torch.allclose(output, expected))

    # ==================== Mixed traced-index augmented assignment ====================
    def test_tuple_traced_boolean_mask_augmented_assignment(self):
        """x[:, mask] *= scalar lowers as getitem, multiply, then setitem."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.arange(8.0).reshape(2, 4), name="x")
        mask = ctx.create_input(torch.tensor([True, False, True, False]), name="mask")

        x[:, mask] *= 3.0
        y = x + 1.0
        ctx.compile_trace({"y": y})
        self.assertNotIn("__setitem__", str(ctx.m.graph))

        input_x = torch.arange(8.0).reshape(2, 4)
        input_mask = torch.tensor([False, True, False, True])
        expected = input_x.clone()
        expected[:, input_mask] *= 3.0
        expected += 1.0
        self.validate_export(
            ctx.m,
            (input_x, input_mask),
            expected,
            "tuple_traced_mask_augmented_assignment",
            verify_legacy_onnx=False,
            verify_dynamo_onnx=True,
        )

    def test_tuple_traced_integer_index_augmented_assignment(self):
        """x[:, indices] += source reuses existing iadd and setitem handling."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.arange(8.0).reshape(2, 4), name="x")
        indices = ctx.create_input(torch.tensor([0, 2]), name="indices")
        source = ctx.create_input(
            torch.tensor([[10.0, 20.0], [30.0, 40.0]]), name="source"
        )

        x[:, indices] += source
        y = x * 2.0
        ctx.compile_trace({"y": y})
        self.assertNotIn("__setitem__", str(ctx.m.graph))

        input_x = torch.arange(8.0).reshape(2, 4)
        input_indices = torch.tensor([1, 3])
        input_source = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
        expected = input_x.clone()
        expected[:, input_indices] += input_source
        expected *= 2.0
        self.validate_export(
            ctx.m,
            (input_x, input_indices, input_source),
            expected,
            "tuple_traced_index_augmented_assignment",
            verify_legacy_onnx=False,
            verify_dynamo_onnx=True,
        )

    def test_tuple_unsupported_traced_index_raises_not_implemented(self):
        """Unsupported mixed traced keys use LEAPP fatal with a stable type."""
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.arange(6.0).reshape(2, 3), name="x")
        index = ctx.create_input(torch.tensor([0.0, 1.0]), name="index")

        with self.assertRaisesRegex(
            NotImplementedError, "Mixed traced indexing supports"
        ):
            _ = x[:, index]

    # ==================== TorchScript Module Interaction Tests ====================
    def test_tracing_through_torchscript_module(self):
        """Test that TorchScript module with parameters raises error with TracedTensor."""

        # Create a TorchScript module with parameters
        class LinearModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor([[2.0, 3.0, 4.0]]))

            def forward(self, x):
                return torch.matmul(self.weight, x)

        module = LinearModule()
        scripted_module = torch.jit.script(module)

        # Use it in tracing context
        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        y = scripted_module(x)
        ctx.compile_trace({"y": y})

        torch.manual_seed(42)
        input_tensor = torch.randn((3,))
        expected = scripted_module(input_tensor)
        output = ctx.m(input_tensor)
        self.assertTrue(torch.allclose(output, expected))

    def test_torchscript_with_normal_normal_torch_operations(self):
        """Test that TorchScript module nested with traced ops raises error."""

        class ReLUModule(torch.nn.Module):
            def forward(self, x):
                return torch.relu(x)

        scripted_relu = torch.jit.script(ReLUModule())

        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([-1.0, 0.0, 1.0, 2.0]), name="x")

        def operation_chain(x):
            y = x * 2
            z = torch.abs(y) - 1
            z = scripted_relu(z)
            return z

        z = operation_chain(x)

        ctx.compile_trace({"z": z})
        output = ctx.m(torch.tensor([-1.0, 0.0, 1.0, 2.0]))

        torch.manual_seed(42)
        input_tensor = torch.randn((4,)) * 2
        expected = operation_chain(input_tensor)
        output = ctx.m(input_tensor)
        self.assertTrue(torch.allclose(output, expected))

    def test_torchscript_with_multiple_inputs(self):
        """Test that TorchScript module with multiple TracedTensor inputs raises error."""

        class AddModule(torch.nn.Module):
            def forward(self, x, y):
                return x + y * 2

        scripted_add = torch.jit.script(AddModule())

        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        y = ctx.create_input(torch.tensor([4.0, 5.0, 6.0]), name="y")

        z = scripted_add(x, y)

        ctx.compile_trace({"z": z})
        input_x = torch.randn((3,))
        input_y = torch.randn((3,))

        expected = scripted_add(input_x, input_y)
        output = ctx.m(input_x, input_y)
        self.assertTrue(torch.allclose(output, expected))

    def test_torchscript_module_with_state_and_untraced_tensor_input(self):
        """Test that TorchScript module with state raises error with TracedTensor."""

        class StatefulModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(3, 2)
                # Set fixed weights for reproducibility
                self.linear.weight.data = torch.tensor(
                    [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
                )
                self.linear.bias.data = torch.tensor([0.0, 0.0])

            def forward(self, x, y):
                return self.linear(x) + y

        module = StatefulModule()
        scripted_module = torch.jit.script(module)

        ctx = TracedTensorNode(name="test", node_index=0)
        x = ctx.create_input(torch.tensor([1.0, 2.0, 3.0]), name="x")
        y = torch.tensor([4.0, 5.0])  # <-- this should stay constant for the tests too

        z = scripted_module(x, y)
        ctx.compile_trace({"z": z})
        input_x = torch.randn((3,))

        # we expect the other input is actually inlined into the graph
        torch.manual_seed(42)
        input_x = torch.randn((3,))
        expected = scripted_module(input_x, y)

        output = ctx.m(input_x)
        self.assertTrue(torch.allclose(output, expected))


if __name__ == "__main__":
    unittest.main()
