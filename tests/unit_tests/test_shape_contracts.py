#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Variable dimension contracts, declarations, loading, and capture."""

import unittest
from types import SimpleNamespace

import onnx
import pytest
import torch
import yaml

from leapp import Axis, InferenceManager, TensorSemantics
from leapp.backends.onnx_export_backend import ONNXDynamoExportBackend
from leapp.leapp_graph.traced_node import TracedTensorNode
from leapp.utils.shape_contracts import (
    build_declared_shape_contract,
    get_capture_shape,
    merge_alias_axis_lengths,
    parse_shape_contract,
    serialize_shape_axes,
    validate_shape_contract,
)
from leapp.utils.tensor_description import (
    TensorDescription,
    validate_connection_compatibility,
)


class TestDynamicShapes(unittest.TestCase):
    def test_inactive_shape_values_are_constants(self):
        """A traced size from a finished or replaced node is recorded as a constant."""
        for replaced in (False, True):
            with self.subTest(replaced=replaced):
                old = TracedTensorNode(name="old", node_index=0)
                source = old.create_input(torch.tensor([1.0, -1.0, 2.0]), name="x")
                n = torch.nonzero(source > 0).shape[0]
                if replaced:
                    old.reset_trace_state()
                else:
                    old._model_captured = True
                ctx = TracedTensorNode(name="consumer", node_index=1)
                sample = torch.ones(8)
                semantics = TensorSemantics("x", sample, axes=[Axis(size=(32,))])
                x = ctx.create_input(sample, name="x", semantics=semantics)
                ctx.compile_trace({"y": x + n})
                torch.testing.assert_close(
                    ctx.m(torch.ones(12)), torch.full((12,), 3.0)
                )


@pytest.mark.parametrize(
    "shape,error",
    [
        pytest.param([2, "renamed_symbol"], None, id="renamed-symbol"),
        pytest.param([None, None], None, id="unknown-dimensions"),
        pytest.param(None, None, id="unknown-rank"),
        pytest.param([2, 8], "dimension 1 is fixed", id="frozen-variable"),
        pytest.param(
            [3, "length"], "dimension 0 is fixed", id="wrong-static-dimension"
        ),
        pytest.param([2], "rank contradicts", id="wrong-rank"),
    ],
)
def test_onnx_metadata_agrees_with_shape_contract(shape, error):
    """A saved ONNX model may rename or omit a symbol but not fix or contradict it."""
    contract = {
        "shape": [2, "length"],
        "dimension_ranges": {"length": {"min": 4, "max": 32}},
    }
    node = SimpleNamespace(
        name="metadata",
        inputs=[SimpleNamespace(name="x", shape_contract=contract)],
        outputs=[SimpleNamespace(name="y", shape_contract=contract)],
    )
    model = onnx.helper.make_model(
        onnx.helper.make_graph(
            [],
            "metadata",
            [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, shape)],
            [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, shape)],
        )
    )
    backend = ONNXDynamoExportBackend(node)
    if error is None:
        backend._validate_shape_contracts(model)
    else:
        with pytest.raises(ValueError, match=error):
            backend._validate_shape_contracts(model)


# =============================================================================
# Shape contracts
# =============================================================================

_LENGTH = {"min": 4, "max": 32, "step": 2}
_PLAIN = {"shape": [2, "length"], "dimension_ranges": {"length": _LENGTH}}


@pytest.mark.parametrize(
    "shape,error",
    [
        ((2, 4), None),
        ((2, 32), None),
        ((2, 8, 1), "expected rank 2"),
        ((3, 8), "expected fixed dimension 2"),
        ((2, 2), "must be in"),
        ((2, 34), "must be in"),
        ((2, 7), "must follow step"),
    ],
)
def test_shape_contract_checks_rank_bounds_and_step(shape, error):
    if error:
        with pytest.raises(ValueError, match=error):
            validate_shape_contract(_PLAIN, shape, name="x")
    else:
        validate_shape_contract(_PLAIN, shape)


def test_yaml_axes_preserve_bounds_and_metadata():
    """A stepped middle dimension survives YAML normalization without editing metadata."""
    contract = {"shape": [2, "length", 3], "dimension_ranges": {"length": _LENGTH}}
    declared = [{"kind": "custom"} for _ in range(3)]
    axes = serialize_shape_axes(SimpleNamespace(shape_contract=contract), declared)
    assert axes == [
        {"kind": "custom"},
        {"kind": "custom", "size": [4, 32, 2]},
        {"kind": "custom"},
    ]
    assert declared == [{"kind": "custom"} for _ in range(3)]
    description = {"shape": [2, -1, 3], "example_shape": [2, 8, 3], "axes": axes}
    assert get_capture_shape(description) == [2, 8, 3]
    public = parse_shape_contract(description)
    for length in (4, 32):
        validate_shape_contract(public, (2, length, 3))


# =============================================================================
# Declarations
# =============================================================================


@pytest.mark.parametrize(
    "size,captured,bounds,invalid",
    [
        ((32,), 8, {"min": 1, "max": 32}, 33),
        ((4, 32), 8, {"min": 4, "max": 32}, 3),
        ((4, 33, 2), 8, {"min": 4, "max": 32, "step": 2}, 7),
        ((3, 12, 2), 7, {"min": 3, "max": 11, "step": 2}, 8),
    ],
)
def test_axis_size_declarations(size, captured, bounds, invalid):
    """Tuple arity and offset steps normalize once and validate captured examples."""
    axis = Axis(size=size)
    value = TensorSemantics("x", torch.ones(2, captured), axes=[None, axis])
    contract = build_declared_shape_contract(
        SimpleNamespace(name="x", shape=(2, captured), semantics=value), "node"
    )
    assert contract["dimension_ranges"][contract["shape"][1]] == bounds
    assert axis.to_dict() == {"size": list(size)}
    with pytest.raises(ValueError, match="must be in|must follow step"):
        TensorSemantics("x", torch.ones(2, invalid), axes=[None, axis])


@pytest.mark.parametrize(
    "size,error,message",
    [
        ((), TypeError, "tuple"),
        ((1, 2, 3, 4), TypeError, "tuple"),
        ([1, 32], TypeError, "tuple"),
        ((True,), ValueError, "positive integers"),
        ((1, 32.0), ValueError, "positive integers"),
        ((1, 32, 0), ValueError, "positive integers"),
        ((8, 4), ValueError, "minimum"),
        ((2**31,), ValueError, "at most"),
    ],
)
def test_axis_rejects_invalid_size_declarations(size, error, message):
    """Tuple shape, bounds and step are validated without exporting a model."""
    with pytest.raises(error, match=message):
        Axis(size=size)


def test_axis_fixed_and_single_length_domains():
    """No maximum keeps static behavior; a singleton domain needs no symbol."""

    def contract(size, axis):
        return build_declared_shape_contract(
            SimpleNamespace(
                name="x", shape=(size,), semantics=SimpleNamespace(axes=[axis])
            ),
            "node",
        )

    assert not Axis().is_variable
    assert Axis().to_dict() == {}
    assert contract(8, Axis()) == {"shape": [8]}
    for size in ((1,), (5, 5), (5, 6, 4)):
        value = size[0]
        assert contract(value, Axis(size=size)) == {"shape": [value]}
    with pytest.raises(ValueError, match="fixed exhaustive names"):
        Axis(names=["a"], size=(8,))


@pytest.mark.parametrize(
    "first,second,expected",
    [
        ((4, 32), (8, 16), (8, 16, 1)),
        ((4, 32, 4), (2, 32, 6), (8, 32, 12)),
        ((4, 10, 4), (6, 8, 2), (8, 8, 1)),
        (None, (16,), (1, 16, 1)),
    ],
)
def test_alias_axis_sizes_use_their_intersection(first, second, expected):
    """Bounds, offset steps and missing declarations merge independently of order."""
    for left, right in ((first, second), (second, first)):
        value = torch.ones(2, 8)
        original = Axis(size=left)
        desc = TensorDescription(
            "left",
            value,
            TensorSemantics("left", value, axes=[None, original]),
        )
        alias = TensorSemantics("right", value, axes=[None, Axis(size=right)])
        desc.aliases.append("right")
        merge_alias_axis_lengths(desc, alias, "right")
        assert desc.semantics.axes[1].size_bounds == expected
        assert original.size == left


# =============================================================================
# Loading
# =============================================================================


@pytest.mark.parametrize(
    "contract_version,changes,error",
    [
        pytest.param(
            3, {}, "Unsupported shape contract version 3", id="unknown-version"
        ),
        pytest.param(
            1,
            {"axes": [None, {"size": [4, 32, 2]}]},
            "require shape contract version 2",
            id="step-under-version-1",
        ),
        pytest.param(
            None, {}, "require shape contract version 1 or 2", id="missing-version"
        ),
        pytest.param(
            1,
            {"example_shape": None},
            "requires a concrete example_shape",
            id="missing-example",
        ),
        pytest.param(
            1,
            {"example_shape": [3, 8]},
            "requires a concrete example_shape",
            id="wrong-fixed-example",
        ),
        pytest.param(
            1,
            {"example_shape": [2, -1]},
            "requires a concrete example_shape",
            id="negative-example",
        ),
        pytest.param(
            1, {"axes": [None, None]}, "requires an axis size range", id="missing-size"
        ),
        pytest.param(
            2, {"axes": [None, {"size": [4, 32, 0]}]}, "step > 0", id="invalid-step"
        ),
    ],
)
def test_loader_rejects_invalid_size_contracts(
    tmp_path, contract_version, changes, error
):
    """Malformed public shapes fail before model loading or negative-size allocation."""
    system = {}
    if contract_version is not None:
        system["shape contract version"] = contract_version
    port = {
        "name": "x",
        "dtype": "float32",
        "shape": [2, -1],
        "example_shape": [2, 8],
        "type": "tensor",
        "axes": [None, {"size": [4, 32]}],
        **changes,
    }
    bundle = {
        "models": {"node": {"inputs": [port], "outputs": [], "parameters": {}}},
        "pipeline": {},
        "system information": system,
    }
    path = tmp_path / "bundle.yaml"
    path.write_text(yaml.safe_dump(bundle))
    with pytest.raises(ValueError, match=error):
        InferenceManager(str(path))


# =============================================================================
# Capture
# =============================================================================


def _split(x):
    return torch.split(x, x.shape[1] // 2, dim=1)


def _topk(x):
    return torch.topk(x, x.shape[1] // 2, dim=1)


@pytest.mark.parametrize(
    "operation",
    [
        pytest.param(lambda x: x.reshape(2, x.size(1) // 2, 2), id="reshape"),
        pytest.param(lambda x: (x + 1).reshape(-1).reshape(x.size()), id="full-size"),
        pytest.param(lambda x: x.view(2, x.shape[1] // 2, 2), id="view"),
        pytest.param(
            lambda x: x.sum(dim=1, keepdim=True).expand(2, x.shape[1]), id="expand"
        ),
        pytest.param(_split, id="split"),
        pytest.param(lambda x: x.split(x.shape[1] // 2, dim=1), id="method-split"),
        pytest.param(_topk, id="topk"),
    ],
)
def test_shape_consumers_use_runtime_shape(operation):
    """An operation given a traced size follows the input length in FX replay."""
    sample = torch.arange(16.0).reshape(2, 8)
    ctx = TracedTensorNode(name="consumer", node_index=0)
    semantics = TensorSemantics(
        "x",
        sample,
        axes=[None, Axis(size=(32,))],
    )
    outputs = operation(ctx.create_input(sample, name="x", semantics=semantics))
    outputs = outputs if isinstance(outputs, tuple) else (outputs,)
    ctx.compile_trace({f"y{index}": output for index, output in enumerate(outputs)})

    fresh = torch.arange(24.0).flip(0).reshape(2, 12)
    actual = ctx.m(fresh)
    expected = operation(fresh)
    actual = actual if isinstance(actual, tuple) else (actual,)
    expected = expected if isinstance(expected, tuple) else (expected,)
    assert len(actual) == len(expected)
    for exported, reference in zip(actual, expected):
        torch.testing.assert_close(exported, reference)


def test_shape_consumer_accepts_parameter_operands():
    """A shape-dependent operation records ``nn.Parameter`` operands as constants."""
    weight = torch.nn.Parameter(torch.full((8,), 2.0))
    bias = torch.nn.Parameter(torch.ones(8))

    def normalize(x):
        return torch.nn.functional.layer_norm(x, x.shape[-1:], weight, bias)

    sample = torch.arange(16.0).reshape(2, 8)
    ctx = TracedTensorNode(name="normalize", node_index=0)
    semantics = TensorSemantics("x", sample, axes=[Axis(size=(8,)), None])
    ctx.compile_trace(
        {"y": normalize(ctx.create_input(sample, name="x", semantics=semantics))}
    )
    fresh = torch.arange(40.0).flip(0).reshape(5, 8)
    torch.testing.assert_close(ctx.m(fresh), normalize(fresh))


def test_static_node_keeps_data_dependent_size_after_slice():
    """Slicing propagates a value-dependent size in a node without variable axes."""
    sample = torch.tensor([[1.0, -1.0, 2.0], [3.0, 0.0, -4.0]])
    ctx = TracedTensorNode(name="static", node_index=0)
    x = ctx.create_input(sample, name="x")
    index = torch.nonzero(x > 0)
    count = index.shape[0]
    picked = x[index[:, 0], index[:, 1]][:count]
    ctx.compile_trace({"y": x.sum().reshape(1) * 0 + picked.shape[0]})
    fresh = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, -6.0]])
    torch.testing.assert_close(ctx.m(fresh), torch.tensor([5.0]))


@pytest.mark.parametrize(
    "offered,accepted,error",
    [
        (8, 8, False),
        (8, (1, 32, 1), False),
        ((4, 16, 1), (1, 32, 1), False),
        ((1, 32, 1), (4, 16, 1), True),
        ((4, 16, 2), (2, 32, 2), False),
        ((4, 16, 1), (2, 32, 2), True),
        ((3, 15, 2), (2, 32, 2), True),
        ((4, 16, 2), 8, True),
    ],
)
def test_connections_require_domain_containment(offered, accepted, error):
    """Fixed sizes are singleton domains; step alignment participates in containment."""

    def contract(domain):
        if isinstance(domain, int):
            return {"shape": [2, domain]}
        minimum, maximum, step = domain
        return {
            "shape": [2, "axis_1"],
            "dimension_ranges": {
                "axis_1": {"min": minimum, "max": maximum, "step": step}
            },
        }

    source, target = contract(offered), contract(accepted)
    arguments = {
        "source_name": "producer/out",
        "source_shape": source["shape"],
        "source_dtype": torch.float32,
        "target_name": "consumer/in",
        "target_shape": target["shape"],
        "target_dtype": torch.float32,
        "source_contract": source,
        "target_contract": target,
    }
    if error:
        with pytest.raises(ValueError, match="input does not encompass output"):
            validate_connection_compatibility(**arguments)
    else:
        validate_connection_compatibility(**arguments)
