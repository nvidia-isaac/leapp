#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Changed-input replay of mutations through independently held aliases."""

import numpy as np
import onnxruntime as ort
import pytest
import torch
from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode

from leapp.leapp_graph.aten_rewrites import rewrite_aten_ops
from leapp.leapp_graph.datatypes.patching import TracingPatcher
from leapp.leapp_graph.traced_node import TracedTensorNode


def nested(x, delta):
    leaf = x[1:10][1:5:2]
    leaf += delta
    return x, leaf, x[3:8]


def base_to_view(x, delta):
    view = x.reshape(3, 4)
    x += delta
    return view, x


def siblings(x, delta):
    left, right = x[1:7], x[3:9]
    left += delta
    x *= 2
    right *= delta
    return x, left, right


def transpose(x, delta):
    view = x.reshape(3, 4).T
    view[1:3] += delta
    return x, view


def base_assignment(x, delta):
    view = x[1:7]
    x[2:3] = delta
    return view, x


def view_assignment(x, delta):
    view = x[1:7][1:4]
    view[:] = delta
    return x, view


def copy_different_layout(x, delta):
    view = x.reshape(3, 4).T
    view[:] = (x + delta).reshape(4, 3)
    return x, view, view.reshape(12)


def independent_copy(x, delta):
    copied = x.copy() if isinstance(x, np.ndarray) else x.clone()
    copied += delta
    return x, copied


def copying_reshape(x, delta):
    transposed = x.reshape(3, 4).T
    copied = transposed.reshape(12)
    copied += delta
    return x, copied


def astype_copy(x, delta):
    copied = x.astype(np.float32)
    copied += delta
    return x, copied


def returned_flat_alias(x, delta):
    alias = x.reshape(3, 4).reshape(12)
    alias += delta
    return x, alias


def select(x, delta):
    selected = x.reshape(3, 4)[1]
    selected += delta
    return x, selected


def squeeze(x, delta):
    view = x.reshape(1, 3, 4).squeeze(0)
    view += delta
    return x, view


def diagonal(x, delta):
    view = x.reshape(3, 4).diagonal()
    view.add_(delta)
    return x, view


def unbind(x, delta):
    rows = x.reshape(3, 4).unbind()
    rows[1].add_(delta)
    return x, *rows


def numpy_to_torch(x, delta):
    alias = torch.from_numpy(x)
    alias += torch.from_numpy(delta)
    return x, alias


def metadata_mutation(x, delta):
    alias = x.detach()
    alias.unsqueeze_(0)
    alias += delta
    return x, alias


CASES = [
    nested,
    base_to_view,
    siblings,
    transpose,
    base_assignment,
    view_assignment,
    copy_different_layout,
    independent_copy,
    copying_reshape,
    returned_flat_alias,
    select,
    squeeze,
]
VARIANTS = [(0, 1), (100, 1), (0, 7), (-20, -3)]


def native(value, library):
    return value.numpy().copy() if library == "numpy" else value.clone()


def capture(function, library, inference=False):
    patcher = TracingPatcher()
    patcher.install()
    try:
        node = TracedTensorNode("views")
        with torch.inference_mode(inference):
            x = node.create_input(native(torch.arange(12.0), library), "x")
            delta = node.create_input(native(torch.tensor([1.0]), library), "delta")
            outputs = function(x, delta)
        node.compile_trace({f"out{i}": value for i, value in enumerate(outputs)})
        return node.m
    finally:
        patcher.uninstall()


def check_replay(model, function, library):
    for offset, amount in VARIANTS:
        x = torch.arange(12.0) + offset
        delta = torch.tensor([float(amount)])
        expected = function(native(x, library), native(delta, library))
        given_x, given_delta = x.clone(), delta.clone()
        actual = model(given_x, given_delta)
        for got, reference in zip(actual, expected):
            if isinstance(reference, np.ndarray):
                reference = torch.from_numpy(reference.copy())
            torch.testing.assert_close(got, reference, rtol=0, atol=0)
        torch.testing.assert_close(given_x, x, rtol=0, atol=0)
        torch.testing.assert_close(given_delta, delta, rtol=0, atol=0)


@pytest.mark.parametrize("library", ["torch", "numpy"])
@pytest.mark.parametrize("function", CASES, ids=lambda fn: fn.__name__)
def test_view_mutation_replay(function, library):
    check_replay(capture(function, library), function, library)


@pytest.mark.parametrize(
    "make_alias",
    [
        lambda x: x.detach(),
        lambda x: x[:],
        lambda x: x.to(torch.float32),
        lambda x: x.detach()[:].to(torch.float32),
    ],
    ids=["detach", "full_slice", "noop_conversion", "chained"],
)
def test_torch_full_layout_alias_mutation_replay(make_alias):
    def apply(x, delta):
        alias = make_alias(x)
        alias += delta
        return x, alias

    model = capture(apply, "torch")
    for replay in (model, torch.jit.script(model)):
        check_replay(replay, apply, "torch")


@pytest.mark.parametrize("inference", [False, True], ids=["normal", "inference"])
@pytest.mark.parametrize(
    "operation", ["augmented", "add_", "copy_", "setitem", "once", "nested"]
)
def test_plain_slice_promotion_replay(operation, inference):
    def apply(x, delta):
        root = torch.full((5, 7), -3.0)
        tile = x.reshape(3, 4) + delta
        if operation in ("augmented", "once"):
            root[1:4, 1:5] += tile
        elif operation == "nested":
            root[1:5, :][0:3, 1:5] += tile
        elif operation == "add_":
            root[1:4, 1:5].add_(tile)
        elif operation == "copy_":
            root[1:4, 1:5].copy_(tile)
        else:
            view = root[1:4, 1:5]
            view[...] = tile
        sibling = root[2:4, 2:5]
        if operation != "once":
            root[2:5, 2:6] += tile + delta
        return root, sibling, root.sum()

    check_replay(capture(apply, "torch", inference=inference), apply, "torch")


@pytest.mark.parametrize("inference", [False, True], ids=["normal", "inference"])
@pytest.mark.parametrize(
    "make_parent,key",
    [
        pytest.param(lambda: torch.zeros(6), slice(None, None, 2), id="step"),
        pytest.param(lambda: torch.zeros(2, 3), 0, id="reduced_rank"),
        pytest.param(
            lambda: torch.empty_strided((1, 6), (0, 1)).zero_(),
            (slice(None), slice(1, 4)),
            id="zero_stride",
        ),
    ],
)
def test_plain_slice_promotion_preserves_alias_guard(make_parent, key, inference):
    patcher = TracingPatcher()
    patcher.install()
    try:
        node = TracedTensorNode("unsupported_plain_view")
        x = node.create_input(torch.ones(3), "x")
        with torch.inference_mode(inference):
            root = make_parent()
            with pytest.raises(RuntimeError, match="captured view relationship"):
                root[key] += x
    finally:
        patcher.uninstall()


def test_unobserved_inference_view_keeps_alias_guard():
    # Pre-existing views cannot supply provenance through PyTorch's _base.
    with torch.inference_mode():
        root = torch.zeros(6)
        view = root[1:4]
    patcher = TracingPatcher()
    patcher.install()
    try:
        node = TracedTensorNode("unobserved_view")
        x = node.create_input(torch.ones(3), "x")
        with torch.inference_mode():
            view += x
            with pytest.raises(RuntimeError, match="captured view relationship"):
                root[1:4] = view
    finally:
        patcher.uninstall()


@pytest.mark.parametrize(
    "function,library",
    [
        (astype_copy, "numpy"),
        (metadata_mutation, "torch"),
        (numpy_to_torch, "numpy"),
        (diagonal, "torch"),
        (unbind, "torch"),
    ],
)
def test_copy_and_metadata_contracts(function, library):
    check_replay(capture(function, library), function, library)


INPUT_LAYOUTS = {
    "contiguous": lambda: torch.arange(24.0).reshape(4, 6),
    "transposed": lambda: torch.arange(24.0).reshape(6, 4).T,
    "permuted": lambda: torch.arange(24.0).reshape(2, 3, 4).permute(2, 0, 1),
    "row_slice": lambda: torch.arange(24.0).reshape(4, 6)[1:3],
    "column_slice": lambda: torch.arange(24.0).reshape(4, 6)[:, 2:4],
    "stepped": lambda: torch.arange(24.0).reshape(4, 6)[::2, ::2],
    "expanded": lambda: torch.arange(3.0).expand(4, 3),
    "overlapping": lambda: torch.arange(4.0).as_strided((2, 3), (1, 1)),
}
NON_DENSE_LAYOUTS = ("column_slice", "stepped", "expanded", "overlapping")


@pytest.mark.parametrize("layout", INPUT_LAYOUTS)
@pytest.mark.parametrize("input_name", ["x", "joint.pos"])
def test_declared_input_layout_mutation_diagnostic(layout, input_name):
    make_input = INPUT_LAYOUTS[layout]
    original = make_input()
    strides = tuple(original.stride())
    # Build the reference from the original layout, not a condensing clone.
    expected = original, original.reshape(-1)
    expected[1].add_(1)
    patcher = TracingPatcher()
    patcher.install()
    try:
        node = TracedTensorNode("input_layout")
        x = node.create_input(make_input(), input_name)
        y = x.reshape(-1)
        y.add_(1)
        if layout in NON_DENSE_LAYOUTS:
            with pytest.raises(ValueError) as error:
                node.compile_trace({"original": x, "reshaped": y})
            message = str(error.value)
            assert f"input '{input_name}'" in message
            assert f"strides {strides}" in message
            assert "Runtime inputs are treated as logically dense" in message
            assert message.endswith(
                f"Pass {input_name}.contiguous() as this input to "
                "annotate.input_tensors()."
            )
            return
        node.compile_trace({"original": x, "reshaped": y})
    finally:
        patcher.uninstall()
    actual = node.m(make_input().clone())
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference)


@pytest.mark.parametrize("layout", NON_DENSE_LAYOUTS)
@pytest.mark.parametrize("mutate_other", [False, True])
def test_read_only_non_dense_input_is_legal(layout, mutate_other):
    make_input = INPUT_LAYOUTS[layout]
    expected = make_input()
    patcher = TracingPatcher()
    patcher.install()
    try:
        node = TracedTensorNode("read_only_layout")
        x = node.create_input(make_input(), "x")
        z = node.create_input(torch.ones(1), "z")
        if mutate_other:
            # Even using x as a source does not make its aliasing load-bearing.
            z.add_(x.sum())
        node.compile_trace({"original": x, "reshaped": x.reshape(-1), "other": z})
    finally:
        patcher.uninstall()
    actual = node.m(make_input().contiguous(), torch.ones(1))
    torch.testing.assert_close(actual[0], expected)
    torch.testing.assert_close(actual[1], expected.reshape(-1))
    torch.testing.assert_close(
        actual[2], torch.ones(1) + expected.sum() if mutate_other else torch.ones(1)
    )


def test_input_layout_validation_handles_argumentless_mutation_marker():
    node = TracedTensorNode("argumentless_mutation")
    marker = node.graph.call_function(torch.rand, (), {"size": (1,)})
    marker.meta["leapp_mutation"] = True
    node._validate_mutated_input_layouts()


SLICE_BOUNDS = [
    (None, None),
    (-3, None),
    (2, 100),
    (4, 2),
    (100, None),
    (-100, None),
    (None, -2),
    (-4, -1),
    (None, -100),
    (2, 4),
]


def mutation_then_slices(x, delta):
    x = x.reshape(2, 6)
    x += delta
    return tuple(x[:, start:stop] for start, stop in SLICE_BOUNDS) + (x[:, ::2],)


def rewritten_slices(copy=False):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    target = torch.ops.aten.slice_copy.Tensor if copy else torch.ops.aten.slice.Tensor
    outputs = [
        graph.call_function(target, (x, -1, start, stop, 1))
        for start, stop in SLICE_BOUNDS
    ]
    graph.output(tuple(outputs))
    rewrite_aten_ops(graph)
    return torch.fx.GraphModule(torch.nn.Module(), graph)


@pytest.mark.parametrize("copy", [False, True])
def test_rewritten_slice_bounds_use_runtime_size(copy):
    model = rewritten_slices(copy)
    traced = torch.jit.trace(model, (torch.ones(2, 6),))
    for loaded in (model, torch.jit.script(model), traced):
        for size in (0, 1, 3, 6, 11, 101):
            x = torch.arange(2.0 * size).reshape(2, size)
            actual = loaded(x)
            for value, (start, stop) in zip(actual, SLICE_BOUNDS):
                torch.testing.assert_close(value, x[:, start:stop])
            if copy:
                actual[0].add_(10)
                torch.testing.assert_close(x, torch.arange(2.0 * size).reshape(2, size))


@pytest.mark.parametrize("backend", ["pt2", "onnx"])
def test_rewritten_slice_dynamic_artifact_reload(tmp_path, backend):
    model = rewritten_slices()
    inputs = (torch.arange(24.0).reshape(2, 12),)
    program = torch.export.export(
        model,
        inputs,
        dynamic_shapes=({1: torch.export.Dim("width", min=8, max=32)},),
    )
    if backend == "pt2":
        path = tmp_path / "dynamic_slices.pt2"
        torch.export.save(program, path)
        loaded = torch.export.load(path).module()
    else:
        path = tmp_path / "dynamic_slices.onnx"
        torch.onnx.export(program, f=path, dynamo=True)
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        name = session.get_inputs()[0].name

        def loaded(x):
            return tuple(
                torch.from_numpy(y) for y in session.run(None, {name: x.numpy()})
            )

    for size in (8, 11, 12, 20, 32):
        x = torch.arange(2.0 * size).reshape(2, size)
        for value, (start, stop) in zip(loaded(x), SLICE_BOUNDS):
            torch.testing.assert_close(value, x[:, start:stop])


@pytest.mark.parametrize("force_native", [False, True])
def test_tensor_slice_bounds_keep_runtime_mutations(force_native, monkeypatch):
    if force_native:

        def unsupported_indices(*args, **kwargs):
            raise GuardOnDataDependentSymNode("Exercise native mutation fallback")

        monkeypatch.setattr(torch.export, "export", unsupported_indices)
    patcher = TracingPatcher()
    patcher.install()
    try:
        node = TracedTensorNode("dynamic_views")
        x = node.create_input(torch.arange(12.0).reshape(2, 6), "x")
        start = node.create_input(torch.tensor(1), "start")
        stop = node.create_input(torch.tensor(4), "stop")
        node.create_input(torch.zeros(2), "unused")
        view = x[:, start:stop]
        view += 3
        node.compile_trace({"base": x, "view": view})
    finally:
        patcher.uninstall()
    assert [description.name for description in node.inputs] == ["x", "start", "stop"]
    for model in (node.m, torch.jit.script(node.m)):
        for left, right in ((2, 6), (0, 0), (1, 2)):
            given = torch.arange(20.0, 32.0).reshape(2, 6)
            expected = given.clone()
            expected[:, left:right] += 3
            base, view = model(given, torch.tensor(left), torch.tensor(right))
            torch.testing.assert_close(base, expected)
            torch.testing.assert_close(view, expected[:, left:right])
            torch.testing.assert_close(given, torch.arange(20.0, 32.0).reshape(2, 6))


@pytest.mark.parametrize("library", ["torch", "numpy"])
@pytest.mark.parametrize("backend", ["jit", "pt2", "onnx"])
@pytest.mark.parametrize("function", [nested, mutation_then_slices])
def test_returned_alias_artifact_reload(tmp_path, library, backend, function):
    model = capture(function, library)
    inputs = (torch.arange(12.0), torch.tensor([1.0]))
    if backend == "jit":
        path = tmp_path / "views.pt"
        torch.jit.save(torch.jit.script(model), path)
        loaded = torch.jit.load(path)
    elif backend == "pt2":
        path = tmp_path / "views.pt2"
        torch.export.save(torch.export.export(model, inputs), path)
        loaded = torch.export.load(path).module()
    else:
        path = tmp_path / "views.onnx"
        torch.onnx.export(model, inputs, path, dynamo=True)
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        names = [value.name for value in session.get_inputs()]

        def loaded(x, delta):
            values = session.run(None, dict(zip(names, [x.numpy(), delta.numpy()])))
            return tuple(torch.from_numpy(value) for value in values)

    check_replay(loaded, function, library)


@pytest.mark.parametrize("library", ["torch", "numpy"])
def test_boolean_update_cardinality_onnx_reload(tmp_path, library):
    patcher = TracingPatcher()
    patcher.install()
    try:
        node = TracedTensorNode("masked_views")
        x = node.create_input(native(torch.arange(12.0).reshape(3, 4), library), "x")
        mask = node.create_input(
            native(torch.tensor([True, False, True, False]), library), "mask"
        )
        delta = node.create_input(native(torch.tensor([2.0]), library), "delta")
        x[:, mask] *= delta
        node.compile_trace({"base": x, "selected": x[:, mask]})
    finally:
        patcher.uninstall()
    path = tmp_path / "masked.onnx"
    torch.onnx.export(
        node.m,
        (
            torch.arange(12.0).reshape(3, 4),
            torch.tensor([True, False, True, False]),
            torch.tensor([2.0]),
        ),
        path,
        dynamo=True,
        input_names=["x", "mask", "delta"],
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for offset, amount in VARIANTS:
        for cardinality in (0, 1, 2, 4):
            given = torch.arange(12.0).reshape(3, 4) + offset
            mask = torch.arange(4) < cardinality
            expected = given.clone()
            expected[:, mask] *= amount
            actual = session.run(
                None,
                {
                    "x": given.numpy(),
                    "mask": mask.numpy(),
                    "delta": np.array([amount], dtype=np.float32),
                },
            )
            torch.testing.assert_close(torch.from_numpy(actual[0]), expected)
            torch.testing.assert_close(torch.from_numpy(actual[1]), expected[:, mask])
            torch.testing.assert_close(given, torch.arange(12.0).reshape(3, 4) + offset)
