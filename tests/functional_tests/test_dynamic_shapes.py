#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Variable dimensions through export, serialization, and runtime inference."""

import importlib.util
import math
import os
import subprocess
import sys

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import yaml

import leapp
from leapp import Axis, InferenceManager, TensorSemantics, annotate
from leapp.backends.export_backend import ExportBackend
from leapp.export_manager import ExportManager
from leapp.leapp import _MANAGER

# The ExecuTorch backend refuses an older torch when it is imported.
HAS_EXECUTORCH = importlib.util.find_spec("executorch") is not None and tuple(
    int(part) for part in torch.__version__.split(".")[:2]
) >= (2, 15)


@pytest.mark.parametrize(
    "backend,size,capture", [("pt2", (4, 12, 2), 8), ("onnx-dynamo", (5, 14, 2), 9)]
)
def test_axis_size_survives_connected_reload(dynamic_session, backend, size, capture):
    """Persist resolved bounds and inherit them across saved models.

    Complementary PT2 and ONNX cases cover export/reload integration; unit
    tests cover declaration boundaries without repeating model exports.
    """
    minimum, maximum, step = Axis(size=size).size_bounds
    calls = []

    @annotate.method(export_with=backend)
    def scale(x):
        calls.append("scale")
        result = x * 2
        return result

    @annotate.method(export_with=backend)
    def shift(x):
        calls.append("shift")
        result = x + 1
        return result

    for length in (capture, minimum):
        produced = scale(
            TensorSemantics(
                "x",
                torch.ones(2, length),
                axes=[
                    Axis("element", names=["left", "right"]),
                    Axis(size=size),
                ],
            )
        )
        if backend == "onnx-dynamo":
            produced = TensorSemantics(
                "x", produced, axes=[None, Axis(size=(maximum + 4,))]
            )
        shift(produced)
    captured_calls = list(calls)
    leapp.stop()
    leapp.compile_graph(visualize=False, validate=True, strict=True)
    assert calls == captured_calls
    with open(dynamic_session) as file:
        bundle = yaml.safe_load(file)
    port = bundle["models"]["scale"]["inputs"][0]
    assert port["shape"] == [2, -1]
    assert "example_shape" not in port
    assert port["axes"][0]["names"] == ["left", "right"]
    external = port["axes"][1]
    inherited = bundle["models"]["shift"]["inputs"][0]["axes"][1]
    assert external == {"size": [minimum, maximum, step]}
    assert inherited == (
        {"size": [1, maximum + 4]} if backend == "onnx-dynamo" else external
    )
    manager = InferenceManager(str(dynamic_session))
    mock = manager.get_mock_input()
    assert mock["scale/x"].shape == (2, maximum)
    torch.testing.assert_close(manager(mock)["shift/result"], mock["scale/x"] * 2 + 1)
    for length in (minimum, minimum + step):
        sample = torch.arange(2 * length, dtype=torch.float32).reshape(2, length)
        actual = manager({"scale/x": sample})["shift/result"]
        torch.testing.assert_close(actual, sample * 2 + 1)
    for length in (minimum - 1, maximum + 1):
        with pytest.raises(ValueError, match="must be in"):
            manager({"scale/x": torch.ones(2, length)})
    with pytest.raises(ValueError, match="must follow step"):
        manager({"scale/x": torch.ones(2, minimum + 1)})

    if backend == "onnx-dynamo":
        bundle["models"]["shift"]["inputs"][0]["axes"][1]["size"] = [minimum, capture]
        narrowed = dynamic_session.with_name("narrowed.yaml")
        narrowed.write_text(yaml.safe_dump(bundle))
        with pytest.raises(ValueError, match="input does not encompass output"):
            InferenceManager(str(narrowed))


@pytest.mark.parametrize("port", ["external", "connected", "output", "trimmed"])
def test_every_seen_example_obeys_axis_lengths(dynamic_session, port):
    """Reject every invalid re-entry after the cache fills, including pruned ports.

    First-only annotations ensure later samples use the original declaration.
    This checks annotation lifecycle behavior that contract unit tests and
    cached-sample export validation cannot establish. No export is needed.
    """
    _MANAGER.set_max_cached_io(1)
    limit = 12
    options = {"size": (4, limit, 2)}

    def run(length, first=False):
        value = torch.ones(2, length)
        if port == "connected":
            payload = (
                TensorSemantics("x", value, axes=[None, Axis(size=(16,))])
                if first
                else {"x": value}
            )
            source = annotate.input_tensors("source", payload)
            value = annotate.output_tensors("source", {"y": source * 2})
        input_axis = Axis(size=(16,)) if port == "output" else Axis(**options)
        payload = (
            TensorSemantics("x", value, axes=[None, input_axis])
            if first
            else {"x": value}
        )
        x = annotate.input_tensors("node", payload)
        if port == "trimmed":
            bias = annotate.input_tensors("node", {"bias": torch.ones(1)})
            result = bias * 2
        else:
            result = x * 2
        output = (
            TensorSemantics("y", result, axes=[None, Axis(**options)])
            if first and port == "output"
            else {"y": result}
        )
        return annotate.output_tensors("node", output)

    run(8, first=True)
    run(limit)
    node = _MANAGER.get_nodes()["node"]
    if port == "trimmed":
        assert "x" in node.trimmed_inputs
    for length, error in (
        (2, "must be in"),
        (7, "must follow step"),
        (limit + 1, "must be in"),
    ):
        with pytest.raises(ValueError, match=error):
            run(length)
    # A rejected value neither widens the original maximum nor poisons re-entry.
    run(4)


@pytest.fixture(autouse=True)
def device(request, monkeypatch):
    device = getattr(request, "param", "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        if os.environ.get("LEAPP_REQUIRE_CUDA") == "1":
            pytest.fail("CUDA is required by this test run but unavailable")
        pytest.skip("CUDA is unavailable")
    if device == "cpu":
        # Runtime defaults prefer CUDA; keep CPU cases on CPU even on GPU runners.
        monkeypatch.setattr(ExportBackend, "_select_runtime_device", lambda self: "cpu")
        monkeypatch.setattr(
            ort, "get_available_providers", lambda: ["CPUExecutionProvider"]
        )
    return device


@pytest.fixture
def dynamic_session(tmp_path):
    leapp.start("dynamic_shapes", save_path=str(tmp_path))
    try:
        yield tmp_path / "dynamic_shapes" / "dynamic_shapes.yaml"
    finally:
        if ExportManager.is_interpret_graph_enabled():
            leapp.stop()
        _MANAGER.reset_nodes()
        _MANAGER.set_dry_run_and_non_traced(False, [])


def _camera_frame(height, width):
    return (
        torch.arange(3 * height * width, dtype=torch.float32).reshape(
            1, 3, height, width
        )
        / 255
    )


def _annotated_frame(image, name="image"):
    return TensorSemantics(
        name,
        image,
        axes=[
            None,
            None,
            Axis(size=(12,)),
            Axis(size=(12,)),
        ],
    )


def _compile_image_pipeline(path):
    leapp.stop()
    results = leapp.compile_graph(visualize=False, validate=True, strict=True)
    assert results and all(result is True for result in results.values())
    return InferenceManager(str(path))


@pytest.mark.parametrize(
    "backend",
    [
        "pt2",
        "onnx-dynamo",
        "onnx-torchscript",
        pytest.param(
            "executorch",
            marks=pytest.mark.skipif(
                not HAS_EXECUTORCH, reason="needs ExecuTorch and torch 2.15"
            ),
        ),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "cuda"], indirect=True)
def test_exported_models_accept_different_input_shapes(
    device, dynamic_session, backend
):
    """Check saved backend artifacts on sizes never used for capture.

    ExecuTorch uses its default XNNPACK delegate. The capture example is
    transposed, since ExecuTorch reads inputs in the exported layout.
    """

    def reshape_tokens(x):
        return (x * 2).reshape(2, x.shape[1] // 2, 2)

    def select_rows(x):
        # A two-dimensional index tensor with a variable dimension.
        return x[(x > 7).long()]

    x = annotate.input_tensors(
        "pairs",
        TensorSemantics(
            "x",
            torch.arange(16, dtype=torch.float32, device=device).reshape(8, 2).t(),
            axes=[
                None,
                Axis(size=(4, 32, 2)),
            ],
        ),
    )
    annotate.output_tensors(
        "pairs", {"y": reshape_tokens(x), "rows": select_rows(x)}, export_with=backend
    )
    leapp.stop()
    leapp.compile_graph(visualize=False, validate=True, strict=True)
    manager = InferenceManager(str(dynamic_session))
    for length in (4, 12, 32):
        fresh = torch.arange(2 * length, dtype=torch.float32, device=device).reshape(
            2, length
        )
        outputs = manager({"pairs/x": fresh})
        torch.testing.assert_close(outputs["pairs/y"], reshape_tokens(fresh))
        torch.testing.assert_close(outputs["pairs/rows"], select_rows(fresh))

    if backend.startswith("onnx"):
        providers = manager.nodes["pairs"].model._session.get_providers()
        expected_provider = (
            "CUDAExecutionProvider"
            if "CUDAExecutionProvider" in ort.get_available_providers()
            else "CPUExecutionProvider"
        )
        assert providers[0] == expected_provider


@pytest.mark.parametrize("backend", ["pt2", "onnx-dynamo"])
def test_size_arithmetic_survives_reload(dynamic_session, backend):
    bias = torch.tensor([1.0, 3.0])

    def calculate(x):
        n = x.shape[1]
        return {
            "square": x.sum(1) + n**2,
            "distance": bias + abs(n - 6),
            "half": (n / 2) * bias,
            "scaled": bias * abs(n / 2 - 3),
            "inverse": bias + n**-1,
            "root": bias + n**0.5,
            "rounded": bias - round(n / 2),
            "reverse": round(n) - bias,
            "divide": torch.true_divide(bias, n),
            "multiply": torch.mul(n, bias),
            "power": bias ** (n % 3),
        }

    for length in (8, 3):
        x = annotate.input_tensors(
            "sizes",
            TensorSemantics(
                "x", torch.ones(2, length), axes=[None, Axis(size=(2, 16))]
            ),
        )
        annotate.output_tensors("sizes", calculate(x), export_with=backend)
    leapp.stop()
    leapp.compile_graph(visualize=False, validate=True, strict=True)
    manager = InferenceManager(str(dynamic_session))
    # Cross the abs() boundary and round half-way cases in both directions.
    for length in (2, 5, 6, 7, 16):
        value = torch.ones(2, length)
        actual = manager({"sizes/x": value})
        for name, expected in calculate(value).items():
            torch.testing.assert_close(actual[f"sizes/{name}"].cpu(), expected)


def test_factories_and_fixed_buffers_follow_runtime_shape(dynamic_session):
    """One artifact retains dynamic factories, fixed writes and inference-created buffers."""

    def factories(length):
        return {
            "zeros": torch.zeros(length),
            "ones": torch.ones(length),
            "full": torch.full((length,), 3),
            "arange": torch.arange(length),
            "eye": torch.eye(length),
        }

    with torch.inference_mode():
        bias = torch.tensor([3.0])
        x = annotate.input_tensors("factory", _sequence())
        outputs = factories(x.shape[1])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            outputs["projected"] = x.T @ torch.ones(2, 3)
        outputs["biased"] = x + bias
        totals = x.sum(dim=1)
        totals[0] = -1
        peak = torch.zeros(3)
        peak[1] = x.max()
        annotate.output_tensors(
            "factory", {**outputs, "totals": totals, "peak": peak}, export_with="pt2"
        )
    leapp.stop()
    # Compilation outside inference mode must still restore the captured inference buffer.
    leapp.compile_graph(visualize=False, validate=True, strict=True)
    manager = InferenceManager(str(dynamic_session))
    for length in (4, 12, 32):
        value = _ramp((2, length))
        actual = manager({"factory/x": value})
        expected = factories(length)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            expected["projected"] = value.T @ torch.ones(2, 3)
        expected["biased"] = value + bias
        expected["totals"] = torch.stack((torch.tensor(-1.0), value[1].sum()))
        expected["peak"] = torch.tensor([0.0, value.max(), 0.0])
        for name, reference in expected.items():
            torch.testing.assert_close(
                actual[f"factory/{name}"],
                reference,
                msg=lambda message, name=name: f"{name}: {message}",
            )


def test_conflicting_axis_declarations_are_rejected(dynamic_session):
    """Connected consumers cannot silently narrow a producer's maximum."""
    x = annotate.input_tensors(
        "first", TensorSemantics("x", torch.ones(8), axes=[Axis(size=(32,))])
    )
    y = annotate.output_tensors("first", {"y": x + 1}, export_with="pt2")
    y = annotate.input_tensors(
        "second", TensorSemantics("y", y, axes=[Axis(size=(16,))])
    )
    annotate.output_tensors("second", {"z": y + 1}, export_with="pt2")
    leapp.stop()
    with pytest.raises(ValueError, match="length declaration conflicts"):
        leapp.compile_graph(visualize=False, validate=False)


def test_inputs_have_independent_dynamic_dimensions(dynamic_session):
    """Reloaded models derive output length from independently varying inputs."""

    def concatenate(left, right):
        return torch.cat((left, right), dim=1)

    left, right = annotate.input_tensors(
        "combine",
        [
            TensorSemantics(
                "left",
                torch.ones(2, 8, 3),
                axes=[None, Axis(size=(32,)), None],
            ),
            TensorSemantics(
                "right",
                torch.ones(2, 8, 3),
                axes=[
                    None,
                    Axis(size=(32,)),
                    None,
                ],
            ),
        ],
    )
    annotate.output_tensors(
        "combine", {"y": concatenate(left, right)}, export_with="pt2"
    )
    leapp.stop()
    leapp.compile_graph(visualize=False, validate=True, strict=True)
    manager = InferenceManager(str(dynamic_session))
    for left_length, right_length in ((4, 8), (12, 8), (12, 32)):
        left = torch.arange(6 * left_length, dtype=torch.float32).reshape(
            2, left_length, 3
        )
        right = torch.arange(6 * right_length, dtype=torch.float32).reshape(
            2, right_length, 3
        )
        actual = manager({"combine/left": left, "combine/right": right})["combine/y"]
        torch.testing.assert_close(actual, concatenate(left, right))


def _ramp(shape):
    return torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)


def test_shape_operations_after_fresh_process_reload(dynamic_session):
    """One cold-loaded bundle covers all backends, shape consumers and singleton axes."""
    backends = ["pt2", "onnx-dynamo", "onnx-torchscript"]
    nodes = [backend.replace("-", "_") for backend in backends]
    for node, backend in zip(nodes, backends):
        x = annotate.input_tensors(
            node,
            TensorSemantics(
                "x", _ramp((2, 3, 8)), axes=[Axis(size=(8,)), None, Axis(size=(32,))]
            ),
        )
        annotate.output_tensors(
            node,
            {
                "batch": x.reshape(x.shape[0], -1),
                "full": (x + 1).reshape(-1).reshape(x.shape),
                "flat": x.reshape(x.numel()),
                "mean": x.sum() / torch.numel(input=x),
            },
            export_with=backend,
        )
    leapp.stop()
    leapp.compile_graph(visualize=False, validate=True, strict=True)
    script = """
import sys
import torch
from leapp import InferenceManager
manager = InferenceManager(sys.argv[1])
nodes = sys.argv[2:]
for shape in ((1,3,1),(5,3,8),(2,3,11),(5,3,14),(8,3,32)):
    value = torch.arange(shape[0]*shape[1]*shape[2],dtype=torch.float32).reshape(shape)
    actual = manager({f"{node}/x":value for node in nodes})
    expected = {"batch":value.reshape(shape[0],-1),"full":value+1,
                "flat":value.flatten(),"mean":value.mean()}
    for node in nodes:
        for name,reference in expected.items():
            torch.testing.assert_close(actual[f"{node}/{name}"],reference,
                msg=lambda message:f"{node}/{name}, {shape}: {message}")
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(dynamic_session), *nodes],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_validation_checks_every_cached_shape(dynamic_session):
    """Every cached sample is validated against its own output, whatever its length."""
    for length in (8, 4, 12, 32):
        x = annotate.input_tensors(
            "cached",
            TensorSemantics(
                "x",
                torch.arange(2 * length, dtype=torch.float32).reshape(2, length),
                axes=[None, Axis(size=(32,))],
            ),
        )
        annotate.output_tensors("cached", {"y": x * 2}, export_with="pt2")
    leapp.stop()
    node = _MANAGER.get_nodes()["cached"]
    node.outputs[0].cached_values[2] = torch.zeros_like(
        node.outputs[0].cached_values[2]
    )
    with pytest.raises(Exception, match="Model validation failed"):
        leapp.compile_graph(visualize=False, validate=True, strict=True)


@pytest.mark.parametrize(
    "backend,port", [("onnx-dynamo", "input"), ("onnx-torchscript", "output")]
)
def test_saved_artifact_cannot_freeze_a_variable_dimension(
    dynamic_session, monkeypatch, port, backend
):
    """Final artifact checks run even when numerical output validation is disabled.

    Unit tests cover the port check itself; each ONNX backend must still call it.
    """
    from leapp.backends.export_backend import SimplifiedONNXProgram

    save = SimplifiedONNXProgram.save

    def save_with_fixed_dimension(self, path, *args, **kwargs):
        result = save(self, path, *args, **kwargs)
        model = onnx.load(path)
        value = getattr(model.graph, port)[0]
        value.type.tensor_type.shape.dim[1].dim_value = 8
        onnx.save(model, path)
        return result

    monkeypatch.setattr(SimplifiedONNXProgram, "save", save_with_fixed_dimension)
    x = annotate.input_tensors(
        "artifact",
        TensorSemantics(
            "x",
            torch.ones(2, 8),
            axes=[None, Axis(size=(32,))],
        ),
    )
    annotate.output_tensors("artifact", {"y": x * 2}, export_with=backend)
    leapp.stop()
    with pytest.raises(ValueError, match="ONNX artifact dimension 1 is fixed at 8"):
        leapp.compile_graph(visualize=False, validate=False)


def test_connected_image_axes_and_static_bias(dynamic_session):
    """Replay fanout with shared contracts, independent spatial axes and a fixed bias."""

    @annotate.method(export_with="pt2")
    def combine(features, residual, *, bias):
        result = features + residual + bias
        return result

    @annotate.method(export_with="pt2")
    def split_image(image):
        features = image * 0.5
        residual = image.flip((-1,))
        return features, residual

    bias = torch.tensor([1.0, 2.0, 3.0]).reshape(1, 3, 1, 1)
    features, residual = split_image(_annotated_frame(_camera_frame(8, 8)))
    features = _annotated_frame(features, "features")
    combine(features, residual, bias=bias)
    manager = _compile_image_pipeline(dynamic_session)
    for height, width in ((1, 7), (11, 5), (12, 12)):
        image = _camera_frame(height, width)
        expected = combine.__wrapped__(*split_image.__wrapped__(image), bias=bias)
        actual = manager({"split_image/image": image, "combine/bias": bias})
        torch.testing.assert_close(actual["combine/result"], expected)


def _sequence():
    return TensorSemantics(
        "x",
        torch.arange(16, dtype=torch.float32).reshape(2, 8),
        axes=[None, Axis(size=(32,))],
    )


def test_derived_output_dimension_is_enforced_downstream(dynamic_session):
    """An inferred affine length reaches YAML and the consumer that inherits it.

    Unit tests cover the contract functions in isolation. Only a compiled,
    connected graph shows that inference, inheritance and the reloaded runtime
    agree on the same derived dimension.
    """
    x = annotate.input_tensors("grow", _sequence())
    grown = annotate.output_tensors(
        "grow", {"grown": torch.cat((x, x, x[:, :1]), dim=1)}, export_with="pt2"
    )
    grown = annotate.input_tensors("halve", {"grown": grown})
    annotate.output_tensors(
        "halve", {"half": grown[:, : grown.shape[1] // 2]}, export_with="pt2"
    )
    leapp.stop()
    leapp.compile_graph(visualize=False, validate=True, strict=True)

    with open(dynamic_session) as file:
        bundle = yaml.safe_load(file)
    produced = bundle["models"]["grow"]["outputs"][0]
    consumed = bundle["models"]["halve"]["inputs"][0]
    assert produced["shape"] == [2, -1]
    assert produced["axes"][1] == {"size": [3, 65, 2]}
    assert consumed["axes"] == produced["axes"]
    assert bundle["models"]["halve"]["outputs"][0]["axes"][1] == {"size": [1, 32]}
    assert (
        bundle["system information"]["leapp config version"] == leapp.__config_version__
    )

    manager = InferenceManager(str(dynamic_session))
    for length in (4, 11, 32):
        fresh = torch.arange(2 * length, dtype=torch.float32).reshape(2, length)
        torch.testing.assert_close(manager({"grow/x": fresh})["halve/half"], fresh)
    with pytest.raises(ValueError, match="must follow step"):
        manager.set_input_value("halve", "grown", torch.ones(2, 12))


@pytest.mark.parametrize(
    "operation",
    [
        pytest.param(lambda x: x.reshape(4, 4), id="fixed-shape"),
        pytest.param(lambda x: x.reshape(2, x.shape[1] // 2, 2), id="even-only"),
    ],
)
def test_graph_that_restricts_a_declared_range_is_rejected(
    dynamic_session, caplog, operation
):
    """Compilation refuses graphs that cannot export the full declared range.

    This is the compile-time guarantee behind a declared range; numerical
    validation is disabled to show the rejection does not depend on it. The
    rejection is also written to the LEAPP log.
    """
    x = annotate.input_tensors("node", _sequence())
    annotate.output_tensors("node", {"y": operation(x)}, export_with="pt2")
    leapp.stop()
    with pytest.raises(ValueError, match="cannot honor requested variable-axis"):
        leapp.compile_graph(visualize=False, validate=False)
    assert not dynamic_session.exists()
    assert "cannot honor requested variable-axis" in caplog.text


def _state_sized_by_variable_input(x):
    state = annotate.state_tensors("node", {"state": torch.zeros(2, 8)})
    updated = state + x
    annotate.update_state("node", {"state": updated})
    annotate.output_tensors("node", {"y": updated * 2}, export_with="pt2")


def _numpy_size_read_with_legacy_onnx(x):
    sorted_x = np.sort(x.numpy(), axis=1)
    annotate.output_tensors("node", {"y": sorted_x}, export_with="onnx-torchscript")


@pytest.mark.parametrize(
    "finish,error",
    [
        pytest.param(
            _numpy_size_read_with_legacy_onnx,
            "onnx-torchscript backend freezes",
            id="numpy-size-read-on-legacy-onnx",
        ),
        pytest.param(
            _state_sized_by_variable_input,
            "feedback-state|cannot honor requested variable-axis",
            id="state-sized-by-variable-input",
        ),
    ],
)
def test_unsupported_variable_configurations_are_rejected(
    dynamic_session, finish, error
):
    """Configurations outside the variable-shape subset fail compilation.

    Each case would otherwise write a bundle that claims a range it cannot
    serve, which no unit-level check observes.
    """
    finish(annotate.input_tensors("node", _sequence()))
    leapp.stop()
    with pytest.raises(ValueError, match=error):
        leapp.compile_graph(visualize=False, validate=False)
    assert not dynamic_session.exists()


def test_variable_output_cannot_feed_an_earlier_node(dynamic_session):
    """A variable shape on a feedback edge fails compilation, not loading.

    The earlier node has no variable input of its own, so only the connected
    graph shows that its feedback input would receive a changing shape.
    """
    carried = torch.zeros(2, 8)
    for _ in range(2):
        carried = annotate.input_tensors("summary", {"carried": carried})
        total = annotate.output_tensors(
            "summary", {"total": carried.sum(dim=1, keepdim=True)}, export_with="pt2"
        )
        x = annotate.input_tensors("scale", _sequence())
        total = annotate.input_tensors("scale", {"total": total})
        carried = annotate.output_tensors(
            "scale", {"scaled": x * 2 + total}, export_with="pt2"
        )
    leapp.stop()
    with pytest.raises(ValueError, match="scale/scaled -> summary/carried.*feedback"):
        leapp.compile_graph(visualize=False, validate=False)
    assert not dynamic_session.exists()


def test_sizes_cannot_escape_into_another_recording_node(dynamic_session):
    """Scalar arithmetic and factories reject sizes owned by another captured node.

    A node that only holds predefined semantics has no ports and does not record.
    """
    annotate.set_semantics(
        "second", inputs=[TensorSemantics("y")], allow_unregistered_ports=True
    )
    x = annotate.input_tensors("first", _sequence())
    length = x.shape[1]
    y = annotate.output_tensors("first", {"y": x * 2}, export_with="pt2")
    # No node is recording here, so the size is used as a plain integer.
    assert y[:, : length // 2].shape == (2, 4)
    y = annotate.input_tensors("second", {"y": y})
    for use in (
        lambda: y.sum(dim=1) / length,
        lambda: torch.full((2,), length),
        lambda: torch.ones(2) + length,
    ):
        with pytest.raises(ValueError, match="while node 'second' is recording"):
            use()
    annotate.output_tensors("second", {"z": y.sum(dim=1)}, export_with="pt2")


def test_fixed_shape_feedback_runs_on_a_variable_node(dynamic_session):
    """A node with a variable input may feed a fixed-shape output back to itself.

    Only a variable shape on the feedback edge is unsupported; the reloaded
    bundle must carry the fixed-shape total across calls of different lengths.
    """
    total = torch.zeros(2, 1)
    for _ in range(2):
        x = annotate.input_tensors("node", _sequence())
        total = annotate.input_tensors("node", {"total": total})
        total = total + x.sum(dim=1, keepdim=True)
        _, total = annotate.output_tensors(
            "node", {"y": x * 2 + total, "total": total}, export_with="pt2"
        )
    leapp.stop()
    leapp.compile_graph(visualize=False, validate=True, strict=True)

    manager = InferenceManager(str(dynamic_session))
    running = 0.0
    for length in (20, 5):
        running += length
        actual = manager({"node/x": torch.ones(2, length)})["node/y"]
        torch.testing.assert_close(actual, torch.full((2, length), 2.0 + running))


def _overwrite_column(y):
    y[:, 0] = -1


def _overwrite_mask(y):
    y[y > 5] = 0


@pytest.mark.parametrize(
    "assign,output_uses_it",
    [
        pytest.param(_overwrite_column, True, id="column"),
        pytest.param(_overwrite_mask, True, id="mask"),
        pytest.param(_overwrite_column, False, id="unused-copy"),
    ],
)
@pytest.mark.parametrize("backend", ["pt2", "onnx-dynamo", "onnx-torchscript"])
def test_assignment_into_a_variable_tensor_replays_runtime_sizes(
    dynamic_session, assign, output_uses_it, backend
):
    """Runtime positions keep declared sizes live through used and unused writes.

    Reload and replay at lengths above and below capture, with changed mask
    cardinalities, to verify normalization preserves the declared domain.
    """
    for _ in range(2):
        x = annotate.input_tensors("node", _sequence())
        y = x.clone()
        assign(y)
        result = y if output_uses_it else x.sum(dim=1) / x.shape[1]
        annotate.output_tensors("node", {"y": result}, export_with=backend)
    leapp.stop()
    leapp.compile_graph(visualize=False, validate=True, strict=True)
    manager = InferenceManager(str(dynamic_session))
    for length in (20, 4):
        fresh = _ramp((2, length)) - 3
        expected = fresh.clone()
        assign(expected)
        if not output_uses_it:
            expected = fresh.mean(dim=1)
        actual = manager({"node/x": fresh})["node/y"]
        torch.testing.assert_close(actual.cpu(), expected)


def test_dynamo_preserves_aliased_inputs_and_outputs(dynamic_session, caplog):
    """Alias constraints intersect across capture, YAML and one reloaded ONNX artifact."""
    _MANAGER.set_max_cached_io(1)
    for height, width in ((8, 8), (4, 6)):
        image = _camera_frame(height, width)
        left, right, view = annotate.input_tensors(
            "aliases",
            [
                _annotated_frame(image, "left"),
                TensorSemantics(
                    "right",
                    image,
                    axes=[None, None, Axis(size=(4, 10, 2)), Axis(size=(4, 12, 2))],
                ),
                TensorSemantics(
                    "view",
                    image.view_as(image),
                    axes=[None, None, Axis(size=(4, 12, 4)), Axis(size=(12,))],
                ),
            ],
        )
        combined = left + right + view
        annotate.output_tensors(
            "aliases",
            {"same": left, "first": combined, "second": combined},
            export_with="onnx-dynamo",
        )
    assert "using intersected size bounds" in caplog.text
    node = _MANAGER.get_nodes()["aliases"]
    for alias in ("left", "right", "view"):
        for height, error in ((10, "must be in"), (6, "must follow step")):
            with pytest.raises(ValueError, match=error):
                node.reentry_validate_inputs({alias: _camera_frame(height, 8)})
    manager = _compile_image_pipeline(dynamic_session)
    with open(dynamic_session) as file:
        port_desc = yaml.safe_load(file)["models"]["aliases"]["inputs"][0]
    assert port_desc["axes"][2:] == [{"size": [4, 8, 4]}, {"size": [4, 12, 2]}]
    inputs = manager.get_mock_input()
    assert len(inputs) == 1
    port = next(iter(inputs))
    for height, width in ((4, 10), (8, 12)):
        value = _camera_frame(height, width)
        actual = manager({port: value})
        for name, expected in (
            ("same", value),
            ("first", value * 3),
            ("second", value * 3),
        ):
            torch.testing.assert_close(actual[f"aliases/{name}"], expected)
    with pytest.raises(ValueError, match="must follow step"):
        manager({port: _camera_frame(6, 8)})


@pytest.mark.skipif(
    not (HAS_EXECUTORCH and torch.cuda.is_available()),
    reason="needs ExecuTorch, torch 2.15 and a CUDA GPU",
)
@pytest.mark.parametrize("fixes_size", [False, True], ids=["softmax", "topk"])
def test_executorch_cuda_checks_lowered_capacity(dynamic_session, fixes_size):
    """The cuda delegate runs variable sizes unless its lowering fixes one.

    Around topk the delegate keeps the captured size without an error, and the
    program returns wrong values for smaller inputs. Only the lowered program's
    capacity shows it, so compilation checks that.
    """

    def compute(x):
        return torch.topk(x, 2, dim=1).values if fixes_size else x.softmax(dim=1)

    x = annotate.input_tensors(
        "node",
        TensorSemantics("x", torch.rand(2, 8), axes=[None, Axis(size=(2, 32))]),
    )
    annotate.output_tensors(
        "node",
        {"y": compute(x)},
        export_with="executorch",
        backend_params={"delegate": "cuda"},
    )
    leapp.stop()
    if fixes_size:
        with pytest.raises(ValueError, match="cannot hold its largest declared shape"):
            leapp.compile_graph(visualize=False, validate=False)
        return
    leapp.compile_graph(visualize=False, validate=True, strict=True)
    manager = InferenceManager(str(dynamic_session))
    for length in (2, 12, 32):
        fresh = torch.rand(2, length)
        torch.testing.assert_close(manager({"node/x": fresh})["node/y"], compute(fresh))


@pytest.mark.parametrize("backend", ["pt2", "onnx-dynamo"])
def test_numpy_variable_ports_survive_reload(dynamic_session, backend):
    """Replay changed sizes through saved NumPy-origin PT2 and ONNX models.

    PT2 covers elementwise NumPy. ONNX combines Torch size operations and a
    constant cast with variable NumPy ports in the same saved model. Sort and
    quantile lowerings read the size, as topk's k and in index arithmetic; a
    captured value would truncate or skew every other length.
    """
    sample = torch.ones(2, 8)
    x = annotate.input_tensors(
        "node",
        TensorSemantics(
            "x",
            sample.numpy(),
            axes=[None, Axis(size=(32,))],
        ),
    )
    y = x * 2
    outputs = {
        "y": y,
        "sorted": np.sort(x, axis=1),
        "median": np.quantile(x, 0.5, axis=1),
    }
    if backend == "onnx-dynamo":
        y = torch.from_numpy(y)
        constant = torch.ones(1).type_as(y)
        outputs |= {
            "y": (y + constant).reshape(y.numel()).numpy(),
            "constant": constant,
        }
    annotate.output_tensors("node", outputs, export_with=backend)
    leapp.stop()
    leapp.compile_graph(visualize=False, validate=True, strict=True)
    manager = InferenceManager(str(dynamic_session))
    for length in (1, 12, 32):
        # Descending rows, so sorting changes them.
        fresh = torch.arange(2 * length, 0, -1, dtype=torch.float32).reshape(2, length)
        expected = fresh * 2
        if backend == "onnx-dynamo":
            expected = (expected + 1).flatten()
        actual = manager({"node/x": fresh})
        torch.testing.assert_close(actual["node/y"], expected)
        torch.testing.assert_close(actual["node/sorted"], fresh.sort(dim=1).values)
        torch.testing.assert_close(
            actual["node/median"], torch.quantile(fresh, 0.5, dim=1)
        )
        if backend == "onnx-dynamo":
            torch.testing.assert_close(actual["node/constant"], torch.ones(1))


def test_numpy_lowering_cannot_branch_on_a_variable_size(dynamic_session):
    """A NumPy lowering whose Python branches depend on a size fails export.

    array_split chooses its pieces by the captured length's divisibility; the
    exported graph would not repeat that choice for other lengths.
    """
    x = annotate.input_tensors(
        "node",
        TensorSemantics(
            "x", np.ones((2, 8), np.float32), axes=[None, Axis(size=(32,))]
        ),
    )
    y = np.array_split(x, 3, axis=1)[0]
    with pytest.raises(NotImplementedError, match="lowering assumes"):
        annotate.output_tensors("node", {"y": y}, export_with="pt2")


@pytest.mark.parametrize("library", ["torch", "numpy", "warp"])
def test_variable_ports_without_backend_save_declared_sizes(dynamic_session, library):
    """Save array size declarations without invoking a model exporter.

    Compile a real no-backend node to cover serialization and re-entry for
    each array type; contract unit tests cannot establish that these ports
    bypass executable shape inference. No Warp kernel or model is exported.
    """
    if library == "warp":
        wp = pytest.importorskip("warp")
    for length in (8, 4):
        sample = torch.ones(length)
        if library == "numpy":
            sample = sample.numpy()
        elif library == "warp":
            sample = wp.array(sample.numpy(), dtype=wp.float32, device="cpu")
        x = annotate.input_tensors(
            "node", TensorSemantics("x", sample, axes=[Axis(size=(4, 16, 2))])
        )
        annotate.output_tensors(
            "node",
            TensorSemantics("y", x, axes=[Axis(size=(4, 16, 2))]),
            static_outputs={"fixed": torch.ones(2)},
            export_with=None,
        )
    leapp.stop()
    leapp.compile_graph(visualize=False, validate=True, strict=True)
    bundle = yaml.safe_load(dynamic_session.read_text())
    node = bundle["models"]["node"]
    assert node["parameters"]["model_path"] is None
    assert node["inputs"][0]["shape"] == [-1]
    assert node["outputs"][0]["shape"] == [-1]
    for port in (node["inputs"][0], node["outputs"][0]):
        assert port["axes"] == [{"size": [4, 16, 2]}]
    assert node["outputs"][1]["shape"] == [2]


def test_warp_variable_export_remains_unsupported(dynamic_session):
    """Accept Warp annotations but reject executable variable-size Warp export."""
    wp = pytest.importorskip("warp")
    x = annotate.input_tensors(
        "node",
        TensorSemantics("x", wp.ones(8, device="cpu"), axes=[Axis(size=(16,))]),
    )
    annotate.output_tensors("node", {"y": x}, export_with="pt2")
    leapp.stop()
    with pytest.raises(TypeError, match="Warp ports are unsupported"):
        leapp.compile_graph(visualize=False, validate=False)
    assert not dynamic_session.exists()


def test_deep_static_pipeline_preserves_variable_detection(dynamic_session):
    """Ordinary capture does not consume Python stack per producer node."""
    value = torch.ones(1)
    for index in range(1100):
        name = f"node_{index}"
        x = annotate.input_tensors(name, {"x": value})
        value = annotate.output_tensors(name, {"y": x + 1}, export_with=None)
    torch.testing.assert_close(value.tensor, torch.full((1,), 1101.0))


def test_output_only_sizes_propagate_to_unannotated_consumer(dynamic_session):
    """A no-backend producer's declared output drives consumer capture/export.

    Its fixed input yields a different output length on re-entry, which only
    the output declaration admits.
    """
    for positives in (8, 4):
        sample = torch.tensor([1.0] * positives + [-1.0] * (8 - positives))
        x = annotate.input_tensors("external", {"x": sample})
        y = annotate.output_tensors(
            "external",
            TensorSemantics("y", x[x > 0] * 2, axes=[Axis(size=(4, 16, 2))]),
            export_with=None,
        )
        z = annotate.input_tensors("consumer", {"z": y})
        annotate.output_tensors(
            "consumer", {"result": z + z.shape[0]}, export_with="pt2"
        )
    leapp.stop()
    leapp.compile_graph(visualize=False, validate=True, strict=True)
    bundle = yaml.safe_load(dynamic_session.read_text())
    producer = bundle["models"]["external"]["outputs"][0]
    consumer = bundle["models"]["consumer"]
    assert consumer["inputs"][0]["shape"] == [-1]
    assert consumer["inputs"][0]["axes"] == producer["axes"]
    model_path = dynamic_session.parent / consumer["parameters"]["model_path"]
    model = torch.export.load(str(model_path)).module()
    for length in (4, 12):
        fresh = torch.arange(length, dtype=torch.float32)
        torch.testing.assert_close(model(fresh), fresh + length)


def test_variable_bundle_preserves_static_filter_outputs(dynamic_session, monkeypatch):
    """An independent variable node must not fix a filter's output count.

    That count also reaches a connected static consumer, whose input keeps the
    captured length.
    """
    x = annotate.input_tensors("filter", {"x": torch.tensor([1.0, -1.0, 2.0])})
    y = annotate.output_tensors("filter", {"y": x[x > 0]}, export_with="jit-trace")
    y = annotate.input_tensors("total", {"y": y})
    annotate.output_tensors("total", {"total": y.sum()}, export_with="jit-trace")
    x = annotate.input_tensors(
        "scale",
        TensorSemantics("x", torch.ones(2, 8), axes=[None, Axis(size=(4, 16))]),
    )
    annotate.output_tensors(
        "scale", {"y": x * 2, "summary": x.sum(dim=1)}, export_with="pt2"
    )
    manager = _compile_image_pipeline(dynamic_session)
    inputs = {"filter/x": torch.tensor([1.0, 3.0, 2.0]), "scale/x": torch.ones(2, 4)}
    actual = manager(inputs)
    # All three filtered values reach the consumer.
    torch.testing.assert_close(actual["total/total"], torch.tensor(6.0))
    torch.testing.assert_close(actual["scale/y"], inputs["scale/x"] * 2)
    torch.testing.assert_close(actual["scale/summary"], torch.full((2,), 4.0))
    monkeypatch.setattr(
        manager.nodes["scale"], "model", lambda x: (x * 2, torch.ones(3))
    )
    with pytest.raises(ValueError, match="expected fixed dimension 2, got 3"):
        manager(inputs)


def test_runtime_checks_every_call_and_assigned_input(dynamic_session, caplog):
    """One loaded bundle serves several lengths and validates assigned inputs.

    Covers runtime state across calls, which export-time tests do not: a later
    call is not tied to an earlier length, and a rejected value is not stored
    but is written to the LEAPP log.
    """
    x = annotate.input_tensors("node", _sequence())
    bias = annotate.input_tensors("node", {"bias": torch.ones(2, 1)})
    annotate.output_tensors("node", {"y": x * 2 + bias}, export_with="pt2")
    leapp.stop()
    leapp.compile_graph(visualize=False, validate=True, strict=True)

    manager = InferenceManager(str(dynamic_session))
    for length in (1, 7, 30):
        fresh = torch.arange(2 * length, dtype=torch.float32).reshape(2, length)
        actual = manager({"node/x": fresh, "node/bias": torch.ones(2, 1)})["node/y"]
        torch.testing.assert_close(actual, fresh * 2 + 1)

    assigned = torch.ones(2, 20)
    manager.set_input_value("node", "x", assigned)
    assert tuple(manager.value_dict["node"]["x"].shape) == (2, 20)
    for illegal, error in (
        (torch.ones(2, 0), r"must be in \[1, 32\], got 0"),
        (torch.ones(2, 34), r"must be in \[1, 32\], got 34"),
        (torch.ones(3, 8), "expected fixed dimension 2, got 3"),
    ):
        with pytest.raises(ValueError, match=error):
            manager.set_input_value("node", "x", illegal)
        assert error.replace("\\", "") in caplog.text
    assert tuple(manager.value_dict["node"]["x"].shape) == (2, 20)
    # A rejected call keeps the stored input for the next call.
    with pytest.raises(ValueError, match="must be in"):
        manager({"node/x": torch.ones(2, 34)})
    actual = manager({"node/bias": torch.ones(2, 1)})["node/y"]
    torch.testing.assert_close(actual, torch.full((2, 20), 3.0))
    # The manager owns its buffers; clearing them leaves the caller's tensor.
    manager.reset()
    torch.testing.assert_close(assigned, torch.ones(2, 20))


@pytest.mark.parametrize(
    "backend,port", [("jit-script", "input"), ("jit-trace", "output")]
)
def test_jit_rejects_variable_io(dynamic_session, backend, port):
    """JIT retains static behavior and rejects variable size declarations at export."""
    x = annotate.input_tensors(
        "node", _sequence() if port == "input" else {"x": torch.ones(2, 8)}
    )
    output = (
        TensorSemantics("y", x + 1, axes=[None, Axis(size=(32,))])
        if port == "output"
        else {"y": x + 1}
    )
    annotate.output_tensors("node", output, export_with=backend)
    leapp.stop()
    with pytest.raises(ValueError, match="variable axes are unsupported"):
        leapp.compile_graph(visualize=False, validate=False)


def test_python_shape_escapes_are_diagnosed(dynamic_session, caplog):
    """Each Python size protocol is diagnosed in the same capture session.

    Selecting an axis by a traced size is rejected: no warning can make the
    exported query follow the runtime size.
    """
    x = annotate.input_tensors("escape", _sequence())
    size = x.shape[1]
    for operation in (bool, lambda n: n > 4, int, float):
        caplog.clear()
        operation(size)
        assert "traced value used by Python" in caplog.text
    selector = x.shape[0] - 1
    for query in (lambda: x.size(selector), lambda: torch.Tensor.size(x, selector)):
        with pytest.raises(ValueError, match="axis cannot be a traced size"):
            query()


def test_slice_cannot_silently_narrow_the_exported_domain(dynamic_session):
    """An exporter restriction must be reported, or replay must honor every declared size."""
    x = annotate.input_tensors("slice", _sequence())
    annotate.output_tensors("slice", {"y": x[:, :12]}, export_with="pt2")
    leapp.stop()
    try:
        leapp.compile_graph(visualize=False, validate=False)
    except ValueError as error:
        assert "cannot honor requested variable-axis" in str(error)
        return
    manager = InferenceManager(str(dynamic_session))
    for length in (4, 12, 32):
        value = _ramp((2, length))
        torch.testing.assert_close(
            manager({"slice/x": value})["slice/y"], value[:, :12]
        )


def test_registered_axis_sizes_survive_metadata_updates(dynamic_session):
    """Later descriptions may omit or repeat registered sizes but not change them."""
    from leapp import Kind

    x = annotate.input_tensors(
        "node",
        TensorSemantics("x", torch.zeros(2, 8), axes=[None, Axis(size=(4, 16, 2))]),
    )
    annotate.output_tensors("node", {"y": x * 2}, export_with="pt2")
    leapp.stop()
    for axes in ([None, Axis(size=(4, 32, 2))], [Axis(size=(1, 4)), None]):
        with pytest.raises(ValueError, match="size cannot change after the port"):
            annotate.set_semantics("node", inputs=[TensorSemantics("x", axes=axes)])
    annotate.set_semantics(
        "node",
        inputs=[TensorSemantics("x", axes=[None, Axis(size=(4, 16, 2))])],
    )
    annotate.set_semantics(
        "node", inputs=[TensorSemantics("x", kind=Kind.JOINT_POSITION)]
    )
    leapp.compile_graph(visualize=False, validate=False)
    port = yaml.safe_load(dynamic_session.read_text())["models"]["node"]["inputs"][0]
    assert port["shape"] == [2, -1]
    assert port["kind"] == Kind.JOINT_POSITION.value
    assert port["axes"] == [None, {"size": [4, 16, 2]}]


def test_predefined_axis_size_applies_at_registration(dynamic_session):
    """A size declared before the tensor is annotated is traced as variable."""
    annotate.set_semantics(
        "node",
        inputs=[TensorSemantics("x", axes=[None, Axis(size=(4, 32, 2))])],
        allow_unregistered_ports=True,
    )
    x = annotate.input_tensors("node", {"x": torch.zeros(2, 8)})
    pairs = x.reshape(2, x.shape[1] // 2, 2).sum(dim=-1)
    annotate.output_tensors("node", {"pairs": pairs}, export_with="pt2")
    leapp.stop()
    graph = _MANAGER.nodes["node"].graph
    assert any(n.op == "call_method" and n.target == "size" for n in graph.nodes)
    leapp.compile_graph(visualize=False, validate=False)
    node = yaml.safe_load(dynamic_session.read_text())["models"]["node"]
    assert node["inputs"][0]["shape"] == [2, -1]
    assert node["inputs"][0]["axes"] == [None, {"size": [4, 32, 2]}]
    assert node["outputs"][0]["shape"] == [2, -1]


def test_set_semantics_rejects_names_on_inherited_variable_axis(dynamic_session):
    """Deferred names on a connected port fail once its inherited bounds are known."""
    x = annotate.input_tensors(
        "producer", TensorSemantics("x", torch.zeros(8), axes=[Axis(size=(4, 16, 2))])
    )
    y = annotate.output_tensors("producer", {"y": x * 2}, export_with="pt2")
    z = annotate.input_tensors("consumer", {"z": y})
    annotate.output_tensors("consumer", {"w": z + 1}, export_with="pt2")
    leapp.stop()
    annotate.set_semantics(
        "consumer", inputs=[TensorSemantics("z", axes=[Axis(names=["a"] * 8)])]
    )
    with pytest.raises(ValueError, match="cannot have fixed exhaustive names"):
        leapp.compile_graph(visualize=False, validate=False)
