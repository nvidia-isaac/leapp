# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Description and runtime validation reject invalid model artifacts and inputs."""

import contextlib
import hashlib
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import yaml

from leapp import InferenceManager
from leapp.backends.export_backend import NoneExportBackend
from leapp.backends.tensorrt_backend import TensorRTProgram
from leapp.backends import tensorrt_backend
from leapp.inference_manager import NodeManager


@pytest.fixture
def description():
    return {
        "models": {
            "policy": {
                "inputs": [],
                "outputs": [],
                "parameters": {
                    "model_path": "unused.pt",
                    "md5sum": "unused",
                    "sha256sum": "unused",
                    "backend": "jit",
                },
            }
        },
        "pipeline": {},
        "system information": {},
    }


def test_missing_description_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="Leapp description file not found"):
        InferenceManager(str(tmp_path / "missing.yaml"))


def test_description_requires_yaml_extension(tmp_path):
    path = tmp_path / "graph.txt"
    path.write_text("")
    with pytest.raises(ValueError, match=r"must end with \.yaml"):
        InferenceManager(str(path))


@pytest.mark.parametrize("missing_key", ["models", "pipeline", "system information"])
def test_description_requires_top_level_keys(tmp_path, description, missing_key):
    description.pop(missing_key)
    path = tmp_path / "graph.yaml"
    path.write_text(yaml.safe_dump(description))
    with pytest.raises(
        ValueError,
        match="Leapp description file must contain models, pipeline, and system_info",
    ):
        InferenceManager(str(path))


@pytest.mark.parametrize(
    "missing_key", ["model_path", "md5sum", "sha256sum", "backend"]
)
def test_description_requires_model_parameters(tmp_path, description, missing_key):
    description["models"]["policy"]["parameters"].pop(missing_key)
    path = tmp_path / "graph.yaml"
    path.write_text(yaml.safe_dump(description))
    with pytest.raises(
        ValueError,
        match="Model description must contain model_path, md5sum, sha256sum, and backend",
    ):
        InferenceManager(str(path))


@pytest.mark.parametrize("suffix", ["engine", "plan", "trt"])
def test_tensorrt_external_artifact_type(suffix):
    backend = NoneExportBackend(None, {"model_path": f"model.{suffix}"})
    assert backend.get_backend_model_type() == "trt"


def test_tensorrt_dependency_is_only_required_when_loading(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "tensorrt", None)
    backend = NodeManager._create_backend(None, "trt", {})
    path = tmp_path / "model.engine"
    path.write_bytes(b"engine")
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="SHA256 checksum mismatch"):
        backend.load(str(path), "incorrect")
    with pytest.raises(
        ImportError, match="Install the TensorRT version and CUDA variant"
    ):
        backend.load(str(path), checksum)
    # The external-model path must reach the same optional runtime guard.
    backend = NoneExportBackend(None, {"model_path": str(path)})
    with pytest.raises(ImportError, match="requires the TensorRT Python package"):
        backend.compile()


def test_tensorrt_external_artifact_copy_and_node_reload(tmp_path, monkeypatch):
    path = tmp_path / "model.trt"
    path.write_bytes(b"engine")
    program = mock.Mock(device=torch.device("cpu"))
    monkeypatch.setattr(tensorrt_backend, "TensorRTProgram", lambda _: program)
    backend = NoneExportBackend(
        None, {"model_path": str(path), "copy_original_model": True}
    )
    backend.compile()
    assert backend.compiled_model is program
    assert backend.runtime_device == program.device
    model_path, md5sum, sha256sum = backend.save(str(tmp_path / "bundle"))
    path.unlink()
    assert (tmp_path / "bundle" / "model.trt").read_bytes() == b"engine"
    node = NodeManager(
        "engine",
        model_path,
        [],
        [],
        {"backend": "trt", "md5sum": md5sum, "sha256sum": sha256sum},
    )
    assert node.model is program
    assert node.device == program.device


@pytest.fixture
def trt_engine(tmp_path, monkeypatch):
    engine = mock.Mock(num_io_tensors=2)
    engine.get_tensor_name.side_effect = ["x", "y"]
    engine.get_tensor_shape.return_value = (2, 3)
    engine.get_tensor_location.return_value = "device"
    engine.get_tensor_format.return_value = "linear"
    engine.get_tensor_dtype.return_value = "float32"
    engine.get_tensor_mode.side_effect = ["input", "output"]
    trt = SimpleNamespace(
        Logger=mock.Mock(),
        Runtime=mock.Mock(),
        init_libnvinfer_plugins=mock.Mock(),
        TensorLocation=SimpleNamespace(DEVICE="device"),
        TensorFormat=SimpleNamespace(LINEAR="linear"),
        TensorIOMode=SimpleNamespace(INPUT="input"),
        float32="float32",
    )
    trt.Runtime.return_value.deserialize_cuda_engine.return_value = engine
    monkeypatch.setitem(sys.modules, "tensorrt", trt)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())
    path = tmp_path / "model.engine"
    path.write_bytes(b"engine")
    return path, engine, trt


@pytest.mark.parametrize(
    "problem,error,message",
    [
        ("cuda", RuntimeError, "CUDA-enabled GPU"),
        ("deserialize", RuntimeError, "Could not deserialize"),
        ("context", RuntimeError, "Could not create"),
        ("dynamic", ValueError, "nonempty fixed shape"),
        ("empty", ValueError, "nonempty fixed shape"),
        ("host", ValueError, "linear device storage"),
        ("packed", ValueError, "linear device storage"),
        ("dtype", TypeError, "Unsupported TensorRT dtype"),
    ],
)
def test_tensorrt_rejects_unusable_engines(
    trt_engine, monkeypatch, problem, error, message
):
    path, engine, trt = trt_engine
    if problem == "cuda":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    elif problem == "deserialize":
        trt.Runtime.return_value.deserialize_cuda_engine.return_value = None
    elif problem == "context":
        engine.create_execution_context.return_value = None
    elif problem in ("dynamic", "empty"):
        engine.get_tensor_shape.return_value = (
            (-1, 3) if problem == "dynamic" else (0, 3)
        )
    elif problem == "host":
        engine.get_tensor_location.return_value = "host"
    elif problem == "packed":
        engine.get_tensor_format.return_value = "packed"
    elif problem == "dtype":
        engine.get_tensor_dtype.return_value = "unsupported"
    with pytest.raises(error, match=message):
        TensorRTProgram(path)


def test_tensorrt_input_checks_and_pointer_binding(trt_engine, monkeypatch):
    path, engine, _ = trt_engine
    program = TensorRTProgram(path)
    assert program.device == torch.device("cuda:0")
    # Exercise buffer preparation and bindings with CPU storage. Numerical CUDA
    # execution is covered separately by the real-engine functional test.
    program.device = torch.device("cpu")
    stream = mock.Mock(cuda_stream=123)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)
    context = engine.create_execution_context.return_value
    with pytest.raises(ValueError, match="Expected 1 inputs"):
        program()
    with pytest.raises(TypeError, match="requires a torch.float32 tensor"):
        program(torch.ones(2, 3, dtype=torch.int32))
    with pytest.raises(ValueError, match="requires shape"):
        program(torch.ones(3, 2))
    context.execute_async_v3.assert_not_called()

    x = torch.arange(6, dtype=torch.float32).reshape(3, 2).T
    (output,) = program(x)
    assert output.shape == x.shape
    assert output.dtype == x.dtype
    assert output.device == x.device
    bindings = dict(call.args for call in context.set_tensor_address.call_args_list)
    assert bindings["x"] != x.data_ptr()  # A noncontiguous input needs a copy.
    assert bindings["y"] == output.data_ptr()
    context.execute_async_v3.assert_called_once_with(123)
    stream.synchronize.assert_called_once()
    context.execute_async_v3.return_value = False
    with pytest.raises(RuntimeError, match="execution failed"):
        program(x)
    assert stream.synchronize.call_count == 2
    context.set_tensor_address.return_value = False
    with pytest.raises(RuntimeError, match="Could not bind"):
        program(x)


@pytest.mark.parametrize(
    "requirements,message",
    [
        (None, "must be a mapping"),
        ([], "must be a mapping"),
        ({"unknown runtime": "1"}, "unknown hard requirement"),
        ({"warp version": None}, "version string"),
        ({"warp version": 1.2}, "version string"),
        ({"executorch delegates": "cuda"}, "nonempty list"),
        ({"executorch delegates": []}, "nonempty list"),
        ({"executorch delegates": [{}]}, "nonempty list"),
        ({"executorch delegates": ["unknown"]}, "nonempty list"),
        ({"executorch delegates": ["cuda"]}, "requires an executorch version"),
        ({"cuda available": False}, "expected true"),
    ],
)
def test_invalid_hard_requirements_prevent_model_loading(
    tmp_path, description, requirements, message
):
    description["system information"]["hard requirements"] = requirements
    path = tmp_path / "graph.yaml"
    path.write_text(yaml.safe_dump(description))
    with mock.patch.object(InferenceManager, "_create_nodes") as load:
        with pytest.raises((ValueError, RuntimeError), match=message):
            InferenceManager(str(path))
    load.assert_not_called()


@pytest.mark.parametrize(
    "failure", [None, ImportError("missing runtime"), OSError("native ABI mismatch")]
)
def test_runtime_requirements_report_all_failures(failure):
    from leapp.utils import runtime_requirements as checks

    def runtime_import(module):
        if failure is not None:
            raise failure
        return SimpleNamespace(__version__="1.19.0")

    with (
        mock.patch.object(checks.importlib, "import_module", runtime_import),
        mock.patch.object(checks, "version", return_value="1.5.0"),
        mock.patch.object(torch.cuda, "is_available", return_value=False),
        pytest.raises(RuntimeError) as error,
    ):
        checks.validate_system_requirements(
            {
                "hard requirements": {
                    "warp version": "1.20.0",
                    "executorch version": "1.6.0",
                    "torch tensorrt runtime version": "0.2.1",
                    "cuda available": True,
                }
            }
        )
    message = str(error.value)
    for name in (
        "warp version",
        "executorch version",
        "torch tensorrt runtime version",
        "cuda available",
    ):
        assert name in message
    assert 'pip install "warp-lang==1.20.0"' in message
    assert str(failure) in message if failure else "found '1.19.0'" in message


@pytest.mark.parametrize("missing", [None, "CudaBackend", "TensorRTBackend"])
def test_runtime_requirements_check_delegates_after_registration(missing):
    from leapp.utils import runtime_requirements as checks

    registered = set()
    registry = SimpleNamespace(is_available=lambda name: name in registered)
    runtime = SimpleNamespace(
        Runtime=SimpleNamespace(get=lambda: SimpleNamespace(backend_registry=registry))
    )

    def runtime_import(module):
        if module == "executorch.runtime":
            registered.update({"XnnpackBackend", "CudaBackend"} - {missing})
            return runtime
        assert module == "torch_tensorrt_executorch_runtime"
        registered.update({"TensorRTBackend"} - {missing})
        return SimpleNamespace()

    with (
        mock.patch.object(checks.importlib, "import_module", runtime_import),
        mock.patch.object(
            checks,
            "version",
            side_effect=lambda name: "1.6.0" if name == "executorch" else "0.2.1",
        ),
    ):
        # Reversed ordering must not query delegates before importing the runtimes.
        info = {
            "hard requirements": {
                "executorch delegates": ["xnnpack", "cuda", "tensorrt"],
                "executorch version": "1.6.0",
                "torch tensorrt runtime version": "0.2.1",
            }
        }
        if missing:
            with pytest.raises(RuntimeError, match="delegate unavailable"):
                checks.validate_system_requirements(info)
        else:
            checks.validate_system_requirements(info)


@pytest.mark.parametrize(
    "backend,warp_segments,exports_model",
    [
        ("onnx", False, True),
        ("onnx", True, True),
        ("onnx", True, False),
        ("pte", False, True),
        ("tensorrt", False, True),
    ],
)
def test_export_requirements_only_include_used_runtimes(
    backend, warp_segments, exports_model
):
    from leapp.utils import utils

    graph = torch.fx.Graph()
    if warp_segments:
        inputs = graph.placeholder("inputs")
        bundle = graph.placeholder("bundle")
        call = graph.call_function(
            torch.ops.leapp.warp_runner.default, args=([inputs], "metadata", bundle)
        )
        call.meta["leapp_warp_segment"] = object()
    node = SimpleNamespace(
        exports_model=exports_model,
        graph=graph,
        get_backend=lambda: "pte" if backend in ("pte", "tensorrt") else backend,
        export_backend=SimpleNamespace(
            delegate="tensorrt" if backend == "tensorrt" else "xnnpack"
        ),
    )
    versions = {
        "executorch": "1.6.0",
        "torch_tensorrt": "2.15.0",
        "torch-tensorrt-executorch-runtime": "0.2.1",
    }
    with (
        mock.patch.object(utils, "_get_warp_version", return_value="1.20.0"),
        mock.patch.object(utils, "version", side_effect=versions.__getitem__),
    ):
        info = utils.get_system_info(iter([node]))["system information"]
    expected = {}
    if warp_segments and exports_model:
        expected["warp version"] = "1.20.0"
    if backend in ("pte", "tensorrt"):
        expected.update(
            {"executorch version": "1.6.0", "executorch delegates": ["xnnpack"]}
        )
    if backend == "tensorrt":
        expected.update(
            {
                "executorch delegates": ["cuda", "tensorrt"],
                "cuda available": True,
                "torch tensorrt runtime version": "0.2.1",
            }
        )
    assert info["hard requirements"] == expected


def test_matching_warp_requirement_and_unused_optional_runtimes():
    from leapp.utils import runtime_requirements as checks

    with mock.patch.object(
        checks.importlib,
        "import_module",
        return_value=SimpleNamespace(__version__="1.20.0"),
    ) as imports:
        checks.validate_system_requirements(
            {"hard requirements": {"warp version": "1.20.0"}}
        )
    imports.assert_called_once_with("warp")
    with mock.patch.object(checks.importlib, "import_module") as imports:
        checks.validate_system_requirements({})
    imports.assert_not_called()
