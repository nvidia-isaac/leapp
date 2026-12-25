# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Integration checks for TorchScript, NativeRT and ExecuTorch."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import lrt as lr
import pytest


@pytest.mark.parametrize("backend", ["torchscript", "pt2"])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_torch_dlpack_outputs_survive_reuse_and_session_close(backend, device):
    if device != "cpu" and os.environ.get("LEAPP_TEST_CUDA") != "1":
        pytest.skip("set LEAPP_TEST_CUDA=1 to exercise CUDA")
    variable = (
        "LEAPP_TORCHSCRIPT_FIXTURES"
        if backend == "torchscript"
        else "LEAPP_PT2_FIXTURES"
    )
    root = os.environ.get(variable)
    if root is None:
        pytest.skip(
            f"set {variable} after generating fixtures and installing the backend"
        )
    torch = pytest.importorskip("torch")
    filename = (
        "scripted.yaml"
        if backend == "torchscript"
        else f"weighted_{'cpu' if device == 'cpu' else 'cuda'}.yaml"
    )
    bundle = lr.Bundle.open(Path(root) / filename)
    values = torch.arange(1.0, 5.0, device=device)
    bias = torch.arange(1.0, 5.0, device=device) * 10
    retained = []
    with lr.Session.open(
        bundle,
        lr.SessionOptions(
            engine=os.environ.get("LEAPP_TEST_ENGINE", "triton"),
            device=device,
            output_device=device,
        ),
    ) as session:
        for offset in [0.0, 7.0, -2.0]:
            values.copy_(torch.arange(1.0, 5.0, device=device) + offset)
            if backend == "torchscript":
                inputs = {"model/INPUT__9": bias, "model/z_values": values}
                weighted_name, transposed_name = "model/z_result", "model/OUTPUT__7"
            else:
                inputs = {"model/values": values}
                weighted_name, transposed_name = "model/output_0", "model/output_1"
            expected = values * torch.arange(2.0, 6.0, device=device) + bias
            target = torch.empty_like(values) if offset == 7.0 else None
            if target is not None:
                with pytest.raises(lr.RuntimeError, match="overlap"):
                    session.run(
                        inputs,
                        outputs={
                            weighted_name: target,
                            transposed_name: target.reshape(2, 2),
                        },
                    )
            result = session.run(
                inputs, outputs={weighted_name: target} if target is not None else None
            )
            weighted = (
                target
                if target is not None
                else torch.from_dlpack(result[weighted_name])
            )
            if target is not None:
                assert weighted_name not in result.keys()
            transposed = torch.from_dlpack(result[transposed_name])
            assert weighted.device == values.device
            torch.testing.assert_close(transposed, values.reshape(2, 2).t())
            retained.append((weighted, expected.clone()))
    for actual, expected in retained:
        torch.testing.assert_close(actual, expected)


@pytest.fixture
def executorch_root():
    root = os.environ.get("LEAPP_EXECUTORCH_FIXTURES")
    if root is None:
        pytest.skip("set LEAPP_EXECUTORCH_FIXTURES after generate_executorch_models.py")
    return Path(root)


def test_executorch_dynamic_outputs(executorch_root):
    """Check the dynamic plugin path with two growing and shrinking results."""
    np = pytest.importorskip("numpy")
    bundle = lr.Bundle.open(executorch_root / "dynamic_cpu/dynamic_cpu.yaml")
    with lr.Session.open(bundle, lr.SessionOptions(engine="native")) as session:
        for size in (2, 8, 3):
            values = np.arange(size, dtype=np.float32)
            result = session.run({"model/values": values})
            np.testing.assert_array_equal(
                np.from_dlpack(result["model/double"]), values * 2
            )
            np.testing.assert_array_equal(
                np.from_dlpack(result["model/plus"]), values + 1
            )


@pytest.mark.parametrize(
    "device,host_io", [("cpu", False), ("cuda:0", False), ("cuda:0", True)]
)
def test_executorch_native_outputs_peers_and_input_ownership(
    device, host_io, executorch_root
):
    """Exercise native .pte execution, device I/O, peer arenas and output leases.

    These checks cover the native adapter rather than the exporter's Python
    runtime, including caller-provided outputs and retained DLPack results.
    """
    if device != "cpu" and os.environ.get("LEAPP_TEST_CUDA") != "1":
        pytest.skip("set LEAPP_TEST_CUDA=1 to exercise CUDA")
    torch = pytest.importorskip("torch")
    name = f"weighted_{'cpu' if device == 'cpu' else 'cuda'}"
    if host_io:
        name += "_host"
    bundle = lr.Bundle.open(executorch_root / name / f"{name}.yaml")
    if host_io:
        with pytest.raises(lr.RuntimeError, match="require execution on cuda:0"):
            lr.Session.open(bundle, lr.SessionOptions(engine="native", device="cpu"))
    streams = {0: torch.cuda.Stream()} if host_io else {}
    options = lr.SessionOptions(
        engine="native", device=device, output_device=device, cuda_streams=streams
    )
    retained = []
    with lr.Session.open(bundle, options) as session:
        with session.new_session() as peer:
            for index, offset in enumerate((0.0, 7.0, -2.0)):
                # A nonzero byte offset must survive the DLPack boundary.
                values = (torch.arange(8.0, device=device) + offset)[4:]
                original = values.clone()
                expected = values * torch.arange(2.0, 6.0, device=device) + 1
                target = torch.empty_like(values) if index == 1 else None
                active = session if index != 2 else peer
                result = active.run(
                    {"model/values": values},
                    outputs={"model/result": target} if target is not None else None,
                )
                actual = (
                    target
                    if target is not None
                    else torch.from_dlpack(result["model/result"])
                )
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(values, original)
                retained.append((actual, expected))
            session.reset()
            values = torch.zeros(4, device=device)
            result = torch.from_dlpack(
                session.run({"model/values": values})["model/result"]
            )
            torch.testing.assert_close(result, torch.ones_like(values))
    for actual, expected in retained:
        torch.testing.assert_close(actual, expected)


def test_executorch_native_rejects_bad_ports_and_tensor_data(tmp_path, executorch_root):
    """Validate the artifact contract before running model SDK code."""
    fixture = executorch_root / "external_cpu/external_cpu.yaml"
    description = json.loads(fixture.read_text())
    model = description["models"]["model"]
    parameters = model["parameters"]
    parameters.update(
        backend="executorch", model_path=str(fixture.parent / "model.pte")
    )
    model["outputs"][0]["dtype"] = "float64"
    path = tmp_path / "bad.yaml"
    parameters["data_path"] = str(fixture.parent / parameters["data_path"])
    path.write_text(json.dumps(description))
    with pytest.raises(lr.RuntimeError, match="artifact dtype or rank"):
        lr.Session.open(lr.Bundle.open(path), lr.SessionOptions(engine="native"))
    model["outputs"][0]["dtype"] = "float32"
    data = tmp_path / "weights.ptd"
    data.write_bytes(b"corrupted tensor data")
    parameters.update(data_path=str(data), data_sha256sum="0" * 64)
    path.write_text(json.dumps(description))
    with pytest.raises(lr.RuntimeError, match="SHA256 mismatch"):
        lr.Session.open(lr.Bundle.open(path), lr.SessionOptions(engine="native"))
    del parameters["data_sha256sum"]
    path.write_text(json.dumps(description))
    with pytest.raises(lr.RuntimeError, match="must be supplied together"):
        lr.Session.open(lr.Bundle.open(path), lr.SessionOptions(engine="native"))
    parameters["data_sha256sum"] = "0" * 64
    path.write_text(json.dumps(description))
    data.unlink()
    with pytest.raises(lr.RuntimeError, match="No such file"):
        lr.Session.open(lr.Bundle.open(path), lr.SessionOptions(engine="native"))


def test_executorch_rechecks_self_contained_program_at_load(executorch_root, tmp_path):
    """Changing a valid PTE after inspection must fail before SDK execution."""
    folder = shutil.copytree(executorch_root / "weighted_cpu", tmp_path / "model")
    bundle = lr.Bundle.open(folder / "weighted_cpu.yaml")
    with (folder / "model.pte").open("ab") as model:
        model.write(b"changed")
    with pytest.raises(lr.RuntimeError, match="SHA256 mismatch"):
        lr.Session.open(bundle, lr.SessionOptions(engine="native"))


def test_executorch_cpu_loads_without_torch_or_gpu(executorch_root):
    """The standalone SDK must resolve its libraries without Torch preloading."""
    program = """
import pathlib, sys
import numpy as np
import lrt
bundle = lrt.Bundle.open(pathlib.Path(sys.argv[1]) / 'weighted_cpu/weighted_cpu.yaml')
with lrt.Session.open(bundle, lrt.SessionOptions(engine='native')) as session:
    result = session.run({'model/values': np.arange(4, dtype=np.float32)})
    np.testing.assert_array_equal(np.from_dlpack(result['model/result']), [1,4,9,16])
assert 'torch' not in sys.modules
assert 'executorch' not in sys.modules
assert 'libtorch' not in pathlib.Path('/proc/self/maps').read_text()
"""
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    environment.pop("LD_LIBRARY_PATH", None)
    result = subprocess.run(
        [sys.executable, "-c", program, executorch_root],
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("name", ["weighted_cpu", "external_cpu"])
def test_executorch_weights_survive_reuse_and_peer_creation(
    executorch_root, tmp_path, name
):
    """Peers need the original program after the host releases its bytes.

    External weights also require a private named-data map per module.
    """
    np = pytest.importorskip("numpy")
    folder = shutil.copytree(executorch_root / name, tmp_path / "model")
    bundle = lr.Bundle.open(folder / f"{name}.yaml")
    with lr.Session.open(
        bundle, lr.SessionOptions(engine="native", device="cpu")
    ) as session:
        # Peers must reuse the loaded resources without reopening either file.
        folder.rename(tmp_path / "moved")
        with session.new_session() as peer:
            for active, offset in ((session, 0.0), (session, 7.0), (peer, -2.0)):
                values = np.arange(4, dtype=np.float32) + offset
                result = active.run({"model/values": values})
                np.testing.assert_array_equal(
                    np.from_dlpack(result["model/result"]),
                    values * np.arange(2, 6, dtype=np.float32) + 1,
                )
