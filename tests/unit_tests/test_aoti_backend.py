#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

from pathlib import Path
import tempfile
from types import SimpleNamespace

import pytest
import torch
import yaml

import leapp
from leapp.backends.aoti_backend import (
    AotiExportBackend,
    _AotiCallable,
    _InputSpec,
)
from leapp.leapp_graph.leapp_node import LeappNode


class _SimpleMlp(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(4, 8)
        self.fc2 = torch.nn.Linear(8, 3)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


class _MultiOutputModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 3)

    def forward(self, x, y):
        h = self.proj(x)
        return h + y, h - y


def _export_aoti_bundle(
    tmpdir: str,
    name: str,
    model: torch.nn.Module,
    inputs: dict[str, torch.Tensor],
    *,
    export_with: str = "aoti",
    backend_params: dict | None = None,
) -> Path:
    leapp.start(name, save_path=tmpdir)
    try:
        annotated = leapp.annotate.input_tensors("policy", inputs)
        if len(inputs) == 1:
            out = model(annotated)
            outputs = {"out": out}
        else:
            out0, out1 = model(*annotated)
            outputs = {"sum": out0, "diff": out1}
        leapp.annotate.output_tensors(
            "policy",
            outputs,
            export_with=export_with,
            backend_params=backend_params,
        )
    finally:
        leapp.stop()
    leapp.compile_graph(visualize=False, validate=True, strict=True)
    return Path(tmpdir) / name / f"{name}.yaml"


@pytest.mark.parametrize("alias", ["aoti", "aotinductor"])
def test_aoti_backend_alias_normalization(alias):
    node = LeappNode("policy")
    node.setup_backend(alias, None)
    assert node.backend == "aoti"
    assert isinstance(node.export_backend, AotiExportBackend)
    assert node.get_backend() == "aoti"


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_aoti_export_save_load_and_inference_manager_parity(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    torch.manual_seed(0)
    model = _SimpleMlp().eval().to(device)
    sample = torch.randn(2, 4, device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        yaml_path = _export_aoti_bundle(
            tmpdir,
            f"mlp_{device}",
            model,
            {"x": sample},
        )
        bundle = yaml.safe_load(yaml_path.read_text())
        params = bundle["models"]["policy"]["parameters"]

        assert params["backend"] == "aoti"
        assert params["torch_version"] == str(torch.__version__)
        assert params["device"] == device
        if device == "cuda":
            major, minor = torch.cuda.get_device_capability()
            assert params["cuda_arch"] == f"sm_{major}{minor}"
        else:
            assert "cuda_arch" not in params

        model_path = yaml_path.parent / params["model_path"]
        assert model_path.is_file()
        assert model_path.suffix == ".pt2"

        # Direct backend load + SHA256 verification.
        backend = AotiExportBackend(None, params)
        with pytest.raises(ValueError, match="SHA256 checksum mismatch"):
            backend.load(str(model_path), "0" * 64)

        backend.load(str(model_path), params["sha256sum"])
        assert backend.runtime_device == device

        # InferenceManager roundtrip, validation, and numerical parity.
        manager = leapp.InferenceManager(str(yaml_path))
        assert manager.nodes["policy"].device == device
        for seed in (1, 2):
            torch.manual_seed(seed)
            fresh = torch.randn(2, 4, device=device)
            with torch.inference_mode():
                expected = model(fresh)
            direct_actual = backend.compiled_model(fresh)
            manager_actual = manager.run_policy({"policy/x": fresh})["policy/out"]
            torch.testing.assert_close(direct_actual, expected, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(manager_actual, expected, rtol=1e-4, atol=1e-5)

        # Static inputs are validated against declared dtype, shape, and contiguity.
        with pytest.raises(ValueError, match="expected dtype"):
            manager.run_policy(
                {"policy/x": torch.randn(2, 4, dtype=torch.float64, device=device)}
            )
        with pytest.raises(ValueError, match="expected shape"):
            manager.run_policy({"policy/x": torch.randn(3, 4, device=device)})
        non_contig = torch.randn(4, 2, device=device).t()
        assert not non_contig.is_contiguous()
        with pytest.raises(ValueError, match="contiguous"):
            manager.run_policy({"policy/x": non_contig})


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_aoti_multi_output_roundtrip(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    torch.manual_seed(7)
    model = _MultiOutputModule().eval().to(device)
    x = torch.randn(2, 4, device=device)
    y = torch.randn(2, 3, device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        yaml_path = _export_aoti_bundle(
            tmpdir,
            f"multi_{device}",
            model,
            {"x": x, "y": y},
        )
        manager = leapp.InferenceManager(str(yaml_path))
        fresh_x = torch.randn(2, 4, device=device)
        fresh_y = torch.randn(2, 3, device=device)
        actual = manager.run_policy({"policy/x": fresh_x, "policy/y": fresh_y})
        with torch.inference_mode():
            exp_sum, exp_diff = model(fresh_x, fresh_y)
        torch.testing.assert_close(actual["policy/sum"], exp_sum, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(
            actual["policy/diff"], exp_diff, rtol=1e-4, atol=1e-5
        )


def test_aoti_save_loads_compiled_runner_and_propagates_inductor_configs(monkeypatch):
    captured: dict[str, object] = {}
    original_compile = torch._inductor.aoti_compile_and_package

    def _recording_compile(exported_program, *, package_path, inductor_configs):
        captured["inductor_configs"] = dict(inductor_configs)
        return original_compile(
            exported_program,
            package_path=package_path,
            inductor_configs=inductor_configs,
        )

    monkeypatch.setattr(torch._inductor, "aoti_compile_and_package", _recording_compile)

    model = _SimpleMlp().eval()
    sample = torch.randn(2, 4)
    node_ctx = SimpleNamespace(
        name="policy",
        inputs=[
            SimpleNamespace(
                name_str="x",
                dtype="float32",
                shape=(2, 4),
                value=sample,
                semantics=None,
            )
        ],
    )
    backend = AotiExportBackend(
        node_ctx,
        backend_params={
            "inductor_configs": {"max_autotune": False, "epilogue_fusion": False}
        },
    )
    backend.compile(model)
    assert not isinstance(backend.compiled_model, _AotiCallable)

    with tempfile.TemporaryDirectory() as tmpdir:
        backend.save(tmpdir)

    assert captured["inductor_configs"] == {
        "max_autotune": False,
        "epilogue_fusion": False,
    }
    assert isinstance(backend.compiled_model, _AotiCallable)
    with torch.inference_mode():
        expected = model(sample)
    torch.testing.assert_close(backend.compiled_model(sample), expected)


def test_aoti_callable_validates_inputs():
    seen = []

    def _fake_runner(*args):
        seen.append(args)
        return [args[0] * 2]

    specs = (
        _InputSpec(name="x", dtype=torch.float32, shape=(-1, 4)),
        _InputSpec(name="y", dtype=torch.int64, shape=(None, 3)),
    )
    adapter = _AotiCallable(_fake_runner, device="cpu", input_specs=specs)

    x = torch.randn(5, 4, dtype=torch.float32)
    y = torch.zeros(2, 3, dtype=torch.int64)
    out = adapter(x, y)
    assert isinstance(out, tuple)
    assert len(seen) == 1

    with pytest.raises(ValueError, match="Expected 2 inputs"):
        adapter(x)
    with pytest.raises(TypeError, match="expected a torch.Tensor"):
        adapter([1.0, 2.0], y)
    with pytest.raises(ValueError, match="expected dtype"):
        adapter(x.to(torch.float64), y)
    with pytest.raises(ValueError, match="expected shape"):
        adapter(torch.randn(5, 5, dtype=torch.float32), y)
    with pytest.raises(ValueError, match="expected shape"):
        adapter(torch.randn(5, 4, 1, dtype=torch.float32), y)
    with pytest.raises(ValueError, match="contiguous"):
        adapter(torch.randn(4, 5, dtype=torch.float32).t(), y)
    if torch.cuda.is_available():
        with pytest.raises(ValueError, match="expected tensor on cpu"):
            adapter(x.cuda(), y)


def test_aoti_rejects_mixed_devices():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    node_ctx = SimpleNamespace(
        name="mixed",
        inputs=[
            SimpleNamespace(value=torch.randn(2, 4, device="cpu")),
            SimpleNamespace(value=torch.randn(2, 4, device="cuda")),
        ],
    )
    backend = AotiExportBackend(node_ctx)
    with pytest.raises(ValueError, match="mixed devices"):
        backend.get_backend_metadata()
