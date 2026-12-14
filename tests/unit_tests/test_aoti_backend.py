#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

from pathlib import Path
import tempfile

import pytest
import torch
import yaml

import leapp
from leapp.backends.aoti_backend import AotiExportBackend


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


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("alias", ["aoti", "aotinductor"])
def test_aoti_export_save_load_and_inference_manager_parity(device, alias):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    torch.manual_seed(0)
    model = _SimpleMlp().eval().to(device)
    sample = torch.randn(2, 4, device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        yaml_path = _export_aoti_bundle(
            tmpdir,
            f"mlp_{device}_{alias}",
            model,
            {"x": sample},
            export_with=alias,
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

        # InferenceManager roundtrip and numerical parity on fresh inputs.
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


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_aoti_multi_output_and_inductor_config_override(device):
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
            backend_params={"inductor_configs": {"max_autotune": False}},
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


def test_aoti_inductor_configs_merge():
    backend = AotiExportBackend(
        None,
        backend_params={"inductor_configs": {"max_autotune": True, "epilogue_fusion": False}},
    )
    configs = backend._inductor_configs()
    assert configs["max_autotune"] is True
    assert configs["epilogue_fusion"] is False
