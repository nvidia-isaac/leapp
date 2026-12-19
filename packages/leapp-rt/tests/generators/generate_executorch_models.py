# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Generate native ExecuTorch fixtures using the public exporter."""

import argparse
import hashlib
import json
from pathlib import Path

from executorch.exir import ExecutorchBackendConfig, to_edge
import leapp
import torch


class ExternalWeights(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("weight", torch.arange(2.0, 6.0))

    def forward(self, values):
        return (values * self.weight + 1,)


def generate_external_cpu(root):
    """Store real CPU weights in .ptd so native peers must load named data."""
    folder = root / "external_cpu"
    folder.mkdir(parents=True, exist_ok=True)
    program = to_edge(
        torch.export.export(ExternalWeights(), (torch.arange(4.0),))
    ).to_executorch(ExecutorchBackendConfig(external_constants=True))
    model = folder / "model.pte"
    model.write_bytes(program.buffer)
    program.write_tensor_data_to_file(str(folder))
    data = next(folder.glob("*.ptd"))
    description = {
        "system information": {"leapp config version": "1.5"},
        "models": {
            "model": {
                "inputs": [{"name": "values", "dtype": "float32", "shape": [4]}],
                "outputs": [{"name": "result", "dtype": "float32", "shape": [4]}],
                "parameters": {
                    "backend": "pte",
                    "model_path": model.name,
                    "sha256sum": hashlib.sha256(program.buffer).hexdigest(),
                    "data_path": data.name,
                    "data_sha256sum": hashlib.sha256(data.read_bytes()).hexdigest(),
                },
            }
        },
        "pipeline": {
            "data_flow": {},
            "feedback_flow": {},
            "inputs": {"model": ["values"]},
            "outputs": {"model": ["result"]},
        },
    }
    (folder / "external_cpu.yaml").write_text(json.dumps(description))


def generate_dynamic_cpu(root):
    leapp.start(name="dynamic_cpu", save_path=str(root))
    for offset in (0.0, 1.0):
        values = leapp.annotate.input_tensors(
            "model",
            leapp.TensorSemantics(
                "values", torch.arange(4.0) + offset, axes=[leapp.Axis(size=(2, 8))]
            ),
        )
        leapp.annotate.output_tensors(
            "model",
            {"double": values * 2, "plus": values + 1},
            export_with="executorch",
        )
    leapp.stop()
    leapp.compile_graph(visualize=False, validate=True, strict=True)


def generate(root, delegate, host_io=False):
    name = f"weighted_{'cpu' if delegate == 'xnnpack' else 'cuda'}"
    if host_io:
        name += "_host"
    device = "cpu" if delegate == "xnnpack" else "cuda:0"
    leapp.start(name=name, save_path=str(root))
    for offset in (0.0, 1.0):
        values = leapp.annotate.input_tensors(
            "model", {"values": torch.arange(4.0, device=device) + offset}
        )
        result = values * torch.arange(2.0, 6.0, device=device) + 1
        leapp.annotate.output_tensors(
            "model",
            {"result": result},
            export_with="executorch",
            backend_params={"delegate": delegate, "device_io": not host_io},
        )
    leapp.stop()
    leapp.compile_graph(visualize=False, validate=True, strict=True)
    if delegate == "xnnpack":
        generate_external_cpu(root)
        generate_dynamic_cpu(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--delegate", choices=("xnnpack", "cuda"), default="xnnpack")
    parser.add_argument("--host-io", action="store_true")
    arguments = parser.parse_args()
    generate(arguments.output, arguments.delegate, arguments.host_io)
