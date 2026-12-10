# Copyright 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture one Warp graph and export ONNX/PT2 bundles for plugin integration."""

import argparse
import json
from pathlib import Path

import torch
import warp as wp

from leapp.leapp_graph.custom_operator_registry.warp_operator.bundle import pack_bundle
from leapp.leapp_graph.custom_operator_registry.warp_operator.metadata import (
    build_runtime_metadata,
    encode_runtime_metadata,
)
from leapp.leapp_graph.datatypes.warp.warp_segment import WarpTensorRef


@wp.kernel
def transform(
    x: wp.array(dtype=wp.vec3),
    gain: wp.array(dtype=wp.int32),
    y: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    y[i] = x[i] * float(gain[i]) + wp.vec3(3.0)


class WarpModel(torch.nn.Module):
    def __init__(self, archive, metadata):
        super().__init__()
        self.register_buffer("archive", torch.tensor(list(archive), dtype=torch.uint8))
        self.metadata = metadata

    def forward(self, x, gain):
        return (
            torch.ops.leapp.warp_runner([x, gain], self.metadata, self.archive)[0] + 1
        )


class TokenizerWarpModel(WarpModel):
    def __init__(self, archive, metadata):
        super().__init__(archive, metadata)
        from tokenizers import Tokenizer, models, pre_tokenizers

        tokenizer = Tokenizer(
            models.WordLevel(
                {"[UNK]": 0, "unused": 1, "hello": 2, "world": 3}, unk_token="[UNK]"
            )
        )
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        self.configuration = tokenizer.to_str()

    def forward(self, x, text):
        from leapp.leapp_graph.datatypes.primitives.utf8 import unpack

        value = unpack(text)
        ids, _, _ = torch.ops.leapp_text.tokenize(
            value.data, value.lengths, self.configuration, False
        )
        gain = ids.sum().to(torch.int32).expand(4)
        return super().forward(x, gain)


def write_bundle(root, name, backend, model_path, mixed=False):
    def port(name, dtype, shape):
        return {"name": name, "dtype": dtype, "shape": shape, "type": "tensor"}

    second = (
        {**port("text", "uint8", [1, 32]), "kind": "string"}
        if mixed
        else port("gain", "int32", [4])
    )
    bundle = {
        "system information": {"leapp config version": "1.3"},
        "models": {
            "model": {
                "inputs": [port("x", "float32", [4, 3]), second],
                "outputs": [port("result", "float32", [4, 3])],
                "parameters": {"backend": backend, "model_path": str(model_path)},
            }
        },
        "pipeline": {
            "data_flow": {},
            "feedback_flow": {},
            "inputs": {"model": ["x", second["name"]]},
            "outputs": {"model": ["result"]},
            "configs": {},
        },
    }
    (root / f"{name}.yaml").write_text(json.dumps(bundle))


def generate(root, mixed=False):
    root.mkdir(parents=True, exist_ok=True)
    wp.init()
    x = wp.zeros(4, dtype=wp.vec3, device="cuda:0")
    gain = wp.zeros(4, dtype=wp.int32, device="cuda:0")
    y = wp.zeros_like(x)
    wp.load_module(device="cuda:0")
    with wp.ScopedCapture(device="cuda:0", apic=True) as capture:
        wp.launch(transform, dim=4, inputs=[x, gain], outputs=[y], device="cuda:0")
    wp.capture_save(
        capture.graph,
        str(root / "segment"),
        inputs={"x": x, "gain": gain},
        outputs={"y": y},
    )
    archive = pack_bundle(root / "segment.wrp")
    output = WarpTensorRef.from_value("y", y)
    metadata = encode_runtime_metadata(
        build_runtime_metadata(
            segment=None,
            input_refs=[
                WarpTensorRef.from_value("x", x),
                WarpTensorRef.from_value("gain", gain),
            ],
            output_refs=[output],
            output_shapes=[list(output.storage_shape)],
            output_dtypes=[output.storage_dtype],
            output_mask=[True],
        )
    )
    for device in ("cpu", "cuda"):
        args = (
            torch.zeros((4, 3), device=device),
            torch.ones(4, dtype=torch.int32, device=device),
        )
        model_type = TokenizerWarpModel if mixed else WarpModel
        if mixed:
            args = (args[0], torch.zeros((1, 32), dtype=torch.uint8, device=device))
        program = torch.export.export(model_type(archive, metadata).to(device), args)
        prefix = "tokenizer_warp" if mixed else "warp"
        name = f"{prefix}_pt2_{device}"
        torch.export.save(program, root / f"{name}.pt2")
        write_bundle(root, name, "pt2", f"{name}.pt2", mixed)
        if device == "cpu":
            torch.onnx.export(
                program,
                args,
                root / f"{prefix}.onnx",
                input_names=["x", "text" if mixed else "gain"],
                output_names=["result"],
                opset_version=18,
                dynamo=True,
                external_data=False,
            )
            write_bundle(root, f"{prefix}_onnx", "onnx", f"{prefix}.onnx", mixed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--with-tokenizer", action="store_true")
    args = parser.parse_args()
    generate(args.output)
    if args.with_tokenizer:
        generate(args.output, mixed=True)
