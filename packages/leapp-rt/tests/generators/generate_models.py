# Copyright 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate small ONNX bundles for the native integration tests."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def port(name, shape, dtype="float32"):
    return {"name": name, "dtype": dtype, "shape": shape, "type": "tensor"}


def save_model(
    root, name, inputs, outputs, nodes, initializers=(), external=False, opsets=()
):
    def value(spec):
        shape = [None if dim == -1 else dim for dim in spec["shape"]]
        return helper.make_tensor_value_info(
            spec["name"],
            helper.np_dtype_to_tensor_dtype(np.dtype(spec["dtype"])),
            shape,
        )

    graph = helper.make_graph(
        nodes,
        name,
        list(map(value, inputs)),
        list(map(value, outputs)),
        list(initializers),
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 18), *opsets], ir_version=10
    )
    directory = root / name
    directory.mkdir(exist_ok=True)
    # External data serialization appends; discard the previous fixture first.
    (directory / "weights.bin").unlink(missing_ok=True)
    path = directory / "model.onnx"
    onnx.save_model(
        model,
        path,
        save_as_external_data=external,
        all_tensors_to_one_file=True,
        location="weights.bin",
        size_threshold=0,
    )
    onnx.checker.check_model(path)
    return {
        "inputs": inputs,
        "outputs": outputs,
        "parameters": {"backend": "onnx", "model_path": f"{name}/model.onnx"},
    }


def generate(root):
    root.mkdir(parents=True, exist_ok=True)
    preprocess = save_model(
        root,
        "preprocess",
        [port("observation", [4])],
        [port("features", [4])],
        [helper.make_node("Add", ["observation", "one"], ["features"])],
        [numpy_helper.from_array(np.ones(4, dtype=np.float32), "one")],
    )
    policy = save_model(
        root,
        "policy",
        [port("features", [4]), port("bias", [4])],
        [port("action", [4]), port("echo", [4])],
        [
            helper.make_node("Mul", ["features", "scale"], ["scaled"]),
            helper.make_node("Add", ["scaled", "bias"], ["action"]),
            helper.make_node("Sub", ["features", "bias"], ["echo"]),
        ],
        [numpy_helper.from_array(np.array([2, 3, 4, 5], dtype=np.float32), "scale")],
        external=True,
    )
    bundle = {
        "models": {"policy": policy, "preprocess": preprocess},
        "pipeline": {
            "data_flow": {
                "preprocess/features": ["policy/features"],
                "policy/echo": [],
            },
            "feedback_flow": {},
            "inputs": {"preprocess": ["observation"], "policy": ["bias"]},
            "outputs": {"policy": ["action"]},
            "configs": {},
        },
    }

    def write(name, data):
        data["system information"] = {"leapp config version": "1.3"}
        (root / f"{name}.yaml").write_text(json.dumps(data, indent=2) + "\n")

    # With capacity 24 the low byte holds the entire packed length.
    tokenizer = save_model(
        root,
        "tokenizer",
        [{**port("text", [1, 32], "uint8"), "kind": "string"}],
        [port("ids", [1, -1], "int64")],
        [
            helper.make_node("Split", ["text", "sizes"], ["header", "data"], axis=1),
            helper.make_node("Gather", ["header", "zero"], ["low_byte"], axis=1),
            helper.make_node(
                "Cast", ["low_byte"], ["lengths"], to=onnx.TensorProto.INT64
            ),
            helper.make_node(
                "HfTokenizerUtf8",
                ["data", "lengths"],
                ["ids", "mask", "types"],
                domain="com.leapp.text",
                add_special_tokens=0,
                tokenizer_json=json.dumps(
                    {
                        "model": {
                            "type": "WordLevel",
                            "unk_token": "[UNK]",
                            "vocab": {"[UNK]": 0, "hello": 1, "世界": 2},
                        },
                        "pre_tokenizer": {"type": "Whitespace"},
                    }
                ),
            ),
        ],
        [
            numpy_helper.from_array(np.array([8, 24], dtype=np.int64), "sizes"),
            numpy_helper.from_array(np.array(0, dtype=np.int64), "zero"),
        ],
        opsets=[helper.make_opsetid("com.leapp.text", 1)],
    )
    write(
        "tokenizer",
        {
            "models": {"tokenizer": tokenizer},
            "pipeline": {
                "data_flow": {},
                "feedback_flow": {},
                "inputs": {"tokenizer": ["text"]},
                "outputs": {"tokenizer": ["ids"]},
                "configs": {},
            },
        },
    )
    write("policy", bundle)
    defaults = copy.deepcopy(bundle)
    del defaults["pipeline"]["inputs"]["policy"]
    write("defaults", defaults)
    accumulator = save_model(
        root,
        "accumulator",
        [port("observation", [4]), port("state", [4])],
        [port("next", [4])],
        [helper.make_node("Add", ["observation", "state"], ["next"])],
    )
    save_model(
        root,
        "dynamic_accumulator",
        [port("observation", [-1]), port("state", [-1])],
        [port("next", [-1])],
        [helper.make_node("Add", ["observation", "state"], ["next"])],
    )
    write(
        "feedback",
        {
            "models": {"accumulator": accumulator},
            "pipeline": {
                "data_flow": {},
                "feedback_flow": {"accumulator/next": ["accumulator/state"]},
                "inputs": {"accumulator": ["observation"]},
                "outputs": {"accumulator": ["next"]},
                "configs": {},
            },
        },
    )
    save_model(root, "passthrough", [port("input", [-1])], [port("input", [-1])], [])
    reshape = save_model(
        root,
        "reshape",
        [port("input", [-1])],
        [port("output", [-1, 2])],
        [helper.make_node("Reshape", ["input", "shape"], ["output"])],
        [numpy_helper.from_array(np.array([-1, 2], dtype=np.int64), "shape")],
    )
    write(
        "reshape",
        {
            "models": {"reshape": reshape},
            "pipeline": {
                "data_flow": {},
                "feedback_flow": {},
                "inputs": {"reshape": ["input"]},
                "outputs": {"reshape": ["output"]},
                "configs": {},
            },
        },
    )
    sliced = save_model(
        root,
        "slice",
        [port("data", [4]), port("start", [1], "int64"), port("end", [1], "int64")],
        [port("output", [2])],
        [helper.make_node("Slice", ["data", "start", "end"], ["output"])],
    )
    write(
        "slice",
        {
            "models": {"slice": sliced},
            "pipeline": {
                "data_flow": {},
                "feedback_flow": {},
                "inputs": {"slice": ["data", "start", "end"]},
                "outputs": {"slice": ["output"]},
                "configs": {},
            },
        },
    )
    for name, shape in [("named_ports", [4]), ("named_ports_dynamic", [-1])]:
        model = save_model(
            root,
            name,
            [port("left", shape), port("right", shape)],
            [port("difference", shape), port("sum", shape)],
            [
                helper.make_node("Sub", ["left", "right"], ["difference"]),
                helper.make_node("Add", ["left", "right"], ["sum"]),
            ],
        )
        write(
            name,
            {
                "models": {"arithmetic": model},
                "pipeline": {
                    "data_flow": {},
                    "feedback_flow": {},
                    "inputs": {"arithmetic": ["left", "right"]},
                    "outputs": {"arithmetic": ["difference", "sum"]},
                    "configs": {},
                },
            },
        )
    for name, spec in [
        ("scalar", port("input", [])),
        ("dynamic", port("input", [-1])),
        ("empty", port("input", [0])),
        ("text", {**port("input", [1, 13], "uint8"), "kind": "string"}),
    ]:
        model = save_model(
            root,
            name,
            [spec],
            [port("output", spec["shape"], spec["dtype"])],
            [helper.make_node("Identity", ["input"], ["output"])],
        )
        write(
            name,
            {
                "models": {name: model},
                "pipeline": {
                    "data_flow": {},
                    "feedback_flow": {},
                    "inputs": {name: ["input"]},
                    "outputs": {name: ["output"]},
                    "configs": {},
                },
            },
        )

    # Mixed provider output placement: arithmetic on CUDA, initializer on CPU.
    for name, shape in [("mixed_outputs", [4]), ("mixed_outputs_dynamic", [-1])]:
        model = save_model(
            root,
            name,
            [port("input", shape), port("state", [1])],
            [port("output", shape), port("constant", [1])],
            [helper.make_node("Add", ["input", "one"], ["output"])],
            [
                numpy_helper.from_array(np.array([1], dtype=np.float32), "one"),
                numpy_helper.from_array(np.array([2], dtype=np.float32), "constant"),
            ],
        )
        write(
            name,
            {
                "models": {name: model},
                "pipeline": {
                    "data_flow": {},
                    "feedback_flow": {f"{name}/constant": [f"{name}/state"]},
                    "inputs": {name: ["input"]},
                    "outputs": {name: ["output", "constant"]},
                    "configs": {},
                },
            },
        )

    # Exercise cuDNN in isolated CUDA deployments, beyond elementwise kernels.
    convolution = save_model(
        root,
        "convolution",
        [port("input", [1, 1, 4, 4])],
        [port("output", [1, 1, 3, 3])],
        [helper.make_node("Conv", ["input", "weight"], ["output"])],
        [numpy_helper.from_array(np.ones((1, 1, 2, 2), dtype=np.float32), "weight")],
    )
    write(
        "convolution",
        {
            "models": {"convolution": convolution},
            "pipeline": {
                "data_flow": {},
                "feedback_flow": {},
                "inputs": {"convolution": ["input"]},
                "outputs": {"convolution": ["output"]},
                "configs": {},
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    generate(parser.parse_args().output)
