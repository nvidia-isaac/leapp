# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ONNX lowering for the native tokenizer custom operator."""

from onnxscript import INT64, UINT8

from . import ONNX_DOMAIN, ONNX_OP_TYPE


def onnx_translation(
    data: UINT8, lengths: INT64, configuration: str, special: bool = True
):
    from onnx.defs import OpSchema
    from onnxscript.values import Op, Opset

    schema = OpSchema(
        ONNX_OP_TYPE,
        ONNX_DOMAIN,
        1,
        inputs=[
            OpSchema.FormalParameter("data", "tensor(uint8)"),
            OpSchema.FormalParameter("lengths", "tensor(int64)"),
        ],
        outputs=[
            OpSchema.FormalParameter(name, "tensor(int64)")
            for name in ("ids", "mask", "types")
        ],
        attributes=[
            OpSchema.Attribute("tokenizer_json", OpSchema.AttrType.STRING),
            OpSchema.Attribute("add_special_tokens", OpSchema.AttrType.INT),
        ],
    )
    op = Op(Opset(ONNX_DOMAIN, 1), ONNX_OP_TYPE, schema)
    return op(
        data, lengths, tokenizer_json=configuration, add_special_tokens=int(special)
    )
