#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""ONNX dynamo lowering for ``leapp::warp_runner``."""

from __future__ import annotations

from leapp.utils.logging import _get_logger

from ..registry import register_onnx_translation
from .metadata import decode_runtime_metadata, output_dtypes, output_shapes
from .schema import (
    QUALIFIED_NAME,
    ONNX_WRP_DOMAIN,
    ONNX_WRP_OPSET,
    ONNX_WRP_OP_TYPE,
    get_op,
    _resolve_dtype,
)


def lower_warp_runner_to_onnx(
    inputs,
    runtime_metadata,
    bundle,
):
    """Lower ``leapp.warp_runner`` to ``com.nvidia.warp::WrpRunner`` during ONNX export."""
    from onnxscript import ir
    from torch.onnx._internal.exporter import _core, _tensors

    tracer = _core.current_tracer
    if tracer is None:
        _get_logger().fatal(
            f"Cannot lower {QUALIFIED_NAME}: ONNX export tracer is not active.",
            error_type=RuntimeError,
        )

    metadata = decode_runtime_metadata(runtime_metadata)
    shape_lists = output_shapes(metadata)
    dtype_lists = output_dtypes(metadata)
    if len(shape_lists) != len(dtype_lists):
        _get_logger().fatal(
            f"{QUALIFIED_NAME}: runtime_metadata output shapes ({len(shape_lists)}) "
            f"and dtypes ({len(dtype_lists)}) must have equal length",
            error_type=ValueError,
        )

    data_inputs = list(inputs)
    dtypes = [_resolve_dtype(name) for name in dtype_lists]
    shapes = [tuple(int(dim) for dim in shape) for shape in shape_lists]

    attrs = {
        "runtime_metadata": runtime_metadata,
    }

    wrp_inputs = [*data_inputs, bundle]

    outputs = [_tensors.SymbolicTensor(tracer.opset) for _ in range(len(shapes))]
    for output, shape, dtype in zip(outputs, shapes, dtypes):
        output.dtype = _core._TORCH_DTYPE_TO_ONNX[dtype]
        output.shape = ir.Shape(shape)

    node = ir.Node(
        ONNX_WRP_DOMAIN,
        ONNX_WRP_OP_TYPE,
        inputs=wrp_inputs,
        attributes=ir.convenience.convert_attributes(attrs),
        outputs=outputs,
        version=ONNX_WRP_OPSET,
    )
    tracer.nodes.append(node)

    return outputs


def register_onnx_lowering() -> None:
    """Register the Warp segment ONNX lowering globally for dynamo export."""
    register_onnx_translation(get_op().default, lower_warp_runner_to_onnx)
    _get_logger().debug(
        f"Registered global ONNX lowering for {QUALIFIED_NAME} -> "
        f"{ONNX_WRP_DOMAIN}::{ONNX_WRP_OP_TYPE}"
    )
