# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Op identity for ``leapp_text::tokenize``."""

QUALIFIED_NAME = "leapp_text::tokenize"
SCHEMA = (
    "(Tensor data, Tensor lengths, str configuration, bool special=True) "
    "-> (Tensor, Tensor, Tensor)"
)

ONNX_DOMAIN = "com.leapp.text"
ONNX_OP_TYPE = "HfTokenizerUtf8"
