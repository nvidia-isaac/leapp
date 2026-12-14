#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Registry of LEAPP custom operators.

Importing this package registers the custom ops it owns (``leapp::warp_runner``
and ``leapp_text::tokenize``) as an import side effect.
"""

from . import tokenizer_operator, warp_operator
from .registry import (
    has_data_dependent_outputs,
    prepare_and_validate,
    register_export_hooks,
    setup_onnx_runtimes,
    setup_torch_runtimes,
    setup_torch_runtimes_for_aoti_package,
)

__all__ = [
    "tokenizer_operator",
    "warp_operator",
    "has_data_dependent_outputs",
    "prepare_and_validate",
    "register_export_hooks",
    "setup_onnx_runtimes",
    "setup_torch_runtimes",
    "setup_torch_runtimes_for_aoti_package",
]
