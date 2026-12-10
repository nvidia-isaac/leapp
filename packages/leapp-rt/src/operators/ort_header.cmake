# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The Warp adapter needs only the C API declarations at build time.
file(DOWNLOAD
    "https://raw.githubusercontent.com/microsoft/onnxruntime/v1.19.2/include/onnxruntime/core/session/onnxruntime_c_api.h"
    "${OUTPUT}/onnxruntime_c_api.h"
    EXPECTED_HASH SHA256=f4047359e0dbf2078fff0e88bfb806de3c2b8891a895ac0dffdc3dfcb8bb489b
    TLS_VERIFY ON)
