# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Import one checksum-pinned, Python-free ORT backend archive as runtime data."""

def _onnx_backend(ctx):
    if len(ctx.attr.sha256) != 64:
        fail("Provide the native archive's SHA-256 from the release SHA256SUMS")
    ctx.download_and_extract(url = ctx.attr.urls, sha256 = ctx.attr.sha256)
    ctx.file("BUILD.bazel", '''filegroup(
    name = "runtime",
    srcs = glob(["lib/**", "share/**"]),
    visibility = ["//visibility:public"],
)
''')

leapp_onnx_backend = repository_rule(
    implementation = _onnx_backend,
    attrs = {
        "urls": attr.string_list(mandatory = True),
        "sha256": attr.string(mandatory = True),
    },
    doc = "Expose one pinned native ORT stack as @name//:runtime. NVIDIA dependencies remain external.",
)
