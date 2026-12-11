#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Write the leapp_rt Bazel module source archive to $1. The module compiles shared
# operator sources through symlinks that leave packages/leapp-rt, so a GitHub tag
# archive with strip_prefix would leave them dangling. Release this archive for
# applications using a Bzlmod archive_override.
set -euo pipefail
runtime_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../packages/leapp-rt" && pwd)
# Only the module's source files: no parent directories, ignored build outputs,
# or pre-existing environments.
git -C "$runtime_root" ls-files --cached --others --exclude-standard -z |
  tar -C "$runtime_root" --dereference --exclude=target --exclude=build --null -T - -czf "$1"
