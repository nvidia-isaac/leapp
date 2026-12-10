#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

# Run inside the ONNX job's clean GPU consumer after installing the PR artifacts.
case "${1:-}" in
    pip)
        export PATH="/app/bin:$PATH"
        launch=()
        helper=leapp-install-onnx-tensorrt
        ;;
    pixi)
        launch=(pixi run --locked --manifest-path /app/pixi.toml --)
        helper=leapp-install-onnx-tensorrt-native
        ;;
    *) echo "Usage: $0 pip|pixi" >&2; exit 2 ;;
esac

cache=$(mktemp -d)
title="ORT TensorRT installer ($1)"
echo "::group::$title"
trap 'rm -rf -- "$cache"; echo "::endgroup::"' EXIT
trap 'echo "::error title=$title::Installer check failed while running $helper or verifying inference."' ERR
"${launch[@]}" "$helper"
# Start a fresh interpreter with the hooks and drop the previous audit's CuPy SDK override.
"${launch[@]}" env -u CUDA_PATH python /tests/check_onnx_tensorrt.py --managed-install \
    --fixtures "${LEAPP_TRITON_FIXTURES:?}" --cache "$cache"
