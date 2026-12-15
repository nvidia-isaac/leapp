#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Native SDK producer. GPU profiles run in the matching CUDA devel image;
# compilation needs no GPU. No artifacts are published by this script.
set -euo pipefail
stack=${1:?Usage: runtime-onnx.sh cpu|cuda12|cuda13|jetpack6|jetpack7}
case "$stack" in cpu|cuda12|cuda13|jetpack6|jetpack7) ;; *) exit 2 ;; esac
work=${LEAPP_ONNX_WORK:-target/onnx-stacks/$stack}
mkdir -p "$work"
work=$(realpath "$work")
python3 -m venv "$work/tools"
python="$work/tools/bin/python"
"$python" -m pip install 'auditwheel==6.8.2' 'lief==1.0.0' 'PyYAML==6.0.3' 'packaging==26.0'
definition=bindings/python/python/lrt/onnx-stacks.json
if [[ "$stack" == cpu ]]; then
  "$python" - "$definition" "$work" <<'PY'
import hashlib, json, platform, sys, tarfile, urllib.request
from pathlib import Path

config = json.loads(Path(sys.argv[1]).read_text())
sdk = config["cpu_sdks"][platform.machine()]
root = Path(sys.argv[2])
archive = root / "sdk.tar.gz"
with urllib.request.urlopen(sdk["url"]) as response, archive.open("wb") as out:
    import shutil
    shutil.copyfileobj(response, out)
assert hashlib.file_digest(archive.open("rb"), "sha256").hexdigest() == sdk["sha256"]
with tarfile.open(archive) as source:
    source.extractall(root / "sdk", filter="data")
(root / "origin").write_text(sdk["url"] + "#sha256=" + sdk["sha256"])
PY
  sdk=("$work"/sdk/onnxruntime-*)
  "$python" packaging/onnx_backend.py --stack cpu --sdk "${sdk[0]}/lib" \
    --output "$work/artifacts" --origin "$(cat "$work/origin")" \
    --notice "${sdk[0]}/LICENSE" --notice "${sdk[0]}/ThirdPartyNotices.txt"
else
  "$python" - "$definition" "$stack" "$work" <<'PY'
import json, platform, sys
from pathlib import Path

definition = json.loads(Path(sys.argv[1]).read_text())
stack = definition["stacks"][sys.argv[2]]
if platform.machine() not in stack["architectures"]:
    raise SystemExit(f"Profile {sys.argv[2]} is unavailable for {platform.machine()}")
work = Path(sys.argv[3])
(work / "requirements.txt").write_text("\n".join(stack["requirements"]) + "\n")
(work / "ort-revision").write_text(stack.get("ort_revision", definition["ort_revision"]))
(work / "trt-revision").write_text(stack.get("tensorrt_headers_revision", ""))
PY
  if [[ "$stack" == cuda* ]]; then
    "$python" -m pip install --extra-index-url https://pypi.nvidia.com -r "$work/requirements.txt"
  fi
  if [[ ! -d "$work/source/.git" ]]; then
    git clone --filter=blob:none --no-checkout https://github.com/microsoft/onnxruntime.git "$work/source"
  fi
  git -C "$work/source" checkout "$(cat "$work/ort-revision")"
  git -C "$work/source" submodule update --init --recursive --depth 1
  if [[ "$stack" == cuda* ]]; then
    if [[ ! -d "$work/trt-headers/.git" ]]; then
      git clone --filter=blob:none --no-checkout https://github.com/NVIDIA/TensorRT.git "$work/trt-headers"
    fi
    git -C "$work/trt-headers" checkout "$(cat "$work/trt-revision")"
    git -C "$work/trt-headers" submodule update --init --depth 1 -- parsers/onnx
    "$python" - "$work" "$stack" <<'PY'
from importlib.metadata import distribution
from pathlib import Path
import sys

work = Path(sys.argv[1])
sdk = work / "tensorrt"
sdk.mkdir(exist_ok=True)
include = sdk / "include"
if include.is_symlink():
    include.unlink()
include.mkdir(exist_ok=True)
for header in [*(work / "trt-headers/include").glob("*.h"), work / "trt-headers/parsers/onnx/NvOnnxParser.h"]:
    target = include / header.name
    if not target.exists():
        target.symlink_to(header)
major = "12" if sys.argv[2] == "cuda12" else "13"
lib = sdk / "lib"
if lib.is_symlink():
    lib.unlink()
lib.mkdir(exist_ok=True)
for library in Path(distribution(f"tensorrt-cu{major}-libs").locate_file("tensorrt_libs")).glob("*.so.*"):
    for name in [library.name, library.name.split(".so.")[0] + ".so"]:
        if not (lib / name).exists():
            (lib / name).symlink_to(library)
name = f"nvidia-cudnn-cu{major}"
(work / "cudnn-root").write_text(str(distribution(name).locate_file("nvidia/cudnn")))
PY
    tensorrt_root="$work/tensorrt"
    cudnn_root=$(cat "$work/cudnn-root")
  else
    tensorrt_root=${TENSORRT_ROOT:-/usr}
    cudnn_root=${CUDNN_ROOT:-/usr}
  fi
  # CUDA libraries in the pip SDK must be visible to the native link step.
  library_path=$(find "$work/tools" -type d -name lib -path '*/site-packages/*' -print | paste -sd :)
  export LD_LIBRARY_PATH="$library_path:${LD_LIBRARY_PATH:-}"
  "$python" packaging/onnx_backend.py --stack "$stack" --source "$work/source" \
    --output "$work/artifacts" --origin "https://github.com/microsoft/onnxruntime/tree/$(cat "$work/ort-revision")" \
    --cuda-root "${CUDA_ROOT:-/usr/local/cuda}" --cudnn-root "$cudnn_root" --tensorrt-root "$tensorrt_root" \
    --notice "$work/source/LICENSE" --notice "$work/source/ThirdPartyNotices.txt" \
    --jobs "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
fi
