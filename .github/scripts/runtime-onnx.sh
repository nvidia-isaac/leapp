#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Package the native ORT libraries in Triton's install layer. The public ARM64
# server ZIP for this release is missing the TensorRT provider.
set -euo pipefail
export LC_ALL=C
output=${1:?Usage: runtime-onnx.sh OUTPUT_DIR [x86_64|aarch64]}
arch=${2:-$(uname -m)}
root=$(cd "$(dirname "$0")/../../packages/leapp-rt" && pwd)
version=$(python3 -c 'import sys,tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["package"]["version"])' "$root/Cargo.toml")

# nvcr.io/nvidia/tritonserver:26.09-py3, COPY build/install tritonserver
case "$arch" in
  x86_64)
    image=1f08352ff9318894ca24bb36a532ad450b1289f7a6aeb163ae752a446c400fe6
    layer=298aee4d2588d7bc9fcfbb9c3e7c6a363f306af3f908465cfe627fc1bde0ec1f
    machine="Advanced Micro Devices X86-64"
    ;;
  aarch64)
    image=6b8d409e272f4fb78dbfff0982ddefc8efe39411adb8b029756922e0f72d1447
    layer=951eec5045bda604b5cc18e52a9aa83f31b99db29914662e2d559fc13524731b
    machine=AArch64
    ;;
  *) echo "Unsupported ORT architecture: $arch" >&2; exit 1 ;;
esac

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
blob=${TRITON_LAYER:-$work/triton.tar.gz}
if [[ -z "${TRITON_LAYER:-}" ]]; then
  token=$(curl -fsSL --retry 3 'https://nvcr.io/proxy_auth?scope=repository:nvidia/tritonserver:pull&service=nvcr.io' | jq -er .token)
  curl -fsSL --retry 3 -H "Authorization: Bearer $token" \
    "https://nvcr.io/v2/nvidia/tritonserver/blobs/sha256:$layer" -o "$blob"
fi
echo "$layer  $blob" | sha256sum -c -

sdk=opt/tritonserver/backends/onnxruntime
tar -xzf "$blob" --no-same-owner -C "$work" opt/tritonserver/LICENSE \
  "$sdk"/{LICENSE,libonnxruntime.so,libonnxruntime.so.1,libonnxruntime.so.1.30.0,libonnxruntime_providers_{shared,cuda,tensorrt}.so}
lib="$work/package/lib/leapp/native-backends/onnxruntime"
notices="$work/package/share/licenses/leapp-rt-onnx"
mkdir -p "$lib" "$notices" "$output"
mv "$work/$sdk"/libonnxruntime*.so* "$lib/"
mv "$work/$sdk/LICENSE" "$notices/LICENSE-ONNXRUNTIME"
mv "$work/opt/tritonserver/LICENSE" "$notices/LICENSE-TRITON"
curl -fsSL --retry 3 https://raw.githubusercontent.com/microsoft/onnxruntime/v1.30.0/ThirdPartyNotices.txt \
  -o "$notices/ThirdPartyNotices.txt"
echo "143764b952fdb1a7c69ce653bfba74a7744d6a8a573bfb73e235fba356c83de3  $notices/ThirdPartyNotices.txt" | sha256sum -c -

# Check the actual ELF dependencies, including on CPU-only release runners.
[[ "$lib/libonnxruntime.so.1.30.0" -ef "$lib/libonnxruntime.so" ]]
for file in "$lib"/*.so; do
  readelf -h "$file" | grep -F "$machine" >/dev/null
  needed=$(readelf -d "$file" | sed -n 's/.*(NEEDED).*\[\(.*\)\].*/\1/p')
  if grep -Eq '^(libpython|libtriton|libnvinfer.*\.so\.10$|libnvonnxparser\.so\.10$)' <<<"$needed"; then
    echo "Unexpected dependency in $file: $needed" >&2
    exit 1
  fi
  case "$file" in
    *_cuda.so) required=(libcudart.so.13 libcublas.so.13 libcublasLt.so.13) ;;
    *_tensorrt.so) required=(libcudart.so.13 libnvinfer.so.11 libnvonnxparser.so.11 libcudnn.so.9) ;;
    *) continue ;;
  esac
  for dependency in "${required[@]}"; do
    grep -Fxq "$dependency" <<<"$needed" || { echo "Missing $dependency in $file" >&2; exit 1; }
  done
done

cat > "$notices/SOURCE" <<EOF
nvcr.io/nvidia/tritonserver:26.09-py3@sha256:$image
$arch layer sha256:$layer
$sdk (ONNX Runtime 1.30.0)
External dependencies: NVIDIA driver, CUDA 13 with cuBLAS, cuDNN 9,
TensorRT 11 (built against 11.3) with plugins and ONNX parser.
EOF
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner \
  -C "$work/package" -czf "$output/leapp-rt-onnx-cuda13-$version-$arch.tar.gz" lib share
