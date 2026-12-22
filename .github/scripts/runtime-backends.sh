#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Run inside the pinned Triton SDK image, from packages/leapp-rt.
set -euo pipefail
backend=$1
engines=(native triton)
work=target/backend-ci
unset PYTHONPATH
git config --global --add safe.directory "$(realpath ../..)"

apt-get update
apt-get install -y --no-install-recommends nlohmann-json3-dev
pixi install --locked
pixi run --locked python -m venv "$work/sdk"
python="$PWD/$work/sdk/bin/python"
"$python" -m pip install --report "$work/fixtures-sdk.json" onnx==1.19.0

export TRITON_ROOT=/opt/tritonserver CUDA_ROOT=/usr/local/cuda TENSORRT_ROOT=/usr
export LD_LIBRARY_PATH="$PWD/.pixi/envs/default/lib:/opt/tritonserver/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
# Generators reuse bundle names, so each fixture family has its own directory.
case "$backend" in
  onnx)
    export LD_LIBRARY_PATH="/opt/tritonserver/backends/onnxruntime:$LD_LIBRARY_PATH"
    "$python" tests/generators/generate_models.py --output "$work/fixtures/onnx"
    ;;
  torchscript|wheel-plugins)
    "$python" -m pip install --report "$work/torch-sdk.json" \
      --index-url https://download.pytorch.org/whl/cu132 'torch==2.15.0+cu132'
    export TORCH_ROOT
    TORCH_ROOT=$("$python" -c 'import torch; print(torch.__path__[0])')
    # Discover the compiler in the toolkit; link and stage PyTorch's runtime.
    export CUDAToolkit_ROOT="$CUDA_ROOT"
    export CUDA_ROOT="$TORCH_ROOT/../nvidia/cu13"
    ln -sf libcudart.so.13 "$CUDA_ROOT/lib/libcudart.so"
    export LD_LIBRARY_PATH="$TORCH_ROOT/lib:$CUDA_ROOT/lib:$LD_LIBRARY_PATH"
    "$python" tests/generators/generate_models.py --output "$work/fixtures/onnx"
    "$python" tests/generators/generate_torchscript_models.py --output "$work/fixtures/torchscript"
    export PYTORCH_SOURCE="$PWD/$work/pytorch"
    git clone --depth 1 --filter=blob:none --sparse --branch v2.15.0 \
      https://github.com/pytorch/pytorch.git "$PYTORCH_SOURCE"
    git -C "$PYTORCH_SOURCE" sparse-checkout set --skip-checks torch/nativert \
      torch/csrc/inductor/aoti_torch third_party/nlohmann third_party/concurrentqueue
    git -C "$PYTORCH_SOURCE" submodule update --init --depth 1 -- third_party/nlohmann
    "$python" tests/generators/generate_pt2_models.py --output "$work/fixtures/pt2"
    ;;
  tensorrt)
    "$python" tests/generators/generate_tensorrt_models.py --output "$work/fixtures/tensorrt" \
      --trtexec /usr/src/tensorrt/bin/trtexec
    ;;
  *) exit 2 ;;
esac

# Keep immutable origins for the SDK image and additional wheels in provenance.
sdk_origin=$("$python" - <<'PY'
import json, os
from pathlib import Path

origins = [os.environ["SDK_IMAGE"]]
if source := os.environ.get("PYTORCH_SOURCE"):
    import subprocess

    revision = subprocess.check_output(
        ["git", "-C", source, "rev-parse", "HEAD"], text=True
    ).strip()
    origins.append(f"https://github.com/pytorch/pytorch/tree/{revision}")
for report in Path("target/backend-ci").glob("*-sdk.json"):
    for item in json.loads(report.read_text())["install"]:
        artifact = item["download_info"]
        origins.append(artifact["url"] + "#sha256=" + artifact["archive_info"]["hashes"]["sha256"])
print(";".join(origins))
PY
)
if [[ "$backend" != wheel-plugins ]]; then
  pixi run --locked build-runtime --output "$work/packages" --glibc 2.39 \
    --backends "$backend" --engines "${engines[@]}" --cuda --sdk-origin "$sdk_origin"
  pixi run --locked package-runtime --input "$work/packages"
fi

# Reuse the SDK and core artifact to verify native pip extras independently.
# The ONNX extras install PyPI's ONNX Runtime, so ONNX has no backend wheel.
mkdir -p "$work/pip-packages/backend-wheels"
if [[ "$backend" != onnx ]]; then
  pip_backends=("$backend")
  pip_sdk=()
  pip_origin=$sdk_origin
  case "$backend" in
    torchscript) pip_backends+=(nativert) ;;
    wheel-plugins) pip_backends=(torchscript nativert tensorrt) ;;
  esac
  if [[ "$backend" == tensorrt || "$backend" == wheel-plugins ]]; then
    # Pip extras use the TensorRT release of the conda-forge packages, not the
    # SDK image's: build the plugin against conda-forge's TensorRT and give the
    # pip check engines built by the same release.
    tensorrt_release=11.5.0.63
    platform=linux-64
    if [[ "$(uname -m)" == aarch64 ]]; then platform=linux-aarch64; fi
    tensorrt_sdk="$PWD/$work/tensorrt-sdk"
    mkdir -p "$tensorrt_sdk"
    cat > "$tensorrt_sdk/pixi.toml" <<EOF
[workspace]
name = "tensorrt-sdk"
channels = ["conda-forge"]
platforms = [{ name = "$platform-cuda", platform = "$platform", cuda = "13.0", glibc = "2.39" }]

[dependencies]
libnvinfer-devel = "==$tensorrt_release"
libnvinfer-plugin-devel = "==$tensorrt_release"
tensorrt-tools = "==$tensorrt_release"
cuda-version = "13.*"
EOF
    # Hosted release runners have no GPU, so pixi cannot detect __cuda; the
    # SDK is only linked against here, so declare the CUDA it targets.
    CONDA_OVERRIDE_CUDA=13.0 pixi install --manifest-path "$tensorrt_sdk/pixi.toml"
    tensorrt_root="$tensorrt_sdk/.pixi/envs/default"
    pip_sdk=(env TENSORRT_ROOT="$tensorrt_root")
    pip_origin+=";$(pixi list --manifest-path "$tensorrt_sdk/pixi.toml" --json | "$python" -c '
import json, sys

packages = json.load(sys.stdin)
print(";".join(p["url"] + "#sha256=" + p["sha256"] for p in packages
               if p["name"].startswith(("libnvinfer", "libnvonnxparser"))))')"
    # trtexec needs a GPU. Release wheels build on GitHub-hosted runners without
    # one, and only the disabled GPU check used these engines.
    if [[ "$backend" != wheel-plugins ]] || nvidia-smi -L >/dev/null 2>&1; then
      # Keep the SDK image's TensorRT 10 and CUDA libraries away from trtexec.
      env -u LD_LIBRARY_PATH "$python" tests/generators/generate_tensorrt_models.py \
        --output "$work/fixtures/tensorrt-pip" --trtexec "$tensorrt_root/bin/trtexec"
      # Engines load only with the release that built them, while the extra
      # accepts any newer TensorRT 11; the pip check installs this release.
      echo "tensorrt-cu13-libs==$tensorrt_release" > "$work/fixtures/tensorrt-pip/constraints.txt"
    fi
  fi
  "${pip_sdk[@]}" pixi run --locked build-runtime --output "$work/pip-packages" --glibc 2.39 \
    --backends "${pip_backends[@]}" --engines native --cuda --sdk-origin "$pip_origin"
  if [[ "$backend" == wheel-plugins ]]; then
    pixi run --locked package-wheels --input "$work/pip-packages" --wheel-source ../../source
    exit
  fi
  pixi run --locked package-wheels --input "$work/pip-packages" --allow-unreleased
fi

# Test-only builds for runtime-tests.sh. No package includes them.
case "$backend" in
  tensorrt)
    build="$work/packages/build-tensorrt"
    pixi run --locked cmake --build "$build" --target tensorrt_stream_test
    "$build/tensorrt_stream_test"
    ;;
  onnx)
    # C++ binding tests, including CUDA inputs and outputs.
    pixi run --locked cmake -S bindings/cxx -B "$work/build-cxx" -GNinja \
      -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DLEAPP_TEST_CUDA=ON -DCUDA_ROOT="$CUDA_ROOT"
    pixi run --locked cmake --build "$work/build-cxx" --parallel 2
    ;;
  torchscript)
    # Triton PT2 against the staged NativeRT library, so no package gains
    # Triton payloads, and the TorchScript backend's own C++ test.
    torch_options=(-GNinja -DCMAKE_BUILD_TYPE=Release -DTRITON_ROOT="$TRITON_ROOT"
      -DTORCH_ROOT="$TORCH_ROOT" -DCUDAToolkit_ROOT="$CUDAToolkit_ROOT"
      -DCUDA_cudart_LIBRARY="$CUDA_ROOT/lib/libcudart.so")
    pixi run --locked cmake -S src/engines/triton/backends/torch/pt2 -B "$work/build-triton-pt2" \
      "${torch_options[@]}" -DCMAKE_INSTALL_PREFIX="$PWD/$work/test-backends" \
      -DNATIVERT_LIBRARY="$PWD/$work/pip-packages/stage/leapp-libs-nativert/lib/libleapp_nativert.so"
    pixi run --locked cmake --build "$work/build-triton-pt2" --parallel 2
    pixi run --locked cmake --install "$work/build-triton-pt2"
    # The test executable links libtritonserver; resolve its libcurl from the
    # SDK image, not the Pixi environment first on LD_LIBRARY_PATH.
    pixi run --locked cmake -S src/engines/triton/backends/torch/jit -B "$work/build-triton-jit" \
      "${torch_options[@]}" -DBUILD_TESTING=ON \
      -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,/usr/lib/x86_64-linux-gnu"
    pixi run --locked cmake --build "$work/build-triton-jit" --parallel 2 --target torchscript_backend_test
    # Python binding tests use the packaging job's core wheel with PyTorch and CuPy.
    "$python" -m pip install "$work"/core/*.whl pytest==9.1.1 cupy-cuda13x==14.2.0
    ;;
esac

# Each consumer installs one engine and one backend. The core wheel is shared
# with the SDK-free packaging job and is never rebuilt in this SDK environment.
for engine in "${engines[@]}"; do
  pixi run --locked consumer --channel "$work/packages/channel" --core-source channel \
    --binding none --output "$work/$engine" --backends "$backend" --engines "$engine" --cuda
done
pixi run --locked python - "${engines[@]}" <<'PY'
from pathlib import Path
import sys

root = Path("target/backend-ci")
wheel = next((root / "core").glob("*.whl"))
for engine in sys.argv[1:]:
    manifest = root / engine / "pixi.toml"
    text = manifest.read_text().replace("[dependencies]\n", '[dependencies]\npython = "3.12.*"\n')
    text += 'CUDA_PATH = "$CONDA_PREFIX/lib/leapp/cuda"\n'
    text += '\n[pypi-dependencies]\nleapp-rt = { path = "/wheels/' + wheel.name + '" }\n'
    text += 'cupy-cuda13x = "==14.2.0"\n'
    manifest.write_text(text)
PY
