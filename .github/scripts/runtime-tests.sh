#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Run leapp-rt tests from packages/leapp-rt. BINARY is the built library test binary.
#   check BINARY    every ignored test belongs to exactly one backend below
#   unit BINARY     tests that need no fixtures, model SDK, or GPU
#   onnx|torchscript|tensorrt|aoti BINARY
#                   GPU tests inside the pinned Triton SDK image, after
#                   runtime-backends.sh built that backend's fixtures, plugins,
#                   and test programs: Rust tests in every job, C++ binding tests
#                   with ONNX, and Triton TorchScript and Python binding tests
#                   with TorchScript (aoti runs the native AOTI fixture test)
set -euo pipefail
mode=$1
binary=$(realpath "$2")
work=target/backend-ci

# Tests in these modules load generated fixtures; the GPU legs run them.
functional=(engines::tests:: engines::native::tests:: engines::triton::tests:: session::native_tests::)

# Ignored tests by backend: "<filter> <engines>". Filters are libtest substrings.
# Session tests that read LEAPP_TEST_ENGINE run once per engine; "any" marks
# tests that select their engines themselves and run once.
ignored() {
  case $1 in
    onnx)
      echo "engines::native::tests::replay:: any"
      # The Triton half of this test runs only with LEAPP_TEST_ENGINE=triton.
      echo "engines::native::tests::streams::external_streams_support_onnx_tensorrt triton"
      ;;
    torchscript)
      echo "engines::tests::torchscript:: native triton"
      echo "engines::tests::execution::public_pt2_execution native triton"
      echo "engines::native::tests::torch:: any"
      echo "engines::native::tests::streams::external_streams_support_torch_ any"
      echo "engines::triton::tests::nativert:: any"
      ;;
    tensorrt)
      echo "engines::tests::tensorrt:: any"
      echo "engines::native::tests::tensorrt:: any"
      ;;
    warp)
      # No CI runner builds the Warp adapters or fixtures yet.
      echo "engines::tests::warp:: native triton"
      echo "engines::triton::tests::warp:: any"
      echo "engines::native::tests::streams::external_streams_support_warp_ any"
      ;;
    aoti)
      # No CI runner builds the AOTI plugin or fixtures yet.
      echo "engines::native::tests::aoti:: any"
      ;;
    *) return 1 ;;
  esac
}
backends=(onnx torchscript tensorrt warp aoti)

# Pass an engine's filters to libtest; "any" tests run in the Triton pass.
run_ignored() {
  local engine=$1 filter engines filters=()
  while read -r filter engines; do
    if [[ " $engines " == *" $engine "* || ($engine == triton && $engines == any) ]]; then
      filters+=("$filter")
    fi
  done < <(ignored "$mode")
  if ((${#filters[@]})); then
    LEAPP_TEST_ENGINE=$engine "$binary" --ignored --test-threads=1 "${filters[@]}"
  fi
}

require() {
  for path; do
    [[ -e $path ]] || { echo "missing $path" >&2; exit 1; }
  done
}

case $mode in
  check)
    # A renamed test or filter would otherwise pass by selecting nothing.
    mapfile -t tests < <("$binary" --list --ignored --format terse | sed -n 's/: test$//p')
    declare -A matches=()
    status=0
    for backend in "${backends[@]}"; do
      while read -r filter _; do
        count=0
        for test in "${tests[@]}"; do
          if [[ $test == *"$filter"* ]]; then
            matches[$test]+="$backend "
            count=$((count + 1))
          fi
        done
        if ((count == 0)); then
          echo "::error::$backend filter $filter selects no ignored test"
          status=1
        fi
      done < <(ignored "$backend")
    done
    for test in "${tests[@]}"; do
      if [[ -z ${matches[$test]:-} ]]; then
        echo "::error::$test is ignored but not assigned in $0"
        status=1
      elif [[ ${matches[$test]} == *" "*" "* ]]; then
        echo "::error::$test is assigned more than once: ${matches[$test]}"
        status=1
      fi
    done
    while read -r filter _; do
      echo "::notice::Not run in CI (Warp adapters unavailable): $filter"
    done < <(ignored warp)
    echo "Checked ${#tests[@]} ignored test assignments"
    exit "$status"
    ;;
  unit)
    skips=()
    for module in "${functional[@]}"; do
      skips+=(--skip "$module")
    done
    "$binary" --test-threads=1 "${skips[@]}"
    exit
    ;;
  aoti)
    require "${LEAPP_AOTI_TEST_BUNDLE:-}"
    if [[ -n ${LEAPP_NATIVE_BACKENDS:-} ]]; then
      require "$LEAPP_NATIVE_BACKENDS/aoti/libleapp_aoti_backend.so"
    fi
    run_ignored triton
    exit
    ;;
  onnx | torchscript | tensorrt) ;;
  *)
    echo "usage: $0 check|unit|onnx|torchscript|tensorrt|aoti BINARY" >&2
    exit 2
    ;;
esac

# Explicitly enabled tests fail, rather than skip, when CUDA is unavailable.
export LEAPP_TEST_CUDA=1
export TRITON_ROOT=/opt/tritonserver
export LEAPP_TRITON_BACKENDS=$TRITON_ROOT/backends
# Native ONNX nodes, including those in Torch bundles, use Triton's ORT build.
export ORT_DYLIB_PATH=$TRITON_ROOT/backends/onnxruntime/libonnxruntime.so
export LD_LIBRARY_PATH="$TRITON_ROOT/lib:$TRITON_ROOT/backends/onnxruntime:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
fixtures=$PWD/$work/fixtures
require "$ORT_DYLIB_PATH"
case $mode in
  onnx)
    export LEAPP_TRITON_FIXTURES=$fixtures/onnx
    require "$LEAPP_TRITON_FIXTURES"
    cxx=$PWD/$work/build-cxx
    require "$cxx/leapp_bundle_test" "$cxx/leapp_cxx_test"
    # Default tests cover both engines; most fixture tests read LEAPP_TEST_ENGINE.
    for engine in triton native; do
      LEAPP_TEST_ENGINE=$engine "$binary" --test-threads=1
    done
    "$cxx/leapp_bundle_test" tests/fixtures/pipeline.yaml
    for engine in triton native; do
      LEAPP_TEST_ENGINE=$engine "$cxx/leapp_cxx_test" "$LEAPP_TRITON_FIXTURES" ON
    done
    ;;
  torchscript)
    # Use the plugins staged by runtime-backends.sh: native plugins and NativeRT
    # from the pip build, Triton TorchScript from the channel build, and PT2.
    stage=$PWD/$work/pip-packages/stage
    torch=$(echo "$PWD/$work"/sdk/lib/python3*/site-packages/torch)
    export LEAPP_NATIVE_BACKENDS=$PWD/$work/native-backends
    export LEAPP_TRITON_BACKENDS=$PWD/$work/triton-backends
    export LEAPP_TRITON_FIXTURES=$fixtures/onnx
    export LEAPP_TORCHSCRIPT_FIXTURES=$fixtures/torchscript
    export LEAPP_PT2_FIXTURES=$fixtures/pt2
    export LD_LIBRARY_PATH="$torch/lib:$torch/../nvidia/cu13/lib:$stage/leapp-libs-nativert/lib:$LD_LIBRARY_PATH"
    sources=(
      "$stage/leapp-backend-torchscript/lib/leapp/native-backends/torchscript"
      "$stage/leapp-backend-nativert/lib/leapp/native-backends/nativert"
      "$PWD/$work/packages/stage/leapp-triton-torchscript/lib/leapp/triton-backends/leapp_torchscript"
      "$PWD/$work/test-backends/backends/leapp_pt2"
      "$TRITON_ROOT/backends/onnxruntime"
    )
    require "$torch/lib" "${sources[@]}" "$LEAPP_TRITON_FIXTURES" \
      "$LEAPP_TORCHSCRIPT_FIXTURES" "$LEAPP_PT2_FIXTURES"
    mkdir -p "$LEAPP_NATIVE_BACKENDS" "$LEAPP_TRITON_BACKENDS"
    ln -sfn "${sources[0]}" "$LEAPP_NATIVE_BACKENDS/torchscript"
    ln -sfn "${sources[1]}" "$LEAPP_NATIVE_BACKENDS/nativert"
    for source in "${sources[@]:2}"; do
      ln -sfn "$source" "$LEAPP_TRITON_BACKENDS/$(basename "$source")"
    done
    "$PWD/$work/build-triton-jit/torchscript_backend_test" cuda
    ;;
  tensorrt)
    export LEAPP_TENSORRT_FIXTURES=$fixtures/tensorrt
    # The native plugin staged by the channel build, against the image's TensorRT.
    export LEAPP_NATIVE_BACKENDS=$PWD/$work/packages/stage/leapp-backend-tensorrt/lib/leapp/native-backends
    require "$LEAPP_TENSORRT_FIXTURES" "$LEAPP_NATIVE_BACKENDS/tensorrt/libleapp_tensorrt_backend.so"
    ;;
esac
for engine in triton native; do
  run_ignored "$engine"
done

if [[ $mode == torchscript ]]; then
  # Python binding tests skip optional cases when PyTorch, CuPy, or a fixture
  # variable is missing. All are installed here, so only hardware skips remain.
  for engine in triton native; do
    log=$PWD/$work/pytest-$engine.log
    LEAPP_TEST_ENGINE=$engine "$work/sdk/bin/python" -m pytest -p no:cacheprovider -rs \
      bindings/python/tests 2>&1 | tee "$log"
    if grep '^SKIPPED' "$log" | grep -v 'requires two CUDA devices'; then
      echo "Python binding tests skipped cases that CI enables" >&2
      exit 1
    fi
  done
fi
