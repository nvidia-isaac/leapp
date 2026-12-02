# Building the LEAPP runtime locally

How to build and check the LEAPP runtime (`leapp-rt`) from source, from a
fresh checkout to a passing inference check.

To use the runtime without building it, install the published packages
instead (`pip install leapp-rt`, `cargo add leapp-rt`, conda-forge, or the Bazel
Central Registry); see `docs/source/runtime/installation.rst`.

Conventions:

- Commands run from `packages/leapp-rt` unless stated otherwise.
- The checkout is at `~/leapp`.
- The C++ SDK and backend plugins install under `$HOME/.local/leapp-rt`.
- SDKs come from the pixi environment in
  [Platform notes](#x86_64-and-jetson-cuda-13-jetpack-7) (`$CONDA_PREFIX`).

## What gets built

| Piece | What it is | Built from | Needs model SDKs to build? |
|---|---|---|---|
| Core | Rust crate `leapp-rt` (import `lrt`): bundle loading, sessions, native and Triton engines | `src/` | No |
| Python binding | `lrt` module; the core is compiled into its extension `lrt._native` | `bindings/python` (Maturin) | No |
| C++ binding | `libleapp_rt.so` + headers + CMake package `leapp-rt`; the core is compiled in | `bindings/cxx` (CMake + Cargo) | No |
| ONNX backend | Built into the core; loads a prebuilt ONNX Runtime at run time. **Nothing to build** | `src/engines/native/backends/onnx.rs` | — |
| TorchScript plugin | `torchscript/libleapp_torchscript.so` | `src/engines/native/backends/torchscript` | CUDA-enabled LibTorch + CUDA Toolkit |
| PT2 plugin | `nativert/libleapp_nativert_backend.so` + a NativeRT library | `src/engines/native/backends/nativert` + PyTorch sources | Matching LibTorch + PyTorch source + CUDA Toolkit |
| Warp adapters (optional) | ONNX/PT2 custom-op adapters for Warp kernels | `scripts/leapp-build-warp-runtime` | ONNX Runtime headers, LibTorch, Warp, CUDA |

The core and bindings build without any model SDK. SDKs are needed only to build
the Torch plugins and at run time.

## Pick your platform

| Platform | CUDA | Recommended dependency source |
|---|---|---|
| x86_64 workstation (dGPU) | 13.x | conda-forge via pixi: `onnxruntime-cpp`, `libtorch`, `libnvinfer` |
| Jetson, JetPack 7 | 13.x driver | Same conda-forge `linux-aarch64` (`sbsa`) packages as x86 |
| CPU-only Linux | — | conda-forge `onnxruntime-cpp` CPU build |

Only JetPack 7 is supported on Jetson. JetPack 7 uses the SBSA CUDA stack, the
same one as ARM servers, so Jetson needs no separate packages. Older JetPack
releases (JetPack 6 and earlier) use the Tegra CUDA stack and are not supported.

## 1. Toolchain

You need:

- Linux (x86_64 or aarch64), git
- Rust 1.88+ (`rustup`), CMake 3.24+ (3.22 for the C++ binding alone), Ninja
- A C++20 compiler (GCC 11+)
- Python 3.10+ for the Python binding and the checks

The simplest way to get a pinned toolchain is the producer environment in this
directory. It provides Python 3.12, Rust, CMake, Ninja, Maturin and rattler-build
for `linux-64` and `linux-aarch64`:

```sh
pixi install --locked
pixi shell            # or prefix commands with `pixi run`
```

Install [pixi](https://pixi.sh) 0.84+ first if needed. Any equivalent toolchain works.

## 2–4. Core and bindings

Build only the interface you use: each binding compiles the core in. Then add
backends in step 5.

### 2. Rust core

No model SDK, CUDA or Triton is needed:

```sh
cargo build --locked --release
cargo test --locked --test bundle --test dlpack
cargo test --locked -p leapp-rt-bindings --test binding_lifecycle
```

To use the checkout from a Rust application, depend on it by path, for example
`leapp-rt = { path = "../leapp/packages/leapp-rt" }` (relative to your
`Cargo.toml`).

### 3. Python binding

```sh
python -m pip install ./bindings/python        # Maturin builds the extension
python -c "import lrt; print(lrt.Bundle)"
```

For an editable development build, use `maturin develop -m bindings/python/Cargo.toml`.
The binding requires NumPy. CuPy or PyTorch are only needed to pass device
tensors.

### 4. C++ binding

```sh
cmake -S bindings/cxx -B target/cxx-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DLEAPP_BUILD_TESTING=OFF
cmake --build target/cxx-build
cmake --install target/cxx-build --prefix $HOME/.local/leapp-rt
```

Then, in your application:

```cmake
find_package(leapp-rt CONFIG REQUIRED)   # with CMAKE_PREFIX_PATH=$HOME/.local/leapp-rt
target_link_libraries(my_app PRIVATE lrt::runtime)
```

`bindings/cxx/tests/consumer` is a minimal application you can build against the
installed SDK to check the install. Build on the target architecture;
cross-compilation is not configured (the CMake project refuses it).

## 5. Backends

### Where the runtime looks

At session open, the core loads backend libraries from `$LEAPP_NATIVE_BACKENDS`
(default `/opt/leapp-rt/backends`). In conda and pixi environments, the backend
packages' activation scripts set it to `$CONDA_PREFIX/lib/leapp/native-backends`:

```
$LEAPP_NATIVE_BACKENDS/
  onnxruntime/libonnxruntime.so                  # or set ORT_DYLIB_PATH instead
  torchscript/libleapp_torchscript.so
  nativert/libleapp_nativert_backend.so          # plus nativert/lib/libleapp_nativert.so
```

`ORT_DYLIB_PATH`, if set, overrides the ONNX Runtime location. All SDK
dependencies of these libraries (LibTorch, CUDA, cuDNN, TensorRT) must be
resolvable by the dynamic loader.

### ONNX Runtime (prebuilt)

The ONNX backend is built into the core; you only supply ONNX Runtime:

- `libonnxruntime.so` with C API 24 (ONNX Runtime 1.24 or newer).
- For GPU, its CUDA provider; for TensorRT, its TensorRT provider. ONNX Runtime
  loads providers **from the directory of `libonnxruntime.so`**, and they must
  come from the same ONNX Runtime build.

Known sources (the upstream microsoft/onnxruntime GitHub repository and its
release archives are currently unavailable):

| Source | Platforms | Contents |
|---|---|---|
| conda-forge `onnxruntime-cpp` (`*_cpu` / `*cuda13*` builds) | x86_64, aarch64 SBSA | `lib/libonnxruntime.so` (+ CUDA provider in CUDA builds) |
| conda-forge `onnxruntime-ep-tensorrt` | x86_64, aarch64 SBSA (CUDA 13.4) | TensorRT provider, installed under the **Python** package only — copy it next to `libonnxruntime.so` (see below) |
| Triton server image (`backends/onnxruntime`) | x86_64 | what CI uses |

Point the runtime at it:

```sh
export ORT_DYLIB_PATH=$CONDA_PREFIX/lib/libonnxruntime.so   # any path to a compatible libonnxruntime.so
```

**TensorRT with conda-forge.** Add `libnvinfer` and `libnvonnxparser` to the
environment, then use the `install-onnx-tensorrt` task from "TensorRT acceleration"
in `docs/source/runtime/installation.rst`. It copies the provider from the
`onnxruntime-ep-tensorrt` build matching your `onnxruntime-cpp` and fixes its
library search path. Don't link the provider from `site-packages` instead: its
search path is relative to that folder.
TensorRT and the Torch backends can only share an environment if ORT and
libtorch use the same `libabseil`/`libprotobuf`. ORT 1.32.0 build 200 pairs with
libtorch 2.15.0; ORT 1.31.1 build 200 pairs with libtorch 2.12.1.

### TorchScript and PT2 plugins

The standalone helper builds both plugins with only Python's standard library and
CMake:

```sh
export TORCH_ROOT=$CONDA_PREFIX   # LibTorch root: include/ and lib/libtorch_cuda.so
# PT2 only: PyTorch sources from the same release as LibTorch
mkdir -p target && curl -L https://github.com/pytorch/pytorch/releases/download/v2.15.0/pytorch-v2.15.0.tar.gz | tar -xz -C target
export PYTORCH_SOURCE=$PWD/target/pytorch-v2.15.0
~/leapp/scripts/leapp-build-runtime-backends --backends torchscript nativert \
  --install-prefix $HOME/.local/leapp-rt/backends --jobs 4
export LEAPP_NATIVE_BACKENDS=$HOME/.local/leapp-rt/backends
```

- **`TORCH_ROOT`:** a CUDA build of LibTorch, even for CPU execution. Any of
  these works:
  - a conda-forge `libtorch` prefix (`$CONDA_PREFIX`);
  - the `torch` directory of a PyTorch wheel
    (`python -c "import torch; print(torch.__path__[0])"`);
  - an unpacked LibTorch archive.
- **CUDA 13 Toolkit:** required. Set `CUDAToolkit_ROOT` or `CUDA_ROOT` if it is
  not on the default path.
- **`PYTORCH_SOURCE` (PT2 only):** NativeRT is built from it, because neither
  PyTorch wheels nor conda-forge's libtorch ship it. It must be the same
  release as LibTorch, 2.12.1 or newer (tested with 2.15; newer releases build
  with a warning). The release tarball
  (`pytorch-vX.Y.Z.tar.gz`) already includes the submodules.
- **Manual CMake builds:** see "Manual plugin builds" in `AGENTS.md`.

### Warp adapters (optional)

Only needed for bundles with Warp operators. Install the exporter (`pip install -e .`
at the repository root) to get `leapp-build-warp-runtime`, then follow the Warp
section of `docs/source/runtime/dependencies.rst`.

## 6. Check the installation

Generate fixtures once. This needs PyTorch and `onnx`, but not the runtime. Use the
**same PyTorch release as your LibTorch** for PT2 fixtures:

```sh
python tests/generators/generate_models.py --output target/triton-fixtures
python tests/generators/generate_torchscript_models.py --output target/torchscript-fixtures
python tests/generators/generate_pt2_models.py --output target/pt2-fixtures
```

Then, with the Python binding installed and `LEAPP_NATIVE_BACKENDS` /
`ORT_DYLIB_PATH` set (CuPy is required for the `--cuda` checks):

```sh
python tests/deployment/check_installation.py --backend onnx --engine native --without-triton --installed-only
python tests/deployment/check_installation.py --backend onnx torchscript nativert --engine native --cuda --without-triton --installed-only
python tests/deployment/check_onnx_tensorrt.py --fixtures target/triton-fixtures --cache target/trt-cache --engine native
```

Fixture locations can be overridden with `LEAPP_TRITON_FIXTURES`,
`LEAPP_TORCHSCRIPT_FIXTURES` and `LEAPP_PT2_FIXTURES`.

From Rust, the native backend suites are:

```sh
LEAPP_TEST_ENGINE=native LEAPP_TEST_CUDA=1 cargo test --locked --lib engines::tests::torchscript -- --ignored --test-threads=1
LEAPP_TEST_ENGINE=native LEAPP_TEST_CUDA=1 cargo test --locked public_pt2 -- --ignored --test-threads=1
LEAPP_TEST_ENGINE=native LEAPP_TEST_CUDA=1 cargo test --locked --lib onnx_tensorrt -- --ignored --test-threads=1
```

The full `cargo test --workspace` also runs Triton tests, which need Triton
2.69.0. Without Triton, expect those to fail.

## Platform notes

### x86_64 and Jetson (CUDA 13, JetPack 7)

The least effort path is a single pixi environment from conda-forge:

```toml
[workspace]
channels = ["conda-forge"]
# Declare the target so pixi can solve CUDA packages; use subdir "linux-aarch64"
# and glibc = "2.39" on Jetson (JetPack 7 is Ubuntu 24.04).
platforms = [{ name = "linux-64-cuda13", subdir = "linux-64", cuda = { driver = "13.0", arch = "7.5" } }]

[dependencies]
python = "3.12.*"
onnxruntime-cpp = { version = "1.32.0", build = "*_200_cuda134" }
libnvinfer = ">=11.5,<12"             # TensorRT; add the provider with install-onnx-tensorrt
libnvonnxparser = ">=11.5,<12"
libtorch = { version = "2.15.0", build = "cuda*" }
cuda-nvcc = "13.*"
cuda-cudart-dev = "13.*"
cxx-compiler = "*"
cmake = "*"
ninja = "*"
rust = ">=1.88"
maturin = "*"
numpy = "*"
cupy = "*"
```

In that environment, `TORCH_ROOT=$CONDA_PREFIX` and
`ORT_DYLIB_PATH=$CONDA_PREFIX/lib/libonnxruntime.so`. Download the matching
`pytorch-v2.15.0.tar.gz` for `PYTORCH_SOURCE`.

On Jetson, conda-forge's SBSA CUDA 13.4/13.5 builds run on the JetPack 7 CUDA
13.0 driver through CUDA minor-version compatibility. If a
host already has a system `libcudart.so` (common on x86 workstations), it can be
picked up through `ldconfig`. Keep that in mind when testing CPU-only
installations.

## Building conda packages locally

The conda-forge recipe lives in
[conda-forge/leapp-feedstock](https://github.com/conda-forge/leapp-feedstock).
It builds `leapp-rt` (Python), `libleapp-rt` (C++),
`leapp-backend-onnx` (`cpu`/`cuda`), `leapp-backend-torchscript` and
`leapp-backend-nativert` from GitHub's archive of the
`runtime-vVERSION` tag (`rt_url` and `rt_sha256` at the top of
`recipe/recipe.yaml`).

To test local changes, archive your checkout (committed changes only), point
`rt_url` at the archive and `rt_sha256` at its checksum, then build:

```sh
git -C ~/leapp archive --prefix=leapp/ -o /tmp/leapp-runtime.tar.gz HEAD
sha256sum /tmp/leapp-runtime.tar.gz
git clone https://github.com/conda-forge/leapp-feedstock ~/leapp-feedstock
cd ~/leapp-feedstock
# In recipe/recipe.yaml: rt_url: file:///tmp/leapp-runtime.tar.gz
#                        rt_sha256: <the sha256sum output>
pixi run -e build rattler-build build --recipe recipe \
  -m .ci_support/linux_64_cuda_compiler_version13.4.yaml \
  --variant 'python=3.12.* *_cpython' --output-dir output
```

Use the `linux_64_cuda_compiler_versionNone.yaml` config for the CPU job (core,
bindings and CPU ONNX), and the `linux_aarch64_*` configs on an aarch64 host (a
JetPack 7 Jetson or an ARM server). Install from the `output/` channel by
listing `file://$HOME/leapp-feedstock/output` before `conda-forge` in your pixi
`channels`.

For the vendor-SDK local channel and pip backend wheels (`pixi run build-runtime`,
`package-runtime`, `package-wheels`), see `docs/source/runtime/dependencies.rst`
and the "Runtime distribution" section of `AGENTS.md`.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `load ONNX Runtime library ...; install a compatible ONNX Runtime ..., or set ORT_DYLIB_PATH` | `LEAPP_NATIVE_BACKENDS/onnxruntime/libonnxruntime.so` missing, or its dependencies (CUDA, cuDNN) unresolvable. Check with `ldd`. |
| `CUDA execution provider is not enabled in this build` | A CPU-only ONNX Runtime was loaded for a CUDA session. |
| `port ... must be on the execution device for direct input binding` | Native CUDA sessions need device inputs (CuPy, PyTorch CUDA tensors, or `cudaMalloc`'d DLPack). |
| `Use PyTorch ... source` / `does not match LibTorch` | `PYTORCH_SOURCE` and `TORCH_ROOT` are different releases. |
| Solver error mentioning `libabseil` when adding TensorRT next to libtorch | ORT and libtorch builds use different abseil versions; use a matching pair (see ONNX Runtime above). |
| `__glibc >=2.34 ... no candidates` in pixi on aarch64 | Add `glibc = "2.39"` (or your host's version) to the pixi platform entry. |
