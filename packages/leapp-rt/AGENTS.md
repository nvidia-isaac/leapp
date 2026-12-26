<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Runtime contributor guide

Keep consumer installation, public APIs, and ownership contracts in
`../../docs/source/runtime/`. Keep internal build and validation recipes here,
and put implementation-specific contracts beside the code.
Use `name.rs` beside `name/` directories, rather than `mod.rs`.

## Layout

- `src/bundle/`: immutable bundle inspection and validation.
- `src/session.rs` and `src/session/`: public execution API, graph routing,
  initial values, feedback, and caller-provided outputs.
- `src/engines.rs`: private engine contract; native is selected by default.
- `src/engines/memory*`: reusable CPU, pinned-host, and CUDA allocations, copies,
  DLPack validation, and output allocation. Keep engine SDK types out of this code.
- `src/engines/triton/`: conversion, model repositories, native requests, and
  Triton-specific datatype and memory tags.
- `src/dlpack/`: ABI, leases, and ownership guards.
- `bindings/common/`: shared lifecycle and locking; Python and C++ adapters
  retain input owners and translate public types.

Tests follow `tests/unit_tests/` and `tests/functional_tests/`. Private unit tests
are included by their implementation modules. Binding tests stay with each binding.

## Updating Triton

Keep the SDK headers, supported server release, and bundled model configuration
schema aligned. The C API major/minor check alone does not identify a Triton
release.

1. Obtain the target Triton SDK and compatible backend libraries. Replace
   `src/engines/triton/convert/model_config.proto` with the schema from the
   matching `triton-inference-server/common` release tag. Rebuild any custom
   backend plugins against the target SDK.
2. Update `TRITON_VERSION` and the release-specific comments and error message in
   `src/engines/triton/native.rs`, plus the generated-release label in
   `src/engines/triton/native/generate_bindings.py`. Update the supported-release
   references in this file and the runtime documentation, and check build/CI
   configuration for old release pins.
3. Set `TRITON_ROOT` to the target SDK and regenerate the C API bindings from
   this package directory:

   ```sh
   python src/engines/triton/native/generate_bindings.py \
     "$TRITON_ROOT/include/triton/core/tritonserver.h"
   rustfmt --edition 2021 src/engines/triton/native/sys.rs
   ```

   Review the generated `sys.rs` diff against the new header; API version
   constants come from the generator. Cargo regenerates the Rust protobuf code
   from `model_config.proto` during the build.
4. Review callback signatures, request/response lifetimes, allocator behavior,
   and error ownership against the target release. In particular, recheck the
   release-specific `TRITONSERVER_InferenceResponseError` ownership assumption in
   `src/engines/triton/native/request.rs` against Triton's implementation.
5. Run the validation below on Linux with the new SDK and backend libraries,
   including CPU/CUDA execution and the applicable ignored backend tests.
   Rebuild/test the language bindings and the installed C++ consumer as below.
   Type checking alone does not validate an SDK upgrade.

## Validation

Core builds and checks require no Triton or CUDA SDK. Run from this package:

```sh
cargo check --locked --workspace --all-targets
cargo deny --locked --workspace check licenses advisories
python packaging/check_release.py
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --test bundle --test dlpack
cargo test --locked -p leapp-rt-bindings --test binding_lifecycle
cargo test --locked --lib -- --test-threads=1 --skip engines::tests:: \
  --skip engines::native::tests:: --skip engines::triton::tests:: --skip session::native_tests::
RUSTDOCFLAGS='-D warnings' cargo doc --locked --workspace --no-deps
```

The standalone Bazel module also builds without model SDKs. After changing
runtime build files, run `bazel test //... --test_output=errors` here and
`bash .github/scripts/runtime-bazel.sh` from the repository root (requires
Bazel and Buildifier). The latter runs the `tests/bazel` downstream smoke tests
against a source archive, including a plugin built with its own STL ABI.
Consumers link `@leapp_rt//:runtime`; `@leapp_rt//:runtime_shared_library`
must expose exactly `libleapp_rt.so` for packaging, which the smoke tests check
by staging it with Skylib's `copy_file`.
Keep the `cxx.rs` Bazel module version aligned with the Cargo `cxx` pin.

After changing Cargo dependencies, regenerate and review the Bazel lockfiles:

```sh
CARGO_BAZEL_REPIN=1 bazel build //:lrt //bindings/cxx:libleapp_rt.so
bazel mod deps
```

Crate-universe also hashes package metadata in Cargo manifests. Regenerate the
Bazel lock after description, keyword, or category edits even when dependency
versions are unchanged; review the lock delta and keep CI's frozen check enabled.
`Cargo.lock` remains the source of truth and is not overwritten. Optional
ONNX/CUDA targets are `//:native_onnx_test` and `//:memory_test`; pass fixture,
library, and CUDA settings using `--test_env` with the environment below.

Build source archives with `packaging/build_sdist.py` (Python 3.12+) so their
lockfile matches Maturin's reduced workspace.
Runtime versions remain independent of the exporter; update the manifests,
CMake version and Cargo lock together when preparing a requested release.

The skipped library modules are the functional tests under `tests/functional_tests/`;
they need generated fixtures.

For execution coverage, install the selected runtimes and generate fixtures:

```sh
python tests/generators/generate_models.py --output target/triton-fixtures
LEAPP_TEST_ENGINE=triton LEAPP_TEST_CUDA=1 cargo test --locked --workspace -- --test-threads=1
LEAPP_TEST_ENGINE=native LEAPP_TEST_CUDA=1 cargo test --locked --workspace -- --test-threads=1
```

These suites require Triton 2.69.0, CUDA, ONNX Runtime, and a GPU. Configure
`TRITON_ROOT`, `CUDA_ROOT`, `LEAPP_TRITON_BACKENDS`, and library search paths for
the installation. `LEAPP_TRITON_FIXTURES` selects another fixture directory.
CUDA memory tests run only with `LEAPP_TEST_CUDA=1`; native Triton callback tests
run only with `LEAPP_TEST_ENGINE=triton`. Explicitly enabled tests must fail
when their required libraries or devices are unavailable.

Optional backend fixtures use `generate_pt2_models.py`,
`generate_torchscript_models.py`, and `generate_tensorrt_models.py` under
`tests/generators/`, each with `--output`. Give each generator its own output
directory: they reuse bundle names such as `dynamic` and `policy`. TensorRT
fixtures serve both engines. Its generator accepts `--trtexec /usr/bin/trtexec`;
build its fixtures on the target GPU with the TensorRT version the plugin loads.
Set `LEAPP_PT2_FIXTURES`, `LEAPP_TORCHSCRIPT_FIXTURES`, or
`LEAPP_TENSORRT_FIXTURES` and run the matching ignored integration tests.
Native Torch tests also need `LEAPP_NATIVE_BACKENDS` with the TorchScript and
NativeRT plugins, and `ORT_DYLIB_PATH` for bundles with ONNX nodes:

```sh
cargo test --locked --lib -- --ignored --test-threads=1 engines::native::tests::replay \
  engines::native::tests::streams::external_streams_support_onnx_tensorrt
cargo test --locked --lib -- --ignored --test-threads=1 engines::tests::torchscript public_pt2
cargo test --locked --lib -- --ignored --test-threads=1 engines::native::tests::torch \
  engines::native::tests::streams::external_streams_support_torch_
cargo test --locked --lib -- --ignored --test-threads=1 engines::triton::tests::nativert
cargo test --locked --lib -- --ignored --test-threads=1 engines::tests::tensorrt \
  engines::native::tests::tensorrt
```

On a CUDA 13 GPU host, build the `tensorrt_stream_test` target in the
TensorRT plugin build directory and run it there. It checks the private
capture stream's green context identity, priority and nonblocking flag without
an engine fixture. The TensorRT GPU job also runs it.

The first command needs ONNX Runtime's CUDA and TensorRT providers. The native
TensorRT tests also need the plugin installed under `LEAPP_NATIVE_BACKENDS`
(see [Manual Build](../../docs/source/runtime/manual_build.rst)). Run the
`engines::tests::` session tests with each `LEAPP_TEST_ENGINE`, and the ONNX
stream test with `LEAPP_TEST_ENGINE=triton` to cover its Triton half.

CI builds the library test binary once in `runtime-packaging`, runs the
fixture-free tests there, and runs it in each GPU backend job through
`../../.github/scripts/runtime-tests.sh`. The ONNX job runs all default
tests and the C++ binding tests for both engines. The TorchScript job also runs
the Triton TorchScript backend test and the Python binding tests for both
engines, failing on any skip other than the two-GPU case. That script assigns
each ignored test to the job that has its SDK and fixtures. When adding or renaming an ignored test, update its
assignment; `runtime-tests.sh check <binary>` fails on unassigned tests and
on filters that select none. Warp tests are assigned but not yet run in CI.

For Warp, install the adapters as described in
`../../docs/source/runtime/installation.rst`.
Generate `tests/generators/generate_warp_models.py` fixtures, set
`LEAPP_WARP_FIXTURES` and an empty `WARP_APIC_TMPDIR`, then run
`LEAPP_TEST_ENGINE=triton cargo test --locked engines::tests::warp -- --ignored --test-threads=1`.
Repeat with `LEAPP_TEST_ENGINE=native` to exercise native execution.
This covers ONNX/PT2 CPU and GPU instances, CPU/pinned/CUDA output placement,
changed inputs, retained results, peer sessions, and unload.
Warp replay requires CUDA even with CPU model instances.

Run the binding validation sections below, including the installed C++ consumer.
Output changes must preserve retained owners, byte offsets, failure cleanup,
feedback isolation, and CPU/pinned/CUDA behavior.

### Minimal backend installations

Use isolated environments where unrelated model SDKs and libraries are absent,
not just excluded from the backend directory. Build the core runtime and bindings
without Triton or CUDA SDKs; reuse those exact binaries for CPU-only ONNX,
GPU ONNX, TensorRT-only, LibTorch-only, and LibTorch/NativeRT installations.
Native execution must work without Triton. CPU-only ONNX must work without CUDA,
including after failed requests for Triton, GPU execution, and pinned allocation.
Build each custom plugin inside its corresponding environment. Warp is optional
and should be omitted from this matrix.

Generate all four fixture sets before isolation and set `LEAPP_TRITON_FIXTURES`,
`LEAPP_TORCHSCRIPT_FIXTURES`, `LEAPP_PT2_FIXTURES`, and `LEAPP_TENSORRT_FIXTURES`.
With the Python binding and NumPy installed (plus CuPy for native CUDA inputs),
run for each engine:

```sh
python tests/deployment/check_installation.py --backend onnx --engine native --cuda
python tests/deployment/check_installation.py --backend onnx --engine triton --cuda
python tests/deployment/check_installation.py --backend onnx --engine native --without-triton --without-cuda
```

Replace `onnx` with `torchscript`, `nativert`, or `tensorrt` in their installations,
or `none` to check startup, inspection, and missing-backend errors without any
model runtime. TensorRT installations require `--cuda`.
`--cuda` adds GPU execution for the other backends. The ONNX check includes
convolution to exercise cuDNN on CUDA. Package smoke tests can use
`--installed-only` with fixtures for just the selected backends; the full matrix
should omit it to retain missing-backend checks. Also run the applicable
Rust integration tests and the installed C++ SDK checks. Audit
shared-library dependencies, loaded-library maps, and binary hashes to confirm
isolation and reuse. Use separate processes for loader cases: successful library
loads remain cached for the process lifetime. The C++ runtime and CPU tests need
no SDKs; `LEAPP_TEST_CUDA=ON` requires the CUDA SDK for its GPU test code only.


## Internal engine and loader contracts

Keep runtime source outside `src/engines/` backend-agnostic, including
`src/session.rs` and `src/engines.rs`. Define backend-specific option keys,
parsing, defaults, validation, and SDK calls under `src/engines/` beside the
engine or backend that uses them. Shared runtime code delegates through engine
or backend interfaces. Document concrete option names in the runtime guide.

Keep the engine distinction out of the consumer documentation for now, but
preserve it when maintaining the implementation. Both engines ship in the same
build; installing a supported backend does not require Cargo feature selection
or exporter packages. ONNX ports match by name. Torch positional arguments follow
bundle port order. Native PT2 can place graph/weights on the selected device;
Triton PT2 requires archive devices matching its model instance.

`engines::validate_options` checks every node's options before any SDK loads:
its `SessionOptions::node_options` entry over the `SessionOptions::options`
keys its backend takes. Both engines use the schemas in the native `backends.rs`
registrations (ONNX's is in `backends/onnx.rs`); a registration's `inherits`
decides which defaults a node takes. `ort.tensorrt.*` reaches both engines
without the prefix or translation, so native takes ORT's names
(`trt_fp16_enable`) and Triton its own (`precision_mode`).

ONNX nodes on CUDA default to the CUDA provider. With `ort.execution_provider: tensorrt`,
`engines::tensorrt_cache_defaults` caches engines in
`<bundle dir>/leapp-cache/<node>/tensorrt` and clears them
when the `MODEL.txt` key for the model's files changes, because ONNX Runtime
names engines without hashing weights. Native backends get the node's folder as
`LoadContext::cache_directory`. Tests that don't exercise TensorRT set
`ort.execution_provider: cuda` in `SessionOptions::options` (in Rust through
`support::open` or `support::cuda_provider`), so they build no engines and leave
fixtures unwritten.

Options that change the session contract, such as `cuda_graph_replay`, are typed
`SessionOptions` fields. A registration's `replay` flag admits replay, and a
backend that can't replay a selected node fails loading.

Prebuilt `.plan`/`.engine` TensorRT artifacts (`trt` nodes) run on Triton and,
through the C++ plugin in `native/backends/tensorrt/`, on the native engine.
Both require CUDA, a compatible GPU/TensorRT version, and matching port names,
shapes, and dtypes, and use optimization profile 0; shape tensors, additional profiles,
and external custom-plugin configuration are not exposed. The native plugin also
rejects data-dependent output shapes. It admits `cuda_graph_replay`, capturing
`enqueueV3` after an uncaptured first call; unlike ONNX replay, peers are
allowed and capture their own graphs. Native caller-owned
outputs can bind directly; Triton copies ensemble results into supplied buffers
and still requires intermediate output storage. Peers have independent feedback
and workspaces but can share mutable model state; guard Torch and Warp execution.

For self-contained TensorRT bundles with a SHA-256 digest on every plan,
check the bytes at session open. Test both native plugin interfaces and
Triton. Verify each plan before deserialization, including on independent
reopens. Keep inspection-time checks for mixed bundles and possible sidecars.

Set loader overrides before process startup. `TRITON_ROOT` and `CUDA_ROOT`
select explicit installations; otherwise lookup uses the system loader followed
by `/opt/tritonserver` and `/usr/local/cuda`. `LEAPP_TRITON_BACKENDS` defaults to
`$TRITON_ROOT/backends` or `/opt/tritonserver/backends`. Libraries stay loaded for
the process lifetime; missing/invalid installations must report the library and
cause rather than silently selecting another engine or device. Native CPU ONNX
with CPU I/O needs no CUDA, whereas the current Torch plugins, TensorRT, and Warp
require their CUDA libraries. Engine libraries load only when selected; CUDA
loads for GPU work, transfers, pinned allocations, or supplied streams.

## DLPack ABI maintenance

See `src/dlpack.rs` and the wrapper methods for ownership contracts.
Keep scalar string packing in `src/text.rs` and keep session execution tensor-only.
Keep the pinned upstream v1.0 header at
`src/dlpack/include/dlpack/dlpack.h` unmodified:
https://github.com/dmlc/dlpack/blob/v1.0/include/dlpack/dlpack.h

Regenerate checked-in Rust ABI declarations with Python, clang, and rustfmt:

```sh
python3 src/dlpack/generate_bindings.py
cargo test --locked --test dlpack
```

The tests compare Rust layouts with the actual C header, then exercise deletion,
ownership transfer, legacy/versioned exports, partial failure, and retained metadata.
On upgrades, update the pinned header and generator together, review new enum/flag
semantics, adjust the protocol version actually supported, and repeat Python/C++
interoperability and CUDA tests. Normal builds do not run the generator.

## Native backend plugins

The standalone `../../scripts/leapp-build-runtime-backends` installs TorchScript
and PT2 plugins without Pixi. Keep it standard-library-only and let CMake own
SDK/version/linkage checks. Test it with
`python -m unittest discover -s tests/deployment -p test_build_backends.py -v`.
Its native build fixtures need no model SDKs or GPU; test real SDK builds locally
when changing orchestration or install layout.

Build plugins from the same source revision as the core, using CMake 3.24+
and C++20. Follow [Manual Build](../../docs/source/runtime/manual_build.rst)
for ONNX, TorchScript, NativeRT, and Warp build/install commands and SDK settings.
ONNX requires API 24; it is built into the core and needs no separate plugin.
SDKs and sources are build dependencies; deployment needs the installed libraries.

The backend library paths and `LEAPP_NATIVE_BACKENDS` override are listed in
[Installation](../../docs/source/runtime/installation.rst).

### Built-in operator interfaces

- **ONNX.** Add a Rust `ort::operator::Operator` or a C++ `OrtCustomOp` to its
  ONNX domain. Attach it in [`BuiltinOperators::attach`](src/engines/native/backends/onnx/operators.rs)
  before model loading, including on CPU-only hosts. Keep any domain borrowed by
  ORT alive until the session drops. Report guard and prepared-input borrowing
  requirements for kernels ORT actually instantiated. CUDA replay sets its own alignment.
- **PT2.** Provide a Torch schema and dispatcher kernels for the supported devices.
  Link the adapter sources into the [NativeRT backend target](src/engines/native/backends/nativert/CMakeLists.txt).
  A C++ adapter can call a Rust kernel through a C ABI, as the tokenizer does.

Validate each supported backend by running an exported graph and checking its outputs.

### Manual plugin builds

Use these CMake recipes when developing plugins outside the package producer.
Set `LEAPP_NATIVE_BACKENDS` to the install prefix and supply matching SDKs as in
[Manual Build](../../docs/source/runtime/manual_build.rst). `TORCH_CXX11_ABI`
defaults to `1`; match LibTorch. `CUDAToolkit_ROOT` selects a nonstandard toolkit.

#### TorchScript

```sh
cmake -S src/engines/native/backends/torchscript -B target/torchscript \
  -DCMAKE_BUILD_TYPE=Release -DTORCH_ROOT="$TORCH_ROOT" \
  -DCMAKE_INSTALL_PREFIX="$LEAPP_NATIVE_BACKENDS"
cmake --build target/torchscript -j4
cmake --install target/torchscript
```

#### PT2

```sh
cmake -S src/engines/triton/backends/torch/nativert -B target/nativert-source \
  -DCMAKE_BUILD_TYPE=Release -DPYTORCH_SOURCE=/path/to/pytorch-v2.15.0 \
  -DTORCH_ROOT="$TORCH_ROOT"
cmake --build target/nativert-source -j4
cmake -S src/engines/native/backends/nativert -B target/pt2 \
  -DCMAKE_BUILD_TYPE=Release -DTORCH_ROOT="$TORCH_ROOT" \
  -DPYTORCH_SOURCE=/path/to/pytorch-v2.15.0 \
  -DNATIVERT_LIBRARY="$PWD/target/nativert-source/libleapp_nativert.so" \
  -DCMAKE_INSTALL_PREFIX="$LEAPP_NATIVE_BACKENDS"
cmake --build target/pt2 -j4
cmake --install target/pt2
```

#### Built-in Warp and tokenizer

Native ONNX and PT2 link their adapter sources at build time. Cargo uses CMake
(`$CMAKE`, else `cmake` on `PATH`) to download the checksum-pinned ONNX Runtime
1.19.2 C header, and Bazel fetches the same header through its repository rule.
Do not commit the header. For offline Cargo builds, set `ORT_INCLUDE_DIR` to a
directory holding ONNX Runtime 1.18+ headers; the adapter's `OrtCustomOp`
layout needs 1.18, which a `static_assert` enforces. The C++ binding forwards
its CMake and `-DORT_INCLUDE_DIR`. docs.rs (`DOCS_RS`) skips the adapter. Warp
replay calls CUDA through Warp's own exports, so it needs only the Warp SDK
(`WARP_ROOT`, the vendored channel SDK, or the Python `warp-lang` package) and
the driver. It calls `wp_init` only when Warp's driver is not yet initialized,
because Python Warp may share the library. Kernel panics in the built-in
tokenizer must become ORT errors: ORT calls kernels through non-unwinding
callbacks. NativeRT's tokenizer lock must stay a subset of `Cargo.lock`;
`packaging/licenses.py` enforces it.

### Adding a backend

Register the backend in [`src/engines/native/backends.rs`](src/engines/native/backends.rs). Rust implementations
implement its `BackendPlugin` trait; C++ implementations derive from
[`lrt::native::BackendPlugin`](src/engines/native/backends/include/leapp/native/backend_plugin.h).
The header and module comments describe required methods, registration, ABI,
ownership, and threading. Use `torch/plugin.cc` and its adjacent executor files
as the shared TorchScript/NativeRT implementation example.

Select `ArtifactSource::Path` for formats that resolve external files. For a
self-contained model, the registry can request `ArtifactSource::Bytes`. C++
plugins opt in with `LEAPP_NATIVE_BACKEND_BYTES(name, loader)` alongside the
required path loader. Consume the borrowed bytes synchronously. The optional
symbol leaves the v1 table unchanged and older plugins use the path loader.

Every `BackendPlugin` method and loader argument has a C++ counterpart in
`BackendPlugin` or `LoadContext`; change both in one commit with `detail/abi.h`,
`bridge/ffi.rs`, `bridge.rs`, `cxx/src/adapter.cc` and the C++ fixture tests.
Bump `kAbiVersion` and `ABI_VERSION` together, and only once the current version
has shipped (`git ls-tree origin/main packages/leapp-rt` prints nothing until
then); if unsure, ask. Without a bump, rebuild plugins after any layout change.

#### Build a C++ plugin

The standalone SDK requires CMake 3.24+ and C++20. Run from
the runtime package directory:

```sh
cmake -S src/engines/native/backends/cxx -B target/native-backend-sdk \
  -DCMAKE_INSTALL_PREFIX=/your/backend-sdk -DLEAPP_NATIVE_BACKEND_TESTS=OFF
cmake --install target/native-backend-sdk
```

Set `CMAKE_PREFIX_PATH` to that prefix and consume the SDK:

```cmake
find_package(leapp_native_backend CONFIG REQUIRED)
add_library(my_backend SHARED plugin.cc)
target_link_libraries(my_backend PRIVATE lrt::native_backend)
```

Source builds can use `add_subdirectory` on `src/engines/native/backends/cxx`
and link the same target. Add the implementation's model SDK dependencies.
The adapter compiles with the plugin's C++ ABI settings, including LibTorch's
`_GLIBCXX_USE_CXX11_ABI`. Build plugins from the matching runtime revision;
the loader rejects incompatible or incomplete libraries with rebuild instructions.

#### Validate a C++ backend

The single CPU fixture under `cxx/tests/` exercises the Rust/C++ boundary.
Run from the runtime package directory:

```sh
cmake -S src/engines/native/backends/cxx -B target/native-backend-tests \
  -DCMAKE_INSTALL_PREFIX=/your/backend-sdk
cmake --build target/native-backend-tests -j4
ctest --test-dir target/native-backend-tests --output-on-failure
LEAPP_NATIVE_TEST_PLUGINS="$PWD/target/native-backend-tests/plugins" \
  cargo test --locked --lib engines::native::backends::bridge -- --test-threads=1
```

Reuse the same fixture against the installed SDK:

```sh
cmake --install target/native-backend-tests
cmake -S src/engines/native/backends/cxx/tests -B target/installed-backend-tests \
  -DCMAKE_PREFIX_PATH=/your/backend-sdk
cmake --build target/installed-backend-tests -j4
ctest --test-dir target/installed-backend-tests --output-on-failure
LEAPP_NATIVE_TEST_PLUGINS="$PWD/target/installed-backend-tests/plugins" \
  cargo test --locked --lib engines::native::backends::bridge -- --test-threads=1
```

Use the validation sections above for the existing
model SDK and CPU/CUDA suites. Format C++ with the repository's Google C++20
`.clang-format` configuration.

## Triton backend plugins

The Torch plugins execute PyTorch artifacts through Triton's backend API.
They build independently of Cargo and install beneath a backend directory selected by
the `LEAPP_TRITON_BACKENDS` environment variable. Applications use the same
`lrt::Session` API as ONNX bundles; see the [runtime guide](../../docs/source/runtime/installation.rst).

Torch build commands below run from the runtime package directory. Supply Linux,
CMake 3.24+, a C++20 compiler, nlohmann_json 3.11+, Triton 2.69.0, CUDA, and
CUDA-enabled LibTorch with the C++11 libstdc++ ABI. CUDA-enabled LibTorch is
required even for CPU execution. Builds use installed dependencies without
fetching or installing them. Set `TRITON_ROOT` and `TORCH_ROOT` to their SDK roots.

### ONNX Runtime

Use Triton's stock `backends/onnxruntime/libtriton_onnxruntime.so` with its
matching ORT libraries. No additional ONNX backend build is required.
See [Session Options](../../docs/source/runtime/session_options.rst) for
per-node TensorRT acceleration.

### PT2 / NativeRT

The PT2 instance source documents raw-archive I/O and device placement.
Models use `max_batch_size: 0` and coupled responses. Preserve input-mutation
isolation, CPU/pinned/CUDA response buffers independent of model placement, and
synchronous completion before request release, including failures.

Supply a NativeRT implementation matching LibTorch. Configuration checks its
headers and linkage. The source-build recipe in `torch/nativert` supports
PyTorch source with submodules from the same release as LibTorch (2.12.1 or
newer; CI uses 2.15.0). `torch_version.cmake` enforces the match and warns
about releases newer than `LEAPP_NATIVERT_NEWEST_TESTED_TORCH_VERSION`. When
moving CI to a new PyTorch release (`.github/scripts/runtime-backends.sh`),
bump that value to the same major.minor in the same change, and update the
feedstock's `libtorch_version` and `pytorch_sha256` when it moves too:

```sh
cmake -S src/engines/triton/backends/torch/nativert -B target/nativert-source \
  -DCMAKE_BUILD_TYPE=Release -DPYTORCH_SOURCE=/path/to/pytorch-v2.15.0 \
  -DTORCH_ROOT="$TORCH_ROOT"
cmake --build target/nativert-source -j4
```

This builds the raw-program dispatcher path without Python bindings, optional
static kernels requiring private ATen symbols, or CUDA Triton/AOTInductor
delegates. Pass the resulting library to the PT2 plugin build:

```sh
cmake -S src/engines/triton/backends/torch/pt2 -B target/pt2-backend \
  -DCMAKE_BUILD_TYPE=Release -DTRITON_ROOT="$TRITON_ROOT" \
  -DTORCH_ROOT="$TORCH_ROOT" \
  -DNATIVERT_LIBRARY="$PWD/target/nativert-source/libleapp_nativert.so"
cmake --build target/pt2-backend -j4
cmake --install target/pt2-backend --prefix "$PWD/target/plugins"
```

The installed library is
`target/plugins/backends/leapp_pt2/libtriton_leapp_pt2.so`. Make LibTorch,
NativeRT, Triton, CUDA, and backend dependencies discoverable through the dynamic
loader, for example with `LD_LIBRARY_PATH`.

For integration tests, also make the installed ONNX Runtime backend available:

```sh
mkdir -p target/plugins/backends/onnxruntime
ln -s "$TRITON_ROOT/backends/onnxruntime/"* target/plugins/backends/onnxruntime/
export LEAPP_TRITON_BACKENDS="$PWD/target/plugins/backends"
python tests/generators/generate_models.py --output target/triton-fixtures
python tests/generators/generate_pt2_models.py --output target/pt2-fixtures
cargo test --locked engines::triton::tests::nativert -- --ignored --test-threads=1
cargo test --locked public_pt2 -- --ignored --test-threads=1
```

Generate fixtures with matching PyTorch and an available CUDA GPU. The optional
checks cover weights, noncontiguous outputs, input mutation, concurrent requests,
dynamic and empty tensors, error recovery, integer tensors, incompatible archive
devices, and ONNX/PT2 ensembles. `LEAPP_TRITON_FIXTURES` and `LEAPP_PT2_FIXTURES`
override fixture directories.

### Warp operators

Native ONNX and PT2 include the Warp and Hugging Face tokenizer kernels. Set
`WARP_ROOT` to the matching Warp SDK when running a Warp graph. Native ONNX
loads the Warp SDK on demand.

For Triton, build the Warp adapters with PyTorch matching NativeRT. Select the
ONNX Runtime header version shipped by Triton's ONNX backend, for example:

```sh
leapp-build-warp-runtime --build-dir /path/to/warp-build -- \
  -DLEAPP_WARP_ONNXRUNTIME_VERSION=1.24.4 -DCMAKE_INSTALL_LIBDIR=lib
```

Use your installed backend's version; omitting the setting uses Python's ONNX
Runtime version. Alternatively, supply `-DORT_INCLUDE_DIR=/path/to/headers`.
`-DWARP_ROOT`, `-DTorch_DIR`, and `-DCUDAToolkit_ROOT` select existing SDKs;
the build does not install them. Keep Warp's export and runtime releases aligned.
Replay requires CUDA even for CPU model instances.
The runner supports CUDA device 0 only. ONNX GPU models use a CUDA custom-op kernel,
keeping replay tensors on the GPU; CPU models retain host staging. The embedded
archive is copied to host once when loading. Warm each model serially before
concurrent inference.
PT2 model unload releases expired Warp cache entries while preserving live models.
Retained Warp results remain valid across subsequent runs and session closure;
the adapters continue to own their internal replay buffers.

Install the adapters and link them beside the backends under
`LEAPP_TRITON_BACKENDS`. Use local backend directories as above so the links do
not modify the Triton SDK:

```sh
cmake --install /path/to/warp-build --prefix "$PWD/target/plugins"
ln -s ../../lib/libleapp_wrp_onnx_custom_op.so \
  target/plugins/backends/onnxruntime/libleapp_wrp_onnx_custom_op.so
ln -s ../../lib/libleapp_wrp_torch_custom_op.so \
  target/plugins/backends/leapp_pt2/libleapp_wrp_torch_custom_op.so
```

Make the selected Warp `bin/`, LibTorch `lib/`, and CUDA library directories
available to the loader, alongside NativeRT and Triton, through `LD_LIBRARY_PATH`
or an explicitly configured `CMAKE_INSTALL_RPATH`. The installation contains the
LEAPP adapters; the SDK libraries stay in their existing locations.

Triton session construction discovers adapters for the backends used by the bundle.
Absent adapters leave ordinary models unchanged; Warp models need their adapter
installed. An invalid installed adapter causes a load error, even for ordinary
models using that backend. PT2 loads the library before creating model instances
and retains its handle until those instances are destroyed.

Generate and run the optional integration fixtures from this package directory:

```sh
python tests/generators/generate_warp_models.py --with-tokenizer --output target/warp-fixtures
export LEAPP_WARP_FIXTURES="$PWD/target/warp-fixtures"
export WARP_APIC_TMPDIR="$(mktemp -d)"
LEAPP_TEST_ENGINE=triton cargo test --locked engines::tests::warp -- --ignored --test-threads=1
cargo test --locked engines::triton::tests::warp -- --ignored --test-threads=1
```

### TorchScript

The TorchScript instance source documents positional ports and supported
returns. Preserve the PT2 mutation-isolation and response-completion guarantees.
Reset restores session feedback/defaults, not mutable state inside shared models.

```sh
cmake -S src/engines/triton/backends/torch/jit -B target/torchscript-backend \
  -DCMAKE_BUILD_TYPE=Release -DTRITON_ROOT="$TRITON_ROOT" \
  -DTORCH_ROOT="$TORCH_ROOT" -DBUILD_TESTING=ON
cmake --build target/torchscript-backend -j4
ctest --test-dir target/torchscript-backend --output-on-failure
./target/torchscript-backend/torchscript_backend_test cuda
cmake --install target/torchscript-backend --prefix "$PWD/target/plugins"
python tests/generators/generate_torchscript_models.py --output target/torchscript-fixtures
cargo test --locked engines::tests::torchscript -- --ignored --test-threads=1
```

The installed library is
`target/plugins/backends/leapp_torchscript/libtriton_leapp_torchscript.so`.
Use the same backend directory and loader setup as the PT2 plugin. Integration
checks require ONNX Runtime and PT2 for mixed ensembles. They cover positional
ports, mutation isolation across inputs and ensemble consumers, feedback after a
failed mutation, dynamic shapes, integer tensors, nested subgraphs, and backend
coexistence. `LEAPP_TORCHSCRIPT_FIXTURES` overrides the fixture directory.

## Python binding validation

Generate ONNX fixtures with `tests/generators/generate_models.py`, then run from the Rust
package directory:

```sh
LEAPP_TRITON_FIXTURES=target/triton-fixtures \
LEAPP_TRITON_BACKENDS=target/public-api-backends \
LEAPP_TEST_CUDA=1 python -m pytest bindings/python/tests
```

Install pytest, PyTorch and CuPy for the complete interoperability suite.
C++ bindings are a separate crate and are not needed to use this package.

## C++ binding validation

Generate fixtures with `tests/generators/generate_models.py`. Configure with
`BUILD_TESTING=ON`, `LEAPP_FIXTURES` pointing to the generated directory, and
`LEAPP_TEST_BACKENDS` pointing to the installed backends. Set
`LEAPP_TEST_CUDA=ON` to compile CUDA input/output tests with the CUDA SDK.
Tests default to native execution; set `LEAPP_TEST_ENGINE=triton` to exercise
Triton. Then run:

```sh
cmake --build target/cxx-build -j
ctest --test-dir target/cxx-build --output-on-failure
```

Also run `bindings/cxx/tests/consumer` against the installed SDK without Rust
sources or generated bridge headers. Python tests cover the shared lifecycle too.


## Runtime distribution and backend environments

Consumer installation is in Sphinx.

- **PyPI and crates.io:** `leapp-rt` is reserved on both. Release wheels, the
  sdist and the crate come from `runtime-release.yml` (below).
- **conda-forge:** the `leapp-feedstock` recipe builds `leapp-rt`,
  `libleapp-rt`, `leapp-backend-onnx` (`cpu`/`cuda`),
  `leapp-backend-torchscript`, `leapp-backend-nativert` and
  `leapp-backend-tensorrt` against conda-forge's ONNX Runtime, LibTorch and
  TensorRT (`libnvinfer`). The native runtime looks in
  `$CONDA_PREFIX/lib/leapp/native-backends` when the directory exists.
  The Python binding also checks its own installation prefix.
  An explicit `LEAPP_NATIVE_BACKENDS` selects the caller's directory. No
  output depends on a package another CI job builds. aarch64 builds natively
  because the C++ binding does not support cross-compiling. Every LEAPP package
  declares
  Apache-2.0. The Python binding ships `leapp-install-onnx-tensorrt`; the native
  ONNX backend ships the same Bash script as `leapp-install-onnx-tensorrt-native`.
  It installs a private native SDK on demand and extracts the matching provider
  from conda-forge's Python package. Retire this workaround when upstream ships
  the provider with the native ORT libraries.
- **Bazel Central Registry:** the docs use `bazel_dep(name="leapp_rt")`. The
  module compiles the shared Warp and tokenizer sources through symlinks that
  leave `packages/leapp-rt`, so the registry `source.json` must use the
  `leapp_rt-bazel-VERSION.tar.gz` release asset, not the GitHub tag archive with
  `strip_prefix`. `runtime-bazel.sh` tests the same archive.
- **Backend wheels:** release wheels include the plugins LEAPP compiles.
  For local builds, `package-wheels` builds standalone plugin wheels.
  The extras require PyPI's `onnxruntime`/`onnxruntime-gpu`, `torch`,
  `nvidia-cuda-runtime` and NVIDIA's `tensorrt-cu13-libs`. The Linux x86-64
  ORT GPU wheels tested here include the TensorRT provider and require
  TensorRT 10 libraries for it. The engine extra supplies TensorRT 11.

Supported targets are CUDA 13 on `linux-64` and `linux-aarch64` (ARM servers
and Jetson with JetPack 7), plus CPU-only ONNX. The native ORT provider helper
passed cold/warm LEAPP inference on JetPack 7.1 Thor with TensorRT 11.5.
For serialized TensorRT plans on Jetson, NVIDIA supports its 11.4.1 SDK on
JetPack 7.2.2 or later. CUDA 12 and JetPack 6 are outside the supported targets.

### Core release artifacts

Run with Python 3.12+, Rust, Maturin, cargo-deny 0.20.2, and the workspace
dependencies available:

```sh
python packaging/licenses.py --check
python packaging/check_release.py
cargo deny --locked --workspace check licenses advisories
cargo package --locked -p leapp-rt --list
cargo package --locked -p leapp-rt
python packaging/check_release.py --crate target/package/leapp-rt-*.crate
python packaging/build_sdist.py
```

`build_sdist.py` uses Maturin to include the core and shared binding sources. It
prunes the unrelated C++ workspace entries from the source archive's Cargo lock
file without changing any retained dependency version. The resulting archive
builds with `--locked`. The shared `runtime-build.yml` workflow checks the tag
and versions, runs `cargo publish --dry-run`, and stages the CUDA 13 plugins
into that archive before building one `cp311-abi3` manylinux_2_39 wheel per
architecture. Pushing a new `runtime-vVERSION` tag triggers
`runtime-release.yml`, which calls that builder and then `release-draft.yml`
to attach its validated artifacts to a GitHub release draft.
Both wheels build on GitHub-hosted runners without a GPU, so the release does
not run the CUDA install check (`check_installation.py --cuda`); run it
manually on x86-64 and aarch64 GPUs. Native x86-64 and aarch64 runners audit the
stable ABI and install the same wheel on CPython 3.11–3.14. CPU DLPack tests
must pass on all eight combinations before the release assets are uploaded.
The Python 3.12 legs also install the wheel's TorchScript/NativeRT extras and
run CPU inference through its bundled plugins. Native Rust and installed C++
consumers build on both architectures, and Bazel tests consume the exact archive
that is attached. Assembly requires both wheels, the crate, the sdist, the
Bazel archive and both native ORT archives. `SHA256SUMS` covers all seven files.

`.github/scripts/runtime-onnx.sh` pins the finished ORT archive per architecture.
CI first tries the GitHub release named by `source_version`, then a matching
unexpired Actions artifact from this repository. If neither is available,
it packages the native libraries from the pinned Triton 26.09 NGC layer.
The public ARM64 ZIP lacks the TensorRT provider. Every path must match the
checked-in archive SHA-256 before extraction. The native consumers test CPU
inference again for each LEAPP release.

Keep `source_version` at the first runtime release shipping those bytes across
ordinary version bumps. When changing ORT, update the source release, image,
layer, library version and notices together. Run the script locally without
`GH_TOKEN` for each architecture. A mismatch prints the new digest. Update
both archive hashes, rerun and review the new contents and provenance.
Before publishing, test the exact archives on x86-64 and Jetson with CUDA 13,
cuDNN 9, TensorRT 11 and matching CuPy installed:

```sh
python tests/deployment/check_onnx_tensorrt.py --archive-root "$sdk" \
  --fixtures target/triton-fixtures --cache "$(mktemp -d)"
```

For the standalone C++ check, configure `bindings/cxx/tests/consumer` against
the installed runtime with `-DLEAPP_TEST_CUDA=ON`. With CUDA, cuDNN and TensorRT
on the library path, run the built consumer twice to check cold and warm starts:

```sh
(
  set -e
  export ORT_DYLIB_PATH="$sdk/lib/leapp/native-backends/onnxruntime/libonnxruntime.so"
  cache=$(mktemp -d)
  for pass in cold warm; do
    "$build/consumer" target/triton-fixtures/feedback.yaml native --onnx-tensorrt "$cache"
    for engine in "$cache"/*.engine; do test -s "$engine"; done
    stat -c '%n %s %y' "$cache"/*.engine > "$cache/$pass"
  done
  diff -u "$cache/cold" "$cache/warm"
)
```

Verify both loaded library paths, cold inference and engine cache reuse.
The older managed SDK uses separate dependencies. Do not use its test result
to qualify the native archive.

The exporter uses `publish.yml` and the shared `exporter-build.yml` for its
`v*` and `release-v*` tags. Follow `CONTRIBUTING.md` to review and publish the
draft manually. Never mark a runtime release as Latest.

`release-rehearsal.yml` checks every PR targeting `main`, including forks.
Runtime files, shared native operator sources and shared release inputs trigger
both builders. Exporter-only changes run just the exporter build. Markdown and
reStructuredText files in either package do not trigger builds.
Its required check is `Release rehearsal`; failed change detection or a failed,
cancelled, skipped or missing required build fails that check. Unrelated PRs
into `main` return success without running the expensive builders.
The rehearsal uses temporary local runtime tags in isolated CI checkouts so
the production provenance checks remain active; it never pushes those tags.
Both builders have read-only repository permissions and only save workflow
artifacts. Only the shared draft job can write release assets. The
rehearsal does not contact Kitmaker or publish to crates.io or conda-forge;
those external services remain separate release steps.

This workflow produces the core crate, Python sdist and wheels, and the
Bazel module source archive. Conda packages come from the conda-forge feedstock. `--auditwheel skip` is only for the local SDK
producer's Conda packages.

`check_release.py` checks versions and the core crate's contents. The crate keeps
Rust tests needed by source builds and only three explicitly listed YAML fixtures,
each limited to 64 KiB. The archive check rejects exported models and unexpected
payloads and enforces a 10,000,000-byte compressed size limit.

Runtime CI and release attachment both run cargo-deny against `deny.toml`.
When a dependency update needs a new license or changes the version of a crate
with a license exception, review the policy change with OSRB.

`dependency-licenses.csv` inventories all external crates in `Cargo.lock`,
including build-only, inactive-feature, and other-target dependencies. Its
non-Cargo SDK and tool entries are maintained separately. After updating the
lockfile, run `python packaging/licenses.py` to refresh the Cargo rows and
`bindings/python/THIRD-PARTY-NOTICES.txt`. The generator verifies published crate
archive checksums against the lockfile and preserves upstream license expressions
and notice texts. It reads Cargo's archive cache, downloading missing archives
from crates.io. CI rejects stale generated files.

The Python sdist and wheels include these dependency notices alongside LEAPP's
license through the Python project's `license-files` metadata. Identical notice
texts are included once with their source packages listed. The notices cover
the workspace's locked crates and vendored schema/header; they do not imply
that every listed dependency is linked into every wheel.

CI and each release-wheel job run `auditwheel show` and check the wheel archive
and ELF imports. The core extension can import only system libraries.
Release wheels also include the expected LEAPP plugins. The complete reports are retained as
`runtime-wheel-audit*` workflow artifacts. To audit a release wheel:

```sh
python -m pip install auditwheel==6.8.2
python packaging/check_release.py --bundled --wheel target/wheels/*.whl
```

The runtime version is independent of the exporter version. Keep the runtime's
Cargo manifests, Python metadata, CMake version, and lockfile aligned when
preparing a release, and keep the packaged license copies synchronized with the
repository license.

### Package selection

These are the local producer's packages. The conda-forge feedstock publishes a
smaller set (see above): no `leapp-libs-*`, `leapp-onnx-cuda`, Triton or Warp
packages, and the CUDA provider comes with the `cuda` build of
`leapp-backend-onnx`.

| Package | Contents |
|---|---|
| `leapp-rt-environment` | Backend discovery configuration; no SDK libraries |
| `leapp-backend-onnx` | Native ONNX Runtime installation |
| `leapp-backend-torchscript` | Native TorchScript plugin |
| `leapp-backend-nativert` | NativeRT library and native plugin |
| `leapp-backend-tensorrt` | Native TensorRT engine plugin and TensorRT runtime |
| `leapp-triton-{backend}` | Selected backend's Triton adapter and server dependencies |
| `leapp-triton-onnx-cuda` | GPU variant of the Triton ONNX adapter, with the stock SDK's matching TensorRT provider and builder resources |
| `leapp-onnx-cuda` | Optional ONNX Runtime CUDA provider and runtime dependencies |
| `leapp-warp-triton-{backend}` | Optional Triton Warp adapter |
| `leapp-libs-warp` | Vendor Warp runtime used for native replay |
| `leapp-rt-python`, `leapp-rt-cxx` | Optional local bindings, built with `--bindings`, for development builds |

`leapp-libs-*` dependencies resolve once per environment. Core-only installs
contain no model SDKs; backend dependencies follow the engine/loader contracts
above. Consumer packages exclude compilers, exporters, SDK headers, and build
tools, except the public LEAPP/DLPack headers in the C++ package.

Builds target the native Linux architecture (`linux-64` or `linux-aarch64`). SDK
versions are inspected and recorded; the runtime and adapters enforce their
compatibility requirements. Python and build tools are pinned in `pixi.toml` and
`pixi.lock`. Maturin builds the core Python wheel with the CPython 3.11 stable ABI.

The producer declares a minimum glibc version with `--glibc`; packaging rejects
binaries for another architecture or requiring newer glibc symbols. This check
does not replace testing on the intended deployment OS. Builds on Jetson also
record the detected L4T release. Create their consumer environments on that release;
the generator and deployment audit reject mismatches. Pixi does not detect L4T
by default, so moving a manifest and running `pixi install` alone does not validate
Jetson compatibility. ARM server and Jetson packages from this producer are not
interchangeable merely because both use aarch64. For conda-forge packages, check SDK support on JetPack 7. The
TensorRT 11.5 packages target servers.

PR CI installs the core wheel and optional pip extras in fresh containers
without Pixi, with the third-party packages from PyPI. It checks the `onnx`
extra on CPU without loading CUDA, `onnx-cuda`, TorchScript and NativeRT on
CPU and CUDA, and TensorRT engines on CUDA. The core wheel is
shared across these trials; each extra gets a separate consumer environment.

### Install an application environment

Use [Manual Build](../../docs/source/runtime/manual_build.rst) for consumer
creation and CPU/CUDA selection. Internal engine variants use `--engines triton`
or `--engines native triton` (native is the default); `--warp onnx` adds Warp.
Warp requires CUDA even for CPU model instances. Dependency-only Rust/C++
consumers use `--binding none`. Install the ONNX TensorRT provider with the deployment helper. Deployment needs a compatible OS and
GPU driver, not a build container or CUDA SDK.

The generated manifest pins the Python core version and local channel's exact build. Commit the consumer's
`pixi.toml` and generated `pixi.lock` with your application. To add another backend,
use the same version and the build string recorded in the channel's `packages.json`:

```sh
build=$(python3 -c 'import json; print(json.load(open("target/packaging/channel/packages.json"))["build"])')
pixi add --manifest-path target/my-app/pixi.toml "leapp-backend-torchscript ==0.1.0 $build"
pixi remove --manifest-path target/my-app/pixi.toml leapp-backend-torchscript
```

An upgrade must update the core and selected plugins together. A PyPI consumer
requires its backend channel to have been built from the clean matching
`runtime-vVERSION` tag. Local development bindings and plugins share an exact
package build. Dependency-only Rust/C++ consumers must build the core from the
same revision recorded in `packages.json`; Cargo/CMake dependencies are managed
by the application.
The package build identifier comes from the source and SDK library checksums;
it is package metadata, not a new versioned runtime interface.

Activation selects the installed backend directories. Explicit
`LEAPP_NATIVE_BACKENDS`, `LEAPP_TRITON_BACKENDS`, `TRITON_ROOT`, `CUDA_ROOT`, and `ORT_DYLIB_PATH` overrides
retain their existing behavior. Libraries use relative ELF search paths, so
installation does not need `LD_LIBRARY_PATH`. Do not inherit an SDK's
`LD_LIBRARY_PATH` when testing or deploying an isolated environment.

### Build pip backend wheels

`payloads.py` collects and relocates SDK libraries for `channel.py` (Conda)
only. `wheels.py` packages just the compiled plugins (and
`libleapp_nativert.so`) from `stage/`, one wheel per TorchScript, NativeRT and
TensorRT backend. `wheels.provider` maps each library a plugin links to the
PyPI package that installs it and its `site-packages` directory, with the same
ranges as the conda-forge feedstock: LibTorch to `torch` within the SDK's minor
release (its C++ ABI changes between minors; exactly the SDK's release for
NativeRT, compiled against its internals), `libcudart` to `nvidia-cuda-runtime`
(`nvidia/cu13/lib`), and TensorRT to `tensorrt-cuXX-libs` from the SDK's release
to the next major (`tensorrt_libs`; users build engines with the installed
release). Keep these ranges aligned with the feedstock. CI builds the pip
TensorRT plugin and its check's engines against conda-forge's TensorRT, pinned in
`.github/scripts/runtime-backends.sh`; bump it with the feedstock, not with the
Triton image. That script also writes a pip constraint for the same release
beside the engines, because the extra accepts any newer TensorRT 11. The RUNPATH points at
those directories; packaging fails on a library no PyPI package provides. glibc,
`libstdc++` and `libgcc_s` come from the system. The builder checks their
required symbol versions against auditwheel's architecture-specific policy.
LEAPP-built wheels, bundled plugins and Conda packages declare `Apache-2.0`;
third-party code compiled into them is covered by shipped notice files, not by
the license expression. Packages that redistribute vendor libraries declare
`LicenseRef-Vendor-Notices`. Both Torch wheels include PyTorch and LLVM-derived
C++ header notices. NativeRT also requires its adapter, implementation library and notices for
nlohmann/json, fmt and concurrentqueue from the matching source or SDK. ONNX has
no wheel: its extras require `onnxruntime` or `onnxruntime-gpu` directly.

`lrt/_backends.py` runs when a native session opens; the binding passes it the
bundle and execution device. Plugin manifests record the provider packages and
relative paths of their ELF dependencies. If pip reuses a provider in another
prefix, discovery preloads those libraries from their installed locations
when the corresponding backend is selected. If Torch and its NVIDIA dependencies
span multiple prefixes, the first Torch session uses PyTorch's own loader for
transitive CUDA dependencies. Discovery runs once and records any problem per backend; `configure`
raises only those for backends the bundle uses, so a broken `torch` does not
block ONNX bundles. An explicit `ORT_DYLIB_PATH` or a custom
`LEAPP_NATIVE_BACKENDS` at the first session overrides ORT discovery.
The default Pixi backend directory remains compatible with the managed SDK.
With pip-installed ORT, discovery sets
`ORT_DYLIB_PATH` to the installed package's `capi/libonnxruntime.so.*` without
importing it (that would load a second ONNX Runtime), and `CUDA_ROOT` to
`nvidia/cu13`. ONNX Runtime's CUDA provider has no RUNPATH, so for CUDA execution of ONNX bundles
with `onnxruntime-gpu` it preloads the NVIDIA libraries listed in
`onnxruntime.preload_dlls()`. `onnxruntime` and `onnxruntime-gpu` share one
folder, and uninstalling either removes files the other installed. Discovery
checks the installed packages' RECORD (read directly: `Distribution.files`
skips missing files from Python 3.12), sizes and the library hash. It accepts
an intact package, and with both installed only an intact CUDA build; otherwise
it names the problem and the pip commands that keep one. It also reports a
CPU-only `torch` for Torch bundles when a Torch plugin is installed.
Release wheels bundle every plugin regardless of extras, so each plugin
manifest records the requirements `wheels.provider()` emitted, and discovery
checks the installed versions before loading a plugin, naming the extra to
install. Until one plugin's requirements are met, discovery leaves
`LEAPP_NATIVE_BACKENDS` unset so the core keeps its `$CONDA_PREFIX` and
`/opt/leapp-rt/backends` defaults.

pypi.org hosts only a build stub for `tensorrt-cu13-libs` that fetches the wheel
from `https://pypi.nvidia.com`, so `--only-binary` installs need that index.
The core wheel includes the manual ONNX TensorRT helper. Triton and Warp use Pixi/manual installation. On an SDK host configured below:

```sh
pixi run build-runtime --output target/pip-sdk --glibc 2.39 \
  --backends torchscript nativert --cuda --sdk-origin "$SDK_ORIGIN"
pixi run package-wheels --input target/pip-sdk
python -m pip wheel --no-deps --wheel-dir target/wheels ./bindings/python
python -m pip install target/wheels/leapp_rt-*.whl \
  target/pip-sdk/backend-wheels/leapp_rt_{torchscript,nativert}_cuda13-*.whl
```

Supply `TORCH_ROOT` and matching `PYTORCH_SOURCE` as required by the producer,
and build against the same `torch` release PyPI publishes (its Linux wheels use
CUDA 13), so the requirement resolves to a matching build.

`SDK_ORIGIN` is an immutable reference to the SDKs: an image digest
(`nvcr.io/...@sha256:...`) or a download URL followed by `#sha256=` and the
archive hash, with several separated by `;`. CI computes it in
`.github/scripts/runtime-backends.sh` and `ci.yml`.

Backend wheels normally require the clean matching `runtime-vVERSION` source.
For a development build from another revision, add `--allow-unreleased` to
`package-wheels`, build the core wheel from the same checkout, and install that
wheel with the standalone plugin:

```sh
python -m pip install target/wheels/leapp_rt-*.whl \
  target/pip-sdk/backend-wheels/leapp_rt_torchscript_cuda13-*.whl
```

Use the wheel filename for your architecture. `--allow-unreleased` does not
publish. All plugin wheels must come from one producer build; SDK changes need
a new backend release, not mixed builds under one distribution version.

The extras use CUDA 13. Standalone plugin wheels pin the core version and
share `_leapp_rt_backends`. Release wheels use `_leapp_rt_bundled_backends`.
Neither Pixi activation nor `LD_LIBRARY_PATH` is needed.

The platform tag is `manylinux_<glibc>_<arch>`. It describes the Linux ABI.
Jetson support also depends on the vendor SDK. The published TensorRT 11.5
wheel targets servers, and Jetson builds use the JetPack-supported SDK.

### Build a local channel

Run on the target architecture in a trusted, compatible SDK environment. Install
[Pixi 0.84 or newer](https://pixi.prefix.dev/latest/installation/), then run from
`packages/leapp-rt`. The producer environment in `pixi.toml` is separate
from every generated consumer environment.

```sh
pixi install --locked
export TRITON_ROOT=/opt/tritonserver
export CUDA_ROOT=/usr/local/cuda
export TORCH_ROOT=/path/to/torch
export PYTORCH_SOURCE=/path/to/pytorch-v2.15.0-with-submodules
export TENSORRT_ROOT=/path/to/TensorRT
# Make these SDK libraries resolvable for builds and dependency inspection.
export LD_LIBRARY_PATH=/path/to/sdk/libraries

pixi run build-runtime --glibc 2.39 \
  --backends onnx torchscript nativert tensorrt --engines native triton --cuda \
  --sdk-origin "$SDK_ORIGIN"
pixi run package-runtime
```

For native CPU ONNX, supply only `ORT_DYLIB_PATH` pointing to its shared library
and the matching license files. This can be an independent ONNX Runtime SDK:

```sh
export ORT_DYLIB_PATH=/path/to/onnxruntime/lib/libonnxruntime.so
pixi run build-runtime --backends onnx --glibc 2.28 \
  --sdk-origin "$SDK_ORIGIN"
pixi run package-runtime
```

With no backends or explicit engines, the producer creates only discovery
configuration and requires no SDK. For unreleased development builds, add
`--bindings python` to the producer command
and `--core-source channel` to the consumer command. Local C++ validation can use
`--bindings cxx` and `--core-source channel --binding cxx`; public C++ integration
uses CMake source builds. The local binding packages are not public release
artifacts.

With Triton selected, the producer packages the SDK’s stock ONNX Runtime adapter.
A CUDA build of that adapter requires the matching TensorRT provider in the
SDK’s `backends/onnxruntime` directory and TensorRT’s standard plugin and
builder resources beside the linked `libnvinfer`. The consumer selects the GPU variant for
`--backends onnx --engines triton --cuda`; native-only consumers use the
one-time helper. In a combined installation both engines can use the stock
provider, and the private helper SDK takes precedence for native ONNX.

Build natively with each architecture's SDK; CUDA, PyTorch, and TensorRT are
not cross-compiled. `--glibc` declares the deployment baseline, not the build-host
version. NativeRT uses matching PyTorch sources against prebuilt LibTorch through
the existing CMake target; missing/incompatible SDKs must fail, not omit a backend.

Plugin builds need the SDK's C++ compiler and compatible CUDA toolchain. Pixi
locks Rust, Python, Maturin, CMake, Ninja, LIEF and rattler-build for both
architectures. SDK acquisition remains explicit: supply an immutable vendor
artifact origin, preserve its licenses, and use matching headers and libraries.
`build.json` and package metadata record source and tool versions; every copied
SDK library has its origin and SHA-256 recorded.

LIEF sets the packaged libraries' relative lookup paths. Conda-forge's
rattler-build still installs patchelf transitively, but this workflow does not
invoke it. Neither relocation tool is included in consumer environments.

`--backends onnx tensorrt --engines native triton` selects producer work.
The `tensorrt` backend is packaged for both engines. Backends and local bindings are
opt-in; `--engines native` is the default. To package Warp for native, pass
`--cuda --warp /path/to/warp-sdk`. For Triton or a channel with both engines,
build the [Warp adapters](#warp-operators) against the same SDK and pass
`--cuda --warp /path/to/adapter-libraries`.

Outputs are under ignored `target/packaging/`:

- `stage/`: original compiled outputs, preserved across packaging attempts.
- `payloads/`: relocated package files, licenses and provenance.
- `channel/`: `.conda` packages, repository metadata and `packages.json` with
  compressed sizes, installed sizes and exact dependency specifications.
- `recipes/`: generated recipes for the shared recipe template.

Use a new `--output` directory for another source build and pass that directory
to `package-runtime --input`. Packaging inspects trusted SDK binaries with `ldd`,
resolves their transitive dependencies, and includes known dynamically loaded
ORT/cuDNN/NVRTC libraries. Missing libraries or licenses fail packaging.
For standalone nlohmann/json installations without a packaged notice, set
`NLOHMANN_JSON_LICENSE` to the MIT license shipped with the headers used
by the Triton Torch adapters. Driver libraries and glibc stay on the host.
Vendor libraries live under
`lib/leapp/vendor`; they cannot overwrite Conda's Python dependencies.

No public redistribution is implied by producing a local package. Vendor license
notices travel with each payload. Public conda packages come from the conda-forge
feedstock instead.

### Validate deployment

For a package smoke check, generate fixtures only for the selected backends in
the SDK build environment. Core-only checks need no model fixtures. TensorRT
plans must be generated on the target GPU.
Copy the fixtures and `tests/deployment/` into a clean runtime container, without
mounting the source SDK or producer environment. Set the existing fixture variables
from [AGENTS.md](#minimal-backend-installations).

Install one consumer at a time and run:

```sh
pixi run --manifest-path /app/pixi.toml python /tests/check_packages.py \
  --backends onnx --engines native --cuda --report /results/onnx.json
```

After installing the managed provider, use the same audit command. It detects
the SDK and exercises native ONNX TensorRT.
For Triton, `--backends onnx --engines triton --cuda` tests cold compilation,
warm cache reuse, and verifies the mapped provider belongs to the installed
Triton SDK package. The GPU CI audit runs in a fresh deployment container.

The audit runs selected engines/backends and Warp adapters, rejects build tools
and unselected runtimes, checks file hashes/library isolation, and records loaded
paths and package sizes. It uses `--installed-only`; missing-backend execution
belongs to the [minimal-installation matrix](#minimal-backend-installations).

For release validation, repeat for core only (omit `--backends`), each individual
backend, ONNX + TensorRT, and TorchScript + NativeRT. Compare the core hashes
between reports: they must remain identical. Also run the existing C++ installed
consumer and test a second installation prefix, backend add/remove, and rejection
of mismatched builds. The audit already exercises mixed ONNX/TensorRT graphs
and installed Warp adapters where selected. A clean consumer container, not merely a
restricted backend directory in a full SDK container, is required for isolation
claims. Run the SDK/GPU matrix on configured workers before releasing those
backend packages.
