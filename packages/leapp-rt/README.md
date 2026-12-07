# LEAPP runtime (`leapp-rt`)

`leapp-rt` runs bundles exported by LEAPP from Python, C++ and Rust on Linux,
with ONNX, TorchScript and PT2 (NativeRT) backends on CPU or CUDA 13 GPUs,
including Jetson with JetPack 7.

- **Install:** `pip install leapp-rt`, `cargo add leapp-rt`, conda-forge
  `leapp-rt` / `libleapp-rt`, or the Bazel Central Registry module `leapp_rt`.
  See [Installation](../../docs/source/runtime/installation.rst).
- **Build from source:** see [Manual Build](../../docs/source/runtime/manual_build.rst)
  for the toolchain, SDKs, backend plugins and installation checks.
- **Use it:** see [Getting Started](../../docs/source/runtime/getting_started.rst).
- **Contribute:** see [AGENTS.md](AGENTS.md) for the layout, tests and release
  process.

| Directory | Contents |
|---|---|
| `src/` | Rust core (crate `leapp-rt`, import `lrt`): bundles, sessions, native and Triton engines |
| `src/engines/native/backends/` | Backend plugins loaded at run time |
| `bindings/python/` | Python binding (Maturin) |
| `bindings/cxx/` | C++ binding and CMake package |
| `packaging/` | Pixi producer for local channels and backend wheels |
| `tests/` | Integration tests, fixture generators and installation checks |
