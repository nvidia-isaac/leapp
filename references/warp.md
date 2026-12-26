# Warp inside a LEAPP pipeline

This is the complete Warp integration reference bundled with `leapp-integrate`. Read it before tracing Warp; a separate skill or source checkout is unnecessary. Consult the online [setup](https://nvidia-isaac.github.io/leapp/tensor_libraries/installation.html), [usage](https://nvidia-isaac.github.io/leapp/tensor_libraries/warp.html), [capture model](https://nvidia-isaac.github.io/leapp/tensor_libraries/warp_how_it_works.html), and [limitations](https://nvidia-isaac.github.io/leapp/tensor_libraries/warp_limitations.html) for the release used by the application.

LEAPP records Warp regions as `leapp::warp_runner` custom operations, embedding APIC archives and compiled kernel modules in an ONNX or PT2 model. It does not translate kernel bodies to Torch operators. Keep the full compute pipeline in one node by default; several Warp regions and Torch operations can share that node.

## Set up the export environment

Current export/capture requirements are Linux, Python >=3.11, a CUDA GPU, Warp >=1.20, and a matching CUDA toolkit with `nvcc`. Native builds also need a C++17 compiler (C++20 for PyTorch >=2.13) and CMake >=3.18. CMake downloads version-matched ONNX Runtime headers from GitHub. For an offline build, set `LEAPP_ONNXRUNTIME_INCLUDE_DIR` to a local directory containing the public headers for the installed ONNX Runtime version. Exports retain generated CUDA source so Warp can recompile an incompatible binary for the destination GPU. Kernels must use features supported by that GPU. Verify version-specific requirements before installing.

Use the application's environment and package manager. A default `leapp` installation does not install Warp support. The `executorch` extra conflicts with `warp-cu12`; use `warp-cu13` with it. Select **one** extra matching the CUDA toolkit (not merely the driver's maximum supported CUDA version):

```bash
python -m pip install "leapp[warp-cu12]"  # CUDA 12; respect the project's LEAPP version pin
# For CUDA 13, use "leapp[warp-cu13]" instead.
leapp-build-operators warp
leapp-build-operators warp --status
```

For an actual LEAPP source checkout managed by uv, `uv sync --extra test --extra warp-cu12` (or `warp-cu13`) is the alternative. Do not assume a downstream project defines these extras.

The CUDA extras select compatible `cupti-python` and keep LEAPP's CPU `onnxruntime`. Check `nvcc --version` and keep the CUPTI major aligned with the toolkit. The ONNX adapter stages CPU tensors through CUDA device 0 to execute Warp kernels. For GPU execution of the surrounding ONNX graph, follow the [ONNX installation guide](https://nvidia-isaac.github.io/leapp/guides/export/onnx.html#onnx-runtime-export-installation). Install only one ONNX Runtime wheel per environment because both wheels write to the same files.

The build command builds **both ONNX and PT2 native adapters** for export and validation. `--status` checks files. Verify capture separately with `wp.init()`, matching CUPTI and a two-pass export. Set `LEAPP_OPERATOR_BUILD_DIR` consistently for build and replay to isolate environments. Default discovery uses the user cache.

- Linux: `${XDG_CACHE_HOME:-~/.cache}/leapp/warp-runtime/build`
- Windows native runtime builds: `%LOCALAPPDATA%\leapp\warp-runtime\build`

No environment variable is required for a valid cached build. For isolation between environments, overrides are available:

```bash
export LEAPP_WARP_ONNX_CUSTOM_OP_LIBRARY="/path/to/libleapp_wrp_onnx_custom_op.so"
export LEAPP_WARP_PT2_CUSTOM_OP_LIBRARY="/path/to/libleapp_wrp_torch_custom_op.so"
```

Use actual built libraries in place of these example paths. An invalid override is an error, not a fallback to the cache. The shared cache is not versioned per environment. After changing Torch, Warp, ONNX Runtime, or CUDA, rebuild and restart processes that loaded the libraries. Account for other environments using that cache before replacing a shared build.

Windows library builds use corresponding `.dll` names and need `LEAPP_WARP_IMPORT_LIBRARY` pointing to `warp.lib`, which the Warp wheel does not ship. This build capability does **not** enable Linux-only LEAPP tracing on Windows. Capture uses CUPTI; replay of an exported bundle is a separate dependency check and is not inherently CUPTI-dependent.

## Capture and export

1. Initialize Warp with `wp.init()` before `leapp.start(..., global_patching=True)`. Keep global patching enabled.
2. Pass application inputs through `annotate.input_tensors` and use returned values. Public Warp calls involving actively traced Warp arrays participate in capture. Work on unrelated raw arrays may be absent from the export.
3. Execute the annotated path **at least twice** before stopping: discovery, then APIC capture. Calls and region ordering must agree. Repeated identical inputs alone are not a correctness test; also validate fresh values on the supported path.
4. Export with `"onnx"` / `"onnx-dynamo"` by default. `"pt2"` / `"exported-program"` is the other supported route. Legacy ONNX and JIT do not support these Warp bundles.

Save this example as `warp_demo.py` so Warp can inspect the kernel source. A file named `warp.py` shadows the installed package. It assumes setup is complete and CUDA device 0 is available:

```python
import torch
import warp as wp
import leapp
from leapp import annotate, InferenceManager


@wp.kernel
def scale_kernel(src: wp.array(dtype=wp.float32), dst: wp.array(dtype=wp.float32)):
    i = wp.tid()
    dst[i] = 2.0 * src[i]


wp.init()
leapp.start("warp_graph", global_patching=True)
try:
    for _ in range(2):
        source = wp.ones(8, dtype=wp.float32, device="cuda:0")
        x = annotate.input_tensors("pipeline", {"x": source})
        with annotate.warp_op("pipeline"):
            y = wp.empty_like(x)
            wp.launch(scale_kernel, dim=x.size, inputs=[x, y], device="cuda:0")
        result = torch.tanh(wp.to_torch(y))
        annotate.output_tensors("pipeline", {"result": result}, export_with="onnx")
finally:
    leapp.stop()
leapp.compile_graph(visualize=False, validate=True, strict=True)

manager = InferenceManager("warp_graph/warp_graph.yaml")
inputs = manager.get_mock_input()
fresh = torch.linspace(-1, 1, 8, device=inputs["pipeline/x"].device)
inputs["pipeline/x"] = fresh
actual = manager.run_policy(inputs)["pipeline/result"]
torch.testing.assert_close(actual, torch.tanh(2 * fresh).to(actual.device), rtol=1e-3, atol=1e-5)
```

In the application, use its existing kernels and compare replay with the original Warp pipeline on fresh inputs; the Torch expression above is just a simple oracle for this example.

## Automatic versus explicit regions

With global patching, public Warp calls touching active traced Warp values automatically open/continue a region. `wp.to_torch()`, Warp `.numpy()`, synchronization, and consumption by traced Torch operations close automatic regions. `wp.from_torch()` / `wp.from_numpy()` do not themselves close them. Use automatic regions when they match existing code; an explicit context is optional.

`annotate.warp_op("node")` protects a region until context exit. Only its node name currently controls capture; `inputs`, `outputs`, and extra keyword arguments do not select its boundary. Capture currently uses `cuda:0`, so this context is not a device-selection API. Keep synchronization, host readback, and unrelated CUDA work outside explicit regions.

A Warp operation must not consume active arrays owned by different nodes. Finish producers and rebind inputs in the consumer first. Equivalent full-range `wp.copy` can preserve a finished node's output identity; transformations/partial copies belong inside annotated compute.

## Constraints and process effects

- Boundary arrays need scalar or densely packed homogeneous dtypes. Logical `(B, N)` `wp.vec3` arrays are represented as `(B, N, 3)` float32. Heterogeneous `@wp.struct` arrays are unsupported at these boundaries.
- Warp inputs and outputs cannot have variable sizes when exporting a model; only `export_with=None` nodes may declare them.
- CPU Warp arrays can execute eagerly but cannot replay in the exported CUDA runner. Successful discovery does not prove export compatibility.
- Public Warp array APIs are traced. Keep geometry resources (`Mesh`, `Bvh`, `HashGrid`, `Volume`), `wp.Tape`, user-created CUDA graphs, and private `warp._*` calls outside traced regions.
- `from warp import launch`-style module aliases imported before `leapp.start()` are redirected for the session; locals, closures, containers, and default arguments holding Warp functions are not.
- Data-dependent changes to the sequence of host Warp calls can diverge between passes. This concerns captured call structure, not every conditional inside a kernel body.
- Capture disables Torch's CUDA caching allocator for the rest of the process. Warp compiler settings remain unchanged, including on import. `wp.config.enable_array_function_overrides` is set for the session and restored at `stop()`.
- Recompilation of retained CUDA source can add first-load latency; separate it from steady-state replay when measuring performance. The runtime caches recompiled code under `${XDG_CACHE_HOME:-~/.cache}/leapp/warp-apic` (override `LEAPP_WARP_APIC_CACHE_DIR`; headers `LEAPP_WARP_INCLUDE_DIR`), so only the first session on a GPU pays it. An unwritable cache recompiles every session.
- `leapp.start(warp_source_recovery=...)`: `"auto"` (default) exports a region binary-only with a warning when its source cannot be retained (external CUDA includes, MathDx/LTO links, LLVM-CUDA compilation, `strip_hash=True`); `"required"` rejects it; `"off"` never retains source. Export and replay need the exact same Warp version.

## Troubleshooting and delivery

| Symptom | Check |
|---------|-------|
| No Warp backend / runtime missing | Matching extra, `leapp-build-operators warp --status`, initialization before start, global patching, and valid overrides. |
| `output_tensors` receives non-traced tensors after `wp.to_torch` | Warp backend absent; `start()` installs none silently. Build the runtime, call `wp.init()` before `start()`, check `--status`. |
| CUPTI initialization fails | CUPTI and toolkit major versions match; do not randomly upgrade packages. |
| Missing second APIC capture pass | Execute the same annotated path twice in one session. Dry-run still needs a second discovery-path replay even though APIC capture is skipped. |
| More regions / segment diverged | Compare host call sequence and boundaries between passes; reset relevant application state without changing intended semantics. |
| Unsupported export backend | Use ONNX Dynamo or PT2; legacy ONNX is not a Warp fallback. |
| CPU ONNX Runtime fails to replay Warp | Check CUDA device 0, the native adapter and the Warp version. The default CPU provider can run the adapter. |
| Cross-context / owner-token error | Keep one node per active operation; leave explicit regions before another node starts. |
| Replay mismatch | Inspect inputs, mutations, region boundaries, and logs; compare fresh inputs with the original before changing tolerances. |
| Replayed sample 0 differs | The export keeps undeclared state between calls, usually an array allocated outside the node that is reset and then accumulated into. Declare it with `annotate.register_buffer()` or allocate it inside the node. |

## Runtime deployment

Deliver the full bundle and match the Warp release used for export. Verify CUDA device 0 even for CPU model placement. Warm each model serially before concurrent use and compare fresh inputs on the deployment host.

- **Native `leapp-rt`** includes the Warp operator. Provide the matching Warp SDK and NVIDIA driver. Python can discover an installed `warp-lang` package. For C++ or Rust, set `WARP_ROOT` to the SDK directory unless the build bundles it. An explicit `WARP_ROOT` takes precedence.
- **Triton and `InferenceManager`** need separate adapters. Run `leapp-build-operators warp` against the deployed ONNX Runtime and LibTorch and expose Warp's `bin/` directory to the library loader. Verify the adapter for the selected backend.

## Only when maintaining LEAPP itself

Traced CUDA Warp-to-Torch conversions use zero-copy DLPack across supported PyTorch versions. CUDA graph allocation pointers are not device-queryable before the first graph launch, so older PyTorch's CUDA array-interface conversion cannot wrap them during capture. Preserve allocation ownership, gradient buffers, and stream ordering when changing this conversion.

For internal changes, use the tracing-maintenance skill if available. Traced Torch operations (including views/indexing) must close a pending automatic Warp region **before eager execution or extracting FX argument proxies**. Closing only at FX insertion can preserve stale proxies; view operations may have no CUDA callback. Internal paused work and explicit owner-protected regions retain their lifecycle. In source checkouts, relevant regression coverage includes `tests/unit_tests/test_warp_torch_boundaries.py` and `test_torch_view_consumes_pending_warp_output` in the Warp functional suite. After capture, identify Warp runners by op target (`iter_warp_runner_nodes`), not FX node metadata: graph functionalization replaces the nodes and drops that metadata (see `AGENTS.md`). This is maintainer guidance, not an application rewrite requirement.
