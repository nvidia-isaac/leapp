<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# LEAPP (this repository)

Instructions for coding agents working **in** nvidia-isaac/leapp: where
code lives, which tests to run, and which skill to load. This is not a
guide for annotating a downstream policy; read [SKILL.md](SKILL.md) for
that workflow, with API documentation in `docs/source/` and at
https://nvidia-isaac.github.io/leapp/

Python 3.11+ (required by `warp-lang` 1.20) and PyTorch 2.7.0+. Environment
is a local venv (typically `uv`), never conda.

## Load this first

All instruction and skill references below are relative to the repository
root and tracked in Git. Do not require machine-local or editor-specific
skill installations.

| If you are changing… | Read this before editing |
|---|---|
| Tracing, `TracedData` / `TracedTensor` / `TracedNpArray`, indexing, mutation, node-boundary identity, FX proxies, NumPy dispatch | [Tracing internals](references/tracing.md) and the connection and trace-loss sections of [SKILL.md](SKILL.md) |
| Warp tracing (`TracedWpArray`, APIC, `warp_op`) | [Warp guide](references/warp.md) |
| Public annotate/lifecycle API or docs examples | `docs/source/api/index.rst` plus the matching guide under `docs/source/` |
| Semantic declarations, validation, or serialization | `docs/source/semantics/usage.rst`, `leapp/leapp_graph/leapp_node.py`, and `tests/unit_tests/test_tensor_semantics.py` |
| Variable axis sizes / shape contracts | `docs/source/semantics/variable_sizes.rst`, `leapp/utils/shape_contracts.py`, `leapp/utils/shape_export.py`, `tests/unit_tests/test_shape_contracts.py` |
| Graph PNG layout | `packages/leapp-visualization/` |
| Export backends | `leapp/backends/` |
| Export/validation diagnostic messages and hint selection | `leapp/utils/diagnostics.py`; model execution, logging, and raising remain with the caller |
| YAML / `InferenceManager` | `leapp/leapp.py` (`compile_graph`), `leapp/inference_manager.py`, `docs/source/generated_configs.rst` |

Do not mix the current `(context_obj, output_port)` identity with
legacy `leapp_tag` helpers. Check the implementation in this repository
when changing tracing internals.

For native runtime changes, read `packages/leapp-rt/AGENTS.md`. Its shared ORT stack definitions and packaging workflow are independent of exporter extras.

## Tree (start here)

```
leapp/                      # installable package
  leapp.py                  # start / stop / compile_graph / annotate facade
  export_manager.py         # annotate.* implementations
  inference_manager.py      # runtime loader for exported YAML
  backends/                 # jit-script/-trace, onnx-dynamo/-torchscript, exported-program (pt2), executorch; trt load-only
  leapp_graph/
    leapp_node.py           # backend selection, semantic map, I/O validation
    traced_node.py          # per-node FX capture and compile
    leapp_graph.py          # pipeline wiring, feedback, visualize hook
    datatypes/              # TracedData, TracedTensor, TracedNpArray, TracedWpArray, TracedInt
  utils/                    # logging, diagnostics, semantics, shape_* (variable axes), GraphConfigs
packages/leapp-visualization/   # static PNG layout (ships with leapp)
docs/source/                # Sphinx (NVIDIA theme)
examples/                   # runnable samples; CI runs tests/test_examples/
tests/
  unit_tests/               # tracer, conversion, export-format helpers
  functional_tests/         # annotate, backends, state, inference, failures
  test_examples/            # examples/* must keep passing
```

Public imports are only what `leapp/__init__.py` exports. Annotation names
allowed on `leapp.annotate` are listed in `AnnotateAPI._ALLOWED_APIS` in
`leapp/leapp.py`. Do not add a consumer API without updating both, the
docs, and tests.

## Keep agent guidance current

For every new feature or change to APIs, behavior, or guidance, review both
`AGENTS.md` and `SKILL.md`. Update the affected guidance and linked references
in the same change. Keep repository development and testing rules in
`AGENTS.md`, and application integration instructions in `SKILL.md` and its
references. Keep shared guidance consistent across these files and verify
changed examples against the implemented API.

## Testing

### Coverage and test design

- Unit tests cover each observed unit-level situation in detail. Parameterize
  repetitive cases where possible, keeping each case identifiable when it fails.
- Functional tests cover larger parts of the LEAPP tracing pipeline and the
  interactions between them. Each functional test must justify its existence
  by providing coverage that unit tests do not provide. State that additional
  coverage in its docstring. Prefer a few representative combined scenarios
  over repeating a unit-test matrix through the full pipeline.

Apply these rules when adding or changing tests:

1. **Extend existing tests first.** Before adding a test, check whether its
   assertions or cases can be merged into an existing test with the same setup
   and behavior. Consolidate overlapping regressions while keeping failures
   understandable. Each new test must cover a distinct behavior, boundary
   condition, or failure mode that does not fit existing coverage. Use existing
   test files; create a new file only when no existing test module is a suitable
   home, and explain why it is necessary. Do not create a separate test or file
   for every agent task or implementation change.
2. **Use the cheapest sufficient layer.** Check frontend tracing through FX
   replay. Add exporter coverage when export is part of the contract or the
   regression. Keep backend-specific lowerings and historical failures covered
   explicitly; a generic helper should not automatically export every unit case
   through every backend.
3. **Justify matrix dimensions.** Document why combinations such as operation,
   dtype, device, and backend interact before taking their Cartesian product.
   Cover independent dimensions separately and retain known failing combinations.
4. **Compile once, replay several inputs.** Reuse captured/exported artifacts
   for changed-input replay. Choose inputs that expose frozen capture values and
   relevant boundaries; extra random samples need a coverage reason.
5. **Capture over several iterations and re-enter.** LEAPP is moving toward
   capture from real data, where each node runs many times with changing
   values. A single pass only covers the first trace. Run annotated paths at
   least twice, and past `max_cached_io` when cached samples matter. Re-enter
   with changed values and declarations, and check both what is accepted and
   what is rejected.
6. **Parameterize for maintainability.** Parameterization removes repeated code
   but still executes every case. Combining cases into one large test or a
   subtest loop also preserves their execution cost. Reduce redundant cases and
   exports rather than optimizing the displayed test count.
7. **Prefer behavioral assertions.** Check values, shapes, dtypes, mutation,
   identity, and pipeline connections as relevant. Exact graph names, node counts,
   private helper calls, and migration-only assertions need a specific contract
   or failure mode to justify them.
8. **Share only immutable expensive fixtures.** Reuse exported artifacts when
   safe; copy fixtures that a test edits. Give independent cases fresh inference
   managers, mutable buffers, and recurrent state. Restore global patches and
   singleton state after each test.
9. **Make validation proportional.** Run affected cases while iterating, then
   the relevant neighboring suites before handoff. Run the full suite for broad
   changes and in CI. After checks pass, rerun or broaden them when new changes,
   failures, or unresolved concerns justify it. Report what ran and material gaps.

### Before handing off

These rules apply to code, scripts, packaging, CI, and documented commands:

- **Validate the way CI and users run it.** Reproduce each CI job's isolation:
  separate configurations, fresh output directories, and no artifacts from
  other jobs or earlier runs. A workaround that only works on your machine
  is a finding to report, not a fix.
- **Test failure paths.** For scripts and commands you add or document, force
  the important failures (missing input, failing tool, partial completion) and
  check exit codes, error messages, and cleanup, not only the success path.
- **Rule out confounders before trusting a result.** Host libraries found
  through `ldconfig`, libraries another component already loaded, warm caches,
  and leftover build output can make a check pass for the wrong reason. Verify
  loader and packaging claims in a clean environment or container.
- **Search the whole repository after changing a version or policy.** Include
  docs, both `AGENTS.md` files, READMEs, CI scripts, inventories such as
  `packages/leapp-rt/dependency-licenses.csv`, and related repositories such
  as the conda-forge feedstock.
- **Check bundled third-party code.** When packaging compiled sources from
  another project, list what is actually compiled in (vendored headers
  included) and ship each notice it requires.
- **Close known risks.** Every risk raised while planning ends fixed, tested,
  or explicitly deferred to the user. List open risks in the handoff.
- **Get an independent review** for packaging, CI, or multi-file changes before
  calling them done, from a reviewer who has not seen your reasoning.

### Choosing validation

Select affected files or pytest node IDs from these areas during iteration;
use the broader commands when the change spans that area.

| Change | Run |
|---|---|
| Torch tracing / indexing | `pytest tests/unit_tests/test_traced_tensor.py tests/unit_tests/test_view_mutations.py -v` |
| NumPy tracing | `pytest tests/unit_tests/test_traced_np_array.py tests/unit_tests/test_numpy_compatibility.py tests/unit_tests/test_numpy_slicing.py tests/unit_tests/test_conversion.py -v` |
| Variable sizes | `pytest tests/unit_tests/test_shape_contracts.py tests/functional_tests/test_dynamic_shapes.py tests/functional_tests/test_data_dependent_shapes.py -v` |
| Annotate / I/O / state | `pytest tests/functional_tests/ -v` |
| Examples | `pytest tests/test_examples/ -v` |
| Visualization | `pytest packages/leapp-visualization/tests/ -v` |
| Native operator builds / discovery | `pytest tests/unit_tests/test_warp_runtime.py -v` |
| Warp tracing | see [Warp guide](references/warp.md) |

Full suite with timing information:

```bash
pytest tests/ packages/leapp-visualization/tests/ -v --durations=30
```

Required regression coverage for affected behavior:

- Shared indexing changes: both Torch and NumPy unit suites, plus FX, JIT, and
  ExportedProgram coverage. Use `onnx-dynamo` for modern indexing cases; require
  legacy ONNX only where that exporter supports the operation.
- Recoverable capture failures: an unsupported unused branch must allow export
  of supported outputs. Test rejection of direct and downstream dependencies on
  a failed capture separately.
- NumPy capture: retain shape, dtype, value, and changed-input parity checks,
  including final exported-node validation rejecting wrong outputs.
- Annotation semantics: update the matching `tests/test_examples/` case when
  its example is affected. Examples are part of CI.
- Add new semantic-registry regressions to
  `tests/unit_tests/test_tensor_semantics.py`, including registration timing,
  overrides, aliases, pruning, and exported metadata. Leave existing tests in
  their original modules.
- Annotation APIs and node state: cover the first capture, an accepted
  re-entry, and a rejected re-entry for any state the API writes.

### Test cost and CI

Use durations and exporter/session call counts to locate expensive repeated
work before removing coverage. Separate pytest execution from container setup,
dependency installation, and native builds when diagnosing CI latency. Prefer
a tested dependency environment and caches in writable locations; account for
cost across the Python/backend matrix. Changing which compatibility checks CI
runs is a separate policy change, not an implicit consequence of test cleanup.

Release rehearsals run through `.github/workflows/release-rehearsal.yml` on
all PRs targeting `main`, regardless of source branch or fork. Exporter sources,
visualization and Python packaging inputs trigger the exporter build. Runtime
files, shared native operator sources and shared release inputs trigger both
builds. Skip Markdown and reStructuredText changes in either package.
Keep runtime paths aligned with `ci.yml` except for these docs. The stable
`Release rehearsal` check must fail when change detection fails or either
required artifact builder fails, is cancelled, or is skipped. Unrelated PRs
must report success through that same check without building. Keep actual
builds and validation in `exporter-build.yml` and `runtime-build.yml`.
Rehearsals save workflow artifacts and never push tags or publish packages.

Creating an exporter or runtime version tag runs the corresponding read-only
builder. Only `release-draft.yml` gets write access to attach the validated
files to a GitHub release draft. Keep retries safe for edited drafts and
refuse to touch published releases. Maintainers choose the commit, push the
tag and publish manually as described in `CONTRIBUTING.md`.
Validate workflow interfaces with Actionlint and run
`packages/leapp-rt/tests/deployment/test_packaging.py` after changing the gate,
tag handling, final distribution assembly or draft uploads.

Before enabling parallel tests, isolate output directories and mutable global
state. Many existing tests share `test_graph`, global patches, and CUDA capture
resources, so parallelism requires checking those assumptions first.

### Documentation checks

CI uses `-W`; spelling needs `enchant-2`:

```bash
python -m pip install -r docs/requirements.txt
python -m sphinx -b html -W --keep-going docs/source docs/build/html
python -m sphinx -b spelling -W --keep-going docs/source docs/build/spelling
python -m sphinx -b linkcheck docs/source docs/build/linkcheck
```

Add unknown words to `docs/source/spelling_wordlist.txt`. New screenshots:
`docs/source/_static/images/`. `*.png` and `*.gif` are Git LFS (see
`.gitattributes`).

## Development commands

```bash
python -m pip install -e ".[dev,test,warp-cu12]"  # CUDA 12
python -m pip install -e ".[dev,test,warp-cu13]"  # CUDA 13
python -m pip install -e ".[dev,test,warp-cu13,executorch]"  # with ExecuTorch (torch 2.15; not with warp-cu12)
```

### Python formatting

Use Ruff for Python formatting. The pinned development dependency and
`[tool.ruff]` configuration in `pyproject.toml` set an 88-character line width
and Python 3.11 compatibility. Run these commands from the repository root
after editing Python code and before handing off changes:

```bash
ruff format .
ruff format --check .
```

This covers the main package, visualization package, tests, and Python
docs configuration. The separate `Ruff formatting` CI job runs `ruff format --check .` on pull requests and
fails if formatting changes are needed. No local Git hook is required.

The entire `examples/` directory is excluded from Ruff formatting, including
when example files are passed explicitly. Preserve their existing layout.
When editing examples, check documentation excerpts and source links; prefer
function names or text boundaries over fixed line ranges.

Use the pinned Ruff version instead of Black. Formatting does not include
lint fixes or import sorting; keep those changes out of formatting-only work.
When upgrading Ruff, update the dependency and `required-version` in
`pyproject.toml`, the install pin in `.github/workflows/ci.yml`, and `uv.lock`
together.

The exporter and both Warp extras install CPU `onnxruntime`. CI checks Warp
replay with this installation, then replaces the CPU wheel with
`onnxruntime-gpu` for CUDA provider tests. Keep the wheels separate and
build the operators against the corresponding headers in each step.

### Native operator builds

Pip distributions ship the native sources under each
`leapp/leapp_graph/custom_operator_registry/<operator>/runtime/`, not
prebuilt libraries. `leapp/build_operators.py` (`leapp-build-operators`)
owns dependency validation and builds; add each new native operator to its
`OPERATORS` table. Keep `leapp/native_runtime.py`, `leapp/warp_runtime.py`, and
`leapp/text_runtime.py` limited to artifact paths, cache paths, and runtime
resolution. The `leapp-build-warp-runtime` entry point
(`deprecated_warp_main`) and `python -m leapp.text_runtime --build` are
deprecated; keep them working.

```bash
leapp-build-operators            # every operator whose tools are installed
leapp-build-operators warp tokenizer
leapp-build-operators --status
```

Each operator builds into `$LEAPP_OPERATOR_BUILD_DIR/<operator>` when that is
set, otherwise into its user cache directory, and runtime lookup searches the
same place. CI sets `LEAPP_OPERATOR_BUILD_DIR` because its home directory is
not writable. CI also installs Rust to build the tokenizer, so its native
replay tests run instead of skipping. The Warp build always produces the ONNX and PT2 adapters
together, by default in
`${XDG_CACHE_HOME:-~/.cache}/leapp/warp-runtime/build` on Linux. It must
never install dependencies: fail clearly when CMake, CUDA `nvcc`, Warp
native/APIC resources, ONNX Runtime, or PyTorch CMake resources are
missing. CMake downloads version-matched ONNX Runtime public headers;
keep its header list complete, including `onnxruntime_error_code.h` for
ONNX Runtime 1.29 and newer. `LEAPP_ONNXRUNTIME_INCLUDE_DIR` supplies
matching local headers for offline builds. Runtime replay is not CUPTI-dependent, so
do not add a blanket Linux build gate. Windows builds require
`LEAPP_WARP_IMPORT_LIBRARY` because the `warp-lang` wheel does not ship
`warp.lib`.

The Warp `core/` and `onnx/` sources and the tokenizer crate are also
compiled into `packages/leapp-rt` (through symlinks under
`packages/leapp-rt/src/operators/`) and into its NativeRT plugin, so changes
here ship in the runtime too. Under `LEAPP_WARP_BUILTIN` they must build
without CUDA or Warp headers, reaching Warp and CUDA only through the symbols
in `core/sdk.h`. The NativeRT plugin links the tokenizer's C ABI, which the
crate's `standalone` feature provides. The built-in ONNX op reports
`OrtCustomOp` version 19, so it needs ONNX Runtime 1.18+ headers. The
tokenizer `Cargo.lock` must lock a subset of the crates in
`packages/leapp-rt/Cargo.lock`, which drives the runtime's license notices;
`packages/leapp-rt/packaging/licenses.py --check` enforces this. Run the
leapp-rt checks in `packages/leapp-rt/AGENTS.md` after changing these
sources. Both builds read `ORT_INCLUDE_DIR`, and it takes precedence over
`LEAPP_ONNXRUNTIME_INCLUDE_DIR`: exporting the runtime's pinned headers
also retargets the exporter's Warp adapter, so set it only for the
runtime build.

Commits must be DCO signed (`git commit -s`). See `CONTRIBUTING.md`.

ExecuTorch runtime versions and required delegates belong in YAML
`system information`; keep model paths and data-file checksums on nodes.
Preserve loading of older bundles with node-level delegate/version metadata.

## Version bump

Keep these in lockstep: `leapp/__init__.py` (`__version__`),
`pyproject.toml`, `uv.lock` (refresh it), `docs/source/conf.py` fallback, and example YAML
`leapp version` in
`docs/source/api/index.rst` and `docs/source/generated_configs.rst`.
`leapp-visualization` has an independent version in
`packages/leapp-visualization/pyproject.toml`. On each LEAPP version
bump, bump the visualization package separately only when that package
has changed since its last release.
`__config_version__` is the YAML schema, not the PyPI version; bump it
only when the config format changes.

`main` is often a **squash** of `develop`. `git log main..develop` can
list hundreds of SHAs that are already in the squash; the merge-base
diff (`git diff origin/main...HEAD`) is the true delta.

## Docs map (`docs/source/`)

| Page | Topic |
|---|---|
| `getting_started.rst` | First annotated pipeline |
| `ecosystem.rst` | Isaac Lab / Isaac ROS Deploy links |
| `guides/nodes.rst` | `method` vs `input_tensors` / `output_tensors` |
| `guides/export.rst` | Backends and `export_with` |
| `guides/graph.rst` | State, `annotate.module`, feedback |
| `guides/patching.rst` | `FunctionPatch` |
| `guides/buffers.rst` | `static_outputs`, `mirror_leapp_tags` |
| `guides/debugging.rst` | Validation, logs, dry_run, `non_traced` |
| `leapp_runtime.rst` | `InferenceManager` |
| `semantics/` | `TensorSemantics`, `set_semantics`, `Kind` / `Axis`, spatial; `TemporalAxis` is legacy |
| `semantics/variable_sizes.rst` | `Axis(size=...)`, when sizes can be declared |
| `tensor_libraries/` | Torch, NumPy, Warp support and limits |
| `generated_configs.rst` | YAML shape |
| `api/index.rst` | Public signatures |

User-facing integration recipes belong here, not in this file.

## Guardrails when changing behavior

- Reject explicit states missing `update_state()` when `output_tensors()`
  finalizes capture. Name the node and missing states, and direct ordinary
  inputs to `input_tensors()`. Collect all annotated modules on the node before
  this check, registering mutated buffers and removing unchanged ones.
- Keep semantic metadata in each node's direction/name map, independent of
  tensor values and input/output descriptions. The map is a passive registry:
  writes check only the descriptor and any port that already exists; port
  registration, YAML generation, and visualization look up entries for the
  ports that actually exist. Never fail on entries without a port; report them
  in the compile-time `Unused ... semantics` warning. Drop nodes created only
  by `set_semantics()` at compile. Preserve declared identity through backend renaming and keep valid
  metadata for intentionally removed inputs out of executable I/O.
- Semantic writes are last-write-wins: inline annotations, at first capture and
  on re-entry, and `set_semantics()` each replace the named entries, and the
  last write before `compile_graph()` is exported.
- Fix axis sizes when a port is registered. Later declarations may omit or
  repeat them; reject a different size (`validate_unchanged_axis_sizes`) rather
  than recapturing implicitly. `set_semantics()` is a no-op outside a tracing
  session for nodes that do not exist.
- Apply pruned-input validation exemptions only to inputs. Outputs and state
  updates sharing a removed input's name must still validate and cache samples.
- Tracing can enter branches that are not needed to produce the declared
  outputs. Report recoverable capture or translation failures with
  `_get_logger().error(...)`, which logs without raising; do not abort the
  entire trace merely because such a branch cannot be captured. Keep this
  distinction from `_get_logger().fatal(...)`, which raises. Preserve
  failed-operation dependencies until output pruning, and reject export if a
  declared output depends on a failed capture.
- NumPy capture checks graph structure and mutation safety. Leave numerical
  comparisons to final exported-node validation; do not add per-call eager
  parity checks to the adapter.
- Observe native Torch views through the session's `TorchFunctionMode`.
  Handle NumPy mask writes in `TracedNpArray.__torch_function__` so worker
  threads also check ownership before Torch consumes the array.
  Assigning `torch.Tensor.__getitem__` or `__setitem__` changes CPython sequence
  slots even after restoring the descriptors. Cover native scalar-tensor
  construction before, during, and after sessions, including failed setup.
  Capture belongs to the thread that called `start()`: reject cross-thread
  annotations, traced operations, and lifecycle calls before resetting the
  owner or removing its mode. Verify the original thread can still stop.
- Use `TracedData.native` to unwrap a carrier to its native value without
  tracing. Tensor and array values share storage. Keep `.data` available for
  the underlying library's semantics; do not override it for unwrapping.
  Torch `.data` reads lower to `detach`. Storage rebinding through `.data =`
  binds the receiver to the donor's proxy, preserving its old storage aliases.
  Uncapturable donor aliases execute eagerly and receive a failed-capture proxy;
  reject required failures during output dependency traversal, not assignment.
  Rebind its proxy directly rather than recording a write to the old storage.
- Prefer extending `TracedData` once (`_map_structure`, index lowering,
  port preserve/clear) over copying logic into tensor, NumPy, and Warp
  classes. Warp value semantics live on `TracedWpArray`; `WarpPatchBackend`
  only intercepts. Covered Warp APIs reach `TracedWpArray.__warp_function__`
  through Warp's native dispatch (`enable_array_function_overrides`), and
  Warp accepts `wp.array` subclasses, so pass traced carriers to Warp
  directly; do not reintroduce raw boundary aliases. Retain explicit hooks only
  for array construction/methods, command replay, and synchronization. Helpers
  such as `wp.map` reach covered APIs without wrappers. Segment
  lifecycle stays in `warp/session.py`, `warp_op.py`, and
  `warp/warp_segment.py`.
- Preserve data-dependent shape provenance through tensor copies and aliases.
  Size reads must honor suppression and replaced-graph guards. Indexed
  assignment positions, broadcasting, and reshapes must use runtime shapes
  when the destination or selection can vary; retain the fixed-shape path
  otherwise. Test changed counts with fixed external input dimensions.
  For `selected[selected.shape[0] // 2:]` writes after `nonzero`, keep the
  PT2 and ONNX Dynamo regression tests separate. Only the data-dependent
  slice length guard is an expected failure on Torch <2.9 for PT2 and
  <2.8 for ONNX Dynamo. Keep replay mismatches as failures on every version.
- When a node records an in-place write or autocast, `functionalize_graph`
  rebuilds its FX graph in place from `torch.export`. Placeholders keep their
  names; every other node is replaced and renamed, LEAPP `node.meta` keys are
  dropped, and constants become `_leapp_lifted_N`. A common trigger is a Warp
  input from `wp.from_torch`, whose runner output writes back into the Torch
  tensor. Treat node metadata, saved `fx.Node`/`Proxy` references, node names
  and constant names as trace-time handles only. Code that runs after
  `build_graph_module` (pruning, export backends, validation, YAML) must
  identify nodes by op target and arguments, as `iter_warp_runner_nodes` does,
  and anything the exported model needs must be an op argument. A metadata
  check after the rebuild sees nothing; confirm whether the rebuild also
  removes the hazard (as for `leapp_numpy_size`) or the check must move.
  Cover such changes with a node that triggers the rebuild.
- Register each native custom operator (Warp, tokenizer) with
  `custom_operator_registry/registry.py` at import: backend support, ONNX
  lowering, and ONNX Runtime/Torch library loading. Backends call the
  registry and contain no per-operator code.
- Do not invent graph edges for data a node did not publish. Clearing
  `output_port` is the correct default after a transforming op.
- Conventional commits (`feat`, `fix`, `docs`, `chore`, …). Do not bump
  the version unless the user asked for a release.
