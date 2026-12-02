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

Python 3.10+ and PyTorch 2.7.0+. Visualization extras install only on
3.11+. Environment is a local venv (typically `uv`), never conda.

## Load this first

All instruction and skill references below are relative to the repository
root and tracked in Git. Do not require machine-local or editor-specific
skill installations.

| If you are changing… | Read this before editing |
|---|---|
| Tracing, `TracedData` / `TracedTensor` / `TracedNpArray`, indexing, mutation, node-boundary identity, FX proxies, NumPy dispatch | [SKILL.md](SKILL.md), especially "Preserve graph connections and computation" and "Diagnose trace loss before changing exporters"; implementation in `leapp/leapp_graph/` |
| Warp tracing (`TracedWpArray`, APIC, `warp_op`) | [Warp guide](references/warp.md) |
| Public annotate/lifecycle API or docs examples | `docs/source/api/index.rst` plus the matching guide under `docs/source/` |
| Graph PNG layout | `packages/leapp-visualization/` |
| Export backends | `leapp/backends/` |
| Export/validation diagnostic messages and hint selection | `leapp/utils/diagnostics.py`; model execution, logging, and raising remain with the caller |
| YAML / `InferenceManager` | `leapp/leapp.py` (`compile_graph`), `leapp/inference_manager.py`, `docs/source/generated_configs.rst` |

Do not mix the current `(context_obj, output_port)` identity with
legacy `leapp_tag` helpers. Check the implementation in this repository
when changing tracing internals.

## Tree (start here)

```
leapp/                      # installable package
  leapp.py                  # start / stop / compile_graph / annotate facade
  export_manager.py         # annotate.* implementations
  inference_manager.py      # runtime loader for exported YAML
  backends/                 # jit, onnx-dynamo, onnx-torchscript, pt2, executorch, none
  leapp_graph/
    traced_node.py          # per-node FX capture and compile
    leapp_graph.py          # pipeline wiring, feedback, visualize hook
    datatypes/              # TracedData, TracedTensor, TracedNpArray, TracedWpArray
  utils/                    # logging, TensorSemantics, enums, GraphConfigs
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
5. **Parameterize for maintainability.** Parameterization removes repeated code
   but still executes every case. Combining cases into one large test or a
   subtest loop also preserves their execution cost. Reduce redundant cases and
   exports rather than optimizing the displayed test count.
6. **Prefer behavioral assertions.** Check values, shapes, dtypes, mutation,
   identity, and pipeline connections as relevant. Exact graph names, node counts,
   private helper calls, and migration-only assertions need a specific contract
   or failure mode to justify them.
7. **Share only immutable expensive fixtures.** Reuse exported artifacts when
   safe; copy fixtures that a test edits. Give independent cases fresh inference
   managers, mutable buffers, and recurrent state. Restore global patches and
   singleton state after each test.
8. **Make validation proportional.** Run affected cases while iterating, then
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
| NumPy tracing | `pytest tests/unit_tests/test_traced_np_array.py tests/unit_tests/test_numpy_compatibility.py tests/unit_tests/test_conversion.py -v` |
| Annotate / I/O / state | `pytest tests/functional_tests/ -v` |
| Examples | `pytest tests/test_examples/ -v` |
| Visualization | `pytest packages/leapp-visualization/tests/ -v` (Python 3.11+) |
| Warp runtime build / discovery | `pytest tests/unit_tests/test_warp_runtime.py -v` |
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

### Test cost and CI

Use durations and exporter/session call counts to locate expensive repeated
work before removing coverage. Separate pytest execution from container setup,
dependency installation, and native builds when diagnosing CI latency. Prefer
a tested dependency environment and caches in writable locations; account for
cost across the Python/backend matrix. Changing which compatibility checks CI
runs is a separate policy change, not an implicit consequence of test cleanup.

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
python -m pip install -e ".[dev,test,warp-cu13,executorch]"  # with ExecuTorch (Python 3.11+, not with warp-cu12)
```

### Python formatting

Use Ruff for Python formatting. The pinned development dependency and
`[tool.ruff]` configuration in `pyproject.toml` set an 88-character line width
and Python 3.10 compatibility. Run these commands from the repository root
after editing Python code and before handing off changes:

```bash
ruff format .
ruff format --check .
```

This covers the main package, visualization package, tests, Python
docs configuration, and `scripts/leapp-build-warp-runtime`. The separate
`Ruff formatting` CI job runs `ruff format --check .` on pull requests and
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

### Warp runtime build

Pip distributions ship the native sources under
`leapp/leapp_graph/custom_operator_registry/warp_operator/runtime/`, not
prebuilt libraries. `scripts/leapp-build-warp-runtime` owns dependency
validation and CMake execution. Keep `leapp/warp_runtime.py` limited to
platform-specific artifact paths, cache paths, and runtime resolution.

```bash
leapp-build-warp-runtime
leapp-build-warp-runtime --status
```

The build always produces the ONNX and PT2 adapters together in
`${XDG_CACHE_HOME:-~/.cache}/leapp/warp-runtime/build` on Linux. It must
never install dependencies: fail clearly when CMake, CUDA `nvcc`, Warp
native/APIC resources, ONNX Runtime, or PyTorch CMake resources are
missing. CMake downloads version-matched ONNX Runtime public headers;
keep its header list complete, including `onnxruntime_error_code.h` for
ONNX Runtime 1.29 and newer. Runtime replay is not CUPTI-dependent, so
do not add a blanket Linux build gate. Windows builds require
`LEAPP_WARP_IMPORT_LIBRARY` because the `warp-lang` wheel does not ship
`warp.lib`.

Commits must be DCO signed (`git commit -s`). See `CONTRIBUTING.md`.

## Version bump

Keep these in lockstep: `leapp/__init__.py` (`__version__`),
`pyproject.toml`, `docs/source/conf.py` fallback, and example YAML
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
| `guides/buffers.rst` | `static_outputs`, `mirror_leapp_tags` |
| `guides/debugging.rst` | Validation, logs, dry_run, `non_traced` |
| `leapp_runtime.rst` | `InferenceManager` |
| `semantics/` | `TensorSemantics`, kinds, `TemporalAxis` |
| `generated_configs.rst` | YAML shape |
| `api/index.rst` | Public signatures |

User-facing integration recipes belong here, not in this file.

## Guardrails when changing behavior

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
- Prefer extending `TracedData` once (`_map_structure`, index lowering,
  port preserve/clear) over copying logic into tensor, NumPy, and Warp
  classes. Warp value semantics live on `TracedWpArray`; `WarpPatchBackend`
  only intercepts (Warp has no `__torch_function__`). Warp launch still
  needs a raw `wp.array` alias because Warp rejects subclasses. Segment
  lifecycle stays in `warp/session.py`, `warp_op.py`, and
  `warp/warp_segment.py`.
- Do not invent graph edges for data a node did not publish. Clearing
  `output_port` is the correct default after a transforming op.
- Conventional commits (`feat`, `fix`, `docs`, `chore`, …). Do not bump
  the version unless the user asked for a release.
