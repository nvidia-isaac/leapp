---
name: leapp-integrate
description: Annotate and export downstream LEAPP pipelines with a single-model ONNX default, function patches, state and deployment semantics, runtime validation, and optional Warp setup/capture. Use for application integration rather than tracer internals.
---

# Integrate LEAPP into a project

**Start by exporting the full compute pipeline as one model (one LEAPP node), unless the user requests multiple models or a concrete technical/deployment requirement justifies splitting it.** Existing preprocessing, policy, and postprocessing helpers can all execute within that node; their function boundaries do not require separate exports.

Preserve the existing computation. **Avoid rewriting pipelines, model implementations, or library call sites to make them traceable. Use `leapp.FunctionPatch` for unsupported module-level functions instead.** Keep adapters in the integration layer, scoped to the behavior the application actually uses. Supported Python helpers can execute unchanged inside a node.

**Recommend ONNX unless the user specifies another format.** Explicitly set `export_with="onnx"` (the `onnx-dynamo` alias); omitting `export_with` exports no model, yet `compile_graph()` still reports validation success. Try compatible alternative exporters when the first fails, before considering application changes.

## Discover docs and establish the environment

Start with the [online LEAPP documentation](https://nvidia-isaac.github.io/leapp/). **Do not assume LEAPP is installed or that a source checkout exists.** Read only the guides relevant to the application:

| Need | Online reference |
|------|------------------|
| Public signatures and annotation patterns | [API](https://nvidia-isaac.github.io/leapp/api/index.html), [nodes](https://nvidia-isaac.github.io/leapp/guides/nodes.html) |
| Export formats, parameters, prebuilt models | [Export](https://nvidia-isaac.github.io/leapp/guides/export.html) |
| Unsupported functions and trace loss | [Function patches](https://nvidia-isaac.github.io/leapp/guides/patching.html), [Torch limitations](https://nvidia-isaac.github.io/leapp/tensor_libraries/torch_limitations.html), [NumPy limitations](https://nvidia-isaac.github.io/leapp/tensor_libraries/limitations.html) |
| State and resets | [State](https://nvidia-isaac.github.io/leapp/guides/graph.html) |
| Variable input sizes | [Variable sizes](https://nvidia-isaac.github.io/leapp/semantics/variable_sizes.html) |
| Optional deployment metadata | [Semantics](https://nvidia-isaac.github.io/leapp/semantics/usage.html), [standard kinds](https://nvidia-isaac.github.io/leapp/semantics/kind_element_names.html), [convenience helpers](https://nvidia-isaac.github.io/leapp/semantics/convenience.html), [temporal axes](https://nvidia-isaac.github.io/leapp/semantics/kind_element_names.html#semantics-time-axes) |
| Validation and deployment | [Debugging](https://nvidia-isaac.github.io/leapp/guides/debugging.html), [runtime](https://nvidia-isaac.github.io/leapp/leapp_runtime.html), [bundle/YAML](https://nvidia-isaac.github.io/leapp/generated_configs.html) |
| Warp | [Setup](https://nvidia-isaac.github.io/leapp/tensor_libraries/installation.html), [capture](https://nvidia-isaac.github.io/leapp/tensor_libraries/warp.html), [limitations](https://nvidia-isaac.github.io/leapp/tensor_libraries/warp_limitations.html) |

Use the project's established Python environment and dependency manager. LEAPP requires Python 3.11+ and PyTorch 2.7.0+. If LEAPP is absent, add `leapp` using that workflow (for example, `python -m pip install leapp` inside a virtual environment). Respect project version constraints; do not broadly upgrade dependencies. Warp needs the extras and native build described below.

Once available, record `leapp.__version__`, `leapp.__file__`, and relevant public signatures. Online docs can be newer than an installed package; verify compatibility before using an API. Resolve conflicting examples against the version's signature or matching upstream source/tests, without requiring a local checkout. Keep the user's single-model/ONNX preferences when docs illustrate other choices.

## Start with one model; split only for a reason

1. Run or inspect the original entrypoint. Map external inputs, meaningful computation stages, final outputs, mutable state, and external services. Record shapes, dtypes, devices, layout, and representative inputs.
2. Place one input boundary before the pipeline's compute and one output boundary after its final result. Include preprocessing, feature fusion, policy inference, and action conversion in that same node where applicable. Multiple helpers, branches, model calls, or stateful components alone are not reasons to split.
3. Keep acquisition, simulator stepping, file/network I/O, visualization, and orchestration outside exported compute nodes. Explicitly identify the runtime responsible for any external computation between nodes; a disconnected graph is not a complete exported pipeline.
4. Keep **every input-dependent transformation** inside the exported compute, including normalization, slicing, reshaping, dtype conversion, clipping, and concatenation. These operations must run on new inputs at inference time, not be omitted or frozen to values from tracing. If multiple nodes are needed, include each transformation in a producer or consumer; unannotated math between nodes can become an extra graph input instead of an edge.
5. Split only when requested or justified by a concrete requirement: separately deployed components, different devices/rates required by the target runtime, incompatible export backends, or an unsupported external operation that a faithful function patch cannot capture. For export failures, investigate patches and compatible exporters before partitioning. State the reason for each split, then choose cohesive stage boundaries with clear tensor contracts.
6. When using multiple nodes, use stable names, finalize producers before consumers, and explicitly connect published outputs at branches and joins. Do not nest independently annotated nodes inside an active node. Node-name reuse means re-entry of the same logical stage and annotation origin; independently exported instances with different inputs, weights, or state need distinct names.

## Annotation API chooser

| API | Use |
|-----|-----|
| `input_tensors` + `output_tensors` | Primary interface for explicit names, semantic metadata, and nodes spanning existing helpers or files. |
| `annotate.set_semantics` | Define or replace named input/output/state metadata independently of tensor values; see [semantics](references/semantics.md). |
| `@annotate.method(...)` | Shorthand when one existing function naturally defines a node. `node_name` defaults to the function name. |
| `leapp.FunctionPatch(module, name, replacement)` | Traceable adapter for an unsupported function, registered through `start(patching=[...])`; not a node declaration. |
| `annotate.module(name, model)` | Track registered `nn.Module` buffers used in a node; reassigned buffers become feedback. |
| `state_tensors` + `update_state` | Explicit recurrent state and its next value. |
| `annotate.register_buffer` | Frozen constants in the exported model, without feedback. |
| `output_tensors(..., static_outputs=...)` | Deliberately constant output tensors. Never use to conceal lost tracing. |
| `annotate.warp_op` | Explicit Warp segment within an existing node; see the Warp subsection below. |

Use `annotate.method` or explicit input/output annotations. The private
`annotate._method` source-capture decorator is unavailable.

## Complete annotation and validation recipe

This runnable stateless example keeps an original function unchanged, caches multiple trace samples, exports one model, and checks fresh inputs. Replace the illustrative function and sample generator with the application's existing compute and representative data. For mutable pipelines, isolate baseline inputs/state and reset both executions to the same initial state; see [state and episode lifecycle](references/state.md).

```python
import torch
import leapp
from leapp import annotate, InferenceManager


def original_pipeline(obs):
    features = (obs - obs.mean()) / (obs.std() + 1e-6)
    return torch.tanh(features[..., :12])


samples = [torch.randn(1, 32) * scale + 0.2 for scale in (0.3, 0.5, 1, 2, 4)]
expected = [original_pipeline(obs) for obs in samples]

leapp.start(name="demo_graph", save_path=".", max_cached_io=5)
try:
    for obs, reference in zip(samples, expected):
        x = annotate.input_tensors("pipeline", {"obs": obs})
        action = original_pipeline(x)
        annotate.output_tensors("pipeline", {"action": action}, export_with="onnx")
        torch.testing.assert_close(action, reference)
finally:
    leapp.stop()
leapp.compile_graph(visualize=True, validate=True, rtol=1e-3, atol=1e-5, strict=True)

manager = InferenceManager("demo_graph/demo_graph.yaml")
assert set(manager.inputs) == {"pipeline/obs"}
assert set(manager.outputs) == {"pipeline/action"}
for scale in (0.7, 1.5, 3.0):
    inputs = manager.get_mock_input()
    fresh = torch.randn_like(inputs["pipeline/obs"]) * scale - 0.4
    reference = original_pipeline(fresh)
    inputs["pipeline/obs"] = fresh
    actual = manager.run_policy(inputs)["pipeline/action"]
    torch.testing.assert_close(actual, reference.to(actual.device), rtol=1e-3, atol=1e-5)
```

`max_cached_io=5` only sets cache capacity; **execute the annotated pipeline repeatedly on distinct inputs** to collect samples. A mock-input run or parity on the first captured input is insufficient. Preserve application weights, execution mode, state, and random seeds as appropriate. Never call `compile_graph()` before `stop()`. Restore session patches on errors; resolve active-wrapper errors before retrying in that process.

- Raw I/O uses a top-level **dict of named tensors**. A single input returns its value, not a dict; multiple inputs return a tuple in dict insertion order. Always use these returned values for computation.
- Nested dictionaries, lists, and tuples can remain nested within named values. Inspect generated flattened port names rather than guessing them or rewriting application containers.
- `input_tensors("node", ...)` may be called at multiple sites while assembling that node's initial trace. One `output_tensors()` finalizes it. Later iterations re-enter the same stage to validate/cache I/O and detect feedback; they do not create additional graph nodes.
- `method()` derives return names from source. Use explicit I/O annotations for ambiguous returns or unavailable source rather than rewriting a function solely for name extraction.

## Export methods and fallback strategy

Select per node through `export_with` on `output_tensors()` or `method()`. LEAPP emits per-node artifacts plus `<graph_name>.yaml`, optional PNG, and feedback initial-value data when applicable.

| `export_with` | Method / artifact | When to try |
|---------------|-------------------|-------------|
| `"onnx"`, `"onnx-dynamo"` | Dynamo ONNX exporter → `.onnx` | Default recommendation; modern tensor graphs and supported Warp nodes. These two names select the same backend. |
| `"onnx-torchscript"` | TorchScript-based ONNX exporter → `.onnx` | Alternative ONNX lowering when Dynamo fails or validates incorrectly; often appropriate first for GRU/LSTM. |
| `"jit"`, `"jit-script"` | TorchScript scripting → `.pt` | A TorchScript target or an alternative when ONNX lowering is unsupported. Both names select the same backend. |
| `"jit-trace"` | TorchScript tracing → `.pt` | Scripting cannot handle the captured graph; requires representative input and execution-path coverage. |
| `"pt2"`, `"exported-program"` | `torch.export` → `.pt2` | A requested ExportedProgram target or a compatible modern PyTorch runtime; supports Warp with its runtime adapter. Both names select the same backend. |
| `"executorch"` | `torch.export` and ExecuTorch → `.pte` (the CUDA backend adds a `.ptd`) | Deployment without Python or libtorch, on the CPU (XNNPACK) or an NVIDIA GPU (CUDA backend or TensorRT). Needs the `executorch` extra; TensorRT also needs `"torch_tensorrt[executorch]>=2.15.0"`. |
