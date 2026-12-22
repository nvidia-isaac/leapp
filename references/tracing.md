# Maintain LEAPP tracing internals

Work from the LEAPP repository root. Check `git status -sb` and
`python -c "import leapp; print(leapp.__version__, leapp.__file__)"` before
trusting a reproduction. Read the checkout's `AGENTS.md` for testing rules
and its root `SKILL.md` for the public annotation workflow. Follow the
implementation on the target branch when features differ across checkouts.

## Find the first wrong result

Change one input while keeping the others fixed. Compare independent copies
of the same starting state at each stage. A write can change the reference
itself if both paths share storage.

| Symptom | First place to look |
| --- | --- |
| An input disappears or an unexpected external input appears | Inspect the producer's returned carrier and the value reaching the consumer. Check `context_obj` and `output_port`, then the snapshot in `leapp/utils/tensor_description.py` and `LeappGraph._build_connections` in `leapp/leapp_graph/leapp_graph.py`. |
| Eager execution is correct, replay repeats the sample | Inspect the recorded FX arguments for a constant where a placeholder or size expression belongs. Check constructor interception, scalar extraction and Python branches. |
| A mutation disappears or affects an independent copy | Compare aliases before and after `TracedTensorNode.build_graph_module` in `leapp/leapp_graph/traced_node.py`. Check the recorded write before pruning and the rebuilt graph afterwards. |
| FX replay passes, a saved model fails | Replay the same input after loading the artifact. Check `leapp/backends/`, emitted port names, shape contracts and runtime bindings. |
| An unsupported call appears in an unused branch | Follow dependencies back from declared outputs and state updates. Check mutation roots before discarding a failed operation. |

### A small changed-input check

Run in the checkout's test environment. This isolates Torch capture from
pipeline wiring and backend export. Replace the indexed expression and its
independent eager reference with the failing operation. If a fixed slice
replaces `idx`, remove its input and replay argument. Compilation can prune
unused inputs.

```python
import torch
from leapp.leapp_graph.traced_node import TracedTensorNode

node = TracedTensorNode("update")
x = node.create_input(torch.arange(6.0), name="x")
idx = node.create_input(torch.tensor([1, 3]), name="idx")
x[idx] += 10
for op in node.graph.nodes:
    print(op.op, op.target, op.args, op.meta.get("leapp_mutation"))
node.compile_trace({"y": x})
print(node.m.graph)

fresh = torch.arange(6.0) + 20
for positions in (torch.tensor([1, 3]), torch.tensor([0, 5])):
    expected = fresh.clone()
    expected[positions] += 10
    replay_input = fresh.clone()
    torch.testing.assert_close(node.m(replay_input, positions), expected)
    torch.testing.assert_close(replay_input, fresh)
```

Preserve the failing call syntax, including positional versus keyword
arguments. Compare the recorded operations above with the compiled graph.
A write should affect the declared result and leave caller inputs unchanged.
For a copied buffer, return both the source and the mutated buffer to expose
accidental aliasing. See `test_plain_full_copy_preserves_independence_and_layout`
in `tests/unit_tests/test_traced_tensor.py`.

### Check the actual pipeline

For global patches, re-entry or cross-node bugs, call
`leapp.start("probe", global_patching=True)`. Run the annotated path at
least twice with changed samples, then call `leapp.stop()`
and `leapp.compile_graph(validate=True, strict=True)`. Select a backend
explicitly on each output annotation. Re-entry checks I/O descriptions
and caches more samples. `max_cached_io` includes the first sample.
Compilation compares cached samples numerically. Replay cases beyond that
limit separately. Validation supplies recorded state at each step, so test
sequential feedback and reset separately.

**Strict validation can pass with a missing edge.** For example, passing
`ids + 1` between finished producer `tok` and consumer `score` can turn
`score/x` into an external input. Pass the published `ids` to the consumer,
then add one inside its capture. Check that YAML `pipeline.data_flow` maps
`tok/ids` to `[score/x]` and that `pipeline.inputs` does not list `x` under
`score`. Look for state edges in `pipeline.feedback_flow`. After loading
with `InferenceManager`, assert the exact external keys, e.g.
`assert set(manager.inputs) == {"tok/text"}` for a text-only pipeline.
Supply every expected external input on each `manager.run_policy(...)` call.
An omitted key can silently reuse its previous value. Compare unseen samples
against the original pipeline.

## Keep connections separate from storage

The paths below are relative to `leapp/leapp_graph/datatypes/` unless given
from the repository root.

- In `traced_data.py`, `is_tracing` follows the owner dynamically. During
  recording, a transformed value can have an FX proxy without a published
  port. After recording, the carrier can still connect nodes through
  `(context_obj, output_port)`. Use the value returned by the annotation.
- In transit, equivalent copies such as Torch `clone`, `detach`, device-only
  `to`, and NumPy `copy` can preserve the published port. Arithmetic, slicing,
  reshape and dtype changes generally lose it. Move a needed transform inside
  a node. Never manufacture a connection to silence a dangling-input warning.
- Use `preserve_port` for equivalent results and `overwrite_port` for writes.
  A full overwrite from a published source with matching shape and dtype
  adopts its identity. Partial writes invalidate the destination port.
  Check `_is_full_assignment_key` before broadening recognized forms.
- Use `.native` for eager comparisons. It can share storage, so clone or copy
  before mutation. Torch `.data` reads lower to detach. Assignment to
  `.data` rebinds storage to the donor and leaves old aliases on the old
  storage. An uncapturable donor can leave a failed proxy.

## Follow writes through functionalization

Carriers store FX proxies directly. In `proxy.py`, assigning through the
proxy setter during recording can emit `copy_` against the existing handle.
This lets writes through views reach the base. Input redeclarations and
graph resets use node-owned bindings. Check `describes_replaced_graph()`
before using a retained proxy.

1. For `x[key] += v`, record selection, arithmetic once and writeback.
   `TracedData._map_structure` projects nested arguments and slice bounds.
   `_create_setitem_proxy` selects flat positions, broadcasts the source,
   applies functional `torch.index_put` and reshapes. Preserve specialized
   whole-key reads. Keep native execution and wrapping in each carrier.
2. For a plain Torch destination, follow `TracedTensor.__torch_function__`
   into `_handle_plain_assignment` in `torch/traced_tensor.py`, then
   `update_proxy` in `proxy.py`. Check `_IndexingMode` for plain slice lineage
   and `TracedNpArray.__torch_function__` for NumPy boolean masks.
   Recover an existing destination first.
   Snapshot an independent partial destination before mutation. For a fresh
   full replacement during capture, preserve independent storage and layout
   with `empty_strided` and a graph copy. Reusing the source handle can make
   a later destination write corrupt the source. Snapshot aliased operands
   before a write when eager semantics require it.
3. For in-place methods, check explicit overrides such as `index_add_` and
   `copy_`, then `_handle_functional_inplace` and `_functional_inplace_spec`.
   The generic path checks matching ATen schemas. Stripping a trailing
   underscore alone can change behavior. Test discarded returns, receiver
   identity, repeated writes, plain and traced receivers, and transit.
4. Writes or autocast can trigger `functionalize_graph` in
   `leapp/leapp_graph/aten_rewrites.py`. Pruning initially preserves writes
   because an alias dependency may still be implicit. The rebuild replaces
   non-placeholder nodes and drops LEAPP metadata. After it, find operations
   by target and arguments. Put required runtime data in op arguments.
   Exercise the rebuild in tests for any post-capture check.
   Without autocast, a `GuardOnDataDependentSymNode` can instead leave
   ordered native mutations on local clones for FX and TorchScript.
   A remaining `copy_` alone does not prove that replay mutates caller data.

### Separate three kinds of changing size

- **Variable ports.** Declare bounded `Axis(size=(min_size, max_size, step))`
  before or at first registration, e.g. `Axis(size=(2, 12, 2))`. Reusing an
  axis does not enforce equal lengths. See `docs/source/semantics/variable_sizes.rst`
  and `leapp/utils/shape_contracts.py`, `leapp/utils/shape_values.py`
  and `leapp/utils/shape_export.py`.
  Check valid unseen lengths and rejection outside the contract. Variable
  destinations for indexed writes or `copy_`, variable feedback and executable
  variable Warp ports have explicit rejection tests. A fixed destination on a
  variable node is a separate case.
- **Intermediate counts.** Even fixed inputs can produce varying lengths
  through masks or `nonzero`. Follow `_data_dependent_shape` and
  `_traced_size_query` separately from variable-input checks in
  `shape_values.enabled`. Inspect `primitives/traced_int.py` for how
  `shape[i]`, `size(i)`, `numel()` and supported integer arithmetic carry
  proxies. Python `int`, `len`, `range`, branching or true division can
  specialize to the sample. Vary the count, including zero and one where
  valid. Check positions, broadcast shape and final reshape for constants.
- **Tensor slice bounds.** Alongside ordinary integer bounds, a supported
  0-D integral tensor start or stop lowers through `narrow` with unit step.
  Check `_is_supported_index_key` for tuple restrictions. Runtime bounds
  can fail outside the range instead of clamping. Vary both offset and
  length. The tensor-bound tests exercise FX and scripted replay. Verify
  backend support separately, especially Dynamo guards on `.item()`.

## NumPy capture and failure handling

- Inspect `numpy/traced_np_array.py` for ufunc, array-function and indexed
  dispatch. An exact plain ndarray destination can silently execute a write
  eagerly even with a traced key. Use a traced destination before the write.
  Rebind the result of `annotate.mirror_leapp_tags(source, target)` for a
  genuine equivalent copy. Existing plain aliases stay plain.
- Resolve `np.array` and `np.asarray` after starting global patching.
  For rectangular numeric lists or tuples, follow each `torch.stack` operand
  in `numpy/patching.py`'s `_nested_array`. A traced result can contain a
  constant leaf. On a nonempty vector, `x[0]` returns a native scalar while
  `x[:1].reshape(())` keeps a scalar-shaped traced array. Change the first
  element at fixed length, then vary length with that element held fixed.
- NumPy `shape` and `size` reads can freeze. Inside a variable-input node,
  keep the size calculation **and its consumer** in supported Torch operations.
  For a traced NumPy result `z`, try
  `torch.from_numpy(z) + torch.from_numpy(x).shape[0]`. Feeding that size
  directly to NumPy can fail PT2 export on a symbolic integer. See
  `test_numpy_variable_ports_survive_reload` in
  `tests/functional_tests/test_dynamic_shapes.py`.
- Static basic reverse reads use `flip` or normalized indices and
  `index_select` on the original axes. Check strides even after
  `ascontiguousarray` for singleton negative strides. Reverse writes, mutation
  through reversed views and mixed advanced indices need separate coverage.
- In `numpy/aten_adapter.py` and `numpy/overrides.py`, inspect the
  `torch._numpy` lowering captured by `make_fx`. Functionalize after
  decomposition to catch temporary mutations. Keep production checks
  structural and guard unsupported writes before touching caller storage.
  Compare shape, dtype and numerical results against native NumPy in tests,
  including changed signs, boundary values and intermediate differences.
- For recoverable capture failures, log with `_get_logger().error`, preserve
  eager behavior and retain the failed dependency. Test successful pruning
  of an unused branch and rejection of both direct and downstream uses.
  Native errors and unsafe mutations still need their own handling.

## Text and Warp boundaries

- **Text.** See `docs/source/guides/string_tracing.rst` and
  `leapp/leapp_graph/string_annotations.py` for publication on re-entry.
  Follow the UTF-8 byte capacity through `primitives/traced_string.py`,
  `primitives/string_patching.py` and `primitives/utf8.py`. Test multibyte input
  and patch restoration on errors. For `json.dumps`, check `primitives/json_encoding.py`
  and the standard encoder hook. Keys and options stay constant while string
  values can change. For fast tokenizers, preserve stock encoding checks,
  constant options and `return_tensors="pt"` or `"np"`. Declare each varying
  token width with output axes such as `[None, leapp.Axis(size=(1, 64))]`
  when 1–64 tokens are valid. Keep byte limits separate from token counts.
  Select PT2 or ONNX Dynamo for text nodes. For validation and Python
  replay of tokenizer operations, check native libraries
  with `python -m leapp.build_operators tokenizer --status`. Trace operator
  capture and lowering in `leapp/leapp_graph/custom_operator_registry/tokenizer_operator/`.
  Check that `transformers` and `tokenizers` import. The fixtures can skip
  tests even when native libraries are present. Use `-rs` to see why.
  See `test_mixed_node_traces_tokenizer_and_tensor_computation` in
  `tests/functional_tests/test_string_patching.py` for independent widths
  and the unit test `test_json_dumps_replays_changed_strings_with_python_formatting`
  for escaping.
- **Warp.** Read `references/warp.md`. Follow native dispatch to
  `warp/traced_wp_array.py`, then `warp/session.py` and `warp/warp_segment.py`.
  A sliced Torch view can expose a whole allocation to APIC. Preserve
  offsets and strides, deduplicate live allocations, and check both segment
  inputs and outputs. Keep weak layout snapshots. Resolve a provisional
  proxy when a new allocation is published. Model writes to existing buffers
  through functionalization. Test a real write and a later Torch consumer.

## Choose a regression

Run the relevant commands from the repository root. Start with a focused
pytest node or `-k` selector, then use the checkout's broader testing matrix.

```bash
python -m pytest tests/unit_tests/test_traced_tensor.py tests/unit_tests/test_view_mutations.py
python -m pytest tests/unit_tests/test_traced_np_array.py tests/unit_tests/test_numpy_compatibility.py tests/unit_tests/test_numpy_slicing.py tests/unit_tests/test_conversion.py
python -m pytest tests/functional_tests/test_connection_case.py
python -m pytest tests/unit_tests/test_traced_int.py tests/unit_tests/test_shape_contracts.py tests/functional_tests/test_dynamic_shapes.py tests/functional_tests/test_data_dependent_shapes.py
python -m pytest -rs tests/unit_tests/test_string_patching.py tests/functional_tests/test_string_patching.py
python -m pytest tests/unit_tests/test_warp_torch_boundaries.py tests/functional_tests/test_warp_tracing.py
```

Shared indexing changes need both Torch and NumPy coverage. Vary destination,
source and indices independently, including partial and full assignments,
broadcasts, masks and surviving aliases. Compare FX, JIT and ExportedProgram
where supported. Use `onnx-dynamo` for modern advanced indexing. For a
TensorRT claim, parse, build, save, reload and replay the engine with fresh
inputs. ONNX Runtime success alone only establishes that runtime's behavior.
