=============
API reference
=============

Public runtime and annotation APIs. Use the ``leapp`` module for graph
lifecycle control and the global ``annotate`` instance for node
annotations.

.. code-block:: python

   import leapp
   from leapp import annotate

   leapp.start(name="my_graph", save_path=".", verbose=False)
   # ... trace your code using annotate.method()
   #     or annotate.input_tensors() / annotate.output_tensors()
   leapp.stop()
   leapp.compile_graph(visualize=True)

Graph lifecycle
===============

.. _api-leapp-start:

``leapp.start()``
-----------------

Initialize and start LEAPP graph tracing.

Signature
~~~~~~~~~

.. code-block:: python

   leapp.start(
       name: str,
       save_path: str = ".",
       verbose: bool = False,
       dry_run: bool = False,
       non_traced=None,
       max_cached_io: int = 5,
       global_patching: bool = True,
       patching=None,
       warp_source_recovery: str = "auto",
   )

Parameters
~~~~~~~~~~

* ``name`` (str, required): Graph name; used as the directory for
  artifacts.
* ``save_path`` (str, optional): Base directory where the graph
  directory is created. Defaults to ``"."``.
* ``verbose`` (bool, optional): Enable verbose logging. Defaults to
  ``False``.
* ``dry_run`` (bool, optional): Skip model compilation and export.
  Useful to verify graph structure without paying export cost. Defaults
  to ``False``.
* ``non_traced`` (list[str], optional): Node names to exclude from export.
  They are still traced, still capture I/O, contribute to graph
  connectivity, and appear in the YAML. Defaults to ``None``.
* ``max_cached_io`` (int, optional): Maximum number of captured input/output
  samples per node, including the initial trace. Repeated calls can record
  consecutive stateful transitions, including state inputs and updates.
  Defaults to ``5``.
* ``global_patching`` (bool, optional): Enable all process-global patches,
  including user-defined replacements. Defaults to ``True``.
* ``patching`` (sequence[FunctionPatch] | None, optional): User-defined
  replacements for module-level functions that LEAPP cannot otherwise trace.
  Defaults to ``None``.
  .. warning::

     Disabling ``global_patching`` disables patches that allow traced
     tensors to pass through ``torch.from_numpy()`` and related numpy
     interop functions, and skips definitions supplied through ``patching``.
     Unsupported operations can then become invisible to LEAPP.
* ``warp_source_recovery`` (str, optional): Whether exported Warp regions
  retain generated CUDA source so they can be recompiled for a GPU that
  rejects the packaged code. ``"auto"`` retains it where Warp supports it and
  otherwise exports that region's binaries only with a warning;
  ``"required"`` rejects such a region; ``"off"`` always exports binaries
  only. Defaults to ``"auto"``. See :doc:`/tensor_libraries/warp_limitations`.

User-defined function patches
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``FunctionPatch`` maps a module attribute to a user-provided traceable
replacement:

.. code-block:: python

   import scipy.ndimage
   import leapp

   leapp.start(
       "pipeline",
       patching=[
           leapp.FunctionPatch(
               scipy.ndimage,
               "gaussian_filter",
               leapp_gaussian_filter,
           ),
       ],
   )

During the tracing session, calls containing active traced data use the
replacement. Calls containing only ordinary values, or traced values from a
finished node, use the original function. Positional arguments, keyword
arguments, and nested lists, tuples, and dictionaries are searched. User
patches require ``global_patching=True``.

The replacement receives traced arguments directly and must build its result
from operations LEAPP already traces. It must accept a compatible signature
and return the output structure, shape, and dtype expected by the caller.
A replacement must not call the patched function.

Call ``leapp.stop()`` before starting a session with a different patch list.
Stopping restores the exact function object captured when the patch was
installed.

.. warning::

   Patching a module attribute does not update references imported before
   ``leapp.start()``. Call ``scipy.ndimage.gaussian_filter(...)`` rather than a
   previously captured ``from scipy.ndimage import gaussian_filter`` alias.
   Installed patches are process-global and can affect other threads.

See :doc:`../guides/patching` for a walkthrough of choosing and registering a
replacement in an existing workflow.

For a complete export and replay using a user-defined patch, run
``python examples/function_patch.py`` from the repository root. It patches
``cv2.cvtColor`` once for a nested stereo-image workflow that converts both
camera frames from BGR to RGB, then crosses from NumPy into torch to extract
features. The adapter supports only three-channel BGR-to-RGB conversion without
a destination buffer. Replay uses new frames and compares against the original
OpenCV workflow. The example also verifies that ``leapp.stop()`` restores the
original OpenCV function. Install ``opencv-python-headless`` to run it.

Behavior
~~~~~~~~

* Creates ``{save_path}/{name}/`` if it does not exist.
* Configures logging based on the ``verbose`` flag. Logs are always
  written to ``{save_path}/{name}/log*``.
* Enables graph interpretation mode for tracing.
* If called while interpretation is already active, the graph resets
  (this is discouraged).

Notes
~~~~~

* Must be called before annotated functions are invoked and before
  ``annotate.input_tensors()`` begins tracing.
* All traced nodes and outputs are saved under
  ``{save_path}/{name}/``.

``leapp.stop()``
----------------

Stop LEAPP graph interpretation and disable tracing.

Signature
~~~~~~~~~

.. code-block:: python

   leapp.stop()

Behavior
~~~~~~~~

* Disables graph interpretation mode that was enabled by ``start()``.
* Performs safety checks to ensure no active tracing is in progress.
* Must be called after all tracing operations are complete and before
  ``compile_graph()``.

``leapp.compile_graph()``
-------------------------

Compile and save the computational graph from traced nodes.

Signature
~~~~~~~~~

.. code-block:: python

   leapp.compile_graph(
       visualize: bool = True,
       verbose: bool | None = None,
       validate: bool = True,
       rtol: float = 1e-3,
       atol: float = 1e-5,
       strict: bool = True,
       graph_configs: GraphConfigs | None = None,
   )

Parameters
~~~~~~~~~~

* ``visualize`` (bool, optional): Generate a graph visualization.
  Defaults to ``True``. Visualization errors stop compilation.
* ``verbose`` (bool | None, optional): Override verbose logging for the
  compile step. ``None`` leaves the current setting unchanged.
* ``validate`` (bool, optional): Validate exported models against all cached
  input/output samples, including exported state updates. Each sample uses
  its recorded inputs and state. It does not generate additional samples or
  rerun decorated functions; see :ref:`stateful-validation` for the
  distinction from sequential runtime replay. Validation then runs sample 0
  again and fails if the result differs, which usually means the export
  keeps undeclared state between calls. Defaults to ``True``.
* ``rtol`` (float, optional): Relative tolerance for
  ``torch.allclose()``. Defaults to ``1e-3``.
* ``atol`` (float, optional): Absolute tolerance for
  ``torch.allclose()``. Defaults to ``1e-5``.
* ``strict`` (bool, optional): Raise on validation failure. Defaults
  to ``True``.
* ``graph_configs`` (GraphConfigs, optional): Graph-level metadata to serialize
  under the generated YAML ``pipeline.configs`` entry.

Behavior
~~~~~~~~

The method performs the complete pipeline:

#. Compile traced nodes into exportable models using configured
   backends.
#. Build connections by analyzing data flow.
#. Save compiled models to ``{save_path}/{name}/``.
#. Generate ``{name}.yaml`` with the complete graph description.
#. Generate ``{name}.png`` if ``visualize=True``.
#. Log graph statistics.

``GraphConfigs``
----------------

Graph-level metadata passed to :func:`~leapp.compile_graph`.

.. code-block:: python

   from leapp import GraphConfigs

   leapp.compile_graph(
       graph_configs=GraphConfigs(
           frequency=50,
           extra={"runtime": "isaac_lab"},
       ),
   )

This emits fields under the generated ``pipeline.configs`` entry:

.. code-block:: yaml

   pipeline:
     data_flow: {}
     feedback_flow: {}
     inputs: {}
     outputs: {}
     configs:
       frequency: 50
       runtime: isaac_lab

Parameters
~~~~~~~~~~

* ``frequency`` (float | int, optional): Graph-level execution frequency in Hz.
* ``extra`` (dict, optional): Additional graph-level fields. Keys are flattened
  into the ``pipeline.configs`` entry rather than serialized under an ``extra`` key.

Generated artifacts
~~~~~~~~~~~~~~~~~~~

* Compiled models --- one file per node (``.pt``, ``.pt2``, ``.onnx``,
  ``.pte``), plus a ``.ptd`` weights file for an ExecuTorch CUDA node.
* ``{name}.yaml`` --- model descriptions, pipeline connections
  (``data_flow`` and ``feedback_flow``), and system information.
* ``{name}.png`` --- graph visualization (when ``visualize=True`` on
  Python 3.11+).

Output YAML structure
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: yaml

   models:
     node_name:
       inputs:
         - name: input_name
           shape: [10, 3]
           dtype: float32
       outputs:
         - name: output_name
           shape: [10, 3]
           dtype: float32
       parameters:
         backend: jit
         model_path: ./node_name.pt
         md5sum: ...
         sha256sum: ...

   pipeline:
     data_flow:
       source_node/output_name: [target_node/input_name]
     feedback_flow:
       later_node/output_name: [earlier_node/input_name]
     inputs:
       node_name: [input1, input2]
     outputs:
       node_name: [output1, output2]

   system information:
     python version: "3.12.9"
     torch version: "2.7.0+cu126"
     warp version: null
     leapp version: "0.8.2"
     leapp config version: "1.5"
     cuda version: "12.6"
     os: Linux

Graph statistics
~~~~~~~~~~~~~~~~

The method logs statistics including:

* Computation nodes --- total node count
* Dangling inputs --- inputs with no connections (graph-level inputs)
* Dangling outputs --- outputs with no connections (graph-level outputs)
* Internal connections --- node-to-node connection count
* Total edges --- total edge count

Semantic metadata
=================

.. warning::

   ``Kind``, ``AxisKind``, ``ExpressionFrame``, ``Axis``, the quantity helpers,
   and the ``axes``, ``is_setpoint``, ``reference``, and ``expressed_in`` fields
   are experimental. They are imported directly from ``leapp``. Their contract
   may evolve in future releases.

``TensorSemantics`` describes a named tensor for
:func:`~leapp.annotate.input_tensors` and
:func:`~leapp.annotate.output_tensors`, and for top-level tensor arguments of
:func:`~leapp.annotate.method`. Quantity helpers return the same class.

.. code-block:: python

   TensorSemantics(name=None, ref=None, kind=None, element_names=None, extra=None,
                   *, axes=None, is_setpoint=None, reference=None,
                   expressed_in=None)

* ``name`` supplies the port name. ``ref`` supplies the tensor value for tensor
  annotations; omit it when using ``annotate.set_semantics()``.
* ``kind`` accepts ``Kind``, ``InputKindEnum``, ``OutputKindEnum``,
  custom strings, or ``None``. The legacy input/output enums are deprecated
  and emit ``FutureWarning`` when used in an annotation.
* ``axes`` accepts ``None`` or a list of ``Axis`` / ``None`` entries, one per
  tensor dimension. Names must match the dimension size. An ``Axis`` can also
  declare a variable dimension; see :ref:`variable-dimensions`.
* ``is_setpoint`` accepts ``True``, ``False``, or ``None`` (the default).
  ``True`` marks an incoming desired value. Outputs accept ``False`` or ``None``
  but reject ``True``. Explicit boolean values are written to YAML; ``None``
  leaves the field unspecified and omitted.
* ``reference`` names the frame against which pose or motion is measured,
  or the coordinate frame for a point cloud.
* ``expressed_in`` accepts a literal frame name, ``ExpressionFrame.SELF``,
  ``ExpressionFrame.REFERENCE``, or ``None`` (global).
* ``extra`` is a dictionary flattened into the tensor YAML entry. Use it only
  for agreed consumer-specific metadata and avoid built-in field names.
* ``element_names`` supplies deprecated element labels and cannot accompany
  ``axes``. It emits ``FutureWarning``; use ``Axis`` labels instead.
  See :doc:`/semantics/legacy` for accepted formats and migration guidance.

.. warning::

   ``extra`` fields are non-standard, project-defined metadata. Downstream
   deployment frameworks should not be expected to understand or support them.
   Use ``extra`` only for project-specific integration data, and prefer
   standard LEAPP semantic fields whenever possible.

For ``input_tensors()`` and ``output_tensors()``, pass a single annotation or a
homogeneous list or tuple directly. Do not wrap annotations in a dict or mix
them with raw tensors in a list. For ``method()``, pass an annotation in place
of the corresponding tensor argument. See :doc:`/semantics/usage` for examples.

``Axis`` and quantity helpers
-----------------------------

.. code-block:: python

   Axis(kind=None, names=None, period_ms=None, *, size=None)
   joint_position(name, ref, *, axes=None, is_setpoint=None)
   joint_acceleration(name, ref, *, axes=None, is_setpoint=None)
   point_cloud(name, ref, *, reference=None, axes=None, is_setpoint=None)
   frame_pose(name, ref, *, axes=None, is_setpoint=None, reference=None)
   frame_twist(name, ref, *, axes=None, is_setpoint=None,
               reference=None, expressed_in=None)
   frame_wrench(name, ref, *, axes=None, is_setpoint=None, expressed_in=None)

``AxisKind`` defines ``SYSTEM``, ``ELEMENT``, ``COMPONENT``, and ``TIME``.
Axis kinds also accept custom strings. Time axes require a finite, positive
``period_ms``; other axis kinds cannot supply a period.

``size`` accepts ``None`` or a tuple of positive integers: ``(max,)``,
``(min, max)``, or ``(min, max, step)``. The maximum is inclusive; omitted
minimum and step default to 1. The step is measured from the minimum.
For example, ``size=(3, 12, 2)`` admits 3, 5, 7, 9 and 11. Every seen example
must satisfy the declared bounds and step. With ``size=None``, external
dimensions remain fixed and connected inputs inherit their producer's
contract. Each declared axis is independent. A variable axis cannot supply
``names``. Variable-size model exports require a supported backend;
``export_with=None`` saves declarations without a model. See
:ref:`export-variable-sizes` and :ref:`variable-dimensions`.

See :doc:`/semantics/kind_element_names` for the ``Kind`` catalog,
:doc:`/semantics/spatial` for spatial fields,
:doc:`/semantics/convenience` for helpers and component validation, and
:ref:`semantics-time-axes` for time axes.

Annotations
===========

``annotate.set_semantics()``
----------------------------

.. code-block:: python

   annotate.set_semantics(node_name, *, inputs=None, outputs=None, states=None,
                          allow_unregistered_ports=False)

Declare or replace node metadata independently of tensor values. Call after
``leapp.start()`` to select the current session, before ``compile_graph()``.
By default, each named port must already be registered on that node in the
specified direction. An invalid port name raises ``ValueError`` with guidance
to pass ``allow_unregistered_ports=True`` for predefinition.

``allow_unregistered_ports=True`` permits descriptions before their ports exist.
It creates the named node if needed, without requiring concrete tensors or
adding ports. Semantics stay in the node's map, keyed by direction and declared
port name. Tensor registration does not consume or copy them onto ports. YAML
generation looks up each surviving port's current description. Missing ports
are checked at compilation. Semantic fields and known shapes validate in both modes.

Each argument accepts a list or tuple of named ``TensorSemantics`` descriptors.
Names come from the descriptors; no dictionary keys or tensor references are
required. Inputs and outputs have separate namespaces. ``states`` applies each
descriptor to both the matching input and output; it does not create feedback
connections. Declare those with ``state_tensors()`` and ``update_state()``.
Both state ports must exist unless ``allow_unregistered_ports=True`` is supplied.

Each valid call replaces the complete description for every supplied port;
omitted fields are cleared and other ports remain unchanged. Missing names,
duplicate names in a direction, incompatible layouts, and setpoint outputs
raise errors without changing prior metadata. Shape checks wait until a port
exists. Unresolved names fail compilation. Set semantics before calling
``compile_graph()``, which may rename ports. Later changes do not update saved
artifacts. A new ``start()`` creates a fresh semantic store. Existing inline
tensor annotations use the same store and replacement rules.

``annotate.input_tensors()``
----------------------------

Create traced tensor inputs for programmatic node definition.

Signature
~~~~~~~~~

.. code-block:: python

   traced_tensors = annotate.input_tensors(node_name: str, tensors)

Parameters
~~~~~~~~~~

* ``node_name`` (str, required): Unique node identifier.
* ``tensors`` (required): Either a dict of named raw tensors or a
  ``TensorSemantics`` / list of ``TensorSemantics``. Bare tensors and
  other unnamed top-level collections are not supported. See
  :doc:`/semantics/usage`.

Returns
~~~~~~~

* A single traced value for a single input, or a tuple in dict key order
  for multiple inputs.

Behavior
~~~~~~~~

* Creates a new traced tensor node context (or reuses the existing one
  if called again with the same ``node_name``).
* Wraps input tensors in ``TracedTensor`` objects that use ``torch.fx``
  to record operations.
* Operations on ``TracedTensor`` objects are captured even across helper
  functions.
* Must be paired with ``output_tensors()`` to finalize the node.

Notes
~~~~~

* ``leapp.start()`` must have been called.
* ``TracedTensor`` supports most PyTorch tensor operations.
* Do not mix ``TracedTensor`` values from different node contexts in a
  single operation.

``annotate.output_tensors()``
-----------------------------

Mark traced tensor outputs and finalize a traced tensor node.

Signature
~~~~~~~~~

.. code-block:: python

   annotate.output_tensors(
       node_name: str,
       tensors,
       static_outputs=None,
       **kwargs,
   )

Parameters
~~~~~~~~~~

* ``node_name`` (str, required): Must match the corresponding
  ``input_tensors()`` call.
* ``tensors`` (required): Same form as ``input_tensors``.
* ``static_outputs`` (optional): Constant outputs not derived from
  traced inputs. Same naming contract as ``tensors``. Underlying values
  must be plain ``torch.Tensor``, not ``TracedTensor``.
* ``**kwargs``:

  * ``export_with`` (str | None): Export backend. Common values
    ``"jit"``, ``"onnx"``, and ``"exported-program"`` (alias ``"pt2"``).
    Other variants are ``"jit-script"``, ``"jit-trace"``,
    ``"onnx-dynamo"``, and ``"onnx-torchscript"``. ``"executorch"``
    writes an ExecuTorch ``.pte`` program. See :doc:`/guides/export`.
  * ``backend_params`` (dict): Backend-specific parameters.

Behavior
~~~~~~~~

* Finalizes the traced node by marking which tensors are outputs.
* Compiles the recorded computation graph into an exportable model.
* Automatically prunes inputs that do not contribute to outputs.
* Returns the underlying raw tensors (unwrapped from ``TracedTensor``).
* After this call, the node's ``TracedTensor`` instances are no longer
  tracing.

``annotate.method()``
---------------------

Decorator that traces a function or method as a single node.

Signature
~~~~~~~~~

.. code-block:: python

   @annotate.method(**params)
   def your_function(...):
       ...

Parameters
~~~~~~~~~~

* ``node_name`` (str, optional): Custom node name. Defaults to the
  function name.
* ``export_with`` (str | None, optional): Export backend. Common values
  ``"jit"``, ``"onnx"``, and ``"exported-program"`` (alias ``"pt2"``).
* ``backend_params`` (dict, optional): Backend-specific parameters.

Behavior
~~~~~~~~

* Wraps the function to trace its execution.
* Captures inputs from the function signature and outputs from the
  return value.
* Creates a ``TracedTensorNode`` internally.
* If interpretation is disabled, the function runs normally without
  tracing.
* An argument may be a ``TensorSemantics``. Its name becomes the port name, its
  metadata (including variable axes) is recorded, and the function receives
  the tensor. See :ref:`variable-dimensions`.
* Tensor-valued default arguments that are not explicitly passed are
  captured as node-local constants.

Notes
~~~~~

* Recommended shorthand for self-contained functions.
* You may still use other ``annotate.*`` APIs inside a decorated method
  to annotate additional inputs or state values.

``annotate.state_tensors()``
----------------------------

Declare recurrent / state tensors for a traced node.

Signature
~~~~~~~~~

.. code-block:: python

   annotate.state_tensors(node_name: str, tensors)

Parameters
~~~~~~~~~~

* ``node_name`` (str, required): Traced node identifier; created if necessary.
* ``tensors`` (required): A dict of state names to initial tensors, or named
  ``TensorSemantics`` descriptors with ``ref`` values. Bound descriptions apply
  to both the input and output state ports.

Returns
~~~~~~~

* A single traced state tensor for a one-entry dict, or a tuple in dict
  key order for multi-entry dicts.

Behavior
~~~~~~~~

* Registers state placeholders as additional node inputs.
* Marks them as feedback-capable.
* Only states later passed to ``update_state()`` become feedback
  outputs. Otherwise they remain regular inputs.
* Nested state structures are not supported.

``annotate.update_state()``
---------------------------

Update output values for state tensors declared with
``annotate.state_tensors()``.

Signature
~~~~~~~~~

.. code-block:: python

   annotate.update_state(node_name: str, tensors)

Parameters
~~~~~~~~~~

* ``node_name`` (str, required): Existing traced node.
* ``tensors`` (required): A dict from declared state names to updated traced
  values, or named ``TensorSemantics`` descriptors with updated traced ``ref``
  values. Their descriptions replace output metadata only.

Returns
~~~~~~~

* Passthrough of the provided values: single value for a one-entry dict,
  tuple for multi-entry.

Behavior
~~~~~~~~

* Binds new output values to state tensors declared with
  ``state_tensors()``.
* Validates that updated values match the original state shape and
  dtype.
* During graph export, these become feedback outputs.

``annotate.register_buffer()``
------------------------------

Declare tensors allocated outside a traced node that the node writes and
reads, such as accumulators.

Signature
~~~~~~~~~

.. code-block:: python

   annotate.register_buffer(node_name: str,
                            tensors: torch.Tensor | list | tuple | dict)

Parameters
~~~~~~~~~~

* ``node_name`` (str, required): Existing traced node.
* ``tensors`` (required): A tensor, a list or tuple of tensors, or a dict
  mapping buffer names to tensors. Names are generated when not given.

Returns
~~~~~~~

* Traced values backed by the given tensors: a single value for one
  tensor, otherwise a tuple in input order.

Behavior
~~~~~~~~

* Work on the returned values inside the node, including in-place
  resets, is part of the exported model and runs on every call.
* Without it, a reset of an outside buffer before the node's first use of
  traced data is not exported, and the exported model accumulates across
  calls. Validation reports this as a replayed sample that differs.
* Outside a tracing session, the tensors are returned unchanged.

Notes
~~~~~

* Call after ``input_tensors()`` on every call of the node.
* Pass Torch tensors. For a Warp array, register ``wp.to_torch(array)``
  and use ``wp.from_torch(result, dtype=array.dtype)`` in its place.

``annotate.module()``
---------------------

Register an ``nn.Module`` for automatic buffer tracking inside a traced
node.

Signature
~~~~~~~~~

.. code-block:: python

   annotate.module(node_name: str,
                   model: torch.nn.Module,
                   buffer_names: list[str] | None = None)

Parameters
~~~~~~~~~~

* ``node_name`` (str, required): Existing traced node.
* ``model`` (``torch.nn.Module``, required): Module whose registered
  buffers should be tracked.
* ``buffer_names`` (list[str] | None, optional): Subset of buffer names
  to track. If omitted, all registered buffers are tracked.

Behavior
~~~~~~~~

* Temporarily injects tracked versions of model buffers so the forward
  pass is traced through them.
* Detects buffer reassignment during execution.
* Emits mutated buffers as feedback state and preserves untouched
  buffers as frozen constants.

Notes
~~~~~

* Call after ``input_tensors()`` and before the module forward pass.
* Reassignment is tracked; in-place mutation like
  ``self.h.copy_(...)`` is not.

``annotate.mirror_leapp_tags()``
--------------------------------

Transfer LEAPP's internal port representation from one value to another when
data is duplicated without using standard PyTorch operations.

Signature
~~~~~~~~~

.. code-block:: python

   target = annotate.mirror_leapp_tags(source, target)

Parameters
~~~~~~~~~~

* ``source`` (required): A value that was registered as a node output, so it
  carries the producing node and output port.
* ``target`` (required): Value that receives the traced state. Must contain
  exactly the same values as ``source``.

Behavior
~~~~~~~~

#. Verifies that ``source`` and ``target`` contain exactly the same
   values.
#. If verification passes, copies the producing node, output port, and
   tracing proxy from ``source`` to ``target``.
#. If data does not match, logs an error and raises rather than copying
   incorrect tracing metadata.
#. Returns the target. Torch and Warp targets are upgraded in place, so the
   return value can be ignored. A raw ``np.ndarray`` cannot be upgraded in
   place, so NumPy callers must assign the returned value.
#. Outside graph interpretation, returns the target unchanged.

See :doc:`/guides/buffers` for between-node copy examples.

Runtime
=======

``InferenceManager``
--------------------

Load an exported LEAPP graph from YAML and run the full pipeline from
Python. Intended as a convenient testing, smoke-validation, and
lightweight deployment utility.

Signature
~~~~~~~~~

.. code-block:: python

   from leapp import InferenceManager

   manager = InferenceManager(model_path: str)

Parameters
~~~~~~~~~~

* ``model_path`` (str, required): Path to the ``.yaml`` graph
  description generated by ``leapp.compile_graph()``.

Behavior
~~~~~~~~

* Loads the exported graph description from YAML.
* Loads the referenced node models.
* Validates pipeline routing and shape/dtype compatibility.
* Preallocates node input buffers.
* Auto-populates feedback inputs from ``pipeline.initial_values`` when
  present.

Common usage
~~~~~~~~~~~~

.. code-block:: python

   from leapp import InferenceManager

   manager = InferenceManager("my_graph/my_graph.yaml")

   print(manager.inputs)
   print(manager.outputs)

   sample_inputs = manager.get_mock_input()
   outputs = manager.run_policy(sample_inputs)

   # Equivalent shorthand:
   outputs = manager(sample_inputs)

Typical use cases:

* validate an exported graph end to end from Python
* build a simple Python deployer around exported LEAPP artifacts
* inspect expected graph inputs, outputs, and feedback state

Methods
~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Method
     - Description
   * - ``run_policy(inputs)``
     - Run the full pipeline. ``inputs`` is a dict that maps
       ``"node_name/input_name"`` keys to ``torch.Tensor`` values. Returns a dict of
       final pipeline outputs. ``manager(inputs)`` is an equivalent
       shorthand.
   * - ``get_mock_input()``
     - Generate random tensors for every external graph input with the
       correct shape, dtype, and device.
   * - ``set_input_value(node_name, input_name, value)``
     - Overwrite a specific node input buffer; useful for manually
       overriding feedback state.

Properties
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Property
     - Description
   * - ``inputs``
     - Expected graph input keys in ``node_name/input_name`` format.
   * - ``outputs``
     - Final graph output keys in ``node_name/output_name`` format.
   * - ``feedback_inputs``
     - Feedback input targets from ``pipeline.feedback_flow``.

Notes
~~~~~

* Input dictionaries passed to ``run_policy()`` must use
  ``node_name/input_name`` keys.
* ``InferenceManager`` currently runs exported or referenced ``jit``,
  ``pt2``, and ``onnx`` models, and exported ``pte`` models.
* For ``pt2`` nodes, runtime inputs should be on the same device as the
  loaded exported program. ``get_mock_input()`` already allocates on the
  node device.
* Feedback state persists across successive ``run_policy()`` calls
  unless you overwrite it manually.

Worked example
==============

A representative example showing the core public workflow:

.. code-block:: python

   import torch
   import torch.nn as nn
   import leapp
   from leapp import annotate

   class SimpleNet(nn.Module):
       def __init__(self):
           super().__init__()
           self.linear = nn.Linear(10, 5)

       def forward(self, x):
           return self.linear(x)

   model = SimpleNet()
   model.eval()

   @annotate.method(export_with="jit", node_name="preprocess")
   def preprocess(raw_data):
       """Normalize input data."""
       normalized = ((raw_data - raw_data.mean())
                     / (raw_data.std() + 1e-6))
       return normalized

   def main():
       leapp.start(
           name="complete_pipeline",
           save_path="./exports",
           verbose=True,
       )

       raw_input = torch.randn(1, 10)

       preprocessed = preprocess(raw_input)

       pred_traced = annotate.input_tensors("inference",
                                            {"features": preprocessed})
       predictions = model(pred_traced)
       annotate.output_tensors("inference",
                               {"predictions": predictions},
                               export_with="jit")

       pred_traced = annotate.input_tensors("postprocess",
                                            {"predictions": predictions})
       probabilities = torch.softmax(pred_traced, dim=1)
       final_output = torch.argmax(probabilities, dim=1)
       annotate.output_tensors("postprocess",
                               {"final_output": final_output},
                               export_with="jit")

       leapp.stop()
       leapp.compile_graph(visualize=True)

   if __name__ == "__main__":
       main()

This creates:

.. code-block:: text

   exports/complete_pipeline/
   |-- complete_pipeline.yaml    # Graph description
   |-- complete_pipeline.png     # Graph visualization
   |-- preprocess.pt             # Preprocessing model
   |-- inference.pt              # Inference model
   |-- postprocess.pt            # Postprocessing model
   `-- log.txt                   # Export log


Best practices
==============

#. Call methods in order: ``start()`` → trace → ``stop()`` →
   ``compile_graph()``.
#. Use meaningful node names --- makes debugging and deployment easier.
#. Always specify ``export_with`` explicitly.
#. Run feedback loops at least twice (see :doc:`/guides/graph`).
#. Use verbose mode during development to debug tracing issues.
#. Choose the right annotation method:

   * ``@annotate.method()`` for self-contained functions
   * ``input_tensors()`` / ``output_tensors()`` for operations spanning
     multiple functions, inline code, or dynamic scenarios

#. Always pair ``input_tensors()`` with ``output_tensors()``.
#. Do not mix ``TracedTensor`` values across node contexts.

See also
========

* :doc:`/getting_started` --- learn the basics
* :doc:`/guides/nodes` --- advanced node patterns
* :doc:`/guides/graph` --- graph and feedback operations
* :doc:`/guides/debugging` --- validation and debugging
* :doc:`/leapp_runtime` --- LEAPP Python runtime
* :doc:`/semantics/usage` --- semantic data annotation
