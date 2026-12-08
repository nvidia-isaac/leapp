===================================
Understanding the Generated Configs
===================================

LEAPP is designed so generated configs and model artifacts are transparent:
you can inspect every file and implement your own runtime when needed.
``leapp.compile_graph()`` writes a directory containing one YAML file, one
compiled model artifact per exported node, optional feedback initial values,
and an optional PNG visualization. The YAML is the runtime contract: it tells a
deployment system which models to load, which external values to provide, how
node outputs feed later node inputs, and how robot-facing tensors should be
named and interpreted.

.. note::

   Understanding this section is only needed for debugging and implementing
   your own runtime. To run an exported bundle, use the
   :doc:`leapp_runtime` page.

Bundle layout
=============

For ``leapp.start(name="sample_pipeline")``, the output directory looks like:

.. code-block:: text

   sample_pipeline/
     sample_pipeline.yaml
     obs_processor.pt
     policy.pt
     sample_pipeline.png
     sample_pipeline_initial_values.safetensors

The PNG is only present when visualization is enabled and supported. The
``*_initial_values.safetensors`` file is only present when the graph has
feedback state.

YAML structure
==============

.. code-block:: yaml

   models:
     obs_processor:
       inputs:
       - name: joint_pos
         dtype: float32
         shape: [6]
         type: tensor
         kind: joint/position
         axes:
         - kind: element
           names: [left_hip, left_knee, left_ankle, right_hip,
             right_knee, right_ankle]
       outputs:
       - name: obs_features
         dtype: float32
         shape: [18]
         type: tensor
       parameters:
         backend: jit
         model_path: obs_processor.pt
         sha256sum: ...
     policy:
       inputs:
       - name: obs_features
         dtype: float32
         shape: [18]
         type: tensor
       outputs:
       - name: joint_targets
         dtype: float32
         shape: [6]
         type: tensor
         kind: joint/position
         axes:
         - kind: element
           names: [left_hip, left_knee, left_ankle, right_hip,
             right_knee, right_ankle]
       parameters:
         backend: jit
         model_path: policy.pt

   pipeline:
     data_flow:
       obs_processor/obs_features: [policy/obs_features]
     feedback_flow: {}
     inputs:
       obs_processor: [joint_pos, joint_vel, orientation, cmd_vel]
     outputs:
       policy: [joint_targets]
     configs:
       frequency: 50

   system information:
     leapp version: 0.8.2
     leapp config version: '1.5'
     torch version: 2.9.1+cu128
     python version: 3.12.9
     cuda version: '12.8'
     os: Ubuntu 24.04

.. _yaml-minimum-contract:

Required and optional fields
============================

The tables below describe the fields emitted by LEAPP. **Always
present** means the key exists; its value may still be empty or ``null``.
Application-specific metadata should not override built-in fields.

Minimum YAML structure
----------------------

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Location
     - Fields
     - Presence and meaning
   * - Top level
     - ``models``, ``pipeline``, ``system information``
     - Always present.
   * - Each model
     - ``inputs``, ``outputs``, ``parameters``
     - Always present. Input/output lists may be empty.
   * - Each tensor entry
     - ``name``, ``dtype``, ``shape``, ``type``
     - Always present. These describe the port independently of semantic
       annotations.
   * - Model ``parameters``
     - ``backend``, ``model_path``, ``md5sum``, ``sha256sum``, ``warp_segments``
     - Always present. Artifact paths and hashes may be ``null``, such as
       during a dry run.
   * - Model ``parameters``
     - Additional backend metadata
     - Backend-dependent; consumers must not assume these fields exist.
   * - ``pipeline``
     - ``data_flow``, ``feedback_flow``, ``inputs``, ``outputs``
     - Always present; mappings may be empty.
   * - ``pipeline``
     - ``configs``
     - Present when ``GraphConfigs`` is supplied; may be ``{}``.
   * - ``pipeline.configs``
     - ``frequency``
     - Present when supplied. Its absence means no execution frequency was
       declared.
   * - ``pipeline``
     - ``initial_values``
     - Present when a feedback-initialization file was written.

Optional tensor metadata
------------------------

A consumer must not assume semantic metadata is present merely because a
tensor has a name or a particular shape.

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Field
     - When present
     - Meaning when absent
   * - ``kind``
     - A quantity or custom kind was supplied.
     - The quantity is unspecified.
   * - ``axes``
     - Axis metadata was supplied.
     - The tensor layout has no declared axis metadata.
   * - ``axes[i]``
     - Each entry corresponds to one dimension. An entry may be ``null`` or
       ``{}``.
     - A ``null`` entry leaves that dimension unspecified; ``{}`` declares
       no axis fields. When ``axes`` is supplied, an entry is required for
       every dimension.
   * - ``axes[i].kind``
     - An axis kind was supplied.
     - The axis category is unspecified.
   * - ``axes[i].names``
     - Labels were supplied.
     - Entries along that dimension are unnamed.
   * - ``axes[i].period_ms``
     - Required for a ``TIME`` axis; otherwise omitted.
     - No sample period is declared.
   * - ``axes[i].size``
     - The corresponding ``shape`` entry is ``-1``. Records its independent
       size bounds and optional step. See :ref:`config-variable-dimensions`.
     - The dimension is fixed at the size in ``shape``.
   * - ``is_setpoint``
     - Emitted when explicitly set to ``true`` or ``false``.
     - Unspecified (``None`` in Python); no setpoint purpose is declared.
   * - ``spatial``
     - Emitted for applicable built-in spatial quantities or explicitly
       supplied spatial fields.
     - No explicit spatial metadata; applicable spatial fields default to
       global. See :ref:`spatial-yaml-fields` for helper-specific output.
   * - ``element_names``, ``temporal_period_ms``
     - Supplied through legacy annotations.
     - No corresponding legacy labels or timing metadata.
   * - Application-specific fields
     - Supplied through ``extra``, flattened into the entry.
     - No application-specific default is implied.

Field Reference
===============

``models``
----------

Per-node model contracts. Each key is a node name; each value identifies the
compiled artifact for that node and describes the tensor ports that the runtime
must provide and consume.

The ``models`` mapping is deterministically ordered. LEAPP guarantees:

* Entries appear in the order nodes were finalized during tracing
  (typically ``output_tensors()``, or when an annotated method returns).
* A runtime that executes nodes in this order runs producers before
  consumers for forward ``pipeline.data_flow`` edges. Cyclic dependencies
  are recorded separately in ``pipeline.feedback_flow``.

``models.<node>.inputs`` and ``models.<node>.outputs``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

   These entries define the tensor ports for a node. Required fields are
   ``name``, ``dtype``, ``shape``, and ``type``. A deployment library should
   use these fields to validate incoming values and preserve backend input and
   output ordering. For variable ports, ``shape`` contains ``-1``; initial
   buffer sizes come from the axis bounds. See :ref:`config-variable-dimensions`.

   Both lists are deterministically ordered. The order of ``inputs`` is the
   order the compiled model expects for its positional arguments, and the
   order of ``outputs`` is the order the model returns values.

``models.<node>.parameters``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

   ``parameters`` contains the export metadata needed to load the node
   artifact.

   ``backend``
      Selects the runtime loader. For example, ``jit`` loads a TorchScript
      ``.pt`` file, ``pt2`` loads a ``torch.export`` ``.pt2`` file, ``pte``
      loads an ExecuTorch ``.pte`` file, ``trt`` loads an external TensorRT
      ``.engine``, ``.plan``, or ``.trt`` file, and ``onnx`` loads an ``.onnx`` file.

   ``model_path``
      Names the compiled artifact relative to the YAML file.

   ``md5sum`` and ``sha256sum``
      Hashes of the compiled artifact LEAPP wrote. A deployment library can
      use these fields to verify that the model file has not changed since
      export.

   ``data_path`` and ``data_sha256sum``
      Present for a ``pte`` node whose program keeps data in a separate
      ``.ptd`` file. They give that file's name, relative to the ``.pte``
      file, and its hash. A deployment library passes the file to
      ExecuTorch with the program.

   ``torch_version``
      The PyTorch build version recorded by ``pt2`` nodes. ExecuTorch versions
      and required delegates are recorded once under ``system information``.

``pipeline``
------------

The pipeline section describes graph wiring and the external runtime boundary.
A deployment library uses it to decide which values must come from outside the
LEAPP graph, how node outputs feed later node inputs, and which outputs should
be returned or published.

``pipeline.data_flow``
~~~~~~~~~~~~~~~~~~~~~~

   Forward edges. Keys are ``node/output`` ports and values are lists of
   ``node/input`` ports. A deployment library should copy or bind each source
   output to every listed target input in dependency order. Each consumer's
   allowed sizes must include every size permitted by its producer; rank and
   dtype must match.

``pipeline.feedback_flow``
~~~~~~~~~~~~~~~~~~~~~~~~~~

   State edges applied across ticks. Treat these like ``data_flow`` after a
   node runs, but feed their values into the next graph invocation rather than
   the current one. Before the first graph invocation, initialize feedback input
   buffers from the safetensors file named by ``pipeline.initial_values``.

``pipeline.inputs`` and ``pipeline.outputs``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

   The external graph boundary. Inputs must be supplied by the embedding
   runtime; outputs are the values the runtime should publish, return, or pass
   to the surrounding controller.

``pipeline.initial_values``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

   Optional safetensors filename containing first-tick values for feedback
   inputs. Keys match target ports such as ``policy/hidden``.

``pipeline.configs``
~~~~~~~~~~~~~~~~~~~~

   Optional graph-level metadata from ``GraphConfigs``, such as execution
   ``frequency`` in Hz and project-specific runtime fields.

``system information``
----------------------

System information separates descriptive export information from explicit runtime
requirements. ``os``, ``python version``, ``cpu architecture``, ``processor``,
``gpu models``, ``torch version``, and ``cuda version`` are soft requirements.
``InferenceManager`` warns when recorded values differ and continues loading.
Missing or null descriptive fields are not compared.

``leapp version``, ``leapp config version``, and optional runtime build versions
are provenance. They are not automatically enforced as exact runtime pins.

ExecuTorch bundles retain these descriptive and loading fields:

* ``executorch version``: the ExecuTorch build version.
* ``executorch delegates``: a sorted list across the bundle, such as
  ``[tensorrt, xnnpack]``. GPU delegates use the first visible GPU.
* ``torch tensorrt version``: the compiler build version, present when a model
  uses TensorRT. The compiler is not required for inference.

``system information.hard requirements``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An optional mapping of constraints checked before any model is loaded. For
example, a bundle containing Warp segments and TensorRT-backed ExecuTorch models
can declare:

.. code-block:: yaml

   system information:
     os: Ubuntu 24.04
     python version: 3.12.11
     cpu architecture: aarch64
     processor: null
     gpu models: [NVIDIA Thor]
     # Existing export provenance and loading fields also appear here.
     hard requirements:
       warp version: 1.20.0
       executorch version: 1.6.0
       executorch delegates: [cuda, tensorrt]
       torch tensorrt runtime version: 0.2.1
       cuda available: true

Supported constraints:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Field
     - Required match
   * - ``warp version``
     - Warp imports successfully and its version matches exactly.
   * - ``executorch version``
     - ``executorch.runtime`` imports successfully and the installed ExecuTorch
       distribution version matches exactly.
   * - ``torch tensorrt runtime version``
     - The separate ``torch_tensorrt_executorch_runtime`` package imports and its
       distribution version matches exactly. This import registers the delegate.
   * - ``executorch delegates``
     - Each named delegate is registered: ``xnnpack``, ``cuda``, or ``tensorrt``.
       Requires an ``executorch version`` constraint.
   * - ``cuda available``
     - Must be ``true``. PyTorch can access a CUDA GPU.

Export adds Warp constraints only for exported nodes containing Warp segments.
It adds ExecuTorch constraints only for ``.pte`` nodes. TensorRT also requires
CUDA fallback and its separate runtime package. Unused installed packages do
not become hard requirements. Other backends retain their loader checks.

All unmet hard constraints are collected into one ``RuntimeError`` with expected
and detected values or the original import error. Unknown names and malformed
constraints also block loading. Version strings are exact matches, including
build suffixes; this is a conservative draft policy, not a complete ABI check.
Passing these checks does not guarantee GPU engine or custom-library compatibility.

The existing export-version fields remain distinct from hard constraints.
Editing descriptive versions does not change hard requirements. The compiled
``.pte`` determines each model's execution. Bundles without ``hard requirements``
retain their existing backend loading behavior, including older node-level
delegate and version metadata.

Semantic Fields
===============

.. warning::

   ``Kind``, ``AxisKind``, ``ExpressionFrame``, ``Axis``, the quantity helpers,
   and the ``axes``, ``is_setpoint``, ``reference``, and ``expressed_in`` fields
   are experimental. They are imported directly from ``leapp``. Their contract
   may evolve in future releases.

Semantic fields are optional tensor-port fields. The example above uses the
quantity and axis representation. See :doc:`semantics/legacy` for the
``element_names`` representation.

``kind`` and ``is_setpoint``
----------------------------

``kind`` describes a quantity, such as ``joint/position`` or ``frame/twist``.
The ``inputs`` and ``outputs`` lists determine direction. An input with
``is_setpoint: true`` carries a desired value that a controller aims to reach
or maintain. Explicit ``true`` and ``false`` values are preserved; ``None``
(the default) omits the field. Outputs accept ``False`` or ``None`` in Python
but reject ``True``. See :doc:`semantics/usage` for setpoints and
:doc:`semantics/kind_element_names` for quantities.

``axes``
--------

The list contains one mapping or ``null`` per tensor dimension. Each mapping
can describe the axis kind and ordered names. Time axes also include sample
spacing in milliseconds. For example, a tensor with shape ``[4, 3]`` can use:

.. code-block:: yaml

   axes:
   - {kind: time, period_ms: 100}
   - {kind: element, names: [hip, knee, ankle]}

See :ref:`semantics-time-axes`. Axis periods are independent of graph frequency.

.. _config-variable-dimensions:

Variable dimensions
-------------------

``shape`` is an integer list. Zero or a positive entry fixes a dimension.
``-1`` marks a variable one. For initial buffers and mock inputs,
``InferenceManager`` uses the largest size permitted by each variable axis's
bounds and step. Fixed dimensions keep their sizes from ``shape``.

Each variable dimension has ``size: [min, max]`` in its matching ``axes``
entry. A third value records a step when it differs from 1. Bounds are
inclusive, and the step is measured from the minimum. Fixed dimensions need
no ``size`` entry.

.. code-block:: yaml

   inputs:
   - name: tokens
     dtype: float32
     shape: [2, -1]
     type: tensor
     axes:
     - null
     - {size: [4, 32, 2]}
   outputs:
   - name: doubled
     dtype: float32
     shape: [2, -1]
     type: tensor
     axes:
     - null
     - {size: [8, 64, 4]}

The output above concatenates the input with itself. Its permitted lengths
are twice the input lengths, giving a step of 4. Inferred output bounds may
conservatively admit extra sizes when an exact progression cannot be proved.
Inferred output bounds may start at 0 for empty results, although Python
``Axis.size`` declarations require positive entries.

``InferenceManager`` checks each port against its own bounds and step.
The YAML does not require dimensions on different ports to have equal lengths.

Variable dimensions need config version ``1.5`` or newer.
``InferenceManager`` refuses to load a ``-1`` dimension without an axis size
range.

``spatial``
-----------

Spatial metadata identifies a reference frame and coordinate basis. For example:

.. code-block:: yaml

   kind: frame/twist
   spatial:
     reference: base
     expressed_in: {selector: self}

A literal frame name uses ``expressed_in: {frame: world}``; a selector uses
``{selector: self}`` or ``{selector: reference}``. Null or missing spatial
fields mean global. Fields apply according to the quantity; see
:doc:`semantics/spatial`. Metadata does not transform tensor values.
