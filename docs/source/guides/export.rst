=====================
Export configuration
=====================

This guide covers export backend selection and advanced export options.
For dry-run and non-traced debugging modes, see :doc:`debugging`.

Backend names and aliases
=========================

LEAPP supports these public backend names:

.. list-table::
   :header-rows: 1
   :widths: 28 28 28

   * - ``export_with`` value
     - Actual backend
     - Output
   * - ``"jit"``
     - ``jit-script``
     - TorchScript ``.pt``
   * - ``"jit-script"``
     - ``jit-script``
     - TorchScript ``.pt``
   * - ``"jit-trace"``
     - ``jit-trace``
     - TorchScript ``.pt``
   * - ``"onnx"``
     - ``onnx-dynamo``
     - ONNX ``.onnx``
   * - ``"onnx-dynamo"``
     - ``onnx-dynamo``
     - ONNX ``.onnx``
   * - ``"onnx-torchscript"``
     - ``onnx-torchscript``
     - ONNX ``.onnx``
   * - ``"exported-program"``
     - ``exported-program``
     - ``torch.export`` ``.pt2``
   * - ``"pt2"``
     - ``exported-program``
     - ``torch.export`` ``.pt2``
   * - ``"executorch"``
     - ``executorch``
     - ExecuTorch ``.pte``
   * - ``"pte"``
     - ``executorch``
     - ExecuTorch ``.pte``
   * - ``None``
     - ``NoneExportBackend``
     - No compilation


.. _export-variable-sizes:

Variable input sizes
====================

Declare changing dimension lengths with :doc:`/semantics/variable_sizes`.
Backend support differs from fixed-shape export:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Backend
     - Variable tensor dimensions
   * - ``pt2`` / ``exported-program``
     - Supported
   * - ``onnx`` / ``onnx-dynamo``
     - Supported
   * - ``onnx-torchscript``
     - Supported, except some NumPy functions.
   * - ``executorch``
     - Supported. Compilation reports a node that the delegate cannot export
       for its full size range.
   * - ``None``
     - Saves declared sizes for Torch, NumPy and Warp ports; no model is exported.
   * - ``jit`` / ``jit-script`` / ``jit-trace``
     - Rejected when a node's input or output dimension is variable.

Variable-size model exports support Torch and NumPy ports with fixed rank.
Warp ports require ``export_with=None``. See the size guide for operation
restrictions and validation recommendations.


TorchScript export
==================

``"jit"`` and ``"jit-script"`` select the TorchScript scripting backend.
``"jit-trace"`` selects the tracing backend.

.. code-block:: python

   import torch
   import leapp
   from leapp import annotate

   leapp.start("torchscript_example")

   x = annotate.input_tensors("normalize", {"x": torch.randn(16)})
   y = torch.relu((x - x.mean()) / (x.std() + 1e-6))
   annotate.output_tensors("normalize", {"y": y}, export_with="jit")

   leapp.stop()
   leapp.compile_graph(validate=True)

ExportedProgram export
======================

``"exported-program"`` exports each node with :func:`torch.export.export`
and saves a ``.pt2`` artifact via :func:`torch.export.save`. The YAML
``backend`` field is written as ``pt2``.

``"pt2"`` is a shorthand alias for ``"exported-program"``, similar to how
``"onnx"`` aliases ``"onnx-dynamo"``.

Use this backend when you want the modern ``torch.export`` graph
representation rather than TorchScript or ONNX. It is a good fit for
feedforward PyTorch graphs that already compile cleanly through LEAPP's
FX capture path.

``InferenceManager`` relocates a loaded PT2 program to CUDA when available,
otherwise CPU. Parameters, constants, tensor factories, and captured device
transfers move together; dtype conversions are retained. Supply inputs on that
runtime device, as returned by ``get_mock_input()``. Outputs also use that
device. The target must support the program's operations; moving a program
does not provide missing device kernels or guarantee identical CPU/CUDA
floating-point results. Loading directly with ``torch.export.load`` retains
the artifact's original placement.

.. code-block:: python

   import torch
   import leapp
   from leapp import annotate

   leapp.start("exported_program_example")

   x = annotate.input_tensors("policy", {"obs": torch.randn(1, 32)})
   action = torch.tanh(x[..., :12])
   annotate.output_tensors(
       "policy",
       {"action": action},
       export_with="exported-program",
   )

   leapp.stop()
   leapp.compile_graph(validate=True)

ExportedProgram backend parameters
----------------------------------

All ExportedProgram backend parameters are passed through
``backend_params``.

.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Parameter
     - Default
     - Description
   * - ``strict``
     - PyTorch default
     - Passed through to :func:`torch.export.export`

Example:

.. code-block:: python

   annotate.output_tensors(
       "policy",
       {"action": action},
       export_with="pt2",
       backend_params={
           "strict": True,
       },
   )


ExecuTorch export
=================

``"executorch"`` exports nodes as ExecuTorch ``.pte`` programs for CPU or
NVIDIA GPU deployment. ``"pte"`` is an alias for the same backend. The
generated YAML records ``backend: pte``.

Validation and :class:`~leapp.InferenceManager` execute the saved program
through `ExecuTorch's runtime <https://docs.pytorch.org/executorch/>`_. C++
deployments can run it without Python or libtorch.

Install and select a delegate
-----------------------------

ExecuTorch export requires PyTorch 2.15. Install the ``executorch`` extra.
PyTorch 2.15's PyPI wheels use CUDA 13, so choose ``warp-cu13`` when combining
ExecuTorch with Warp:

.. code-block:: bash

   pip install "leapp[executorch]"
   # With Warp, use this instead:
   pip install "leapp[executorch,warp-cu13]"

The TensorRT delegate also needs Torch-TensorRT and its ExecuTorch runtime:

.. code-block:: bash

   pip install "torch_tensorrt[executorch]>=2.15.0"

On Jetson, these Torch-TensorRT wheels require JetPack 7 and glibc 2.39.
Older PyTorch versions can still use LEAPP's other export backends.

Select the delegate through ``backend_params``:

.. code-block:: python

   annotate.output_tensors(
       "policy",
       {"action": action},
       export_with="executorch",
       backend_params={"delegate": "tensorrt"},
   )

ExecuTorch backend parameters
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Parameter
     - Default
     - Description
   * - ``delegate``
     - ``"xnnpack"``
     - ``"xnnpack"`` runs on x86 or Arm CPUs. ``"cuda"`` uses ExecuTorch's
       CUDA backend. ``"tensorrt"`` builds TensorRT engines and sends
       unsupported operations to the CUDA backend. Both GPU delegates
       require Linux.
   * - ``device_io``
     - ``True``
     - GPU delegates only. The program reads and writes GPU memory.
       ``False`` selects CPU memory for program inputs and outputs.
   * - ``tensorrt_options``
     - ``{}``
     - TensorRT delegate only. Named settings of
       :func:`torch_tensorrt.dynamo.compile`, overriding LEAPP's defaults.
   * - ``strict``
     - PyTorch default
     - Passed to :func:`torch.export.export`.

TensorRT compiler settings
--------------------------

LEAPP sets these defaults, which ``tensorrt_options`` can override:

* ``min_block_size=1``: allow single-operation TensorRT regions.
* ``disable_tf32=True``: compute float32 in full precision.
* ``fallback_pytorch_plugin_ops=True``: avoid TensorRT plugins that depend
  on libtorch.
* ``timing_cache_path``: use a private cache that is deleted after the build.

Each engine replays as a CUDA graph to reduce launch overhead. For float64
nodes, set ``tensorrt_options={"truncate_double": True}``. Computation then
uses float32 while inputs and outputs remain float64.

LEAPP rejects settings that cannot preserve the node's contract:

* ``tensorrt_options`` with another delegate, including an empty dictionary.
* Names absent from the compiler's named parameters, including the deprecated
  ``truncate_long_and_double``. Use ``truncate_double`` instead.
* ``exported_program``, ``inputs``, ``arg_inputs``, ``kwarg_inputs``, ``device``
  and ``dryrun``. LEAPP supplies these values and always builds the engines.
* ``release_weights_after_build=True``, which frees weights still used by the
  original model or later nodes.

Keep output dtypes unchanged. For example, ``enable_autocast`` with a float16
``autocast_low_precision_type`` can change an output's dtype and fail
validation. The YAML records the captured dtype.

TensorRT state and output restrictions
--------------------------------------

LEAPP records input and state updates as functional outputs. If the exported
program still writes stored state, the TensorRT delegate rejects it to avoid
lost updates:

* **Buffer writes:** use ``"cuda"``, ``"xnnpack"`` or another backend.
* **Parameter writes:** use another backend. The CUDA and XNNPACK delegates
  cannot export these writes either.

TensorRT also rejects outputs that directly return a stored buffer,
parameter, captured tensor or static output. This includes ``detach()``
aliases and full slices such as ``buffer[:]`` because saving them can crash
ExecuTorch.

Return ``buffer.clone()`` or use another delegate. A static output is always
stored as a buffer and cannot use this workaround, so it needs another
delegate. Partial slices and computed outputs can export normally.

GPU export and deployment
--------------------------

Both GPU delegates need a CUDA toolkit, including ``nvcc`` and CUDA headers,
at export. Use the target device or a machine with a matching CPU
architecture and GPU generation.

Programs target the first visible GPU. Select it with
``CUDA_VISIBLE_DEVICES``. LEAPP makes it current when loading and running
the program; a C++ runner must do the same.

The CUDA backend writes weights to ``<node>.ptd`` beside the ``.pte``.
Keep both files together, including when a TensorRT program uses CUDA fallback.
The YAML records ``data_path`` and ``data_sha256sum`` for this file, and
loading verifies its checksum.

GPU node names must satisfy ExecuTorch's data-name rules:

* At most 200 ASCII letters, digits, ``_``, ``-`` or ``.``.
* No leading ``.`` or ``-``, no ``.ptd`` suffix, and no Windows device name
  such as ``aux``.

For TensorRT deployment, install the ``torch_tensorrt[executorch]`` version
recorded as ``torch tensorrt version`` under ``system information`` in the YAML. Its runtime pins the
TensorRT version required by the engines. Omit any local build suffix, such
as ``+cu132``, from the pip requirement. For example:

.. code-block:: bash

   pip install "torch_tensorrt[executorch]==2.15.0"

GPU programs contain native code that executes when loaded or run. Load
ExecuTorch bundles only from sources you trust.

Device memory and output placement
-----------------------------------

LEAPP returns outputs on the inputs' device with every delegate. A node with
no inputs returns outputs on the GPU when one is available. Later ExecuTorch
and ONNX nodes follow their inputs' device.

With ``device_io=True``, GPU programs normally pass CUDA tensors between
nodes without host copies. Two exceptions apply:

* An input returned unchanged stays in host memory if no GPU operator reads it.
* A CUDA-backend output such as ``x[:, ::2]`` or ``x[:, 0]`` is copied through
  host memory on every call, even with a batch of one. A contiguous block of
  whole rows, such as ``x[1:3]`` or ``x[0]``, avoids this round trip.

ExecuTorch's Python runtime allocates GPU output buffers. C++ applications
must supply them with ``Module::set_output``.

LEAPP enables XNNPACK's weight cache so repeated calls to a layer share one
packed copy of its weights. C++ applications can enable the same behavior
with the ``weight_cache_enabled`` backend option.

Temporary files and caches
---------------------------

Torch-TensorRT keeps engine files in the temporary directory until the
program is saved. Ensure there is enough space. On shared machines, use a
private directory because its default engine folders are shared or named
after your account:

.. code-block:: bash

   mkdir -p "$HOME/leapp-tmp"
   chmod 700 "$HOME/leapp-tmp"
   TMPDIR="$HOME/leapp-tmp" python export.py

Create the directory and set ``TMPDIR`` before Python starts. Python ignores
a missing directory and caches its choice of temporary directory.

LEAPP's timing cache is private to each build. To reuse timings, set
``tensorrt_options={"timing_cache_path": "trt/timing_cache.bin"}`` to a file
in a directory you own. Include a directory component: a bare filename fails
after the first engine build.

The separate engine cache uses ``cache_built_engines`` and
``reuse_cached_engines``. It requires ``immutable_weights=False`` and also
uses the temporary directory by default.

Precision and unsupported operations
------------------------------------

TensorRT defaults to full float32 precision unless
``tensorrt_options={"disable_tf32": False}`` enables TF32. The CUDA backend
uses PyTorch's matrix-multiply precision at export, so keep
``torch.backends.cuda.matmul.allow_tf32=False`` for full float32 precision.

PyTorch GPU convolutions use TF32 by default. Captured outputs can therefore
differ from the exported program by about 1e-3. Set
``torch.backends.cudnn.allow_tf32=False`` before ``leapp.start()``, or choose
a suitable ``atol`` for ``compile_graph()``.

Choose another delegate or backend for these unsupported cases:

* **Boolean masks** such as ``x[x > 0]`` fail to export with every delegate.
* ``nonzero`` fails to export with GPU delegates. XNNPACK returns wrong
  indices for inputs with two or more dimensions, which validation catches.
* **Nodes with no inputs that write a buffer** fail to export.
* **Empty tensors** cannot run in the CUDA backend. Both GPU delegates reject
  empty input or output tensors because TensorRT may use CUDA fallback.
* CUDA buffer updates with ``device_io=True`` can fail at export with an
  error about ``skip_h2d_for_method_inputs`` when returning the modified buffer.
  Return a copy such as ``buf.clone()`` or set ``device_io=False``.

If TensorRT cannot build a node, try ``delegate="cuda"`` for that node.


ONNX export
===========

LEAPP exposes two ONNX backends:

* ``onnx-dynamo`` is the default behind ``export_with="onnx"``
* ``onnx-torchscript`` is the TorchScript-based ONNX path

Use ``onnx-dynamo`` for typical feedforward models. Use
``onnx-torchscript`` when the dynamo path produces unstable graphs or when
exporting recurrent models (e.g. ``nn.GRU``, ``nn.LSTM``). See
``examples/stateful_gru_export.py`` for a complete example.

.. code-block:: python

   import torch
   import leapp
   from leapp import annotate

   leapp.start("onnx_example")

   x = annotate.input_tensors("policy", {"obs": torch.randn(1, 32)})
   action = torch.tanh(x[..., :12])
   annotate.output_tensors("policy", {"action": action}, export_with="onnx")

   leapp.stop()
   leapp.compile_graph(validate=True)

ONNX backend parameters
-----------------------

All ONNX backend parameters are passed through ``backend_params``.

.. list-table::
   :header-rows: 1
   :widths: 20 15 25 40

   * - Parameter
     - Default
     - Used by
     - Description
   * - ``opset_version``
     - PyTorch default
     - both ONNX backends
     - Override the ONNX opset version
   * - ``report``
     - ``False``
     - both ONNX backends
     - Emit exporter diagnostics
   * - ``verify``
     - ``False``
     - ``onnx-dynamo``
     - Enable exporter-side verification
   * - ``optimize``
     - ``True``
     - ``onnx-dynamo``
     - Enable dynamo ONNX optimization
   * - ``prescript``
     - ``False``
     - ``onnx-torchscript``
     - Script the module before ONNX export
   * - ``skip_validation``
     - ``False``
     - both at save time
     - Skip ``onnx.checker.check_model()`` when saving

Example:

.. code-block:: python

   annotate.output_tensors(
       "policy",
       {"action": action},
       export_with="onnx-dynamo",
       backend_params={
           "opset_version": 17,
           "verify": False,
           "optimize": True,
           "report": True,
       },
   )

Validation guidance
-------------------

Exporter-side options like ``verify`` are optional and backend-specific.
The main LEAPP validation path is still:

.. code-block:: python

   leapp.compile_graph(validate=True, rtol=1e-3, atol=1e-5, strict=True)

That validation compares exported model outputs against the captured
traced outputs. See :doc:`debugging` for validation details and
:doc:`/leapp_runtime` for Python runtime usage.

Bringing your own model
=======================

Set ``export_with=None`` when you want a node to appear in the graph
without asking LEAPP to compile it. This is useful for:

* prebuilt ``.pt``, ``.pt2``, ``.onnx``, or TensorRT engine artifacts
* placeholder nodes that will be filled in later
* flows where LEAPP should capture I/O and graph edges but not produce a
  model

.. code-block:: python

   import torch
   import leapp
   from leapp import annotate

   leapp.start("precompiled_example")

   x = annotate.input_tensors("precompiled_inference",
                              {"input_data": torch.randn(1, 10)})
   predictions = x  # representative traced output shape

   annotate.output_tensors(
       "precompiled_inference",
       {"predictions": predictions},
       export_with=None,
       backend_params={
           "model_path": "/models/my_optimized_model.pt",
           "copy_original_model": True,
       },
   )

   leapp.stop()
   leapp.compile_graph()

``None`` backend parameters
---------------------------

* ``model_path`` (optional): Path to an existing model artifact.
* ``copy_original_model`` (optional, default ``False``): Copy the provided
  artifact into the LEAPP output directory.

Important behavior:

* LEAPP still records input/output shapes and graph connectivity from the
  traced example tensors.
* If ``model_path`` is provided, LEAPP verifies the file and stores
  checksums in the YAML.
* The model path written into the YAML is made relative to the YAML
  directory when possible.
* ``InferenceManager`` currently runs referenced ``.pt``, ``.pt2``, and
  ``.onnx`` artifacts, and TensorRT engines.
