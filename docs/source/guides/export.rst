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
     - Supported
   * - ``None``
     - Saves declared sizes for Torch, NumPy and Warp ports; no model is exported.
   * - ``jit`` / ``jit-script`` / ``jit-trace``, ``executorch``
     - Rejected when a node's input or output dimension is variable.

Variable-size model exports support Torch and NumPy ports with fixed rank.
Warp ports require ``export_with=None``. See the size guide for operation
restrictions and validation recommendations.

.. _string-capture:

Experimental string capture
===========================

When ``input_tensors`` receives Python strings, in a dictionary or as
``TensorSemantics`` values, the node captures string preprocessing, Hugging Face
fast tokenization, and tensor computation.
Export with ``"onnx"`` (the default) or ``"pt2"``. Capture needs
``tokenizers>=0.22,<0.23`` and ``transformers>=4.57,<5``.

.. code-block:: python

   leapp.start("text_bundle")
   text = leapp.annotate.input_tensors(
       "tokenizer",
       leapp.TensorSemantics("text", " HELLO ", axes=leapp.utf8_axes(64)),
   )
   encoded = tokenizer(text.strip().lower(), padding=True, return_tensors="pt")
   leapp.annotate.output_tensors(
       "tokenizer",
       leapp.TensorSemantics(
           "input_ids", encoded["input_ids"], axes=[None, leapp.Axis(size=(1, 512))]
       ),
   )
   leapp.stop()
   leapp.compile_graph()

* Supported string operations: ``lower``, ``upper``, ``strip``, ``lstrip``,
  ``rstrip``, literal ``replace``, ``join`` of a fixed list, and ``+``, with
  constant arguments. ``re.sub`` needs a :ref:`regex implementation
  <api-regex-sub-patch>`.
* Tokenizers are found on first use. They must be fast tokenizers without Python
  overrides of encoding, called with constant options and ``return_tensors``
  ``"pt"`` or ``"np"``. Text pairs, offsets, and overflow outputs are unsupported.
* Unsupported operations are dropped when no output uses them. Outputs that
  depend on them, or on Python control flow over captured strings, reject export.
* ``leapp.utf8_axes(max_bytes)`` limits a string input's UTF-8 length in bytes;
  undeclared inputs accept 4096 bytes, and empty strings are always accepted.
  Pass only the helper's result as the string's ``axes``. String nodes accept no
  ``backend_params``.
* Only the first call is traced. Later calls run normally and are checked by
  validation, so the exported model keeps the first call's code path and
  tokenizer configuration.
* Capture patches ``str`` methods process-wide; call ``stop()`` after an error.
  Feedback is unsupported.

Tokenizer models need a native runtime for validation and replay. Build it with
Rust 1.88+ and a C++20 compiler, or set ``LEAPP_TEXT_RUNTIME_LIBRARY`` (ONNX) and
``LEAPP_TEXT_PT2_RUNTIME_LIBRARY`` (PT2) to prebuilt libraries. ONNX needs ONNX
Runtime 1.23+.

.. code-block:: bash

   python -m leapp.text_runtime --build

String models run on CPU; connect a separate tensor node to use the GPU. See
:ref:`runtime-string-inputs` for replay.

.. _string-tensor-dimensions:

Token dimensions
----------------

The exporter cannot infer a tokenizer output's width from the text, so every
output whose size depends on a tokenizer declares it with ``TensorSemantics``,
for example ``axes=[None, leapp.Axis(size=(1, 512))]``. Export rejects an
undeclared width. Declare a fixed padded width as one size, such as
``Axis(size=(16, 16))``. Connected nodes inherit the bounds, and replay rejects
lengths outside them. Sizes must be positive, so text that produces no tokens is
rejected; most tokenizers add special tokens that prevent this.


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

``"executorch"`` exports each node with :func:`torch.export.export`, lowers
it with `ExecuTorch <https://docs.pytorch.org/executorch/>`_, and saves a ``.pte``
program. The YAML ``backend`` field is written as ``pte``. Validation and
:class:`~leapp.InferenceManager` run the ``.pte`` file through ExecuTorch's
runtime, so they check the program a deployment runs. ExecuTorch programs
also run from C++ without Python or libtorch.

Install the ``executorch`` extra first (Python 3.11 or newer, since ExecuTorch
1.6 has no Python 3.10 wheels). It needs PyTorch 2.15, whose PyPI wheels use
CUDA 13, so with Warp add the ``warp-cu13`` extra in the same command, not
``warp-cu12``:

.. code-block:: bash

   pip install "leapp[executorch]"
   # with Warp:
   pip install "leapp[executorch,warp-cu13]"

.. code-block:: python

   annotate.output_tensors(
       "policy",
       {"action": action},
       export_with="executorch",
       backend_params={"delegate": "cuda"},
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
     - ``"xnnpack"`` runs on the CPU (x86 and Arm). ``"cuda"`` runs on an
       NVIDIA GPU with ExecuTorch's CUDA backend, on Linux only.
   * - ``device_io``
     - ``True``
     - ``"cuda"`` only. The program reads and writes GPU memory. ``False``
       makes it read and write CPU memory.
   * - ``strict``
     - PyTorch default
     - Passed through to :func:`torch.export.export`

LEAPP loads an XNNPACK program with the XNNPACK weight cache on, so a layer
called many times, such as in a loop, keeps one packed copy of its
weights. A C++ app gets the same if it sets the XNNPACK backend option
``weight_cache_enabled`` to true when it loads the program.

With either delegate, LEAPP returns a node's outputs on the device of its
inputs. A node with no inputs, such as one whose inputs were all pruned,
returns its outputs on the GPU when there is one, as TorchScript and
``torch.export`` nodes do. Later ExecuTorch and ONNX nodes follow their
inputs, so their outputs then move to the GPU too.

The ``"cuda"`` delegate needs a CUDA toolkit (``nvcc`` and the CUDA headers)
at export. A CUDA program is built for the first visible GPU, and LEAPP makes
that GPU current when it loads and runs the program; another runner, such as a
C++ app, must make it current itself. Choose the physical GPU with
``CUDA_VISIBLE_DEVICES``. The program holds native code for the export
machine's CPU architecture and GPU generation, so export on the target device
or on one like it. Its ``.ptd`` file is named after the node, so the node name
must be one ExecuTorch accepts as a data name: up to 200 ASCII letters,
digits, ``_``, ``-`` and ``.``, not starting with ``.`` or ``-``, not ending in
``.ptd``, and not a Windows device name such as ``aux``.

With ``device_io`` on (the default), a pipeline fed CUDA tensors passes them between nodes
without host copies, with two exceptions. An input the node returns
unchanged, and that no CUDA operator reads, stays in host memory. An output
that is a slice of another tensor, such as ``x[:, ::2]`` or ``x[:, 0]``, comes
back in GPU memory, but the CUDA backend copies it through host memory on
every call, even with a batch of 1. A block of whole rows taken without a
step, such as ``x[1:3]`` or ``x[0]``, does not take that round trip. A C++ app
passes GPU tensors and sets GPU output buffers with ``Module::set_output``,
since the program does not allocate them. LEAPP's runtime does that, and moves
outputs to the device of the inputs.

The CUDA backend writes the node's weights to ``<node>.ptd`` beside the
``.pte``; keep the two files together. The YAML records its checksum as
``data_sha256sum``, and loading checks it the same way as the ``.pte``. A CUDA
program holds compiled native code that runs when it is loaded, so load
ExecuTorch exports only from a source you trust.

The CUDA backend compiles with the matrix multiply precision PyTorch has at
export, so keep ``torch.backends.cuda.matmul.allow_tf32`` at its default,
``False``, when exporting with it. On a GPU, PyTorch runs float32
convolutions in TF32 by default, so the outputs LEAPP captures there can
differ from the program by about 1e-3. Set
``torch.backends.cudnn.allow_tf32 = False`` before ``leapp.start()``, or pass
a larger ``atol`` to ``compile_graph()``.

Boolean masks such as ``x[x > 0]`` do not export with either delegate, and
the CUDA backend does not export ``nonzero``; both fail at export with an
error. Export such a node with another backend. The CUDA backend also refuses
a node that reads or returns a tensor with no elements, since it cannot run
one. Export such a node with ``"xnnpack"`` or another backend. With
``device_io``, a node that returns a buffer it changes in place can fail at
export with an ExecuTorch error about ``skip_h2d_for_method_inputs``. Return a
copy, such as ``buf.clone()``, or export such a node with ``device_io=False``.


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
