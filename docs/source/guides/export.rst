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

``"executorch"`` exports each node with :func:`torch.export.export`, lowers
it with `ExecuTorch <https://docs.pytorch.org/executorch/>`_, and saves a ``.pte``
program. The YAML ``backend`` field is written as ``pte``. Validation and
:class:`~leapp.InferenceManager` run the ``.pte`` file through ExecuTorch's
runtime, so they check the program a deployment runs. ExecuTorch programs
also run from C++ without Python or libtorch.

Install the ``executorch`` extra first. It needs PyTorch 2.15, whose PyPI wheels use
CUDA 13, so with Warp add the ``warp-cu13`` extra in the same command, not
``warp-cu12``. With an older PyTorch, picking this backend raises an error
that names both versions, and the other backends still work. The ``tensorrt``
delegate also needs Torch-TensorRT 2.15.0 or newer with its ExecuTorch runtime.
On a Jetson, its wheels need JetPack 7, since they need glibc 2.39:
