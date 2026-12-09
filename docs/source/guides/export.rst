=====================
Export configuration
=====================

Each node chooses its export backend with ``export_with`` in
:func:`~leapp.annotate.output_tensors`, plus backend-specific options in
``backend_params``. This page compares the backends. Each backend has its own
page for setup and parameters:

* :doc:`export/onnx`
* :doc:`export/exported_program`
* :doc:`export/executorch`
* :doc:`export/torchscript` (deprecated)

For dry-run and non-traced debugging modes, see :doc:`debugging`.

.. toctree::
   :hidden:

   export/onnx
   export/exported_program
   export/executorch
   export/torchscript

.. _export-choose-backend:
.. _export-variable-sizes:

Which backend should I use?
===========================

.. list-table::
   :header-rows: 1
   :stub-columns: 1
   :class: leapp-backend-matrix

   * -
     - ONNX
     - PT2
     - ExecuTorch
   * - ``export_with``
     - ``onnx``, ``onnx-torchscript``
     - ``pt2``
     - ``executorch``
   * - Variable input sizes
     - ✅ [#numpy-size]_
     - ✅
     - ✅ [#delegate-range]_
   * - Warp kernels inside the node
     - ✅ [#warp-dynamo]_ [#warp-runtime]_
     - ✅ [#warp-runtime]_
     - ❌
   * - GPU execution
     - ✅ [#ort-gpu]_
     - ✅
     - ✅ [#gpu-delegate]_
   * - Convert to TensorRT
     - ✅
     - —
     - ⚠️ [#trt-match]_
   * - Any PyTorch version LEAPP supports
     - ✅
     - ✅
     - ❌ [#pytorch-215]_

✅ supported · ⚠️ supported with conditions · ❌ not supported · — not covered by these docs

.. [#numpy-size] With ``onnx-torchscript``, NumPy functions that read a
   variable size, such as ``np.sort`` along that dimension, are fixed to the
   captured size.
.. [#delegate-range] The delegate must export the node for its full size
   range; compilation reports a node that it cannot.
.. [#warp-dynamo] ``onnx`` (dynamo) only, not ``onnx-torchscript``.
.. [#warp-runtime] Requires LEAPP's Warp runtime library
   (``leapp-build-warp-runtime``).
.. [#ort-gpu] Requires ``onnxruntime-gpu``.
.. [#gpu-delegate] With ``delegate="cuda"`` or ``delegate="tensorrt"``,
   Linux only.
.. [#trt-match] With ``delegate="tensorrt"``. Engines are built at export,
   so the deployment GPU and TensorRT version must match the ones used at
   export.
.. [#pytorch-215] Requires PyTorch 2.15.

Some choices are recommendations rather than hard limits:

* For recurrent models such as ``nn.GRU`` or ``nn.LSTM``, prefer
  ``onnx-torchscript`` when exporting to ONNX.
* If ``onnx-dynamo`` produces an unstable graph, try ``onnx-torchscript``.
* If the TensorRT delegate cannot build a node, try ``delegate="cuda"``.


.. _export-with-none:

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
* Runtime support depends on the artifact format and installed model libraries;
  see :doc:`/runtime/installation`.
