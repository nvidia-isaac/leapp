ONNX export
===========

``"onnx"`` exports each node as an `ONNX <https://onnx.ai/>`_ model
(``.onnx``) that runs in `ONNX Runtime <https://onnxruntime.ai/docs/>`_ or
other ONNX-compatible runtimes, including TensorRT. The generated YAML records
``backend: onnx`` and the ``opset_version`` used.

LEAPP exposes two exporters from :mod:`torch.onnx`:

* ``"onnx"`` (alias ``"onnx-dynamo"``) uses the ``torch.export``-based
  exporter. Use it for typical feedforward models.
* ``"onnx-torchscript"`` uses the TorchScript-based exporter. Use it when the
  dynamo path produces unstable graphs or when exporting recurrent models such
  as ``nn.GRU`` and ``nn.LSTM``. See ``examples/stateful_gru_export.py`` for a
  complete example.

Installation
------------

ONNX export and CPU execution need no extra install: ``onnx``,
``onnxscript`` and ``onnxruntime`` are LEAPP dependencies. For GPU execution,
install ``onnxruntime-gpu``. The ``warp-cu12`` and ``warp-cu13`` extras already
include it.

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

Large models
------------

When a model's weights approach ONNX's 2 GB model size limit, LEAPP saves them to
``<node>.onnx.data`` beside ``<node>.onnx``. Keep both files together when
deploying.

Runtime optimization level
--------------------------

LEAPP validates ONNX models with ONNX Runtime's ``ORT_ENABLE_BASIC`` graph
optimization level, because ``ORT_ENABLE_ALL`` can silently change results for
some graph patterns, such as chains of ``Gemm`` operations. For better
performance in deployment, try ``ORT_ENABLE_ALL`` through
``SessionOptions.graph_optimization_level`` and check that its outputs match
the ``ORT_ENABLE_BASIC`` results. Fall back to ``ORT_ENABLE_BASIC`` if they
differ.
