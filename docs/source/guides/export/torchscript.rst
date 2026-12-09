TorchScript export
==================

.. warning::

   The TorchScript backends (``"jit"``, ``"jit-script"`` and ``"jit-trace"``)
   are deprecated. Use ``"pt2"``, ``"onnx"`` or ``"executorch"`` for new
   exports. See :ref:`export-choose-backend`.

``"jit"`` and ``"jit-script"`` select the TorchScript scripting backend.
``"jit-trace"`` selects the tracing backend.
