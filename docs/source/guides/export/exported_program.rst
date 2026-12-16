ExportedProgram export
======================

``"pt2"`` (alias ``"exported-program"``) exports each node with
:func:`torch.export.export` and saves a ``.pt2`` file with
:func:`torch.export.save`. Load it with :func:`torch.export.load`. See the
`torch.export documentation <https://docs.pytorch.org/docs/stable/export.html>`_
for the program format. The generated YAML records ``backend: pt2``.

Use this backend when you want PyTorch's ``torch.export`` graph
representation rather than ONNX. It suits PyTorch graphs that already compile
cleanly through LEAPP's FX capture path.

Installation
------------

No extra install is needed. A node that contains Warp kernels also needs
LEAPP's PT2 Warp runtime library, built by ``leapp-build-warp-runtime``; see
:doc:`/tensor_libraries/warp`.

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

Device placement
----------------

A saved program keeps the devices it was captured on, including device
transfers recorded in the graph. :func:`torch.export.load` restores that
placement. To run on another device, apply
``torch.export.passes.move_to_device_pass`` to the loaded program.
``Module.to()`` moves parameters but leaves captured transfers on the original
device.

Moving a program does not provide missing device kernels or guarantee
identical CPU and CUDA floating-point results.

Variable sizes
--------------

PT2 can reject the smallest declared size; see :doc:`/semantics/variable_sizes`.
