===========
Limitations
===========

Torch tracing records the operations that dispatch through ``TracedTensor``.
The cases below are where the recorded graph cannot follow what the Python code
does.

View and mutation support
=========================

View updates rely on PyTorch's functionalization support for the recorded
operations. Unsupported mutation or view combinations fail during graph
construction. Aliases must be represented in the captured graph: a slice
created before tracing does not automatically acquire a relationship to a
separately declared base tensor.

Assigning ``x.data = y`` makes ``x`` share storage with ``y``. Existing views
of ``x`` keep the original storage. If PyTorch accepts the assignment but
LEAPP cannot trace it, execution continues. Export fails if a declared
output needs the new value. A later in-place write through ``x`` can also
prevent export because it may affect other tensors that share the storage.

Exported artifacts expose value updates through declared outputs or feedback
state; callers must consume those values rather than expect their input
storage to change. Backend restrictions still apply, including restrictions on
tensor-derived slice bounds.

.. note::

   ``torch.autocast`` with runtime tensor slice bounds requires PyTorch 2.10+, including
   TorchScript export. On PyTorch 2.7–2.9, this can raise
   ``GuardOnDataDependentSymNode`` during capture.

Data-dependent control flow
===========================

An exported graph is a static structure and cannot hold a branch that depends
on tensor values. Using a traced tensor in a boolean context records only the
branch taken during tracing and logs an error:

.. code-block:: text

   Attempted to use TracedTensor 'x' from node 'node' in a boolean context
   (if/while/and/or/not) during tracing.
   ...
   The traced graph is a static DAG and cannot represent dynamic branches.

Use ``torch.where()`` for element-wise choices, fixed iteration counts instead
of value-driven loops, or split the node around the decision so the branch
becomes the caller's problem rather than the graph's.

Extracting Python values
========================

``.item()`` on an integer or floating tensor returns a traced number that
reads the tensor at run time. Arithmetic with ``+``, ``-``, ``*`` and ``/``,
integer ``//`` and ``%``, slicing with the result, and passing it to a torch
operation keep that dependency:

.. code-block:: python

   count = (x > 0).sum().item()
   total = x.sum().item()
   y = x[:count] * (total / 2)

The ``pt2``, ``onnx-dynamo`` and ``jit-script`` backends export it as a runtime
value. ``onnx-torchscript`` and ``jit-trace`` store the captured value, which
validation detects only when the cached samples differ.

The exported graph still holds one computation, so the following uses fix the
value captured at trace time:

* Python decisions and conversions: ``if total > 0``, ``int(total)``,
  ``float(total)`` and ``abs(total)``. LEAPP warns for these.
* Float ``//`` and ``%``, such as ``total // 2``. LEAPP warns; write
  ``torch.floor(...)`` on a tensor instead.
* ``**``, ``divmod()``, ``round()``, ``range(count)`` and ``math`` functions.
  These can fix the value without a warning.
* A constant on the left of a traced integer, as in ``0.5 * count``, or a NumPy
  scalar operand, as in ``count * np.float64(0.5)``. Write ``count * 0.5``.
* A plain tensor combined with the number, as in ``table * total`` where
  ``table`` is not traced. Register ``table`` with
  ``annotate.register_buffer()`` first.
* ``.item()`` on a boolean tensor, ``.tolist()``, ``float(tensor)`` and
  ``int(tensor)``, which return ordinary Python values.

Capture computes the number with Python's 64-bit floats. An exporter may
compute it in the tensor's dtype instead, so results can differ slightly.

For variable inputs, use ``shape``, ``size()`` and ``numel()`` in supported size
calculations. Python conversions or control flow can still fix the result to
the captured size. See :doc:`/semantics/variable_sizes` for supported operations
and alternatives.
