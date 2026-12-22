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

``.item()``, ``.tolist()``, ``float()``, and ``int()`` return ordinary Python
values captured at trace time. They leave the graph, and anything computed
from them afterwards is frozen at its traced value.

Torch tensor scalar extraction does not reliably warn. A scalar pulled out
mid-node and multiplied back in can become a captured constant, so treat
scalar extraction as a deliberate trace break.

For variable inputs, use ``shape``, ``size()`` and ``numel()`` in supported size
calculations. Python conversions or control flow can still fix the result to
the captured size. See :doc:`/semantics/variable_sizes` for supported operations
and alternatives.
