.. _variable-dimensions:

Variable input sizes
====================

By default an exported node accepts only the tensor shapes seen during
capture. To accept a range of sizes along a dimension, declare that dimension
with ``Axis(size=(max_size,))`` on the node input:

.. tabs::

   .. tab:: Python

      .. code-block:: python

         import torch

         import leapp
         from leapp import Axis, TensorSemantics, annotate

         leapp.start("tokens")
         tokens = annotate.input_tensors(
             "scale",
             TensorSemantics(
                 "tokens", torch.zeros(2, 8), axes=[None, Axis(size=(32,))]
             ),
         )
         scaled = tokens * 2
         annotate.output_tensors("scale", {"scaled": scaled}, export_with="onnx-dynamo")
         leapp.stop()
         leapp.compile_graph()

   .. tab:: YAML

      The generated YAML includes these tensor descriptions. Model parameters
      and pipeline wiring are omitted. See :ref:`config-variable-dimensions`
      for the shape contract fields.

      .. code-block:: yaml

         models:
           scale:
             inputs:
             - name: tokens
               dtype: float32
               shape: [2, -1]
               example_shape: [2, 8]
               type: tensor
               axes:
               - null
               - {size: [1, 32]}
             outputs:
             - name: scaled
               dtype: float32
               shape: [2, -1]
               example_shape: [2, 8]
               type: tensor
               axes:
               - null
               - {size: [1, 32]}

The exported ``scale`` node accepts any length from 1 to 32. ``-1`` marks
its variable dimension, and ``example_shape`` records the captured shape.
The first dimension stays fixed at 2. Each port has its own ``size`` bounds;
compiler symbols and formulas are not part of the YAML interface.

Declaring a variable axis
-------------------------

The position in ``axes`` selects the tensor dimension. The optional ``size``
tuple describes its allowed lengths:

.. code-block:: python

   Axis(size=(32,))        # max: every length from 1 through 32
   Axis(size=(4, 32))      # min, max: every length from 4 through 32
   Axis(size=(4, 32, 2))   # min, max, step: 4, 6, 8, ..., 32
   Axis(size=(3, 12, 2))   # 3, 5, 7, 9, 11
   Axis()                 # no variable-size declaration

Size constraints:

* All entries must be positive integers, and the minimum cannot exceed the
  maximum. The maximum is inclusive.
* The default minimum is 1 and the default step is 1.
* The step is measured from the minimum, so a step of 2 can describe even or
  odd lengths. If the maximum is not on that progression, the last admitted
  length is the greatest one below it.
* A one-entry tuple needs a trailing comma.
* Every seen example must satisfy the bounds and step, even after the sample
  cache is full.

Tensor layout and connections:

* A tuple admitting only one length fixes that dimension.
* Variable axes cannot carry ``names``, because a fixed list of labels cannot
  describe a changing size.
* The tensor rank stays fixed.
* With ``size=None``, an external input dimension keeps its captured size.
  A connected input or output inherits or infers its shape.
* Each declared axis has its own internal identity, even when two axes reuse
  the same ``Axis`` object. Equal maximum lengths do not require equal runtime
  lengths.
* A connected input must accept every size permitted by its producer's output.
  Rank and dtype must match. Fixed dimensions are single-size domains.
  Explicit consumer bounds may be wider than the producer's bounds.

For a decorated function, pass the ``TensorSemantics`` as the argument. The
port takes the ``TensorSemantics`` name, and the function receives the tensor:

.. code-block:: python

   @annotate.method(export_with="pt2")
   def encode(image):
       features = image.mean(dim=-1)
       return features

   encode(
       TensorSemantics(
           "image", image, axes=[None, None, Axis(size=(16,)), None]
       )
   )

What stays variable during capture
----------------------------------

Inside a node with a variable input, ``tensor.shape[i]``, ``tensor.size(i)``,
and ``tensor.numel()`` return traced sizes. The exported graph records a traced
size when it is:

* combined with another integer by ``+``, ``-``, ``*``, ``//`` or ``%``;
* passed to an operation that also takes a traced tensor, such as
  ``x.reshape(...)``, ``x[:, :n]`` or ``torch.split(x, n)``;
* passed to ``torch.tensor``, ``torch.zeros``, ``torch.ones``, ``torch.full``,
  ``torch.arange`` or ``torch.eye``.

.. warning::

   Everywhere else a traced size is used as the size of the captured sample:

   * Python conversions and control flow: ``int(...)``, ``len(tensor)``,
     comparisons such as ``if tensor.shape[1] == 8``, and
     ``range(tensor.shape[1])``. The exported graph follows the captured branch
     or loop count for every input.
   * Other arithmetic on a size, such as ``/``, ``**``, ``abs()`` and
     ``round()``, and arithmetic between a size and a constant tensor.
   * Indexing a constant tensor, such as ``table[:, :n]``. Register the constant
     first with ``annotate.register_buffer()`` and index the returned tensor.
   * Other factories that take no traced tensor, such as ``torch.rand`` and
     ``torch.empty``.
   * NumPy operations inside the node.

   LEAPP logs a warning when a traced size is consumed by Python comparison,
   boolean conversion, integer conversion or ``range()``. The graph still
   contains the captured branch or loop count. Other unsupported uses may
   specialize silently. Check warnings and run representative sizes before
   using the exported model.

Variable dimensions between nodes
---------------------------------

Declare a variable dimension once, on the input where the tensor enters the
pipeline. LEAPP uses each producer's inferred shape to export its connected
consumers, so they need no declaration. These relationships stay internal;
each saved port exposes its own size bounds and optional step.

Nothing else passes between nodes. Code between two nodes is not exported and
runs once, on the captured sample:

* A tensor computed between nodes is a new pipeline input. Declare its variable
  dimensions again on that input; otherwise they are fixed.
* A size read between nodes, such as ``n = y.shape[1]``, is the captured size.
  A later node that uses it may return wrong results at other sizes, and
  validation cannot detect this. To avoid it, do not carry a size from one
  node into another. Read it inside the node that uses it.

Limits
------

``compile_graph()`` rejects a node with variable dimensions that has:

* no export backend (``export_with``), or ``executorch``, which exports the
  captured shapes only;
* a NumPy or Warp input or output;
* an indexed assignment (``y[:, 0] = value``, ``y[mask] = value``) or
  ``copy_()`` into a tensor with a variable dimension, even when no output uses
  the assigned tensor. The error names the assignment. Build the result with
  ``torch.where`` instead; assignment into a tensor whose dimensions are all
  fixed is unaffected;
* ``torch.linspace`` or ``torch.logspace`` with a variable count. Build the
  range from ``torch.arange`` instead;
* a tensor with a variable dimension fed back to an earlier node. A
  fixed-shape tensor can be fed back;
* an output whose finite size bounds cannot be derived from the input domains.
  Compiler shape reasoning supplies output bounds. These may conservatively
  admit extra sizes when the exact set cannot be represented by bounds and a
  step.

Use a minimum or step when the computation requires them. For example,
``size=(4, 32, 2)`` lets a pairs reshape export across even lengths; declaring
every length from 1 through 32 would also require it to work at odd lengths.
The exporter receives symbolic constraints rather than a list of samples.

The PT2 backend can reject the smallest admitted size when a derived root is
0 or 1. For example, a pairs reshape with ``size=(2, 32, 2)`` can reject length
2. Check the saved artifact at the sizes the application needs, particularly
for manually annotated nodes.

Validation
----------

``compile_graph(validate=True)`` compares each exported model with the captured
input/output examples. Decorated functions are not re-executed during validation.
Capture representative sizes with ``max_cached_io`` set to retain them, then
check the saved model at the sizes needed by the application.

At runtime, each input and output is checked against its own rank, bounds and
step. The YAML stores these independent domains rather than equations between
ports. Connection validation requires the consumer's domain to encompass the
producer's domain.
