.. _variable-dimensions:

Variable input sizes
====================

By default an exported node accepts only the captured tensor shapes.
To accept a range of sizes along a dimension, declare that dimension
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
      for the field definitions.

      .. code-block:: yaml

         models:
           scale:
             inputs:
             - name: tokens
               dtype: float32
               shape: [2, -1]
               type: tensor
               axes:
               - null
               - {size: [1, 32]}
             outputs:
             - name: scaled
               dtype: float32
               shape: [2, -1]
               type: tensor
               axes:
               - null
               - {size: [1, 32]}

The exported ``scale`` node accepts any length from 1 to 32. ``-1`` marks
its variable dimension. The first dimension stays fixed at 2.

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
* Every example seen during capture must satisfy the bounds and step.

Tensor layout and connections:

* A tuple admitting only one length fixes that dimension.
* Variable axes cannot carry ``names``, because a fixed list of labels cannot
  describe a changing size.
* The tensor rank stays fixed.
* With ``size=None``, an external input dimension keeps its captured size.
  A connected input or output inherits or infers its shape.
* Reusing an ``Axis`` object or size tuple does not require equal runtime
  lengths across tensors.
* A connected input must accept every size permitted by its producer's output.
  Its bounds may be wider. Rank and dtype must match.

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

Supported size calculations
---------------------------

Inside a node with a variable input, ``tensor.shape[i]``, ``tensor.size(i)``,
and ``tensor.numel()`` can be used to calculate sizes that change with the
input. You can use these sizes:

* in integer arithmetic with ``+``, ``-``, ``*``, ``//`` or ``%``;
* in an operation on the input or a tensor computed from it, such as
  ``x.reshape(...)``, ``x[:, :n]`` or ``torch.split(x, n)``;
* as arguments to ``torch.tensor``, ``torch.zeros``, ``torch.ones``, ``torch.full``,
  ``torch.arange`` or ``torch.eye``.

.. warning::

   Other uses can fix the exported computation to the captured size:

   * Python conversions and control flow: ``int(...)``, ``len(tensor)``,
     comparisons such as ``if tensor.shape[1] == 8``, and
     ``range(tensor.shape[1])``. The exported graph follows the captured branch
     or loop count for every input.
   * Other arithmetic on a size, such as ``/``, ``**``, ``abs()`` and
     ``round()``, and arithmetic between a size and a constant tensor.
   * Indexing a constant tensor, such as ``table[:, :n]``. Register the constant
     first with ``annotate.register_buffer()`` and index the returned tensor.
   * Other tensor factories, such as ``torch.rand`` and ``torch.empty``.

   LEAPP warns about Python comparisons, boolean tests and numeric conversions,
   but not every unsupported use produces a warning. Keep size calculations in
   the supported operations above, and test representative sizes before deployment.

NumPy inputs and outputs support variable-size export for supported operations,
including functions such as ``np.sort`` and ``np.quantile`` that use the length
internally. The ``onnx-torchscript`` backend cannot export those functions with
variable dimensions; use ``onnx-dynamo`` or ``pt2``. A NumPy function whose
result depends on the captured length in another way, such as
``np.array_split``, is rejected when a declared output uses it. Size reads in
your own code, including ``x.shape`` and ``x.size``, still use the captured
size. For these and for changing reshape or slice sizes, convert with
``torch.from_numpy(x)`` and use the supported size calculations above.

Variable dimensions between nodes
---------------------------------

Declare a variable dimension once, on the input where the tensor enters the
pipeline. LEAPP uses each producer's inferred shape to export its connected
consumers, so they need no declaration.

Nothing else passes between nodes. Code between two nodes is not exported and
runs once, on the captured sample:

* A tensor computed between nodes is a new pipeline input. Declare its variable
  dimensions again on that input; otherwise they are fixed.
* A size read between nodes, such as ``n = y.shape[1]``, is the captured size.
  A later node that uses it may return wrong results at other sizes, and
  validation cannot detect this. To avoid it, do not carry a size from one
  node into another. Read it inside the node that uses it.

Describing a node without exporting it
----------------------------------------

With ``export_with=None``, size declarations can describe Torch, NumPy and Warp
inputs and outputs without exporting a model. Declare variable output sizes
explicitly; undeclared output dimensions keep their captured sizes.
The deployment runtime must supply the node's implementation.

Limits
------

When exporting a model, ``compile_graph()`` rejects a node with variable
dimensions that has:

* a TorchScript backend (``jit``, ``jit-script``, ``jit-trace``). Use ``pt2``,
  ``onnx-dynamo``, ``onnx-torchscript`` or ``executorch`` for variable sizes;
  see :ref:`export-variable-sizes`;
* an ``executorch`` program that cannot hold the largest declared size. The
  ``cuda`` delegate fixes the captured size around ``topk``, for example. Use
  the ``xnnpack`` delegate or another backend for that node;
* a Warp input or output when exporting a model. Variable-size Warp kernel
  export is not supported yet;
* an indexed assignment (``y[:, 0] = value``, ``y[mask] = value``) or
  ``copy_()`` into a tensor with a variable dimension, even when no output uses
  the assigned tensor. The error names the assignment. Build the result with
  ``torch.where`` instead; assignment into a tensor whose dimensions are all
  fixed is unaffected;
* ``torch.linspace`` or ``torch.logspace`` with a variable count. Build the
  range from ``torch.arange`` instead;
* a tensor with a variable dimension fed back to an earlier node. A
  fixed-shape tensor can be fed back;
* an output whose size depends on tensor values, such as ``nonzero(x)`` or
  ``x[x > 0]``. Use a fixed-size result and a mask or count instead.
  Other operations whose output size cannot be bounded from the input sizes
  are also unsupported.

Use a minimum or step when the computation requires them. For example,
``size=(4, 32, 2)`` lets a pairs reshape export across even lengths; declaring
every length from 1 through 32 would also require it to work at odd lengths.

The PT2 backend can reject the smallest admitted size. For example, a pairs
reshape with ``size=(2, 32, 2)`` can reject length 2. Test the saved model at the
smallest required size. If the application does not need length 2, use
``size=(4, 32, 2)`` instead.

.. _variable-sizes-validation:

Validation
----------

``compile_graph(validate=True)`` compares each exported model with the
captured input/output examples, at the sizes they were captured with. It does
not generate inputs at other sizes in the declared range, and decorated
functions are not re-executed.

What compilation checks across the whole range is structure, not values:

* every retained example must fit its declared sizes;
* export fails if the graph fixes a declared dimension, for example a reshape
  to the captured length.

A size that became a constant value instead, for example through ``float()``
or ``len()``, still exports. Only an example at a different size reveals it.
To cover this:

1. Capture several different sizes, and set ``max_cached_io`` high enough to
   retain them. Include the smallest size the application uses.
2. Replay the saved model at the sizes the application needs, especially
   the minimum and maximum, and compare with the original computation:

   .. code-block:: python

      from leapp import InferenceManager

      manager = InferenceManager("tokens/tokens.yaml")
      for length in (1, 17, 32):
          tokens = torch.rand(2, length)
          outputs = manager.run_policy({"scale/tokens": tokens})
          torch.testing.assert_close(outputs["scale/scaled"], tokens * 2)

At runtime, inputs and outputs must satisfy their configured shapes, bounds
and step. See :doc:`/leapp_runtime` for running the model with new inputs.
