.. _string-capture:

==============
String tracing
==============

Pass a Python string to ``input_tensors`` using :ref:`leapp.string()
<api-string>` or a dictionary, or to an ``@annotate.method`` function. The node
captures string preprocessing, Hugging Face fast tokenization, and tensor
computation.
Export with ``"onnx"`` (the default) or ``"pt2"``. Capture needs
``tokenizers>=0.22,<0.24`` and ``transformers>=4.57,<6``.

.. code-block:: python

   import leapp
   from transformers import AutoTokenizer

   tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
   # Tokenizer output widths depend on the text; declare their bounds.
   axes = [None, leapp.Axis(size=(1, 64))]

   leapp.start("instructions", save_path="./leapp_out")
   for instruction in ("Pick up the red cup!", "  Open the DRAWER "):
       text = leapp.annotate.input_tensors(
           "tokenize", leapp.string("instruction", instruction, max_bytes=256)
       )
       encoded = tokenizer(text.strip().lower(), return_tensors="pt")
       leapp.annotate.output_tensors(
           "tokenize",
           [
               leapp.TensorSemantics(name, encoded[name], axes=axes)
               for name in ("input_ids", "attention_mask")
           ],
       )
   leapp.stop()
   leapp.compile_graph()

* Supported string operations: ``lower``, ``upper``, ``strip``, ``lstrip``,
  ``rstrip``, literal ``replace``, ``join`` of a fixed list, and ``+``, with
  constant arguments. Capturing ``re.sub`` uses
  :ref:`leapp.regex_sub_patch() <api-regex-sub-patch>`.
* LEAPP groups consecutive unlimited ``replace`` calls matching one ASCII
  character each into byte translation tables. Later calls also replace
  characters inserted by earlier calls. Each table multiplies the incoming
  capacity by its longest mapping. For example,
  ``text.replace("a", "aa").replace("b", "bb")`` uses one table and doubles
  the byte limit. LEAPP targets 4096 bytes per mapping and allows longer
  literals. When a chain needs several tables, their bounds multiply and
  can overestimate the space needed for the final string.
* Call a Hugging Face fast tokenizer with traced text, constant options and
  ``return_tensors="pt"`` or ``"np"``. The call must run no Python overrides of
  encoding. Text pairs, offsets, and overflow outputs are unsupported.
* Unsupported operations are dropped when no output uses them. Outputs that
  depend on them, or on Python control flow over captured strings, reject export.
* The ``max_bytes`` argument sets the input's UTF-8 byte limit. Raw dictionary
  inputs default to 4096 bytes. Empty strings are accepted. String nodes
  accept no ``backend_params``.
* ``leapp.start()`` installs process-wide string patches with its other global
  patches, or at the first string input with ``global_patching=False``. They
  trace only calls involving active input values and are restored by
  ``stop()``, including after an error. Tensor feedback uses the usual shape contracts.

The bundle records string inputs as ``kind: string`` on
``uint8[1, capacity + 8]`` tensor ports. The first eight bytes store the
little-endian UTF-8 byte length. Tokenizer output ports record their declared
axis sizes.

UTF-8 tensors follow ordinary device placement. Tokenization runs on the CPU
and accepts CUDA inputs.

.. _runtime-string-inputs:

Replaying string inputs
=======================

Pass Python strings to ``InferenceManager.run_policy()`` for string inputs.
The manager packs them into their ``uint8`` ports and rejects inputs longer
than their declared UTF-8 capacity. Outputs are tensors.
``set_input_value()`` also accepts strings. For string ports,
``get_mock_input()`` returns packed tensors representing empty strings, and
``reset()`` clears the input buffers. With ``InferenceManager``, tokenizer nodes
need the :ref:`native tokenizer libraries <string-tokenizer-operator>` built on
the deployment machine.

With ``leapp-rt``, use :ref:`pack_string <api-lrt-pack-string>` to prepare each
scalar string input before passing its tensor to the session. The runtime's
native engine includes the tokenizer operator for ONNX and PT2, so nothing needs
to be built.

.. _string-tokenizer-operator:

Native tokenizer operator
=========================

String operations such as ``lower`` and ``join`` export as ordinary tensor
operations. A captured tokenizer call exports as LEAPP's native tokenizer
operator instead: ``com.leapp.text::HfTokenizerUtf8`` in ONNX and
``leapp_text::tokenize`` in PT2. It runs the Hugging Face ``tokenizers`` library
with the tokenizer configuration stored in the model.

The exporter ships the operator's source, not its libraries. ``compile_graph()``
needs them to validate a tokenizer node, and ``InferenceManager`` needs them to
replay one. Build them on each machine that does either, in the Python
environment that runs LEAPP. Deployments with the ``leapp-rt`` native engine
need no separate build.

.. code-block:: bash

   leapp-build-operators tokenizer
   leapp-build-operators tokenizer --status

The build needs Rust 1.88+ with Cargo and a C++20 compiler, and runs on Linux.
The PT2 library links against the installed PyTorch. The command
installs no dependencies. ONNX replay needs ONNX Runtime 1.23+.

Libraries are written to ``${XDG_CACHE_HOME:-~/.cache}/leapp/text-runtime/release``,
or to ``$LEAPP_OPERATOR_BUILD_DIR/tokenizer/release`` when that is set, and LEAPP
finds them there. To use prebuilt libraries, set ``LEAPP_TEXT_RUNTIME_LIBRARY``
(ONNX) and ``LEAPP_TEXT_PT2_RUNTIME_LIBRARY`` (PT2). A missing library fails
with the command to run.

A node whose outputs use no tokenizer call needs no native library, because
unused string operations are pruned before export.

.. _string-tensor-dimensions:

Token dimensions
================

Tokenizer output widths depend on the text, so declare them with
``TensorSemantics`` axes, as in the example above. Use one size for a fixed
padded width, such as ``Axis(size=(16, 16))``. For ``@annotate.method``, declare
them before the first call with ``annotate.set_semantics(...,
allow_unregistered_ports=True)``.

Export rejects an undeclared width, and capture rejects one as soon as it
changes between calls. Connected nodes inherit the declared bounds, and replay
rejects lengths outside them. Widths must be positive, so text that produces
no tokens is rejected; most tokenizers add special tokens that prevent this.


.. toctree::
   :maxdepth: 1

   regex_patching
