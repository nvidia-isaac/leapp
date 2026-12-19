ExecuTorch export
=================

``"executorch"`` exports nodes as ExecuTorch ``.pte`` programs for CPU or
NVIDIA GPU deployment. ``"pte"`` is an alias for the same backend. The
generated YAML records ``backend: pte``.

Validation executes the saved program
through `ExecuTorch's runtime <https://docs.pytorch.org/executorch/>`_. C++
deployments can run it without Python or libtorch.

Install and select a delegate
-----------------------------

ExecuTorch export requires PyTorch 2.15. Install the ``executorch`` extra.
PyTorch 2.15's PyPI wheels use CUDA 13, so choose ``warp-cu13`` when combining
ExecuTorch with Warp:

.. code-block:: bash

   pip install "leapp[executorch]"
   # With Warp, use this instead:
   pip install "leapp[executorch,warp-cu13]"

The TensorRT delegate also needs Torch-TensorRT and its ExecuTorch runtime:

.. code-block:: bash

   pip install "torch_tensorrt[executorch]>=2.15.0"

On Jetson, these Torch-TensorRT wheels require JetPack 7 and glibc 2.39.
Older PyTorch versions can still use LEAPP's other export backends.

Select the delegate with ``backend_params={"delegate": ...}``; see the
parameters below.

ExecuTorch backend parameters
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Parameter
     - Default
     - Description
   * - ``delegate``
     - ``"xnnpack"``
     - ``"xnnpack"`` runs on x86 or Arm CPUs. ``"cuda"`` uses ExecuTorch's
       CUDA backend. ``"tensorrt"`` builds TensorRT engines and sends
       unsupported operations to the CUDA backend. Both GPU delegates
       require Linux.
   * - ``device_io``
     - ``True``
     - GPU delegates only. The program reads and writes GPU memory.
       ``False`` selects CPU memory for program inputs and outputs.
   * - ``tensorrt_options``
     - ``{}``
     - TensorRT delegate only. Named settings of
       :func:`torch_tensorrt.dynamo.compile`, overriding LEAPP's defaults.
   * - ``strict``
     - PyTorch default
     - Passed to :func:`torch.export.export`.

GPU export and deployment
--------------------------

Both GPU delegates need a CUDA toolkit, including ``nvcc`` and CUDA headers,
at export. Use the target device or a machine with a matching CPU
architecture and GPU generation.

Programs target the first visible GPU. Select it with
``CUDA_VISIBLE_DEVICES``. LEAPP makes it current when loading and running
the program; a C++ runner must do the same.

The CUDA backend writes weights to ``<node>.ptd`` beside the ``.pte``.
Keep both files together, including when a TensorRT program uses CUDA fallback.
The YAML records ``data_path`` and ``data_sha256sum`` for this file, and
loading verifies its checksum.

GPU node names must satisfy ExecuTorch's data-name rules:

* At most 200 ASCII letters, digits, ``_``, ``-`` or ``.``.
* No leading ``.`` or ``-``, no ``.ptd`` suffix, and no Windows device name
  such as ``aux``.

GPU programs contain native code that executes when loaded or run. Load
ExecuTorch bundles only from sources you trust.

Device memory and output placement
-----------------------------------

LEAPP returns outputs on the inputs' device with every delegate. A node with
no inputs returns outputs on the GPU when one is available. Later ExecuTorch
and ONNX nodes follow their inputs' device.

With ``device_io=True``, GPU programs normally pass CUDA tensors between
nodes without host copies. Two exceptions apply:

* An input returned unchanged stays in host memory if no GPU operator reads it.
* A CUDA-backend output such as ``x[:, ::2]`` or ``x[:, 0]`` is copied through
  host memory on every call, even with a batch of one. A contiguous block of
  whole rows, such as ``x[1:3]`` or ``x[0]``, avoids this round trip.

ExecuTorch's Python runtime allocates GPU output buffers. C++ applications
must supply them with ``Module::set_output``.

LEAPP enables XNNPACK's weight cache so repeated calls to a layer share one
packed copy of its weights. C++ applications can enable the same behavior
with the ``weight_cache_enabled`` backend option.

Precision and unsupported operations
------------------------------------

TensorRT defaults to full float32 precision unless
``tensorrt_options={"disable_tf32": False}`` enables TF32. The CUDA backend
uses PyTorch's matrix-multiply precision at export, so keep
``torch.backends.cuda.matmul.allow_tf32=False`` for full float32 precision.

PyTorch GPU convolutions use TF32 by default. Captured outputs can therefore
differ from the exported program by about 1e-3. Set
``torch.backends.cudnn.allow_tf32=False`` before ``leapp.start()``, or choose
a suitable ``atol`` for ``compile_graph()``.

Choose another delegate or backend for these unsupported cases:

* **Boolean masks** such as ``x[x > 0]`` fail to export with every delegate.
* ``nonzero`` fails to export with GPU delegates. XNNPACK returns wrong
  indices for inputs with two or more dimensions, which validation catches.
* **Nodes with no inputs that write a buffer** fail to export.
* **Empty tensors** cannot run in the CUDA backend. Both GPU delegates reject
  empty input or output tensors because TensorRT may use CUDA fallback.
* CUDA buffer updates with ``device_io=True`` can fail at export with an
  error about ``skip_h2d_for_method_inputs`` when returning the modified buffer.
  Return a copy such as ``buf.clone()`` or set ``device_io=False``.

If TensorRT cannot build a node, try ``delegate="cuda"`` for that node.

TensorRT delegate
-----------------

``delegate="tensorrt"`` builds TensorRT engines inside the ExecuTorch
program and sends unsupported operations to the CUDA backend. The
following applies only to this delegate.

TensorRT compiler settings
~~~~~~~~~~~~~~~~~~~~~~~~~~

LEAPP sets these defaults, which ``tensorrt_options`` can override:

* ``min_block_size=1``: allow single-operation TensorRT regions.
* ``disable_tf32=True``: compute float32 in full precision.
* ``fallback_pytorch_plugin_ops=True``: avoid TensorRT plugins that depend
  on libtorch.
* ``timing_cache_path``: use a private cache that is deleted after the build.

Each engine replays as a CUDA graph to reduce launch overhead. For float64
nodes, set ``tensorrt_options={"truncate_double": True}``. Computation then
uses float32 while inputs and outputs remain float64.

LEAPP rejects settings that cannot preserve the node's contract:

* ``tensorrt_options`` with another delegate, including an empty dictionary.
* Names absent from the compiler's named parameters, including the deprecated
  ``truncate_long_and_double``. Use ``truncate_double`` instead.
* ``exported_program``, ``inputs``, ``arg_inputs``, ``kwarg_inputs``, ``device``
  and ``dryrun``. LEAPP supplies these values and always builds the engines.
* ``release_weights_after_build=True``, which frees weights still used by the
  original model or later nodes.

Keep output dtypes unchanged. For example, ``enable_autocast`` with a float16
``autocast_low_precision_type`` can change an output's dtype and fail
validation. The YAML records the captured dtype.

TensorRT state and output restrictions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

LEAPP records input and state updates as functional outputs. If the exported
program still writes stored state, the TensorRT delegate rejects it to avoid
lost updates:

* **Buffer writes:** use ``"cuda"``, ``"xnnpack"`` or another backend.
* **Parameter writes:** use another backend. The CUDA and XNNPACK delegates
  cannot export these writes either.

TensorRT also rejects outputs that directly return a stored buffer,
parameter, captured tensor or static output. This includes ``detach()``
aliases and full slices such as ``buffer[:]`` because saving them can crash
ExecuTorch.

Return ``buffer.clone()`` or use another delegate. A static output is always
stored as a buffer and cannot use this workaround, so it needs another
delegate. Partial slices and computed outputs can export normally.
TensorRT deployment
~~~~~~~~~~~~~~~~~~~

For TensorRT deployment, install the ``torch_tensorrt[executorch]`` version
recorded as ``torch tensorrt version`` under ``system information`` in the YAML. Its runtime pins the
TensorRT version required by the engines. Omit any local build suffix, such
as ``+cu132``, from the pip requirement. For example:

.. code-block:: bash

   pip install "torch_tensorrt[executorch]==2.15.0"

Temporary files and caches
~~~~~~~~~~~~~~~~~~~~~~~~~~

Torch-TensorRT keeps engine files in the temporary directory until the
program is saved. Ensure there is enough space. On shared machines, use a
private directory because its default engine folders are shared or named
after your account:

.. code-block:: bash

   mkdir -p "$HOME/leapp-tmp"
   chmod 700 "$HOME/leapp-tmp"
   TMPDIR="$HOME/leapp-tmp" python export.py

Create the directory and set ``TMPDIR`` before Python starts. Python ignores
a missing directory and caches its choice of temporary directory.

LEAPP's timing cache is private to each build. To reuse timings, set
``tensorrt_options={"timing_cache_path": "trt/timing_cache.bin"}`` to a file
in a directory you own. Include a directory component: a bare filename fails
after the first engine build.

The separate engine cache uses ``cache_built_engines`` and
``reuse_cached_engines``. It requires ``immutable_weights=False`` and also
uses the temporary directory by default.
