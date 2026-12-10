===========
Limitations
===========

Warp support is built on APIC capture and replay, so the restrictions below
follow from what LEAPP has to guarantee for a capture to be replayable in an
exported model. Plain Warp restrictions that apply with or without LEAPP are
not repeated here.

Exports retain kernel source
============================

Exported bundles carry compiled kernels and, where possible, their CUDA source
(see :ref:`warp-portability`). They require the exact Warp version that
exported them, so install the same Warp release (1.20 or newer) on the export
and inference machines.

Caller-provided CUDA include directories, ``LLVM-CUDA`` compilation,
``LTO-IR``/``fatbin`` link inputs such as MathDx operations, and
``strip_hash=True`` modules prevent retaining source. ``leapp.start`` selects
what happens then with ``warp_source_recovery``:

* ``"auto"`` (default): export that region's binaries only and log a warning
  naming the blocking modules. It replays only where the packaged code loads.
* ``"required"``: reject the region with the same reason.
* ``"off"``: always export binaries only.

The two passes must match
=========================

The discovery pass and the capture pass have to encounter the same Warp
regions, in the same order, with the same calls. Warp control flow that
depends on the data therefore cannot be exported, because the second pass
would take a different path.

Each way of breaking this is reported:

.. list-table::
   :header-rows: 1
   :widths: 38 24 38

   * - Cause
     - Raised at
     - Message
   * - Node executed only once
     - ``compile_graph()``
     - ``not executed a second time for APIC capture``
   * - Capture pass skips a discovered region
     - ``compile_graph()``
     - ``not executed a second time for APIC capture``
   * - Capture pass adds a region
     - the second execution
     - ``Warp capture encountered more regions than discovery``
   * - Capture pass calls different Warp operations
     - the second execution
     - ``Warp segment diverged between discovery and capture``

Linux and CUDA only
===================

Entering a Warp region on any other platform raises ``ImportError``:

.. code-block:: text

   LEAPP: Warp tracing is only available on Linux.

CPU Warp arrays are a quieter case. Tracing and capture succeed, but the
exported Warp runner requires a CUDA device, so the export fails at the
validation step that ``leapp.compile_graph()`` runs by default:

.. code-block:: text

   Model validation failed for 1 node(s): ['node_a']

Only two export backends
========================

A node containing a Warp segment must use ``export_with="onnx"`` or
``export_with="pt2"``. The bundle is embedded as a constant input, which the
other backends cannot represent, so they raise ``NotImplementedError`` naming
the two that work.

Boundary dtypes
===============

Arrays crossing a segment or node boundary must have a primitive scalar dtype
or a densely packed homogeneous compound dtype such as ``wp.vec3``, a
quaternion, or a matrix. Compound dtypes are described in expanded scalar
torch layout, so a logical ``(2, 4)`` array of ``wp.vec3`` is recorded as a
``(2, 4, 3)`` ``float32`` tensor.

Heterogeneous ``@wp.struct`` arrays have no such layout and are rejected with
``Unsupported dtype``.

A Warp call cannot span two nodes
=================================

A single Warp call cannot consume traced arrays owned by different LEAPP
nodes, because the call would have to belong to two segments at once:

.. code-block:: text

   <call> received traced Warp arrays from different LEAPP trace contexts.

Reaching into another node's values from inside an explicit
``annotate.warp_op()`` block fails differently, since the open block cannot be
closed by anything but its own context manager:

.. code-block:: text

   Cannot begin WarpOp because the active WarpOp is protected by an owner token.

``warp_op()`` uses only the node name
=====================================

``annotate.warp_op()`` accepts ``inputs``, ``outputs``, and further keyword
arguments for symmetry with the other annotations, but Warp capture reads none
of them. The capture also always runs on ``cuda:0``, so an explicit block is
not a way to target a second GPU.

Inside the block, LEAPP protects the segment rather than policing it. A
synchronization or host readback that would close an automatic segment only
logs a warning and leaves the explicit block open, so the capture keeps
growing. Keep the block limited to Warp work that is meant to be replayed.

What is not intercepted
=======================

Public Warp array APIs are traced. Geometry resources (``wp.Mesh``,
``wp.Bvh``, ``wp.HashGrid``, ``wp.Volume``), ``wp.Tape``, user-created CUDA
graphs, and private ``warp._*`` entry points are not; keep them outside traced
regions. Record reusable launch commands with traced arrays inside the node
before replaying them.

A Warp call that receives no traced Warp value opens no segment and leaves
nothing in the graph, so Warp work on arrays that never passed through
:func:`~leapp.annotate.input_tensors` is simply absent from the export. Inside an
open segment, such work is captured with the segment.

Warp functions imported into a module before ``leapp.start()``, as in
``from warp import launch``, are redirected for the session. References held in
local variables, closures, containers, or default arguments are not; obtain
them after ``leapp.start()`` or call through the ``warp`` module.

Tracing changes process-wide state
==================================

Warp patching is installed by ``leapp.start(..., global_patching=True)``, the
default. It disables Torch's CUDA caching allocator for the rest of the
process, which can slow down torch allocations afterwards.

For the duration of the session LEAPP also sets
``wp.config.enable_array_function_overrides``, which is process-wide, and
restores the previous value at ``leapp.stop()``. Avoid concurrent Warp calls
from other threads while a session starts or stops.

Running the export needs the native library
===========================================

An exported Warp graph is not self-executing: it needs the custom operator
library that matches the backend. The PT2 path fails at ``compile_graph()``
and the ONNX path fails at inference, both with a message pointing at the
build command:

.. code-block:: text

   LEAPP warp pt2 runtime was not found at <path>. Run leapp-build-operators
   warp, or set LEAPP_WARP_PT2_CUSTOM_OP_LIBRARY or LEAPP_OPERATOR_BUILD_DIR.

See :doc:`installation`.

.. _warp-runtime-deployment:

Runtime deployment
==================

Keep the Warp release used for export and for replay aligned. Embedded Warp
execution requires CUDA device 0, even for CPU model placement. Warm each model
serially before concurrent use. Warp operators are not supported in TorchScript
artifacts.

**LEAPP runtime, native engine.** Native ONNX and PT2 include the Warp operator,
so there is no adapter to build. Replay needs only the Warp SDK and the NVIDIA
driver; CUDA work goes through Warp itself, so no separate CUDA runtime library
is required. The runtime looks for ``warp.so`` in this order:

#. ``$WARP_ROOT/bin/warp.so``. When ``WARP_ROOT`` is set, no other location is
   tried.
#. ``lib/leapp/vendor/warp.so`` in the environment where the runtime is
   installed, then under ``$CONDA_PREFIX``: the SDK bundled by a channel built
   with ``build-runtime --warp`` (see :ref:`manual-build-warp`).
#. ``warp.so`` on the loader's search path.

The Python runtime sets ``WARP_ROOT`` to an installed ``warp-lang`` package when
no bundled SDK exists, so ``pip install warp-lang`` or conda-forge's
``warp-lang`` is enough. C++ and Rust applications set ``WARP_ROOT`` themselves,
for example to ``site-packages/warp``. To recompile retained CUDA source, Warp
reads headers from ``LEAPP_WARP_INCLUDE_DIR``, else ``$WARP_ROOT/native``, else
the ``native/`` directory next to the one holding the loaded ``warp.so``.

**Triton engine and** ``InferenceManager``. These load the separately built
adapters. Build them with ``leapp-build-operators warp`` against the ONNX Runtime
and LibTorch versions used for deployment, and expose Warp's ``bin/`` directory
to the loader. With Triton, an invalid installed adapter fails loading even for
ordinary models that use the same backend.
