============
Installation
============

A default ``pip install leapp`` does not install
``warp-lang`` support libraries for leapp. Tracing and exporting Warp APIC currently requires:

* Linux
* a CUDA-capable GPU
* ``warp-lang>=1.20.0``
* ``nvcc`` from the CUDA Toolkit, matching the installed CUDA version

Building the native runners additionally requires a C++17 compiler and CMake
3.18 or newer. CMake downloads matching ONNX Runtime C API headers from GitHub.
For an offline build, set
``LEAPP_ONNXRUNTIME_INCLUDE_DIR`` to a local directory containing the public
headers for the installed ONNX Runtime version, including
``onnxruntime_c_api.h``.

Python packages (Export Environment Only)
=========================================

Install the extra that matches the CUDA toolkit on the machine:

.. code-block:: bash

   pip install "leapp[warp-cu12]"   # CUDA 12
   pip install "leapp[warp-cu13]"   # CUDA 13

Both extras keep LEAPP's default CPU ONNX Runtime. During validation and
replay, the Warp adapter copies data to CUDA device 0, runs the kernels
there, and copies the results back to the host. A CUDA GPU is still required.
For GPU execution of the surrounding ONNX graph, see
:ref:`onnx-runtime-export-installation`.

Do not install ``cupti-python`` independently. Its major version must match
the CUDA toolkit's ``libcupti`` major version, or CUPTI initialization
fails.

From a source checkout:

.. code-block:: bash

   uv sync --extra test --extra warp-cu12   # CUDA 12
   uv sync --extra test --extra warp-cu13   # CUDA 13


Native runners
==============

Exported ONNX and PT2 models that contain a Warp runner need LEAPP's native
custom-operator libraries. After the Python extra is installed, build both
adapters in the same environment that will run LEAPP:

.. code-block:: bash

   leapp-build-operators warp
   leapp-build-operators --status

Without operator names, ``leapp-build-operators`` builds every custom operator
whose build tools are installed, including the
:ref:`native tokenizer <string-tokenizer-operator>` used by string models.

The build command does not install dependencies. It checks for the Warp
library and APIC header, the ONNX Runtime shared library, PyTorch CMake
resources, CMake, and ``nvcc``, then fails with the missing item
if any of those are absent.

Libraries are written to a user cache. LEAPP discovers a valid cached
build automatically:

* Linux: ``${XDG_CACHE_HOME:-~/.cache}/leapp/warp-runtime/build``
* Windows: ``%LOCALAPPDATA%\leapp\warp-runtime\build``

Set ``LEAPP_OPERATOR_BUILD_DIR`` to build and find every operator under
``<dir>/<operator>`` instead, for example on a machine whose home directory is
not writable.

Rebuild after changing PyTorch, Warp, ONNX Runtime, or CUDA, and restart
Python processes that already loaded either library. The cache is not
versioned per environment, so the most recent build is the one every
environment without an override discovers.

.. _warp-recompilation-cache:

Recompilation cache
===================

When a destination GPU rejects a packaged Warp binary, the runtime compiles the
retained source with the installed Warp's headers (override with
``LEAPP_WARP_INCLUDE_DIR``), which adds a one-time cost on the first load.
Compiled code is kept in ``${XDG_CACHE_HOME:-~/.cache}/leapp/warp-apic`` (or
``LEAPP_WARP_APIC_CACHE_DIR``) and reused by later sessions; delete the
directory to reclaim space. If it is not writable, the runtime compiles again
in a temporary directory each session.

Overrides
=========

Environment variables can point at explicit library paths:

.. code-block:: bash

   export LEAPP_WARP_ONNX_CUSTOM_OP_LIBRARY="/path/to/libleapp_wrp_onnx_custom_op.so"
   export LEAPP_WARP_PT2_CUSTOM_OP_LIBRARY="/path/to/libleapp_wrp_torch_custom_op.so"

An invalid override is an error and does not fall back to the cache.
Windows uses the corresponding ``.dll`` names. A Windows build also needs
a Warp import library; the ``warp-lang`` wheel does not currently ship
``warp.lib``, so provide one through ``LEAPP_WARP_IMPORT_LIBRARY``.
