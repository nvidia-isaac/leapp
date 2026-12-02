Model Dependencies
==================

The published packages on :doc:`installation` cover the supported SDK
versions. Use this page only to build backends against your own SDKs. Commands
run from ``packages/leapp-rt`` in a LEAPP checkout at the same release as the
deployed core.

Requirements
------------

* Linux, Python 3.10+, CMake 3.24+, and a C++20 compiler.
* **Torch plugins:** a CUDA 13 Toolkit, even for CPU execution. Set
  ``CUDAToolkit_ROOT`` or ``CUDA_ROOT`` if it is in a nonstandard location.

  * **TorchScript:** a CUDA-enabled LibTorch with C++11 ABI ``1`` in
    ``TORCH_ROOT``.
  * **PT2:** the same LibTorch, plus PyTorch sources with submodules in
    ``PYTORCH_SOURCE``. Sources and LibTorch must be the same release, 2.12.1
    or newer. Releases newer than 2.15, the newest tested, build with a warning.

* **ONNX:** built into the core; nothing to build. Point ``ORT_DYLIB_PATH`` at
  ONNX Runtime (C API 24), plus its CUDA or TensorRT provider for GPU.

Build plugins
-------------

``leapp-build-runtime-backends`` is installed with the LEAPP exporter. Without
the exporter, run ``scripts/leapp-build-runtime-backends`` from the repository
root of a LEAPP checkout.

.. code-block:: bash

   leapp-build-runtime-backends --backends torchscript nativert \
     --install-prefix $HOME/.local/leapp-rt/backends
   export LEAPP_NATIVE_BACKENDS=$HOME/.local/leapp-rt/backends

* Pass only ``torchscript`` or ``nativert`` to build one plugin.
* PT2 builds NativeRT automatically. Set ``NATIVERT_LIBRARY`` to reuse an
  existing matching library.
* LibTorch, CUDA, and other SDK libraries are not copied. Keep them where the
  dynamic loader finds them.
* Outside a checkout, pass the checkout's ``packages/leapp-rt`` directory with
  ``--source-dir``.
* ``--build-dir`` (default ``target/standalone-backends``) and ``--jobs``
  control the CMake build.

Build backend packages
----------------------

The Pixi producer packages your SDKs and the plugins into a local channel.
It does not download SDKs. Set these first:

* ``ORT_DYLIB_PATH`` for ONNX, ``TORCH_ROOT`` for Torch backends, and
  ``PYTORCH_SOURCE`` for PT2.
* ``CUDA_ROOT`` for CUDA builds and the Torch plugins; ``TENSORRT_ROOT`` for
  ONNX TensorRT.
* ``SDK_ORIGIN``: an immutable reference to the SDKs, recorded in the package
  provenance. Use an image digest (``nvcr.io/...@sha256:...``) or a download
  URL followed by ``#sha256=`` and the archive hash. Separate several with
  ``;``.

.. code-block:: bash

   pixi install --locked
   pixi run build-runtime --glibc 2.39 --backends onnx torchscript nativert \
     --cuda --sdk-origin "$SDK_ORIGIN"
   pixi run package-runtime
   pixi run consumer --channel target/packaging/channel --output ~/leapp-app \
     --backends onnx torchscript nativert --cuda
   pixi install --manifest-path ~/leapp-app/pixi.toml

* ``--backends`` takes any of ``onnx``, ``torchscript``, and ``nativert``.
* ``--cuda`` adds the ONNX CUDA provider. Add ``--onnx-tensorrt`` for
  TensorRT.
* ``--glibc`` is the oldest glibc on the deployment hosts: ``2.39`` for
  Ubuntu 24.04 and JetPack 7.
* Output goes to ``target/packaging``, and the channel to its ``channel/``
  directory. Delete the directory before rebuilding, or pass a new one with
  ``--output`` / ``--input``.
* ``consumer`` writes a locked application environment pinned to the
  channel's build. It checks glibc and the Jetson Linux release against the
  channel. Add ``--binding none`` for C++ and Rust applications.

To add a backend to that environment later, use the channel's build string:

.. code-block:: bash

   build=$(python3 -c 'import json; print(json.load(open("target/packaging/channel/packages.json"))["build"])')
   pixi add --manifest-path ~/leapp-app/pixi.toml "leapp-backend-torchscript ==0.1.0 $build"

Python backend wheels
---------------------

.. code-block:: bash

   pixi run package-wheels
   python -m pip install --find-links=target/packaging/backend-wheels 'leapp-rt[onnx]'

* The producer requires a clean checkout at the matching ``runtime-vVERSION``
  tag.
* For a development build, pass ``--allow-unreleased`` and install the core
  wheel built from the same checkout, so pip cannot pick the released core:

  .. code-block:: bash

     pixi run package-wheels --allow-unreleased
     python -m pip wheel --no-deps --wheel-dir target/wheels ./bindings/python
     python -m pip install --find-links=target/packaging/backend-wheels \
       "$(ls target/wheels/leapp_rt-*.whl)[onnx]"

* For Pixi Python bindings from the checkout, add ``--bindings python`` to
  ``build-runtime`` and ``--core-source channel`` to ``consumer``.

Model formats
-------------

* **PT2:** raw ``torch.export.save`` archives with tensor-only inputs and
  outputs in exported-program order. AOTInductor and CUDA Triton delegates
  are unsupported.
* **TorchScript:** positional tensor arguments in bundle port order. Outputs
  are a tensor, or a flat tuple or list of tensors.

Warp operators
--------------

* Build the ONNX/PT2 adapters with ``leapp-build-warp-runtime``; see
  :doc:`Warp installation <../tensor_libraries/installation>`. They are written
  to ``~/.cache/leapp/warp-runtime/build`` (``--status`` shows the directory).
* To package them, add ``--cuda --warp ~/.cache/leapp/warp-runtime/build`` to
  ``build-runtime`` with ``onnx``, ``nativert``, or both. Then add
  ``--warp onnx`` (or ``nativert``) to ``consumer``.
* Backend wheels do not include the adapters.
* Check the :ref:`Warp runtime requirements <warp-runtime-deployment>` before
  deployment.
