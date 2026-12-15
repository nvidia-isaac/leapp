Build with the scripts
======================

The Pixi tasks build the bindings and backends from the checkout, package them
with your SDKs into a local channel, and create a locked application
environment from that channel. Set up the :doc:`toolchain and SDKs <manual_build>`
for your backends, then run the commands from ``packages/leapp-rt``.

For the default ONNX packages, use :doc:`onnx_stacks` and
``pixi run package-onnx``. That producer packages a matched ORT core, CUDA
provider and TensorRT provider. The ``build-runtime`` path below packages SDKs
you supply, including embedded Triton adapters.

Set the SDK environment variables before building:

* ``ORT_DYLIB_PATH`` for ONNX and ``TORCH_ROOT`` for Torch backends.
  Set ``PYTORCH_SOURCE`` to the matching PyTorch source tree for PT2, or when
  packaging TorchScript with a LibTorch SDK that omits the PyTorch or LLVM notices.
* ``CUDA_ROOT`` for CUDA builds and the Torch plugins; ``TENSORRT_ROOT`` for
  the TensorRT engine plugin.
* ``SDK_ORIGIN``: an immutable reference to the SDKs, recorded in the package
  provenance. Use an image digest (``nvcr.io/...@sha256:...``) or a download
  URL followed by ``#sha256=`` and the archive hash. Separate several with
  ``;``.

.. code-block:: bash

   pixi install --locked
   pixi run build-runtime --glibc 2.39 --bindings python cxx \
     --backends onnx torchscript nativert --cuda --sdk-origin "$SDK_ORIGIN"
   pixi run package-runtime
   pixi run consumer --channel target/packaging/channel --output ~/leapp-app \
     --core-source channel --binding both \
     --backends onnx torchscript nativert --cuda
   pixi install --manifest-path ~/leapp-app/pixi.toml

``build-runtime`` options:

* ``--bindings`` takes ``python``, ``cxx``, or both. Omit it to package only
  backends and use the published core.
* ``--backends`` takes any of ``onnx``, ``torchscript``, ``nativert``, and
  ``tensorrt`` (the :ref:`TensorRT engine <runtime-native-tensorrt>` plugin).
* ``--engines`` defaults to ``native``. To package Triton adapters and
  the server libraries, add ``--engines native triton`` to both
  ``build-runtime`` and ``consumer`` and set ``TRITON_ROOT`` to the
  matching Triton SDK.
* ``--cuda`` adds the ONNX CUDA provider. For the Triton engine, it also
  packages the TensorRT provider and plugins from the Triton SDK. To opt into
  TensorRT on the native engine, follow the
  :ref:`ONNX TensorRT setup <onnx-tensorrt-provider>`.
* ``--glibc`` is the oldest glibc on the deployment hosts: ``2.39`` for
  Ubuntu 24.04 and JetPack 7.
* Output goes to ``target/packaging``, and the channel to its ``channel/``
  directory. Delete the directory before rebuilding, or pass a new one with
  ``--output`` / ``--input``.

``consumer`` options:

* ``--core-source channel`` installs the bindings built above. The default,
  ``pypi``, uses the published ``leapp-rt`` with the channel's backends; it
  requires a channel built from a clean checkout at the matching
  ``runtime-vVERSION`` tag.
* ``--binding`` takes ``python``, ``cxx``, ``both``, or ``none``. Use ``none``
  for Rust applications.
* The environment is pinned to the channel's build. ``consumer`` checks glibc
  and the Jetson Linux release against the channel.

To add a backend to that environment later, use the channel's build string:

.. code-block:: bash

   build=$(python3 -c 'import json; print(json.load(open("target/packaging/channel/packages.json"))["build"])')
   pixi add --manifest-path ~/leapp-app/pixi.toml "leapp-backend-torchscript ==0.1.0 $build"

Python backend wheels
---------------------

GitHub releases provide separate core and plugin wheels. For a local source build,
package the ``build-runtime`` output as plugin wheels and install the selected
wheel alongside the core built from the same checkout:

.. code-block:: bash

   pixi run package-wheels
   python -m pip wheel --no-deps --wheel-dir target/wheels ./bindings/python
   python -m pip install target/wheels/leapp_rt-*.whl \
     target/packaging/backend-wheels/leapp_rt_torchscript_cuda13-*.whl

* Wheels hold only the ``torchscript``, ``nativert``, and ``tensorrt`` plugins
  that LEAPP compiles. They require the PyPI packages for everything else,
  with the same ranges as the conda-forge packages: ``torch`` in the minor
  release of ``TORCH_ROOT`` (exactly that release for ``nativert``), NVIDIA's
  ``nvidia-cuda-runtime``, and ``tensorrt-cu13-libs`` from the release of
  ``TENSORRT_ROOT`` to the next major release. Packaging fails if a plugin
  needs a library that none of its required PyPI packages provide.
* TorchScript and NativeRT wheels include notices for the PyTorch headers they
  compile. If your SDK omits these notices, set ``PYTORCH_SOURCE`` to the
  matching PyTorch source release before running ``package-wheels``.
* ONNX extras select the private ORT wheels built by ``package-onnx``;
  see :doc:`onnx_stacks` for CPU, CUDA and JetPack profiles.
* The ``aarch64`` tag covers the Linux ABI. Check each SDK's platform support,
  especially :ref:`runtime-jetson-tensorrt` for TensorRT on JetPack.
* The producer requires a clean checkout at the matching ``runtime-vVERSION``
  tag.
* For a development build, pass ``--allow-unreleased`` and install the core
  wheel built from the same checkout, so pip cannot pick the released core:

  .. code-block:: bash

     pixi run package-wheels --allow-unreleased
     python -m pip wheel --no-deps --wheel-dir target/wheels ./bindings/python
     python -m pip install target/wheels/leapp_rt-*.whl \
       target/packaging/backend-wheels/leapp_rt_torchscript_cuda13-*.whl

.. _manual-build-warp:

Warp operators
--------------

* Native ONNX and PT2 include Warp and tokenizer operators. To package the
  Warp SDK, add ``--cuda --warp /path/to/warp-sdk`` to ``build-runtime``.
* For Triton, or for a channel with both engines, build the adapters with
  ``leapp-build-operators warp``, then add ``--cuda --warp /path/to/adapters``
  to ``build-runtime``. The adapters are written to
  ``$LEAPP_OPERATOR_BUILD_DIR/warp`` when that is set, otherwise to
  ``${XDG_CACHE_HOME:-~/.cache}/leapp/warp-runtime/build``;
  ``leapp-build-operators --status warp`` prints their paths. To match Triton's
  ONNX Runtime, set ``LEAPP_ONNXRUNTIME_INCLUDE_DIR`` to its headers.

In ``consumer``, add ``--cuda`` and select ``--warp onnx`` or ``--warp nativert``.
See :ref:`Warp runtime requirements <warp-runtime-deployment>`.

After installing the packages, :ref:`check the installation <manual-build-check>`.
