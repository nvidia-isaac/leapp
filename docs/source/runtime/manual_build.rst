Manual Build
============

Build the runtime and its backends from a LEAPP checkout instead of installing
the published packages, for example to use your own SDKs or to test changes.
Commands run from ``packages/leapp-rt``. When you mix built and published
packages, use a checkout at the same release as the deployed core.

There are two ways to build:

* :ref:`Build with the scripts <manual-build-scripts>` for a complete
  installation. The Pixi tasks build the bindings and backends against your
  SDKs, package them into a local channel, and create an application
  environment from it.
* :ref:`Build individual components <manual-build-components>` to add a single
  binding or the Torch plugins to an environment or build you already have.

Both need the toolchain and the SDKs for the backends you use.

Toolchain
---------

* Linux ``x86-64`` or ``aarch64``. On Jetson, only JetPack 7 is supported.
* Rust 1.88+, CMake 3.24+ (3.22+ for the C++ binding alone), Ninja, a C++20
  compiler, and Python 3.11+.
* Build on the target architecture; cross-compilation is not configured.

The Pixi environment in ``packages/leapp-rt`` provides a pinned toolchain,
including Maturin. It needs Pixi 0.84 or newer:

.. code-block:: bash

   pixi install --locked
   pixi shell

Model SDKs
----------

The core needs no model SDK, CUDA, or Triton. Each backend needs its SDK:

* **ONNX:** built into the core; nothing to build. Supply ONNX Runtime with C
  API 24 (1.24 or newer), from conda-forge's ``onnxruntime-cpp`` or a Triton
  server image's ``backends/onnxruntime``. Point ``ORT_DYLIB_PATH`` at
  ``libonnxruntime.so`` or install it as described in the SDKs tab of
  :doc:`installation`.

  * ONNX Runtime loads its CUDA and TensorRT providers from the directory of
    ``libonnxruntime.so``. They must come from the same ONNX Runtime build.
  * With conda-forge, install the TensorRT provider with
    :ref:`leapp-install-onnx-tensorrt <onnx-tensorrt-provider>`.

* **TensorRT engines:** a TensorRT 10 or 11 SDK with ``include/`` and
  ``lib/`` in ``TENSORRT_ROOT``, and a CUDA Toolkit. Build ``trt`` engines with
  the TensorRT version the plugin loads.

* **Torch plugins:** a CUDA 13 Toolkit, even for CPU execution. Set
  ``CUDAToolkit_ROOT`` or ``CUDA_ROOT`` if it is in a nonstandard location.

  * **TorchScript:** a CUDA-enabled LibTorch with C++11 ABI ``1`` in
    ``TORCH_ROOT``: a conda-forge ``libtorch`` prefix, the ``torch`` directory
    of a PyTorch wheel, or an unpacked LibTorch archive.
  * **PT2:** the same LibTorch, plus PyTorch sources with submodules in
    ``PYTORCH_SOURCE``. NativeRT is built from these sources, because neither
    PyTorch wheels nor conda-forge's ``libtorch`` include it. Sources and
    LibTorch must be the same release, 2.12.1 or newer. Releases newer than
    2.15, the newest tested, build with a warning. The release archive
    already includes the submodules:

    .. code-block:: bash

       mkdir -p target
       curl -L https://github.com/pytorch/pytorch/releases/download/v2.15.0/pytorch-v2.15.0.tar.gz | tar -xz -C target
       export PYTORCH_SOURCE=$PWD/target/pytorch-v2.15.0

All of these SDKs are available from conda-forge for ``linux-64`` and
``linux-aarch64``:

.. code-block:: toml

   [workspace]
   channels = ["conda-forge"]
   # On Jetson, use subdir "linux-aarch64" and add glibc = "2.39".
   platforms = [{ name = "linux-64-cuda", subdir = "linux-64", cuda = { driver = "13.0", arch = "7.5" } }]

   [dependencies]
   python = "3.12.*"
   onnxruntime-cpp = { version = "1.32.0", build = "*_200_cuda134" }
   libtorch = { version = "2.15.0", build = "cuda*" }
   cuda-nvcc = "13.*"
   cuda-cudart-dev = "13.*"
   cxx-compiler = "*"
   cmake = "*"
   ninja = "*"
   rust = ">=1.88"
   maturin = "*"
   numpy = "*"
   cupy = "*"

In that environment, ``TORCH_ROOT`` and ``CUDA_ROOT`` are ``$CONDA_PREFIX`` and
``ORT_DYLIB_PATH`` is ``$CONDA_PREFIX/lib/libonnxruntime.so``. TensorRT and
the Torch backends share an environment only if ONNX Runtime and LibTorch use
the same ``libabseil`` and ``libprotobuf``. ONNX Runtime 1.32.0 build 200
pairs with LibTorch 2.15.0, and 1.31.1 build 200 with 2.12.1. On Jetson, these
CUDA 13.4 builds run on the JetPack 7 CUDA 13.0 driver through CUDA
minor-version compatibility.

.. _manual-build-scripts:

Build with the scripts
----------------------

The Pixi tasks build the bindings and backends from the checkout, package them
with your SDKs into a local channel, and create a locked application
environment from that channel. They do not download SDKs. Set these first:

* ``ORT_DYLIB_PATH`` for ONNX, ``TORCH_ROOT`` for Torch backends, and
  ``PYTORCH_SOURCE`` for PT2.
* ``CUDA_ROOT`` for CUDA builds and the Torch plugins; ``TENSORRT_ROOT`` for
  the TensorRT engine plugin and ONNX TensorRT.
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
* ``--cuda`` adds the ONNX CUDA provider. Add ``--onnx-tensorrt`` for the ONNX
  TensorRT provider, which ONNX nodes on CUDA use by default; without it, set
  the ``execution_provider`` option to ``cuda`` as described in
  :ref:`runtime-node-options`.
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
~~~~~~~~~~~~~~~~~~~~~

To install the backends with pip instead, package the ``build-runtime`` output
as wheels:

.. code-block:: bash

   pixi run package-wheels
   python -m pip install --find-links=target/packaging/backend-wheels 'leapp-rt[torchscript]'

* Wheels hold only the ``torchscript``, ``nativert``, and ``tensorrt`` plugins
  that LEAPP compiles. They require the PyPI packages for everything else,
  with the same ranges as the conda-forge packages: ``torch`` in the minor
  release of ``TORCH_ROOT`` (exactly that release for ``nativert``), NVIDIA's
  ``nvidia-cuda-runtime``, and ``tensorrt-cu13-libs`` from the release of
  ``TENSORRT_ROOT`` to the next major release. Packaging fails if a plugin
  needs a library that none of its required PyPI packages provide.
* ``onnx`` needs no wheel: its extras install ``onnxruntime`` or
  ``onnxruntime-gpu``.
* ARM servers and Jetson with JetPack 7 use the same ``aarch64`` wheels.
* The producer requires a clean checkout at the matching ``runtime-vVERSION``
  tag.
* For a development build, pass ``--allow-unreleased`` and install the core
  wheel built from the same checkout, so pip cannot pick the released core:

  .. code-block:: bash

     pixi run package-wheels --allow-unreleased
     python -m pip wheel --no-deps --wheel-dir target/wheels ./bindings/python
     python -m pip install --find-links=target/packaging/backend-wheels \
       "$(ls target/wheels/leapp_rt-*.whl)[torchscript]"

Warp operators
~~~~~~~~~~~~~~

* Build the ONNX/PT2 adapters with ``leapp-build-warp-runtime``; see
  :doc:`Warp installation <../tensor_libraries/installation>`. They are written
  to ``~/.cache/leapp/warp-runtime/build`` (``--status`` shows the directory).
* To package them, add ``--cuda --warp ~/.cache/leapp/warp-runtime/build`` to
  ``build-runtime`` with ``onnx``, ``nativert``, or both. Then add
  ``--warp onnx`` (or ``nativert``) to ``consumer``.
* Backend wheels do not include the adapters.
* Check the :ref:`Warp runtime requirements <warp-runtime-deployment>` before
  deployment.

.. _manual-build-components:

Build individual components
---------------------------

Bindings
~~~~~~~~

Each binding compiles the Rust core into itself, so every build below needs
Rust 1.88+. Build only the interface you use.

.. tab-set::

   .. tab-item:: Python
      :sync: python

      Building the binding compiles the Rust core, so it needs Rust 1.88+ and
      Python 3.11+. pip fetches Maturin, the build backend, by itself. The
      installed module doesn't need Rust. To skip the build, install
      ``leapp-rt`` from PyPI or conda-forge as described in :doc:`installation`.

      Build and install the binding with pip, then check the import:

      .. code-block:: bash

         python -m pip install ./bindings/python
         python -c "import lrt"

      For an editable development build, run
      ``maturin develop -m bindings/python/Cargo.toml`` instead. NumPy is
      installed as a dependency; CuPy or PyTorch are needed only to pass CUDA
      tensors.

   .. tab-item:: C++
      :sync: cpp

      Building the library compiles the Rust core with Cargo, so it needs
      Rust 1.88+ in addition to CMake 3.22+ and a C++20 compiler. Applications
      linking the installed library don't need Rust. To skip the build, install
      ``libleapp-rt`` from conda-forge, or use the Bazel module, which
      downloads its own Rust toolchain. Both are described in
      :doc:`installation`.

      Build the shared library and install it with its headers and CMake
      package:

      .. code-block:: bash

         cmake -S bindings/cxx -B target/cxx-build -G Ninja \
           -DCMAKE_BUILD_TYPE=Release -DLEAPP_BUILD_TESTING=OFF
         cmake --build target/cxx-build
         cmake --install target/cxx-build --prefix $HOME/.local/leapp-rt

      Link it from your application with ``CMAKE_PREFIX_PATH`` set to
      ``$HOME/.local/leapp-rt``:

      .. code-block:: cmake

         find_package(leapp-rt CONFIG REQUIRED)
         target_link_libraries(my_application PRIVATE lrt::runtime)

      To build the checkout as part of your application instead, see the
      CMake tab under **Language interface** in :doc:`installation`.

   .. tab-item:: Rust
      :sync: rust

      In your application's crate directory, add the checkout as a path
      dependency and build. Replace ``~/leapp`` with your LEAPP checkout:

      .. code-block:: bash

         cargo add --path ~/leapp/packages/leapp-rt
         cargo build --release

      This adds ``leapp-rt = { version = "0.1.0", path = "..." }`` to
      ``Cargo.toml``; import the library as ``lrt``. Cargo builds the core
      with your application. To build and test the core on its own, run from
      ``packages/leapp-rt``:

      .. code-block:: bash

         cargo build --locked --release
         cargo test --locked --test bundle --test dlpack

Torch plugins
~~~~~~~~~~~~~

``leapp-build-runtime-backends`` builds the TorchScript and PT2 plugins and
installs them in a backend directory. It is installed with the LEAPP exporter.
Without the exporter, run ``scripts/leapp-build-runtime-backends`` from the
repository root of a LEAPP checkout.

.. code-block:: bash

   export TORCH_ROOT=$CONDA_PREFIX
   export PYTORCH_SOURCE=$PWD/target/pytorch-v2.15.0  # PT2 only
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

TensorRT engine plugin
~~~~~~~~~~~~~~~~~~~~~~

The :ref:`TensorRT engine <runtime-native-tensorrt>` plugin builds with CMake.
Set ``CUDAToolkit_ROOT`` if the CUDA Toolkit is in a nonstandard location:

.. code-block:: bash

   cmake -S src/engines/native/backends/tensorrt -B target/tensorrt -G Ninja \
     -DCMAKE_BUILD_TYPE=Release -DTENSORRT_ROOT=$TENSORRT_ROOT \
     -DLEAPP_NATIVE_BACKEND_TESTS=OFF \
     -DCMAKE_INSTALL_PREFIX=$HOME/.local/leapp-rt/backends
   cmake --build target/tensorrt
   cmake --install target/tensorrt

It installs ``tensorrt/libleapp_tensorrt_backend.so`` under the prefix. The
dynamic loader needs the CUDA runtime, TensorRT's ``libnvinfer``, and its
standard plugin library ``libnvinfer_plugin``.

Check the installation
----------------------

Generate test bundles once. This needs PyTorch and ``onnx``, but not the
runtime. Use the same PyTorch release as LibTorch for PT2 bundles:

.. code-block:: bash

   python tests/generators/generate_models.py --output target/triton-fixtures
   python tests/generators/generate_torchscript_models.py --output target/torchscript-fixtures
   python tests/generators/generate_pt2_models.py --output target/pt2-fixtures

Then, with the Python binding installed and ``LEAPP_NATIVE_BACKENDS`` or
``ORT_DYLIB_PATH`` set, run the checks for your backends. The ``--cuda`` checks
need CuPy.

.. code-block:: bash

   python tests/deployment/check_installation.py --backend onnx --engine native --without-triton --installed-only
   python tests/deployment/check_installation.py --backend onnx torchscript nativert \
     --engine native --cuda --without-triton --installed-only
   python tests/deployment/check_onnx_tensorrt.py --fixtures target/triton-fixtures \
     --cache target/trt-cache --engine native

``LEAPP_TRITON_FIXTURES``, ``LEAPP_TORCHSCRIPT_FIXTURES``, and
``LEAPP_PT2_FIXTURES`` override the bundle directories. A system
``libcudart.so`` found through ``ldconfig`` can make a CPU-only installation
appear to work with CUDA; check CPU-only installations on a host without one.

conda-forge packages
--------------------

The conda-forge packages are built by `conda-forge/leapp-feedstock
<https://github.com/conda-forge/leapp-feedstock>`_ from GitHub's archive of the
``runtime-vVERSION`` tag. To build them from local changes, archive the
checkout (committed changes only) and point the recipe at it:

.. code-block:: bash

   git archive --prefix=leapp/ -o /tmp/leapp-runtime.tar.gz HEAD
   sha256sum /tmp/leapp-runtime.tar.gz
   git clone https://github.com/conda-forge/leapp-feedstock ~/leapp-feedstock
   cd ~/leapp-feedstock
   # In recipe/recipe.yaml, set rt_url to file:///tmp/leapp-runtime.tar.gz
   # and rt_sha256 to the checksum.
   pixi run -e build rattler-build build --recipe recipe \
     -m .ci_support/linux_64_cuda_compiler_version13.4.yaml \
     --variant 'python=3.12.* *_cpython' --output-dir output

* The ``linux_64_cuda_compiler_versionNone.yaml`` configuration builds the
  core, the bindings, and CPU ONNX. Use the ``linux_aarch64_*``
  configurations on an ``aarch64`` host.
* To install the result, list ``file://$HOME/leapp-feedstock/output`` before
  ``conda-forge`` in the application's Pixi ``channels``.

Model formats
-------------

* **PT2:** raw ``torch.export.save`` archives with tensor-only inputs and
  outputs in exported-program order. AOTInductor and CUDA Triton delegates
  are unsupported.
* **TorchScript:** positional tensor arguments in bundle port order. Outputs
  are a tensor, or a flat tuple or list of tensors.

Troubleshooting
---------------

``load ONNX Runtime library ...``
   ``libonnxruntime.so`` is missing, or the loader cannot find its CUDA or
   cuDNN dependencies. Check ``ORT_DYLIB_PATH`` or
   ``$LEAPP_NATIVE_BACKENDS/onnxruntime/``, then run ``ldd`` on the library.

``CUDA execution provider is not enabled in this build``
   A CPU-only ONNX Runtime was loaded for a CUDA session.

``port ... must be on the execution device for direct input binding``
   Native CUDA sessions need device inputs: CuPy, PyTorch CUDA tensors, or
   DLPack tensors in CUDA memory.

``PyTorch source ... does not match LibTorch``
   ``PYTORCH_SOURCE`` and ``TORCH_ROOT`` are different releases.

Pixi solver error mentioning ``libabseil``
   ONNX Runtime and LibTorch use different ``libabseil`` versions. Use a
   matching pair as described under `Model SDKs`_.

Pixi reports ``__glibc`` has no candidates on ``aarch64``
   Add ``glibc = "2.39"`` (or the host's version) to the platform entry.
