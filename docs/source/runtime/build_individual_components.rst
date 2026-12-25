Build individual components
===========================

Use the :doc:`toolchain and SDKs <manual_build>` for the binding or plugin you
want to build. Run the commands from ``packages/leapp-rt`` unless another
directory is specified.

Bindings
--------

Each binding compiles the Rust core into itself, so every build below needs
Rust 1.88+ and a C++17 compiler for the built-in Warp operator. The core also
needs the ONNX Runtime C API header: by default the build downloads a
checksum-pinned copy with CMake 3.22+, so ``cmake`` must be on ``PATH`` and
GitHub reachable. pip installs CMake for an isolated build. For an offline
build, set ``ORT_INCLUDE_DIR`` to a directory containing
``onnxruntime_c_api.h`` from ONNX Runtime 1.18 or newer; the C++ build also
accepts ``-DORT_INCLUDE_DIR``. Build only the interface you use.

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
-------------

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

.. _runtime-build-executorch-plugin:

ExecuTorch plugin
-----------------

Use CMake 3.28+ and the ExecuTorch 1.6 SDK matching the exported program.
Set ``EXECUTORCH_ROOT`` to the package directory containing
``share/cmake/executorch-config.cmake`` and ``lib/``. The following command builds
the CPU plugin with optimized kernels and XNNPACK, without LibTorch or CUDA.

.. code-block:: bash

   export EXECUTORCH_ROOT=/path/to/site-packages/executorch
   export LEAPP_NATIVE_BACKENDS=$HOME/.local/leapp-rt/backends
   ../../scripts/leapp-build-runtime-backends --backends executorch \
     --install-prefix "$LEAPP_NATIVE_BACKENDS"

For the CUDA delegate, add ``--executorch-cuda`` to the same command. Use a
CUDA-enabled ExecuTorch SDK and set ``CUDAToolkit_ROOT`` to a CUDA 13 toolkit.
The resulting plugin supports CPU and CUDA. Both builds reference the SDK
libraries in place. Keep those libraries available at runtime.

The plugin runs ``forward`` with contiguous tensor inputs and outputs in bundle
port order. Select ``cpu`` for XNNPACK and ``cuda:0`` for CUDA programs, including
exports with host I/O. The plugin does not support the ExecuTorch TensorRT
delegate, custom delegates, node options or CUDA graph replay. For serialized
TensorRT engines, use the separate plugin below.

.. _runtime-build-tensorrt-plugin:

TensorRT engine plugin
----------------------

The :ref:`TensorRT engine <runtime-native-tensorrt>` plugin builds with CMake.
For Jetson, choose the SDK listed in the
`NVIDIA JetPack migration guide <https://docs.nvidia.com/deeplearning/tensorrt/latest/api/migration/tensorrt-10x-to-11x-jetson.html>`_.
Set ``CUDAToolkit_ROOT`` if the CUDA Toolkit is in a nonstandard location:

.. code-block:: bash

   cmake -S src/engines/native/backends/tensorrt -B target/tensorrt -G Ninja \
     -DCMAKE_BUILD_TYPE=Release -DTENSORRT_ROOT=$TENSORRT_ROOT \
     -DLEAPP_NATIVE_BACKEND_TESTS=OFF \
     -DCMAKE_INSTALL_PREFIX=$HOME/.local/leapp-rt/backends
   cmake --build target/tensorrt
   cmake --install target/tensorrt

When adding the plugin to a Pixi application on Jetson, activate that environment
and pass ``-DCMAKE_INSTALL_PREFIX="$CONDA_PREFIX/lib/leapp/native-backends"``.
This puts the plugin beside the other backends used by that application.
For the standalone prefix above, export
``LEAPP_NATIVE_BACKENDS=$HOME/.local/leapp-rt/backends`` before opening a session.

CMake installs ``tensorrt/libleapp_tensorrt_backend.so`` under the prefix. The
dynamic loader needs the CUDA runtime, TensorRT's ``libnvinfer``, and its
standard plugin library ``libnvinfer_plugin``.

To verify the binding and backends together, :ref:`check the installation <manual-build-check>`.
