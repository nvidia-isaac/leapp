Installation
============

The runtime targets Linux. Install the ``leapp-rt`` core and the model libraries
needed by your bundle. Python and Rust import it as ``lrt``; C++ uses the
``lrt`` namespace. Bundle inspection needs no model libraries. Opening a session
loads the selected libraries without downloading anything.

Language interface
------------------

Choose a language, then one installation method. The core is published on
PyPI and crates.io as ``leapp-rt``, on conda-forge as ``leapp-rt`` (Python) and
``libleapp-rt`` (C++), and in the Bazel Central Registry as ``leapp_rt``.
To build from a LEAPP checkout instead, see :doc:`manual_build`. Keep the core
and backend packages on the same release.

.. tab-set::

   .. tab-item:: Python
      :sync: python

      Each Linux architecture (``x86-64`` or ``aarch64``) has one core wheel for
      standard CPython 3.11–3.14 with glibc 2.39+. NumPy is a dependency;
      PyTorch and CuPy are optional
      DLPack producers and consumers. Import the runtime with ``import lrt``.

      Install with **one** of these methods:

      .. tab-set::

         .. tab-item:: pip

            Install the core for bundle inspection, or select the required
            backends with extras as described under **Model libraries** below:

            .. code-block:: bash

               python -m pip install leapp-rt

            The release wheel contains LEAPP's compiled plugins. Extras
            install the vendor libraries needed to use them.

         .. tab-item:: Pixi

            Use Pixi 0.84+ to create a locked application environment from
            conda-forge. This example selects CPU ONNX:

            .. code-block:: bash

               pixi init leapp-app && cd leapp-app
               pixi add python=3.12 leapp-rt 'leapp-backend-onnx[build=cpu*]'
               pixi run python -c 'import lrt'

            Omit the backend for an inspection-only environment. For GPU
            backends, see **Pixi packages** under **Model libraries** below.

   .. tab-item:: C++
      :sync: cpp

      Applications require C++20 and link ``lrt::runtime``. An installed
      runtime library needs neither Rust nor model SDK headers at deployment.

      Install with **one** of these methods:

      .. tab-set::

         .. tab-item:: Pixi

            ``libleapp-rt`` from conda-forge provides the prebuilt core,
            headers, and CMake package. Add it with the model libraries and
            your build tools:

            .. code-block:: bash

               pixi init leapp-app && cd leapp-app
               pixi add libleapp-rt 'leapp-backend-onnx[build=cpu*]' cxx-compiler cmake ninja

            Link the package as in the CMake tab. Run CMake and the
            application through ``pixi run``: CMake then finds the package
            without ``CMAKE_PREFIX_PATH``, and activation sets up the model
            libraries.

         .. tab-item:: CMake

            Building the core requires Rust 1.88+, CMake 3.22+, and a C++20
            compiler. From ``packages/leapp-rt`` in a LEAPP checkout, build and
            install the SDK into a prefix:

            .. code-block:: bash

               cmake -S bindings/cxx -B target/cxx-build -DCMAKE_BUILD_TYPE=Release -DLEAPP_BUILD_TESTING=OFF
               cmake --build target/cxx-build -j
               cmake --install target/cxx-build --prefix $HOME/.local/leapp-rt

            Set ``CMAKE_PREFIX_PATH`` to that prefix and link the installed SDK:

            .. code-block:: cmake

               find_package(leapp-rt CONFIG REQUIRED)
               target_link_libraries(my_application PRIVATE lrt::runtime)

            The shared library is ``libleapp_rt.so``. To embed a checkout
            instead, for example a Git submodule at ``external/leapp``, add its
            C++ binding directory to your application's build:

            .. code-block:: cmake

               add_subdirectory(external/leapp/packages/leapp-rt/bindings/cxx leapp-rt)
               target_link_libraries(my_application PRIVATE lrt::runtime)

            FetchContent users must retain the full repository layout and select
            ``packages/leapp-rt/bindings/cxx`` as ``SOURCE_SUBDIR``. Pin the
            source to the ``runtime-v0.1.0`` release tag. Embedded builds leave
            tests off by default; use ``LEAPP_BUILD_TESTING=ON`` to enable them.
            Debug builds use Rust's ``dev`` profile; other configurations use
            its release profile. Build on the target Linux architecture;
            cross-compilation is not configured.

         .. tab-item:: Bazel

            The runtime is a standalone Bzlmod module named ``leapp_rt``. Build
            on Linux with a C++20 compiler; Bazel downloads the declared Rust
            toolchain, dependencies, and code generators. Building the core
            needs no Cargo, CMake, Pixi, Python, or model SDK installation.

            Add the module from the Bazel Central Registry to your
            application's ``MODULE.bazel``:

            .. code-block:: python

               bazel_dep(name="leapp_rt", version="0.1.0")
               bazel_dep(name="rules_cc", version="0.2.17")

            To use a local checkout instead, add
            ``local_path_override(module_name="leapp_rt", path=...)``, setting
            ``path`` to the absolute path of the checkout's ``packages/leapp-rt``
            directory. No dependency setup macros or application toolchain
            registration are required. Link ``@leapp_rt//:runtime`` and include
            ``<leapp/runtime.h>``; :doc:`getting_started` provides a complete
            application build definition. Rust applications can depend on
            ``@leapp_rt//:lrt`` using ``rules_rust``.

            Bazel supplies ``libleapp_rt.so`` when running with ``bazel run``.
            For deployment outside Bazel, ship that shared library and make it
            available to the dynamic loader. ``@leapp_rt//:runtime_shared_library``
            contains only ``libleapp_rt.so``, so packaging rules such as
            Skylib's ``copy_file`` can stage it. Model libraries remain separate:
            install them as described under **Model libraries** below.

   .. tab-item:: Rust
      :sync: rust

      Rust 1.88+ and a C++17 compiler are required. Building the core needs no
      model-runtime or CUDA SDK. It downloads the checksum-pinned ONNX Runtime
      C API header with CMake 3.22+, so ``cmake`` must be on ``PATH`` and GitHub
      reachable. For offline builds, set ``ORT_INCLUDE_DIR`` to a directory
      containing ``onnxruntime_c_api.h`` from ONNX Runtime 1.18 or newer. Rust
      applications need **both** steps:

      1. Add the crate. Cargo builds the core:

         .. code-block:: bash

            cargo add leapp-rt@0.1

         The Cargo package is ``leapp-rt`` and its library import is ``lrt``.
         It pins the Rust ``ort`` binding to ``=2.0.0-rc.13``. This is separate
         from the dynamically loaded ONNX Runtime library, which must support
         C API 24.

      2. Provide the model libraries, for example with Pixi in your crate's
         directory:

         .. code-block:: bash

            pixi init && pixi add 'leapp-backend-onnx[build=cpu*]'

         Run your application through ``pixi run cargo run`` so backend
         discovery uses that environment. Other options are under **Model
         libraries** below.

Model libraries
---------------

Install only what the bundle uses. Model libraries are separate from the core;
adding a supported backend does not rebuild it or require Cargo features.
Pixi is the default for locked deployments. Python applications can also use
pip extras. Deployment needs compatible shared libraries and, for GPU work,
an NVIDIA driver supporting CUDA 13 (JetPack 7 on Jetson), rather than the
exporter environment or build tools.

For ExecuTorch (``pte``), :ref:`build the optional plugin <runtime-build-executorch-plugin>`
from source. The pip extras and Pixi packages below do not include it.

Use **one** of these sources, matching the method chosen above:

.. tab-set::

   .. tab-item:: pip extras (Python)

      These extras install the model libraries used by the release wheel:

      .. code-block:: bash

         python -m pip install 'leapp-rt[onnx]'
         python -m pip install 'leapp-rt[onnx-cuda]'
         python -m pip install 'leapp-rt[torchscript,nativert]'
         python -m pip install --extra-index-url https://pypi.nvidia.com 'leapp-rt[tensorrt]'

      For a GitHub release wheel, use its local filename in place of
      ``leapp-rt``, with the same extras.

      Choose the command for your bundle:

      .. list-table::
         :header-rows: 1

         * - Extra
           - Installs
         * - ``onnx``
           - ``onnxruntime``, CPU only
         * - ``onnx-cuda``
           - ``onnxruntime-gpu`` with NVIDIA's CUDA and cuDNN packages
         * - ``torchscript``
           - ``torch`` 2.15 and the CUDA runtime
         * - ``nativert``
           - ``torch`` 2.15.0 and the CUDA runtime
         * - ``tensorrt``
           - TensorRT 11 and the CUDA runtime for the
             :ref:`TensorRT engine <runtime-native-tensorrt>` (``trt``) on
             servers. See :ref:`TensorRT setup <runtime-jetson-tensorrt>` for
             Jetson.

      Release wheels already include LEAPP's ``torchscript``, ``nativert`` and
      ``tensorrt`` plugins; their extras install the libraries those plugins
      load. Opening a session checks that the installed versions match the
      plugin and otherwise names the extra to install.

      The GPU extras use CUDA 13. Choose ``onnx`` or ``onnx-cuda``, not both:
      ``onnxruntime`` and ``onnxruntime-gpu`` install into the same folder, and
      opening a session reports the conflict when one replaced the other's
      files. The Torch extras need PyPI's CUDA build of ``torch``; a CPU-only
      build is also reported. These are the same releases as the Pixi packages.
      Build ``trt`` engines with the installed TensorRT release, which
      ``pip show tensorrt-cu13-libs`` prints.

      ONNX on GPU uses the CUDA provider by default. For optional TensorRT
      acceleration, see :ref:`onnx-tensorrt-provider`.
      For native Warp replay, install the matching ``warp-lang`` wheel. The
      Python runtime discovers it automatically. Warp executes on CUDA device 0.

      The extras are discovered when a session opens and need neither Pixi
      activation nor ``LD_LIBRARY_PATH``. Explicit ``LEAPP_NATIVE_BACKENDS`` or
      ``ORT_DYLIB_PATH`` settings select the manual or Pixi installation instead.
      Until a ``torchscript``, ``nativert`` or ``tensorrt`` extra is installed,
      the runtime keeps its default plugin directories.

   .. tab-item:: Pixi packages

      conda-forge publishes each backend as its own package for ``linux-64`` and
      ``linux-aarch64``. GPU packages target CUDA 13. On Jetson, omit
      ``leapp-backend-tensorrt`` from the example. See :ref:`onnx-tensorrt-provider`
      for ONNX acceleration and serialized engines.

      .. list-table::
         :header-rows: 1

         * - Package
           - Purpose
         * - ``leapp-backend-onnx``
           - ONNX Runtime. The ``cpu*`` build is CPU-only; the ``cuda*`` build adds
             the CUDA provider.
         * - ``leapp-backend-torchscript``
           - TorchScript plugin and LibTorch
         * - ``leapp-backend-nativert``
           - NativeRT library, PT2 plugin, and LibTorch
         * - ``leapp-backend-tensorrt``
           - :ref:`TensorRT engine <runtime-native-tensorrt>` plugin and
             TensorRT 11

      Select the ONNX build explicitly. Without a build selector, environments
      that declare a CUDA driver get the CUDA build and others get the CPU
      build. GPU environments declare the CUDA driver and GPU architecture in
      the platform entry (``7.5`` is the oldest architecture CUDA 13 supports),
      plus the glibc version for ``linux-aarch64``:

      .. code-block:: toml

         [workspace]
         name = "leapp-app"
         channels = ["conda-forge"]
         platforms = [
             { name = "linux-64-cuda", platform = "linux-64", cuda = { driver = "13.0", arch = "7.5" } },
             { name = "linux-aarch64-cuda", platform = "linux-aarch64", cuda = { driver = "13.0", arch = "7.5" }, glibc = "2.39" },
         ]

         [dependencies]
         python = "3.12.*"
         leapp-rt = "0.1.*"
         leapp-backend-onnx = { version = "0.1.*", build = "cuda*" }
         leapp-backend-torchscript = "0.1.*"
         leapp-backend-nativert = "0.1.*"
         leapp-backend-tensorrt = "0.1.*"

      Keep only the backends the bundle needs. C++ applications replace
      ``python`` and ``leapp-rt`` with ``libleapp-rt``; Rust applications list
      only the backends. Build ``trt`` engines with TensorRT 11, the version
      ``leapp-backend-tensorrt`` installs. For embedded Warp operators, add
      conda-forge's ``warp-lang`` package matching the exporting Warp version,
      with a ``cuda*`` build. The Python runtime discovers it automatically. C++
      and Rust applications set ``WARP_ROOT`` to its package directory, for
      example ``$CONDA_PREFIX/lib/python3.12/site-packages/warp``. Channels you
      build yourself can vendor the SDK instead, as described in
      :ref:`manual-build-warp`.

   .. tab-item:: SDKs and CMake

      Use ``leapp-build-runtime-backends`` to build TorchScript, PT2 and ExecuTorch plugins
      without Pixi, and CMake for the TensorRT engine plugin. Follow
      :doc:`build_individual_components` for the build commands. To package
      backends from your own SDKs, follow :doc:`build_with_scripts`. Plugin builds require
      CMake 3.24+ (3.28+ for ExecuTorch) and C++20. The PT2 plugin also builds the built-in tokenizer,
      so it needs Rust 1.88+ with Cargo and access to crates.io, or a
      pre-fetched Cargo cache. SDK headers and sources are build dependencies;
      deployment needs the resulting libraries and their shared dependencies.

      Set the backend directory before launching the application:

      .. code-block:: bash

         export LEAPP_NATIVE_BACKENDS=$HOME/.local/leapp-rt/backends

      By default, the runtime looks under ``$CONDA_PREFIX/lib/leapp/native-backends``
      in an active Pixi environment when that directory exists. Otherwise it uses
      ``/opt/leapp-rt/backends``. Install libraries at these relative paths:

      .. list-table::
         :header-rows: 1

         * - Export
           - Library below the backend directory
           - Requirements
         * - ONNX
           - ``onnxruntime/libonnxruntime.so``
           - ONNX Runtime supporting C API 24; CUDA provider and cuDNN for GPU;
             TensorRT provider if selected
         * - TorchScript (``jit``, ``jit-script``, ``jit-trace``)
           - ``torchscript/libleapp_torchscript.so``
           - CUDA-enabled LibTorch, including for CPU execution
         * - ExportedProgram (``pt2``)
           - ``nativert/libleapp_nativert_backend.so``
           - Matching LibTorch and NativeRT
         * - ExecuTorch (``pte``, ``executorch``)
           - ``executorch/libleapp_executorch_backend.so``
           - ExecuTorch runtime, optimized kernels, XNNPACK and optionally CUDA
         * - TensorRT engine (``trt``)
           - ``tensorrt/libleapp_tensorrt_backend.so``
           - CUDA runtime, TensorRT's ``libnvinfer`` and ``libnvinfer_plugin``

.. _tensorrt-on-jetson:
.. _runtime-jetson-tensorrt:
.. _onnx-tensorrt-provider:

TensorRT
--------

**ONNX models.** LEAPP uses ONNX Runtime's CUDA provider by default on GPU. To
enable TensorRT, complete the setup for your platform below and set
``ort.execution_provider`` to ``tensorrt`` in :ref:`runtime-node-options`.

* With **pip on x86-64**, install ``leapp-rt[onnx-cuda]``. The ONNX Runtime 1.32
  GPU wheel includes the provider. Install the matching runtime, plugins, and
  ONNX parser on the library search path using
  `NVIDIA's TensorRT 10 installation guide <https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/installing-tensorrt/installing.html>`_.
* With **pip on ARM64**, including Jetson, run ``leapp-install-onnx-tensorrt``
  once in your LEAPP virtual environment.
* With **Pixi on either architecture**, install ``leapp-backend-onnx`` and run
  ``pixi run leapp-install-onnx-tensorrt-native`` once.

Start your application normally after setup. Reopen any existing Pixi shell once.
On Jetson, the helper was tested on AGX Thor with JetPack 7.1 and uses a TensorRT
build outside NVIDIA's JetPack support matrix.

**Serialized TensorRT engines** (``trt``). On servers, install the ``tensorrt``
pip extra or ``leapp-backend-tensorrt`` with Pixi. On Jetson AGX Orin and Thor,
use NVIDIA's TensorRT 11.4.1 SDK with JetPack 7.2.2 or later to
:ref:`build the engine plugin <runtime-build-tensorrt-plugin>`.

.. toctree::
   :maxdepth: 1

   manual_build
