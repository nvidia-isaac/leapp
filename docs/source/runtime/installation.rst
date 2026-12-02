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
Source builds run from ``packages/leapp-rt`` in the LEAPP checkout. Keep the
core and backend packages on the same release.

.. tab-set::

   .. tab-item:: Python
      :sync: python

      Python 3.10+ is required. Release wheels target CPython 3.10–3.14 on Linux
      ``x86-64`` and ``aarch64`` with glibc 2.28+. Backend libraries can require a newer
      deployment OS. NumPy is a dependency; PyTorch and CuPy are optional
      DLPack producers and consumers. Import the runtime with ``import lrt``.

      Install with **one** of these methods:

      .. tab-set::

         .. tab-item:: pip

            Install the core for bundle inspection, or select the required
            backends with extras as described under **Model libraries** below:

            .. code-block:: bash

               python -m pip install leapp-rt

            The core wheel contains no model runtimes or NVIDIA libraries;
            optional backend wheels supply those libraries.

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
            compiler. Build and install the SDK into a prefix:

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
            available to the dynamic loader. Model libraries remain separate:
            install them as described under **Model libraries** below.

   .. tab-item:: Rust
      :sync: rust

      Rust 1.88+ is required. Building the core needs no model-runtime or CUDA
      SDK. Rust applications need **both** steps:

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

Use **one** of these sources, matching the method chosen above:

.. tab-set::

   .. tab-item:: pip extras (Python)

      These extras install the companion backend wheels from PyPI:

      .. code-block:: bash

         python -m pip install 'leapp-rt[onnx]'
         python -m pip install 'leapp-rt[onnx-cuda]'
         python -m pip install 'leapp-rt[torchscript,nativert]'

      Choose the command for your bundle. ``onnx`` stays CPU-only even when GPU
      wheels are available. The GPU and Torch extras use CUDA 13.

      Backend wheels include the required SDK libraries. Torch backends do not
      require the Python ``torch`` package. Embedded Warp operators still need
      Pixi or manual adapter installation. TensorRT acceleration is available
      only with the Pixi packages.

      Backend wheels are discovered when a session opens and need neither Pixi
      activation nor ``LD_LIBRARY_PATH``. Explicit ``LEAPP_NATIVE_BACKENDS`` or
      ``ORT_DYLIB_PATH`` settings select the manual or Pixi installation instead.
      Backend wheels must match the core version.

   .. tab-item:: Pixi packages

      conda-forge publishes each backend as its own package for ``linux-64`` and
      ``linux-aarch64`` (ARM servers and Jetson with JetPack 7). GPU packages
      target CUDA 13.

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
             { name = "linux-64-cuda", subdir = "linux-64", cuda = { driver = "13.0", arch = "7.5" } },
             { name = "linux-aarch64-cuda", subdir = "linux-aarch64", cuda = { driver = "13.0", arch = "7.5" }, glibc = "2.39" },
         ]

         [dependencies]
         python = "3.12.*"
         leapp-rt = "0.1.*"
         leapp-backend-onnx = { version = "0.1.*", build = "cuda*" }
         leapp-backend-torchscript = "0.1.*"
         leapp-backend-nativert = "0.1.*"

      Keep only the backends the bundle needs. C++ applications replace
      ``python`` and ``leapp-rt`` with ``libleapp-rt``; Rust applications list
      only the backends. Packages for embedded Warp operators are not published;
      build the adapters as described in :doc:`dependencies`.

      .. rubric:: TensorRT acceleration (temporary workaround)

      TensorRT is optional. ONNX Runtime loads its TensorRT provider from the
      directory of ``libonnxruntime.so``, but conda-forge currently installs that
      provider only inside its Python ``onnxruntime`` package. Until conda-forge
      ships it with ``onnxruntime-cpp``, add TensorRT to the CUDA environment above
      and a task that copies only the provider from conda-forge's
      ``onnxruntime-ep-tensorrt``:

      .. code-block:: toml

         [dependencies]
         libnvinfer = ">=11.5,<12"
         libnvonnxparser = ">=11.5,<12"

         [tasks]
         install-onnx-tensorrt = "bash leapp-onnx-tensorrt.sh"

      Save this script as ``leapp-onnx-tensorrt.sh`` beside ``pixi.toml``:

      .. code-block:: bash

         #!/usr/bin/env bash
         # Copy ONNX Runtime's TensorRT provider next to libonnxruntime.so.
         set -euo pipefail
         : "${CONDA_PREFIX:?Run this with pixi run.}"
         metas=("$CONDA_PREFIX"/conda-meta/onnxruntime-cpp-*.json)
         [[ -f ${metas[0]} ]] || { echo "onnxruntime-cpp is not installed in this environment." >&2; exit 1; }
         pkg=$(basename "${metas[0]}" .json)
         version=${pkg#onnxruntime-cpp-}; version=${version%%-*}
         build=${pkg##*-}
         [[ $build == *cuda* ]] || { echo "Install a CUDA build of onnxruntime-cpp first." >&2; exit 1; }
         case $(uname -m) in
           x86_64) subdir=linux-64 ;;
           aarch64) subdir=linux-aarch64 ;;
           *) echo "Unsupported architecture $(uname -m)." >&2; exit 1 ;;
         esac
         glibc=$(getconf GNU_LIBC_VERSION | cut -d' ' -f2)
         target="$CONDA_PREFIX/lib/libonnxruntime_providers_tensorrt.so"
         staged="$target.partial"
         work=$(mktemp -d)
         trap 'rm -rf "$work" "$staged"' EXIT
         # A throwaway workspace with the provider built with this onnxruntime-cpp.
         cat > "$work/pixi.toml" <<EOF
         [workspace]
         name = "leapp-onnx-tensorrt"
         channels = ["conda-forge"]
         platforms = [{ name = "host", subdir = "$subdir", cuda = { driver = "13.0", arch = "7.5" }, glibc = "$glibc" }]

         [dependencies]
         onnxruntime-ep-tensorrt = { version = "==$version", build = "*_${build#*_}" }
         patchelf = "*"
         EOF
         pixi install --manifest-path "$work/pixi.toml" --platform host
         env="$work/.pixi/envs/default"
         providers=("$env"/lib/python3*/site-packages/onnxruntime/capi/libonnxruntime_providers_tensorrt.so)
         [[ -f ${providers[0]} ]] || { echo "onnxruntime-ep-tensorrt has no TensorRT provider." >&2; exit 1; }
         install -m 755 "${providers[0]}" "$staged"
         # The provider's search path is relative to site-packages; point it at lib/.
         "$env/bin/patchelf" --set-rpath '$ORIGIN' "$staged"
         deps=$(ldd "$staged")
         if grep -v providers_shared <<<"$deps" | grep 'not found' >&2; then
           echo "The TensorRT provider is missing libraries; check the TensorRT dependencies." >&2
           exit 1
         fi
         mv "$staged" "$target"
         echo "Installed $target"

      Run ``pixi run install-onnx-tensorrt`` once, and again whenever
      ``onnxruntime-cpp`` changes: the provider must come from the same ONNX
      Runtime build. Pixi does not track the copied file, so ``pixi install``
      neither updates nor removes it. The script deletes its temporary workspace;
      the downloaded packages stay in Pixi's cache. Then enable TensorRT per ONNX
      node as described in :doc:`session_options`.

      Each backend package's activation script sets ``LEAPP_NATIVE_BACKENDS`` to
      ``$CONDA_PREFIX/lib/leapp/native-backends`` unless you set it yourself, so
      run applications through ``pixi run`` or an activated shell. Commit
      ``pixi.toml`` and ``pixi.lock`` with your application.

   .. tab-item:: SDKs and CMake

      Use ``leapp-build-runtime-backends`` to build TorchScript and PT2 plugins
      without Pixi. Follow :doc:`dependencies` for the command and SDK setup, or
      for producing backend packages from your own SDKs. Plugin builds require
      CMake 3.24+ and C++20. SDK headers and sources are build dependencies;
      deployment needs the resulting libraries and their shared dependencies.

      Set the backend directory before launching the application:

      .. code-block:: bash

         export LEAPP_NATIVE_BACKENDS=$HOME/.local/leapp-rt/backends

      The fallback is ``/opt/leapp-rt/backends``. Install libraries at these
      relative paths:

      .. list-table::
         :header-rows: 1

         * - Export
           - Library below the backend directory
           - Requirements
         * - ONNX
           - ``onnxruntime/libonnxruntime.so``
           - ONNX Runtime supporting C API 24; CUDA provider and cuDNN for GPU
         * - TorchScript (``jit``, ``jit-script``, ``jit-trace``)
           - ``torchscript/libleapp_torchscript.so``
           - CUDA-enabled LibTorch, including for CPU execution
         * - ExportedProgram (``pt2``)
           - ``nativert/libleapp_nativert_backend.so``
           - Matching LibTorch and NativeRT

Backend packages must match the deployment architecture and glibc baseline.
On Jetson, only JetPack 7 is supported. It uses the same ``linux-aarch64``
CUDA 13 packages as ARM servers.

.. toctree::
   :maxdepth: 1

   dependencies
