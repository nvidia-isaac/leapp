Manual Build
============

Build the runtime and its backends from a LEAPP checkout instead of installing
the published packages, for example to use your own SDKs or to test changes.
Commands run from ``packages/leapp-rt``. When you mix built and published
packages, use a checkout at the same release as the deployed core.

* .. _manual-build-scripts:

  :doc:`build_with_scripts` for a complete installation. The Pixi tasks build
  the bindings and backends against your SDKs, package them into a local
  channel, and create an application environment from it.
* .. _manual-build-components:

  :doc:`build_individual_components` to add a binding or a backend plugin
  to an existing environment or build.

.. toctree::
   :hidden:

   build_with_scripts
   build_individual_components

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
  * To opt into TensorRT in pip and Pixi deployments, follow the
    :ref:`TensorRT instructions for your platform <onnx-tensorrt-provider>`.

* **TensorRT engines:** a TensorRT 10 or 11 SDK with ``include/`` and
  ``lib/`` in ``TENSORRT_ROOT``, and a CUDA Toolkit. Build ``trt`` engines with
  the TensorRT version the plugin loads. See
  :ref:`runtime-jetson-tensorrt` for the supported JetPack SDK.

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
   # On Jetson, use platform "linux-aarch64" and add glibc = "2.39".
   platforms = [{ name = "linux-64-cuda", platform = "linux-64", cuda = { driver = "13.0", arch = "7.5" } }]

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

.. _manual-build-check:

Check the installation
----------------------

Generate test bundles once. This needs PyTorch and ``onnx``, but not the
runtime. Use the same PyTorch release as LibTorch for PT2 bundles. Generate
PT2 fixtures with CUDA-enabled PyTorch and a visible GPU if you plan to run the
NativeRT CUDA check. A CPU-only generator skips its ``weighted_cuda.yaml``.

.. code-block:: bash

   python tests/generators/generate_models.py --output target/triton-fixtures
   python tests/generators/generate_torchscript_models.py --output target/torchscript-fixtures
   python tests/generators/generate_pt2_models.py --output target/pt2-fixtures

Run the checks in the environment containing the Python binding and the
selected backends. A custom SDK installation needs ``LEAPP_NATIVE_BACKENDS``
or ``ORT_DYLIB_PATH``. The ``--cuda`` checks need CuPy.

.. code-block:: bash

   python tests/deployment/check_installation.py --backend onnx --engine native --without-triton --installed-only
   python tests/deployment/check_installation.py --backend onnx torchscript nativert \
     --engine native --cuda --without-triton --installed-only
   python tests/deployment/check_onnx_tensorrt.py --fixtures target/triton-fixtures \
     --cache target/trt-cache --engine native

To check a serialized TensorRT engine directly, generate plans on the target
GPU with a compatible ``trtexec`` on ``PATH``. Run the direct backend check
with the TensorRT plugin installed. Set ``LEAPP_TENSORRT_FIXTURES`` if the
plans are outside ``target/tensorrt-fixtures``.

.. code-block:: bash

   python tests/generators/generate_tensorrt_models.py --output target/tensorrt-fixtures
   python tests/deployment/check_installation.py --backend tensorrt --engine native --cuda --installed-only

``LEAPP_TRITON_FIXTURES``, ``LEAPP_TORCHSCRIPT_FIXTURES``, and
``LEAPP_PT2_FIXTURES`` override the bundle directories. A system
``libcudart.so`` found through ``ldconfig`` can make a CPU-only installation
appear to work with CUDA; check CPU-only installations on a host without one.

conda-forge packages
--------------------

The conda-forge backend packages target the native engine. The runtime
feedstock recipe uses the repository layout from the
``runtime-vVERSION`` tag. To try it before release, use a checkout of the
feedstock branch that contains the runtime recipe. The following example
archives committed LEAPP sources and builds the Python binding and CPU ONNX
backend on Linux x86-64:

.. code-block:: bash

   repo=$(git rev-parse --show-toplevel)
   build_dir=$(mktemp -d)
   git -C "$repo" archive --prefix=leapp/ -o "$build_dir/leapp.tar.gz" HEAD
   export LEAPP_RUNTIME_URL="file://$build_dir/leapp.tar.gz"
   export LEAPP_RUNTIME_SHA256=$(sha256sum "$build_dir/leapp.tar.gz" | cut -d' ' -f1)
   cd ~/leapp-feedstock
   pixi run -e build rattler-build build --recipe recipe \
     -m .ci_support/linux_64_.yaml --target-platform linux-64 \
     --up-to leapp-backend-onnx --variant onnx_provider=cpu \
     --variant 'python=3.12.* *_cpython' --output-dir "$build_dir/channel"

* For ARM64, use ``.ci_support/linux_aarch64_.yaml`` and
  ``--target-platform linux-aarch64`` on an ARM64 Linux host. Building the
  ARM64 TensorRT package requires glibc 2.34 or later.
* To build the CUDA ONNX package, select ``--variant onnx_provider=cuda``.
  Builders without a GPU need ``CONDA_OVERRIDE_CUDA=13.4`` to solve the CUDA
  dependencies. Select another output with ``--up-to``, or omit it to build
  all outputs.
* To install the result, put the absolute ``file://`` URL for
  ``$build_dir/channel`` before ``conda-forge`` in the application's Pixi
  ``channels``.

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
   Use a CuPy or PyTorch CUDA tensor on the execution device for direct
   binding. Some prepared operations can stage CPU inputs internally. Native
   CUDA sessions require caller-supplied output buffers on the execution GPU.
   To receive an allocated CPU output, set ``output_device="cpu"`` and omit
   the caller buffer for that port.

``PyTorch source ... does not match LibTorch``
   ``PYTORCH_SOURCE`` and ``TORCH_ROOT`` are different releases.

Pixi solver error mentioning ``libabseil``
   ONNX Runtime and LibTorch use different ``libabseil`` versions. Use a
   matching pair as described under `Model SDKs`_.

Pixi reports ``__glibc`` has no candidates on ``aarch64``
   Add ``glibc = "2.39"`` (or the host's version) to the platform entry.
