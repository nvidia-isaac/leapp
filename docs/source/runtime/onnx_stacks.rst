.. _runtime-onnx-stacks:

ONNX Runtime packages
=====================

Native ONNX backend packages provide a matched ONNX Runtime core and execution
providers without installing Python's ``onnxruntime`` module. The LEAPP core
stays independent of CUDA and model libraries. Select one ORT stack per
environment.
Embedded Triton deployments still require an ORT adapter and libraries matched
to their Triton server SDK; these native profiles do not replace that adapter.

Stack selection
---------------

.. list-table:: Build profiles
   :header-rows: 1
   :widths: 19 12 12 17 40

   * - pip extra
     - ORT
     - CUDA
     - TensorRT
     - Deployment target
   * - ``onnx``
     - 1.32.0
     - None
     - None
     - Linux CPU, glibc 2.28+
   * - ``onnx-cuda12``
     - 1.24.4
     - 12.6
     - 10.3.0
     - x86-64 Linux server, glibc 2.35+
   * - ``onnx-cuda13``
     - 1.32.0
     - 13.2
     - 11.5.0.63
     - Linux server, glibc 2.39+
   * - ``onnx-jetpack6``
     - 1.24.4
     - JetPack's 12.6
     - JetPack's 10.3
     - Jetson Linux R36.4.4+ within R36
   * - ``onnx-jetpack7``
     - 1.32.0
     - JetPack's 13.2
     - JetPack's 11.4.1
     - AGX Orin/Thor, Jetson Linux R39.2.2+ within R39

TensorRT 10.3 has no ARM64 pip library wheel. The CUDA 12 server profile
is x86-64 only; Jetson uses the separate ``onnx-jetpack6`` profile.

The generic ``onnx-cuda`` extra selects ``onnx-cuda13``. These are build
profiles, not a promise that every GPU or OS with the same CUDA major works.
Qualify each published profile on its deployment hardware. Jetson profiles
require native ARM64 builds against the supported JetPack SDK and use its
installed NVIDIA libraries. Server pip profiles install pinned NVIDIA packages.
The CUDA 13 pins match Torch 2.15. CUDA 12 native archives include the Linux TensorRT 10 libraries,
which conda-forge does not supply; CUDA and cuDNN remain external.
Server CUDA backends reject detected Jetson installations; select the matching
JetPack backend instead. TensorRT 11.5 server libraries must not be installed on Jetson. Refer to
`NVIDIA's Jetson support guidance
<https://docs.nvidia.com/deeplearning/tensorrt/latest/api/migration/tensorrt-10x-to-11x-jetson.html>`_.

For example, install a server profile with:

.. code-block:: bash

   python -m pip install --extra-index-url https://pypi.nvidia.com 'leapp-rt[onnx-cuda13]'

Install a Jetson profile only after installing the supported JetPack SDK:

.. code-block:: bash

   python -m pip install 'leapp-rt[onnx-jetpack7]'

Python requires 3.11 or newer, including on JetPack 6. Keep CUDA 12 and CUDA 13
stacks in separate environments. The Torch and direct TensorRT plugin extras
target CUDA 13. GPU backend installation does not change the default ONNX
execution provider. Set ``ort.execution_provider`` to ``tensorrt`` to select
TensorRT. Existing fixed shape-input workarounds remain active.

CUDA 12.6 profiles use ORT 1.24.4. ORT 1.32's CUDA provider uses newer CUDA
compiler features that do not compile with that SDK, even with FP4 kernels disabled.
The CPU and CUDA 13 profiles use ORT 1.32.0. Pins and source revisions live in
``packages/leapp-rt/bindings/python/python/lrt/onnx-stacks.json``. Explicit
``ORT_DYLIB_PATH`` and custom ``LEAPP_NATIVE_BACKENDS`` settings override package
discovery. External ORT installations retain the core's C API 24 requirement.
The selected pip stack takes precedence over automatic native and legacy SDK
discovery; explicit path overrides still win.
Native packages also supersede the legacy managed SDK. An explicit
``ORT_DYLIB_PATH`` can still select that SDK when needed.
Models must use operators and ONNX versions supported by their selected ORT
release; choosing the legacy CUDA stack also selects the older ORT release.

Build and package a backend
---------------------------

The producer accepts a trusted ORT SDK or builds a clean checkout at the pinned
ORT revision. GPU source builds require matching CUDA, cuDNN and TensorRT SDKs.
It checks architecture, glibc/C++ symbol requirements, provider presence and
CUDA/TensorRT library major versions. Supply the ORT license and dependency
notices. For an existing CPU SDK:

.. code-block:: bash

   pixi run package-onnx --stack cpu --sdk /sdk/ort/lib \
     --notice /sdk/ort/LICENSE --notice /sdk/ort/ThirdPartyNotices.txt \
     --origin 'https://example.org/ort.tar.gz#sha256=ACTUAL_SHA256' \
     --output target/ort-cpu --conda

Use an actual checksum in ``--origin``. For source builds, replace ``--sdk``
with ``--source /src/onnxruntime`` and add ``--cuda-root``, ``--cudnn-root`` and
``--tensorrt-root``. The Python producer environment must contain the profile's
exact NVIDIA dependencies when creating server wheels. Build Jetson profiles
on the matching board with its SDK.

For CUDA 13.2, the producer reuses ORT's header correction in a private build
directory to handle an `NVIDIA compiler/header issue
<https://github.com/NVIDIA/cccl/issues/8833>`_. Original and corrected header
hashes are recorded in the build report. The SDK and ORT checkout remain
unchanged.

The output contains a private backend wheel, a Python-free native archive, a
Conda recipe and a provenance report with artifact hashes. ``--conda`` builds
the local Conda channel. CUDA and cuDNN remain external; native CUDA 12 archives
also contain TensorRT 10. Packaging does not publish artifacts or replace the
runtime release tag.

Native installation
-------------------

Conda/Pixi uses the same profiles as explicit ``leapp-backend-onnx`` build
variants. Generate a consumer against the producer's local channel:

.. code-block:: bash

   pixi run consumer --onnx-stack cpu --binding none \
     --channel target/ort-cpu/channel --output target/my-app

``--binding none`` installs no Python for a Cargo, CMake or Bazel application.
For Python, omit it. Commit the resulting Pixi lock file. The generated
activation selects ``lib/leapp/native-backends`` and the matching CUDA runtime.

For a standalone native archive, unpack it into your application prefix and
provide the external libraries listed in its report. Set
``LEAPP_NATIVE_BACKENDS`` to that prefix's ``lib/leapp/native-backends``.
Install external libraries into the same prefix's ``lib`` directory, or add
their directories to the system loader's search path.
Cargo uses the existing ``leapp-rt`` dependency without backend Cargo features.
CMake can install an unpacked archive with the C++ runtime by passing
``-DLEAPP_ONNX_SDK=/unpacked/backend``.

Bazel can import the same checksum-pinned archive in ``MODULE.bazel``:

.. code-block:: python

   ort_backend = use_repo_rule("@leapp_rt//:onnx.bzl", "leapp_onnx_backend")
   ort_backend(
       name = "ort_backend",
       urls = ["https://example.org/leapp-rt-onnx-cpu-VERSION-ARCH.tar.gz"],
       sha256 = "ACTUAL_SHA256",
   )

Add ``@ort_backend//:runtime`` to the application's runtime data and resolve its
backend directory through ``runfiles``. NVIDIA dependencies and driver libraries
are deployment dependencies, independent of the LEAPP core build.

Validation
----------

The ORT backend workflow audits native CPU artifacts on both architectures and
builds CUDA providers in pinned SDK images. GPU qualification runs native CUDA
inference and cold/warm TensorRT inference with
``ort.disable_cpu_fallback: "1"``. The latter maps to ORT's
``session.disable_cpu_ep_fallback`` setting and is supported by the native
engine. CPU fallback remains enabled by default.

Before publishing a Jetson or ARM64 GPU profile, repeat these checks on that
target. Include changed inputs, cache reuse, retained outputs and a clean
environment without the private SDK installer. Keep the legacy installer until
replacement paths have passed this hardware qualification.
Release builds require provisioned self-hosted ``gpu`` runners labeled
``cuda12`` or ``cuda13`` for matching hardware, plus ``jetpack6`` and
``jetpack7`` runners. The Jetson jobs build against each runner's installed SDK.
Server SDK builds use native x64/ARM64 ``ort-build`` runners with Docker,
at least 32 CPU cores, 64 GB RAM and 80 GB free disk. They need no GPU.
SDK build directories are isolated and removed after artifacts are uploaded.
