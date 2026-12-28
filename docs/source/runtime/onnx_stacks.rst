.. _runtime-onnx-archives:

Native ONNX Runtime archives
============================

Use this archive to run an ONNX model with the **TensorRT 11 execution
provider** on CUDA 13. It contains ONNX Runtime 1.30.0 and the matching
shared, CUDA and TensorRT providers from Triton 26.09. The native C++ and
Rust runtimes can load these libraries without installing Python, Docker
or Triton Server. Keep the four libraries together. Replacing only the
TensorRT provider in another ONNX Runtime installation can break loading.

Choose a Linux archive matching the deployment machine (``x86_64`` or
``aarch64``). The libraries require glibc 2.38 or newer and a C++ runtime
providing ``GLIBCXX_3.4.31``. The machine must also provide a compatible GPU
driver, CUDA 13 including cuBLAS, cuDNN 9 and TensorRT with its plugins and
ONNX parser. The provider was built against TensorRT 11.3. Use a compatible
TensorRT 11 runtime. On JetPack 7.2.2, use the
`TensorRT 11.4.1 libraries for Jetson <https://docs.nvidia.com/deeplearning/tensorrt/latest/api/migration/tensorrt-10x-to-11x-jetson.html>`_.
An ARM64 archive alone does not establish compatibility with a given JetPack
release. Validate inference on the target device.

Installation
------------

Download ``leapp-rt-onnx-cuda13-VERSION-ARCH.tar.gz`` and ``SHA256SUMS``
from the same ``runtime-vVERSION`` GitHub release. From the download directory,
set ``version`` to the runtime version and run the following commands.

.. code-block:: bash

   archive="leapp-rt-onnx-cuda13-${version:?Set the runtime version}-$(uname -m).tar.gz"
   awk -v file="$archive" '$2 == file' SHA256SUMS | sha256sum --check - &&
     mkdir "$PWD/ort" &&
     tar -xzf "$archive" -C "$PWD/ort" &&
     export ORT_DYLIB_PATH="$PWD/ort/lib/leapp/native-backends/onnxruntime/libonnxruntime.so"

Set the variable before opening the first LEAPP session. The same override
works with the Python binding. Installing ``leapp-rt[onnx-cuda13]`` alone
selects the upstream GPU wheel. It does not install this archive.

Ensure NVIDIA libraries are visible to the system loader. If they are in a
private prefix, set ``CUDA_ROOT`` to the CUDA installation and add the library
directories to ``LD_LIBRARY_PATH`` before starting the application.
Select the native engine, a CUDA device and
``ort.execution_provider=tensorrt`` in :ref:`runtime-node-options`.
The default provider on GPU remains CUDA. TensorRT 11 uses the model's
tensor types to determine precision and ignores ``trt_fp16_enable``.
The direct ``trt`` backend for
serialized engines is independent of this setup.

Bazel
-----

With the matching ``leapp_rt`` module, pin the target archive in
``MODULE.bazel``. Replace the URL and checksum with values from that release.

.. code-block:: python

   ort_backend = use_repo_rule("@leapp_rt//:onnx.bzl", "leapp_onnx_backend")
   ort_backend(
       name = "ort_cuda13",
       urls = ["https://github.com/nvidia-isaac/leapp/releases/download/runtime-vVERSION/leapp-rt-onnx-cuda13-VERSION-ARCH.tar.gz"],
       sha256 = "SHA256_FROM_RELEASE",
   )

Include ``@ort_cuda13//:runtime`` in your binary's ``data`` or deployment
package. Preserve the directory structure and license files. Resolve
``ORT_DYLIB_PATH`` against that deployment directory or the Bazel ``runfiles`` tree.
