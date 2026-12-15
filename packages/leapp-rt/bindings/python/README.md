# leapp-rt: the LEAPP runtime

[Runtime docs](https://nvidia-isaac.github.io/leapp/runtime/getting_started.html) · [LEAPP exporter](https://pypi.org/project/leapp/) · [GitHub](https://github.com/nvidia-isaac/leapp)

**Run pipelines exported by LEAPP from Python, C++, or Rust, without the training environment.**

**Status:** alpha (0.1). Linux `x86-64` and `aarch64` (glibc 2.28+ for the core; backend requirements vary), CPython 3.11–3.14. ONNX offers separate CUDA 12, CUDA 13 and JetPack profiles.

[LEAPP](https://github.com/nvidia-isaac/leapp) exports the policy code you already run (PyTorch, NumPy, NVIDIA Warp, string, and tokenizer operations) as per-stage models plus a YAML bundle that records how they connect. `leapp-rt` opens that bundle, checks inputs against its tensor contracts, runs each stage on its backend, carries feedback state between calls, and returns outputs through DLPack. Exported Hugging Face tokenizers and Warp kernels run natively, with nothing to build.

## Install

```bash
pip install 'leapp-rt[onnx]'
```

The shared core wheel stays independent of model libraries. Extras install separate backend packages:

| Extra | Runs |
|---|---|
| `onnx` | ONNX models on CPU through private ORT 1.32 |
| `onnx-cuda12` | ONNX with CUDA 12 / TensorRT 10 |
| `onnx-cuda13` (also `onnx-cuda`) | ONNX with CUDA 13 / TensorRT 11 |
| `onnx-jetpack6`, `onnx-jetpack7` | ONNX using the matching JetPack SDK |
| `nativert` | PT2 models (NativeRT with LibTorch) |
| `torchscript` | TorchScript models (LibTorch) |
| `tensorrt` | Prebuilt TensorRT engines |

For TensorRT binary dependencies, use `--extra-index-url https://pypi.nvidia.com`.

Install one ONNX stack per environment. See the [profile requirements](https://nvidia-isaac.github.io/leapp/runtime/onnx_stacks.html) for supported SDKs and hardware qualification. Server TensorRT packages do not establish Jetson compatibility. Warp kernels replay with a matching `warp-lang`. The core alone inspects bundles. `leapp-rt` is also on crates.io, conda-forge (`leapp-rt`, `libleapp-rt`), and the Bazel Central Registry (`leapp_rt`); see [installation](https://nvidia-isaac.github.io/leapp/runtime/installation.html).

## Run a bundle

This runs the bundle from the [LEAPP quick start](https://github.com/nvidia-isaac/leapp#quick-start):

```python
import numpy as np
import lrt

bundle = lrt.Bundle.open("robot_policy/robot_policy.yaml")  # parses the YAML; loads no models
for name, spec in bundle.pipeline_inputs().items():
    print(name, spec.dtype, spec.shape)

session = lrt.Session.open(bundle, lrt.SessionOptions())  # CPU by default
session.warmup()
result = session.run({"control/position": np.zeros(6, np.float32), "control/velocity": np.ones(6, np.float32)})
targets = np.from_dlpack(result["control/targets"])
```

Inputs and outputs use the bundle's `node/port` names. Inputs are borrowed until `run` returns; outputs are shared through DLPack with NumPy, PyTorch, or CuPy. Keep one session per control loop: it owns the pipeline's feedback state.

For GPU execution, open the session with `lrt.SessionOptions(device="cuda:0")` and pass inputs on that device. String inputs are packed first with `lrt.pack_string(bundle, "node/port", text)`.

[Getting started](https://nvidia-isaac.github.io/leapp/runtime/getting_started.html) · [Session options](https://nvidia-isaac.github.io/leapp/runtime/session_options.html) · [Memory and DLPack](https://nvidia-isaac.github.io/leapp/runtime/memory.html) · [C++ and Rust interface](https://nvidia-isaac.github.io/leapp/runtime/interface.html) · [API reference](https://nvidia-isaac.github.io/leapp/api/leapp_rt.html)

## License

Apache-2.0. Wheels and the source distribution include [LICENSE-LEAPP](https://github.com/nvidia-isaac/leapp/blob/main/packages/leapp-rt/bindings/python/LICENSE-LEAPP) and [THIRD-PARTY-NOTICES.txt](https://github.com/nvidia-isaac/leapp/blob/main/packages/leapp-rt/bindings/python/THIRD-PARTY-NOTICES.txt).
