<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# LEAPP: Lightweight Export Annotations for Policy Pipelines

[Full Isaac LEAPP docs](https://nvidia-isaac.github.io/leapp/)

**Export the policy code you already run: preprocessing, model inference, and action processing together.**

**Status:** alpha ([Latest exporter 0.9.1](https://github.com/nvidia-isaac/leapp/releases/tag/v0.9.1), [Latest runtime 0.1.1](https://github.com/nvidia-isaac/leapp/releases/tag/runtime-v0.1.1)). `leapp-rt` targets Linux `x86-64` and `aarch64`; GPU backends need CUDA 13 (JetPack 7 on Jetson Orin and Thor).

Isaac LEAPP is NVIDIA's library for machine learning pipeline export. Mark the inputs and outputs of code you already run; LEAPP traces the PyTorch, NumPy, [NVIDIA Warp](https://nvidia-isaac.github.io/leapp/tensor_libraries/warp.html), string, and tokenizer operations between them, exports each stage with PyTorch's own exporters (`torch.onnx.export`, `torch.export`, ExecuTorch), validates against your Python outputs, and writes a bundle that **`leapp-rt`** runs from Python, C++, or Rust.

If your pipeline fits in one exportable PyTorch module and you write your own deployment, call the exporter directly. LEAPP is for processing spread across NumPy, strings, tokenizers, Warp kernels, and helper functions: it captures the supported operations in that code where they already run, with no wrapper module or environment interface, instead of a C++ port that can drift from training. Used by projects such as [Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/source/policy_deployment/05_leapp/exporting_policies_with_leapp.html), [Isaac ROS Deploy](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_deploy/index.html), and [WBC-AGILE](https://github.com/nvidia-isaac/WBC-AGILE).

**Capture scope.** LEAPP records the executed tensor path: data-dependent branches keep their traced outcome, shapes are fixed unless declared with [`leapp.Axis`](https://nvidia-isaac.github.io/leapp/semantics/variable_sizes.html) (not for Warp, feedback, or NumPy shape reads), and scalar extraction (`.item()`, NumPy indexing down to a scalar) can freeze values without a warning. `compile_graph` checks each exported node against up to five captured samples (`max_cached_io`) and raises on a mismatch, so capture representative inputs and test on the target. See the [PyTorch](https://nvidia-isaac.github.io/leapp/tensor_libraries/torch_limitations.html) and [NumPy](https://nvidia-isaac.github.io/leapp/tensor_libraries/limitations.html) limitations.

| Model | Runs in |
|---|---|
| ONNX | `leapp-rt` (ONNX Runtime on CPU or CUDA, optional TensorRT); plain ONNX Runtime if no LEAPP custom operators |
| PT2 | `leapp-rt` (NativeRT with LibTorch) |
| ExecuTorch `.pte` | ExecuTorch runtime, not `leapp-rt` |
| TorchScript (deprecated in PyTorch) | `leapp-rt` (LibTorch) |
| Prebuilt TensorRT engine ([bring your own](https://nvidia-isaac.github.io/leapp/guides/export.html#bringing-your-own-model)) | `leapp-rt` |

Warp kernels (with their compiled modules) and tokenizers (run on the CPU) become operators inside ONNX and PT2 models.

## Quick start

```bash
pip install leapp 'leapp-rt[onnx]'  # Python 3.11+, PyTorch 2.7+ (2.15 for leapp[executorch])
```

Export NumPy preprocessing, a PyTorch policy, and action clipping as one ONNX model; `export_with` picks each node's backend:

```python
import numpy as np
import torch
import leapp
from leapp import annotate

def make_observation(position, velocity):
    return np.concatenate([np.clip(position, -1.0, 1.0), velocity * 0.1])

policy = torch.nn.Sequential(torch.nn.Linear(12, 32), torch.nn.Tanh(), torch.nn.Linear(32, 6)).eval()

leapp.start(name="robot_policy")
for _ in range(3):  # each iteration becomes a validation sample
    position, velocity = annotate.input_tensors("control", {
        "position": np.random.randn(6).astype(np.float32),
        "velocity": np.random.randn(6).astype(np.float32),
    })
    with torch.no_grad():
        observation = torch.from_numpy(make_observation(position, velocity))
        targets = torch.clamp(policy(observation) * 0.25, -1.0, 1.0)
    annotate.output_tensors("control", {"targets": targets}, export_with="onnx")

leapp.stop()
leapp.compile_graph()  # export, then validate against the 3 samples
```

Writes `robot_policy/control.onnx`, `robot_policy/robot_policy.yaml`, a graph PNG, and `log.txt` with the validation results.

## Text and tokenizers

Hugging Face fast tokenizer calls become a native operator inside the model, after [supported string operations](https://nvidia-isaac.github.io/leapp/guides/string_tracing.html); one string per call (no pairs or offsets). Needs `transformers>=4.57,<6`, `tokenizers>=0.22,<0.24`, and, for export-time validation, a one-time `leapp-build-operators tokenizer` (Rust 1.88+, C++20); `leapp-rt` already includes it.

```python
import leapp
from leapp import annotate
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
leapp.start("instructions")
for instruction in ("Pick up the red cup!", "  Open the DRAWER "):
    text = annotate.input_tensors("tokenize", leapp.string("instruction", instruction, max_bytes=256))
    ids = tokenizer(text.strip().lower(), return_tensors="pt")["input_ids"]
    tokens = leapp.Axis(size=(1, 64))  # token count varies with the text
    annotate.output_tensors("tokenize", [leapp.TensorSemantics("input_ids", ids, axes=[None, tokens])], export_with="onnx")
leapp.stop()
leapp.compile_graph()
```

## Deploy with leapp-rt

```python
import numpy as np
import lrt

bundle = lrt.Bundle.open("robot_policy/robot_policy.yaml")
session = lrt.Session.open(bundle, lrt.SessionOptions())  # CPU by default
result = session.run({"control/position": np.zeros(6, np.float32), "control/velocity": np.ones(6, np.float32)})
targets = np.from_dlpack(result["control/targets"])
```

For the tokenizer bundle, pack text with `lrt.pack_string(lrt.Bundle.open("instructions/instructions.yaml"), "tokenize/instruction", text)`. For CUDA, C++ (`lrt::runtime`), Rust (`lrt`), conda-forge, and Bazel, see the [runtime docs](https://nvidia-isaac.github.io/leapp/runtime/getting_started.html).

[Getting started](https://nvidia-isaac.github.io/leapp/getting_started.html) · [Annotation patterns](https://nvidia-isaac.github.io/leapp/guides/nodes.html) · [Export options](https://nvidia-isaac.github.io/leapp/guides/export.html) · [FunctionPatch](https://nvidia-isaac.github.io/leapp/guides/patching.html) · [Semantic metadata](https://nvidia-isaac.github.io/leapp/semantics/usage.html) · [Stateful example](examples/stateful_gru_export.py) · [API reference](https://nvidia-isaac.github.io/leapp/api/index.html)

## License

Copyright (c) 2026, NVIDIA Corporation & affiliates. Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [thirdparty.txt](thirdparty.txt).

Runtime distributions include copies of the Apache-2.0 license so each package
contains the full license text:

- The Rust runtime under `packages/leapp-rt/` includes
  [LICENSE](packages/leapp-rt/LICENSE) in its crates.io source package.
- The Python binding under `packages/leapp-rt/bindings/python/` includes
  [LICENSE-LEAPP](packages/leapp-rt/bindings/python/LICENSE-LEAPP) in its source
  distribution and wheels.

These package copies reproduce the root license. Runtime third-party licenses
and attributions are collected in
[THIRD-PARTY-NOTICES.txt](packages/leapp-rt/bindings/python/THIRD-PARTY-NOTICES.txt).
Vendored code retains its original license terms and notices.
