# leapp-rt: the LEAPP runtime

[Documentation](https://nvidia-isaac.github.io/leapp/runtime/getting_started.html) · [Rust API](https://docs.rs/leapp-rt) · [LEAPP exporter](https://pypi.org/project/leapp/) · [GitHub](https://github.com/nvidia-isaac/leapp)

**Run robot policy pipelines exported by LEAPP directly from Rust, without Python or the training environment.**

[LEAPP](https://github.com/nvidia-isaac/leapp) exports existing Python pipelines containing PyTorch, NumPy, NVIDIA Warp, string and tokenizer operations into deployable models and a YAML bundle describing how they connect.

`leapp-rt` loads that bundle and executes the complete pipeline, including preprocessing, model inference, postprocessing and feedback state.

- Supports ONNX Runtime, TensorRT, TorchScript and NativeRT.
- Runs on CPU and NVIDIA GPUs, with CUDA stream and CUDA Graph support.
- Maintains feedback state across inference calls.
- Supports tensor interoperability through DLPack.

## Installation

```bash
cargo add leapp-rt@0.1
```

The Cargo package is `leapp-rt`. Import it in Rust as `lrt`.

Model libraries are loaded dynamically. Install only the backends your pipeline uses.

See the [installation guide](https://nvidia-isaac.github.io/leapp/runtime/installation.html) for build requirements, backend installation and GPU configuration.

## Quick start

This example runs the ONNX pipeline exported by the [LEAPP quick start](https://github.com/nvidia-isaac/leapp#quick-start).

```text
robot_policy/
├── robot_policy.yaml
└── control.onnx
```

```rust
use std::collections::HashMap;

use lrt::dlpack::BorrowedTensor;
use lrt::{Bundle, Session, SessionOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Load the exported pipeline.
    let bundle = Bundle::open("robot_policy/robot_policy.yaml")?;

    // Create an inference session.
    let mut session = Session::open(&bundle, SessionOptions::default())?;
    session.warmup()?;

    // Prepare observations.
    let position = [0.0_f32; 6];
    let velocity = [1.0_f32; 6];

    let inputs = HashMap::from([
        ("control/position", BorrowedTensor::cpu(&position, &[6])?),
        ("control/velocity", BorrowedTensor::cpu(&velocity, &[6])?),
    ]);

    // Execute the pipeline.
    let result = session.run(&inputs)?;

    // Read the action targets.
    let targets = result
        .get("control/targets")
        .ok_or("missing control/targets")?;

    println!("{:?}", targets.to_cpu_vec::<f32>()?);

    Ok(())
}
```

```bash
cargo run --release
```

Inputs and outputs use the bundle's `node/port` names. Input buffers are borrowed until `run` returns.

Create a session once and reuse it across control-loop iterations. The session maintains feedback state between calls. Use `session.reset()` to reset that state between episodes.

## Documentation

- [Getting started](https://nvidia-isaac.github.io/leapp/runtime/getting_started.html)
- [Installation and model backends](https://nvidia-isaac.github.io/leapp/runtime/installation.html)
- [Session options](https://nvidia-isaac.github.io/leapp/runtime/session_options.html)
- [Memory and DLPack](https://nvidia-isaac.github.io/leapp/runtime/memory.html)
- [Rust API reference](https://docs.rs/leapp-rt)

## License

[Apache-2.0](https://github.com/nvidia-isaac/leapp/blob/main/LICENSE).
