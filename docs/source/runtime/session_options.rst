Session Options
===============

Set options when opening the session. Peers created by ``new_session`` inherit
those options; sessions that replay ONNX nodes as CUDA graphs require an
independent session instead of a peer. Per-call output buffers are configured on the run operation.
Defaults use CPU execution, preserve each output's backend storage location, and
use internally managed CUDA streams when needed. On CUDA, ONNX nodes use the CUDA provider by
default. Select the TensorRT provider explicitly to build and cache engines. See :ref:`runtime-node-options`.

Placement and execution options
-------------------------------

.. list-table::
   :header-rows: 1
   :widths: 23 29 48

   * - Setting
     - Python / C++ / Rust
     - Behavior and optimization impact
   * - Execution device
     - ``device`` / ``device`` plus ``device_id`` / ``device``
     - CPU by default. CUDA moves model execution and private state to a GPU;
       supply inputs on that device for direct binding.
   * - Default output location
     - ``output_device`` / ``output_location`` / ``output_placement.default_location``
     - Unset by default, preserving backend storage without an output device
       transfer. CUDA outputs stay on CUDA; CPU fallback and constant outputs
       can remain on CPU. An explicit location requests a transfer. Pinned host
       placement can help subsequent transfers, with CUDA and page-locked
       allocation costs.
   * - Per-output location
     - ``output_overrides`` / ``output_overrides`` / ``output_placement.overrides``
     - Empty by default. Keys are qualified public output names; each value
       overrides the default location. An unset value preserves backend placement
       for that output even when the default requests a transfer. Unknown names
       fail session construction. Native caller-supplied buffers must match the execution device.
   * - Default node options
     - ``options`` in all languages
     - Empty by default. String options for every node; each node takes the
       keys its backend defines. See :ref:`runtime-node-options`.
   * - Node options
     - ``node_options`` in all languages
     - Empty by default. Maps node names to string options interpreted by each
       node's backend, replacing default node options with the same key; see
       :ref:`runtime-node-options`. ONNX nodes can select TensorRT or configure either
       provider.
   * - CUDA graph replay
     - ``cuda_graph_replay`` in all languages
     - Empty by default. Selects node names whose backend replays a captured
       CUDA graph. Requires fixed CUDA bindings and caller-owned public outputs;
       see :ref:`runtime-cuda-graph-replay`.
   * - Caller-owned CUDA streams
     - ``cuda_streams`` in all languages
     - Maps CUDA device IDs to :ref:`caller-owned streams <runtime-cuda-streams>`
       for native execution and transfers. Missing device entries use internal streams.

Use ``None`` in Python, ``std::nullopt`` in C++, or ``None`` in Rust to leave the
default or a per-output location unset. Rust wraps explicit locations in
``Some(...)``. Keeping backend placement avoids a device transfer; copies for
independent ownership and feedback isolation can still be needed.

This example runs ``control`` on GPU 0 and returns its six joint targets to the
CPU. Inputs must be CUDA tensors on GPU 0; use CPU options for the NumPy and
CPU-buffer examples in :doc:`getting_started`.

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         options = lrt.SessionOptions(
             device="cuda:0",
             output_device="cuda:0",
             output_overrides={"control/joint_targets": "cpu"},
         )

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         lrt::SessionOptions options;
         options.device = lrt::ExecutionDevice::kCuda;
         options.device_id = 0;
         options.output_location = lrt::MemoryLocation{lrt::MemoryType::kCuda, 0};
         options.output_overrides["control/joint_targets"] =
             lrt::MemoryLocation{lrt::MemoryType::kCpu, 0};

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         use lrt::{ExecutionDevice, MemoryLocation, OutputPlacement, SessionOptions};
         use std::collections::HashMap;

         let options = SessionOptions {
             device: ExecutionDevice::Cuda { device_id: 0 },
             output_placement: OutputPlacement {
                 default_location: Some(MemoryLocation::Cuda { device_id: 0 }),
                 overrides: HashMap::from([
                     ("control/joint_targets".into(), Some(MemoryLocation::Cpu)),
                 ]),
             },
             ..Default::default()
         };


.. _runtime-node-options:

Node options
------------

Set ``SessionOptions.node_options`` to a map from node names to string-valued
options interpreted by each node's backend; nodes without an entry use the
default options described below and their backend's defaults. Each backend
defines its accepted keys. Namespaces such as ``ort.tensorrt`` group related
settings. Unknown nodes, keys, and namespaces are rejected when the session
opens. ONNX is currently the only backend that accepts options.

ONNX nodes support the following options. The execution provider settings require CUDA.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - Behavior
   * - ``ort.execution_provider``
     - ``cuda`` (default) or ``tensorrt``. TensorRT requires the
       :ref:`TensorRT setup <onnx-tensorrt-provider>` and falls back to the CUDA
       provider for operations it does not run.
   * - ``ort.intra_threads``
     - Number of threads ONNX Runtime uses within an operator. Set a positive
       integer up to 2,147,483,647. If omitted, ONNX Runtime chooses the thread
       count. Supported by the native runtime on CPU and CUDA.
   * - ``ort.graph_optimization_level``
     - Graph optimization level for the native ONNX Runtime session on CPU or
       CUDA. Use ``0`` for disabled, ``1`` for basic (default), ``2`` for extended,
       ``3`` for layout, or ``99`` for all optimizations.
   * - ``ort.tensorrt.<option>``
     - ONNX Runtime TensorRT provider option, such as ``trt_fp16_enable``,
       forwarded unchanged. Set ``ort.execution_provider`` to ``tensorrt`` for the
       node, or in ``SessionOptions.options`` for session-wide TensorRT settings.
       It overrides the engine cache defaults below.
   * - ``ort.cuda.<option>``
     - ONNX Runtime CUDA provider option, forwarded unchanged. It also applies
       when the CUDA provider is TensorRT's fallback. LEAPP sets ``use_tf32=0``
       by default. Set ``ort.cuda.use_tf32`` to ``1`` to allow TF32.

Within the provider namespaces, ``device_id``, ``user_compute_stream``, and
``has_user_compute_stream`` are controlled by session options, and
``trt_cuda_graph_enable`` and ``enable_cuda_graph`` by
:ref:`cuda_graph_replay <runtime-cuda-graph-replay>`; setting them is rejected.
Keys and values must not contain NUL.

``SessionOptions.options`` sets defaults for every node in the same form. Each
node takes the keys its backend defines, and its ``node_options`` entry replaces
keys with the same name. A node that selects the CUDA provider itself skips
inherited ``ort.tensorrt.`` options. Default options follow the same device and
engine rules as node options, and a key that no backend defines is rejected even
when the bundle has no node that uses it.

This example keeps every ONNX node on the CUDA provider except ``control``:

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         options = lrt.SessionOptions(
             device="cuda:0",
             options={"ort.execution_provider": "cuda"},
             node_options={"control": {"ort.execution_provider": "tensorrt"}},
         )

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         lrt::SessionOptions options;
         options.device = lrt::ExecutionDevice::kCuda;
         options.device_id = 0;
         options.options["ort.execution_provider"] = "cuda";
         options.node_options["control"]["ort.execution_provider"] = "tensorrt";

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         use std::collections::HashMap;

         let options = lrt::SessionOptions {
             device: lrt::ExecutionDevice::Cuda { device_id: 0 },
             options: HashMap::from([("ort.execution_provider".into(), "cuda".into())]),
             node_options: HashMap::from([(
                 "control".into(),
                 HashMap::from([("ort.execution_provider".into(), "tensorrt".into())]),
             )]),
             ..Default::default()
         };

Use the documentation matching your installed ONNX Runtime and TensorRT versions:

* `ONNX Runtime TensorRT provider reference
  <https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html#execution-provider-options>`_
  and `CUDA provider reference
  <https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html>`_
  for option names, accepted values, defaults, and compatibility requirements.
* `NVIDIA TensorRT documentation
  <https://docs.nvidia.com/deeplearning/tensorrt/latest/>`_
  for TensorRT installation, supported hardware, and performance guidance.
  Select the documentation for your installed version.

For mixed precision with TensorRT 11, prepare the ONNX model using ModelOpt
AutoCast before deployment, as described in the
`TensorRT mixed-precision migration guide
<https://docs.nvidia.com/deeplearning/tensorrt/latest/api/migration/tensorrt-10x-to-11x-python-api-patterns.html#migrating-from-weak-typing-to-strong-typing>`_.
Precision is encoded in the model rather than selected by a session provider
option. Use a compatible ONNX Runtime and TensorRT combination.

.. _runtime-tensorrt-engine-cache:

TensorRT engine cache
~~~~~~~~~~~~~~~~~~~~~

Building a TensorRT engine can take minutes, so by default the runtime caches
engines in a ``leapp-cache`` folder beside the bundle YAML:

.. code-block:: text

   my_bundle/
     pipeline.yaml
     control.onnx
     leapp-cache/
       README.txt
       control/              one folder per ONNX node
         tensorrt/
           MODEL.txt         the model these engines were built from
           *.engine
           *.profile

The next session rebuilds engines after you delete ``leapp-cache`` or a node's
cache folder. Clear it after changing GPU, TensorRT options, TensorRT or ONNX
Runtime versions, or after a failed build. Runtime 0.1.0 tracks the names,
sizes and modification times of files beside the ONNX model. Replacing nested
external weights or preserving file sizes and times can leave stale engines.
Clear the cache after replacing the model or its weights in those cases.
Leave ``leapp-cache`` out of copies and version control.

If the folder can't be created, for example in a read-only bundle, the session
doesn't open. ``ort.tensorrt.trt_engine_cache_path`` selects another folder,
which the runtime never clears, and ``ort.tensorrt.trt_engine_cache_enable``
set to ``0`` turns caching off. Set in ``options``, they apply to every
TensorRT node; ONNX Runtime names engines after the model file and tensor
names, so nodes whose model files share a name need their own folders.

These snippets move the getting-started node's cache to an application folder:

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         options = lrt.SessionOptions(
             device="cuda:0",
             node_options={"control": {
                 "ort.execution_provider": "tensorrt",
                 "ort.tensorrt.trt_engine_cache_path": "/var/cache/my-app/control",
             }},
         )

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         lrt::SessionOptions options;
         options.device = lrt::ExecutionDevice::kCuda;
         options.device_id = 0;
         options.node_options["control"] = {
             {"ort.execution_provider", "tensorrt"},
             {"ort.tensorrt.trt_engine_cache_path", "/var/cache/my-app/control"},
         };

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         let options = lrt::SessionOptions {
             device: lrt::ExecutionDevice::Cuda { device_id: 0 },
             node_options: std::collections::HashMap::from([
                 ("control".into(), std::collections::HashMap::from([
                     ("ort.execution_provider".into(), "tensorrt".into()),
                     ("ort.tensorrt.trt_engine_cache_path".into(), "/var/cache/my-app/control".into()),
                 ])),
             ]),
             ..Default::default()
         };

Optimization profiles
~~~~~~~~~~~~~~~~~~~~~

TensorRT builds each engine for an optimization profile: MIN, OPT and MAX values
for every dynamic dimension and shape input (an integer input whose values set
other tensors' shapes). Set it with ``ort.tensorrt.trt_profile_min_shapes``,
``ort.tensorrt.trt_profile_opt_shapes`` and
``ort.tensorrt.trt_profile_max_shapes``, giving dimensions for ordinary inputs
and values for shape inputs. Use the ONNX model's local input names, as in
``data:12,grid:1x2x6``. Omit the bundle's ``node/`` prefix.

Otherwise ONNX Runtime builds the engine on the first run and rebuilds it when
an input falls outside the range seen so far. It widens each dimension and
value separately, so the profile can combine values that never occurred
together, and the rebuild fails with
``kOPT values for profile 0 violate shape constraints`` when that combination
isn't a valid input. For example, grids ``1x2x6`` (12 data elements), ``1x3x8``
(24) and ``1x4x4`` (16) widen the grid's MAX to ``1x4x8`` while the data's MAX
stays 24.

Set a profile when inputs can change in different directions or rebuilding
during inference is too slow. Make MIN and MAX valid inputs and keep inputs
within them. ONNX Runtime 1.24.4 swaps OPT and MAX for int64 shape inputs with
TensorRT newer than 10.10. Use the same OPT and MAX values on affected
versions. A separate native workaround, tested with TensorRT 10.16.1,
flattens fixed, nonempty integer inputs of rank two or higher for the provider.

.. _runtime-native-tensorrt:

TensorRT engine nodes
---------------------

Bundle nodes with backend ``trt`` run a serialized TensorRT engine (``.plan``
or ``.engine``) directly with TensorRT, without ONNX Runtime. They use the
``tensorrt`` backend plugin from the backends directory and require CUDA
execution. Build each engine with the TensorRT version that the
runtime loads, on a compatible GPU. ``trt`` nodes accept no
:ref:`node options <runtime-node-options>` and support
:ref:`CUDA graph replay <runtime-cuda-graph-replay>`.

When the session opens, the runtime checks that the engine's inputs and
outputs match the node's declared ports by name, direction, dtype and rank, and
that fixed dimensions agree. Build the engine with linear, device-resident
inputs and outputs. The plugin rejects host tensors and non-linear I/O formats at session open.

* Execution uses the engine's first optimization profile. Inputs outside its
  shape ranges fail that call.
* Engines with shape inputs (integer inputs whose values set other tensors'
  shapes) are rejected. Outputs whose shape depends on input values, such as
  ``NonZero`` results, fail the call.
* TensorRT's standard plugins are registered when the backend loads. Engines
  that require an output to share writable storage with an input, such as an
  in-place ``KVCacheUpdate`` layer, are rejected when the session opens.
* Each peer from ``new_session()`` has its own execution context and shares the
  loaded engine.

.. _runtime-cuda-graph-replay:

CUDA graph replay
-----------------

CUDA graph replay reduces repeated launch work for selected nodes. Enable it
with ``cuda_graph_replay`` using node names, not qualified port names. Two
backends support replay:

* ONNX nodes, through the default CUDA provider or through TensorRT when the
  node's ``ort.execution_provider`` option is ``tensorrt``.
* :ref:`TensorRT engine <runtime-native-tensorrt>` (``trt``) nodes.

An unknown node, another backend, CPU execution, or the Triton engine is
rejected when the session opens. Replay is off unless explicitly requested.

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         options = lrt.SessionOptions(
             device="cuda:0",
             output_device="cuda:0",
             cuda_graph_replay={"control"},
         )

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         lrt::SessionOptions options;
         options.device = lrt::ExecutionDevice::kCuda;
         options.device_id = 0;
         options.output_location = lrt::MemoryLocation{lrt::MemoryType::kCuda, 0};
         options.cuda_graph_replay = {"control"};

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         let options = lrt::SessionOptions {
             device: lrt::ExecutionDevice::Cuda { device_id: 0 },
             output_placement: lrt::OutputPlacement {
                 default_location: Some(lrt::MemoryLocation::Cuda { device_id: 0 }),
                 ..Default::default()
             },
             cuda_graph_replay: std::collections::HashSet::from(["control".into()]),
             ..Default::default()
         };

The configuration above selects replay; executing it requires the following
buffer and model contracts. Ordinary calls retain their existing flexibility
when replay is disabled.

* **Fixed bindings:** Use fixed, nonempty tensor shapes and 256-byte-aligned CUDA
  buffers. Keep bound input and output allocations alive at the same addresses
  until close. Values may change in place, but host-side shape/control values
  must remain fixed. Address changes are rejected before execution; the runtime
  adds no public I/O staging copies to stabilize them.
* **Output buffers:** Supply every public output of an enabled node using Python
  ``run(inputs, outputs=...)``, C++ ``Run(inputs, &result, outputs)``, or Rust
  ``run_into``. Omitted outputs from other nodes retain normal allocation rules.
  Private intermediate and fixed-shape feedback bindings stay in their prepared
  buffers; feedback retains its existing copies.
* **ONNX capture:** ONNX Runtime captures on the first call. Perform initial
  captures serially, with no concurrent CUDA work on other host threads. All
  operations must run on the selected GPU provider; fallback regions and control
  flow are unsupported. Select the CUDA provider for a node when TensorRT can't
  run all of its operations. Disable replay for constant or input-forwarding
  outputs whose destination writes ONNX Runtime may skip.
* **TensorRT engine capture:** On the first call, each session waits for any
  caller-supplied stream, then runs and captures the node on a private stream.
  Later calls launch the graph on the configured execution stream. The private
  stream inherits the caller's priority and CUDA green context, if any.
  For green contexts, use a plugin and TensorRT runtime built with CUDA 13
  or newer, a compatible driver and a TensorRT version supporting green
  contexts. Build the engine with a profiling stream matching the target
  partition. Keep the original green context alive until the session and
  all peers close. A different context with identical resources cannot
  replace it. If the driver supports green contexts but the query API is
  unavailable, the plugin runs eagerly on the supplied stream.
  If a green context is detected but creating a matching stream is
  unsupported, session creation fails. Disable replay for that node or
  upgrade the plugin and driver.
* **Session lifecycle:** ``new_session`` is unavailable when an ONNX node replays;
  open an independent session instead. Peers of sessions that replay only
  ``trt`` nodes capture their own graphs. ``reset`` restores feedback without
  discarding capture or relaxing the binding requirements. ``warmup`` is
  unavailable because the first call with caller buffers performs the capture.
  After a replay backend error, close and reopen the session before retrying.

.. _caller-owned-cuda-streams-rust:
.. _runtime-cuda-streams:

Caller-owned CUDA streams
-------------------------

For native execution, set the stream for device 0 in ``SessionOptions.cuda_streams``:

* **Python:** ``lrt.SessionOptions(device="cuda:0", cuda_streams={0: stream})`` accepts
  a CUDA Stream Protocol object, such as a CuPy or PyTorch stream. The session
  and its peers retain the stream object.
* **C++:** ``options.cuda_streams[0] = stream;`` borrows a ``cudaStream_t`` or ``CUstream``.
* **Rust:** ``options.cuda_streams.insert(0, unsafe { lrt::CudaStream::from_raw(raw_stream) });``

Keep each stream's primary context and any associated green context alive
until the session and every peer close.
C++ and Rust callers also keep the borrowed stream alive for that lifetime.
Initialization validates that the stream belongs to the selected device.

Null and ``cudaStreamLegacy`` select the legacy default stream.
``cudaStreamPerThread`` is unsupported because sessions may move between threads.
By default inputs must be ready and runs complete before return. See
:ref:`runtime-enqueue` for the native TensorRT exception. Peers inherit
supplied streams and their ordering, which can limit overlap; backends may use
auxiliary streams with synchronization.
