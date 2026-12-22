Session
========

A session loads the bundle's models and owns its feedback and default-input
state. Open it once and run it repeatedly. By default, inference, required
transfers and output writes finish before return. C++ and Rust callers can
opt into :ref:`runtime-enqueue` for native TensorRT.

Lifecycle
---------

.. list-table::
   :header-rows: 1

   * - Operation
     - Python
     - C++
     - Rust
   * - Load models and capture initial state
     - ``Session.open(bundle, options)``
     - ``Session::Open(bundle, options, &session)``
     - ``Session::open(&bundle, options)``
   * - Run with allocated results
     - ``session.run(inputs)``
     - ``session.Run(inputs, &result)``
     - ``session.run(&inputs)``
   * - Run into caller buffers
     - ``session.run(inputs, outputs=buffers)``
     - ``session.Run(inputs, &result, buffers)``
     - ``session.run_into(&inputs, &mut buffers)``
   * - Run once on synthetic inputs, keeping feedback
     - ``session.warmup()``
     - ``session.Warmup()``
     - ``session.warmup()``
   * - Restore captured initial state
     - ``session.reset()``
     - ``session.Reset()``
     - ``session.reset()``
   * - Set the feedback value the next run reads
     - ``session.set_feedback(name, value)``
     - ``session.SetFeedback(name, value)``
     - ``session.set_feedback(name, value)``
   * - Create a session with fresh state
     - ``session.new_session()``
     - ``session.NewSession(&peer)``
     - ``session.new_session()``
   * - Release this session
     - ``session.close()``
     - ``session.Close()``
     - ``session.close()``
   * - Inspect the retained bundle
     - ``session.bundle()``
     - ``session.bundle()``
     - ``session.bundle()``

The retained bundle is available through ``session.bundle()`` even after closing
the session.

* **Python:** Use ``with Session.open(...) as session`` for automatic closure.
  Operations on one session serialize; loading, execution, warmup, reset, feedback
  updates, and close release the GIL.
* **C++:** ``Open`` and ``NewSession`` require empty destinations; assign a default
  instance to reuse a handle. Sessions are movable and noncopyable, and
  operations on one session serialize.
* **Rust:** Execution borrows the session mutably.

Input contract
--------------

Supply every declared public input using its qualified ``node/port`` name.
Dictionary order does not affect routing. The runtime handles internal
connections and feedback; supply only public input ports.

* **Shape and layout:** Match each port's dtype and shape, resolving dynamic
  dimensions consistently with the model. Inputs must be contiguous and use
  supported native-endian numeric dtypes. Byte offsets are honored.
* **Lifetime:** Keep input storage, descriptors, shape/stride arrays, and producer
  owners alive for the entire call. Do not modify or resize storage during it.
  With :ref:`runtime-cuda-graph-replay`, retain the bound allocations until close
  and update values in place between calls.
* **Device and conversions:** Direct binding requires inputs on the execution
  device. Some prepared operations can stage inputs internally. Output
  placement applies only to outputs. Perform contiguous copies,
  dtype conversions, and transfers explicitly in the producing library.
* **Python protocol:** Inputs implement ``__dlpack__`` and ``__dlpack_device__``,
  including NumPy, PyTorch, CuPy, and returned outputs. Read-only inputs are
  accepted if the producer can export them; export errors propagate. The
  protocol supports legacy and DLPack 1.0 versioned capsules.
* **Python CUDA synchronization:** Producers hand work to a runtime-owned stream
  per device. After batch import, each participating stream is synchronized
  once. Leases stay alive through all waits, including failure cleanup.
* **C++ and Rust raw DLPack:** For synchronous runs, finish producer work before the call, including
  work on nondefault CUDA streams. The caller guarantees sufficient storage;
  the descriptor cannot establish allocation bounds.

LEAPP describes a bounded variable dimension with ``-1`` in ``shape`` and a
size range in the matching ``axes[i].size``. Each range applies to that
dimension of that port. Bounds are inclusive, and the optional step is measured
from the minimum. For example, ``[3, 12, 2]`` permits 3, 5, 7, 9, and 11.
The runtime checks each port's rank, dtype, fixed dimensions, bounds, and step.
It rejects a connection at bundle load if the consumer cannot accept every size
the producer allows. A feedback edge with a declared size range on either
endpoint fails at bundle open, even when both ranges match. This restriction
applies to declared size ranges. Legacy ``-1`` dimensions without bounds
have no range to validate. Supplied output buffers must match the actual result shape
for that invocation. See :ref:`config-variable-dimensions` for the YAML format
and version requirement.

Allocated outputs
-----------------

Ordinary runs allocate fresh storage for each public output, in declaration
order. Repeated declarations share one named entry.

* **Lifetime:** Results own their allocations and metadata independently of the
  session. They survive later calls, reset, and closure.
* **Shared storage:** Exporting a result multiple times can share its allocation.
  Keep each consumer owner alive until all uses finish, including CUDA work.
* **Placement:** Outputs keep their backend storage location by default. Request
  transfers with the construction-time options in :doc:`session_options`.
* **Feedback isolation:** Outputs used as feedback are copied to their selected
  public location before publication; the default preserves backend placement.
  Mutating a public output cannot change private feedback or the reset snapshot.

These snippets use the bundle and input tensors from :doc:`getting_started`;
see :doc:`memory` for allocating inputs and reading returned tensors.

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         # Session: load the models with default CPU execution options.
         session = lrt.Session.open(bundle, lrt.SessionOptions())

         # Execution: borrow the input arrays until this call returns.
         result = session.run(inputs)

         # Optional cleanup: close explicitly to release session resources now.
         session.close()
         # result retains its output allocations after session closure.

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         // Session: load the models with default CPU execution options.
         lrt::Session session;
         auto status = lrt::Session::Open(bundle, lrt::SessionOptions{}, &session);
         if (!status.ok()) return 1;

         // Execution: pass named inputs and let the runtime allocate outputs.
         lrt::RunResult result;
         status = session.Run({{"control/joint_pos", &p}, {"control/joint_vel", &v},
                               {"control/orientation", &q}, {"control/cmd_vel", &c}},
                              &result);
         if (!status.ok()) return 1;

         // Cleanup: the session releases its resources when it leaves scope.
         // result owns its output allocations independently of the session.

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         // Session: load the models with default CPU execution options.
         let mut session = lrt::Session::open(&bundle, lrt::SessionOptions::default())?;

         // Execution: borrow the input tensors until this call returns.
         let result = session.run(&inputs)?;

         // Cleanup: the session releases its resources when dropped.
         // result owns its output allocations independently of the session.


Caller-owned output buffers
---------------------------

Supply writable output buffers to reuse allocations and allow direct backend
binding. A synchronous run borrows them until it returns. For
:ref:`runtime-enqueue`, keep them alive until the queued work completes.
For CUDA graph replay, keep the bound buffers at stable addresses until
the session closes.

* **Buffer requirements:** Match each output's dtype and resolved shape, meet
  backend device/alignment requirements, and keep buffers disjoint from inputs
  and each other.
* **Result contents:** Supplied outputs are omitted from the returned result.
  Only outputs without supplied buffers allocate storage and appear there.
* **Placement:** Native execution requires supplied buffers on the execution
  device. For example, to receive an allocated NumPy-compatible CPU output
  from a CUDA session, set ``output_device="cpu"`` and omit that output from
  ``outputs``. To supply its buffer yourself, use writable CUDA storage on the
  execution GPU.
* **Capacity:** A backend may reject a data-dependent output buffer if its
  required capacity exceeds the final shape.
* **Failure:** Supplied buffer contents are unspecified on error.
* **CUDA graph replay:** Supply every public output of each enabled node.
  See :ref:`runtime-cuda-graph-replay` for its binding requirements.
* **Copies:** Reuse avoids result allocation but does not guarantee that backend
  operations or state updates avoid copies.

These snippets use the open session and input tensors from
:doc:`getting_started`. The C++ printing code also needs ``<iostream>``.

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         # Output memory: allocate a writable buffer owned by NumPy.
         targets = np.empty(6, dtype=np.float32)

         # Execution: write the named output into the supplied buffer.
         remaining = session.run(inputs, outputs={"control/joint_targets": targets})

         # Read the supplied buffer; remaining has no entry for this output.
         print(targets)

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         // Output memory: allocate a writable buffer and describe its shape.
         std::array<float, 6> target_values{};
         int64_t target_shape[] = {6};
         DLTensor output{target_values.data(), {kDLCPU, 0}, 1,
                         {kDLFloat, 32, 1}, target_shape, nullptr, 0};

         // Execution: write the named output into the supplied buffer.
         lrt::RunResult remaining;
         auto run_status = session.Run(
             {{"control/joint_pos", &p}, {"control/joint_vel", &v},
              {"control/orientation", &q}, {"control/cmd_vel", &c}},
             &remaining, {{"control/joint_targets", &output}});
         if (!run_status.ok()) return 1;

         // Read the supplied buffer; remaining has no entry for this output.
         for (std::size_t i = 0; i < target_values.size(); ++i) {
             std::cout << "joint_targets[" << i << "] = " << target_values[i] << '\n';
         }

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         use lrt::dlpack::OutputBuffer;
         use std::collections::HashMap;

         // Output memory: allocate a writable array owned by the caller.
         let mut targets = [0.0_f32; 6];
         {
             let mut outputs = HashMap::from([
                 ("control/joint_targets", OutputBuffer::cpu(&mut targets, &[6])?),
             ]);

             // Execution: borrow the output array exclusively until run_into returns.
             let remaining = session.run_into(&inputs, &mut outputs)?;
             assert!(remaining.get("control/joint_targets").is_none());
         }

         // The mutable borrow has ended; read the supplied array directly.
         println!("{targets:?}");


.. _runtime-enqueue:

Stream-ordered TensorRT execution
---------------------------------

For a prepared native TensorRT pipeline, C++ can omit all per-model waits
for one call. Rust exposes the same operation as the unsafe method
``session.enqueue_into(&inputs, &mut outputs)``. Python runs synchronously.

.. code-block:: cpp

   // Set options.cuda_streams[device] = stream before opening the session.
   lrt::RunResult result;
   auto status = session.Run(inputs, &result, outputs, {.synchronize = false});
   // Even a failed submission may have queued work.
   auto completion = cudaStreamSynchronize(stream);
   // Check both status and completion before reading the outputs.

Use fixed, nonempty CUDA tensors on one device, a caller-owned stream and
a destination for every public output. Keep feedback, staging and dynamic
models out of this path. The runtime does not preflight the full pipeline.
A successful submission returns an empty result. Order producers and consumers
on that stream or use CUDA events for dependencies on other streams.

Keep all buffers, the session, stream and context alive until completion.
Do not reuse or close the session while work is pending. The caller must
check asynchronous errors and also drain partial work on submission failure.
For per-model replay, run once synchronously with the final bindings first.

For **external CUDA graph capture**, leave ``cuda_graph_replay`` empty.
Warm up with an ordinary run using the final buffers. Call the same
unsynchronized operation between capture begin and end on the configured
stream. Omit the wait in the example during capture, including on failure.
End a failed capture and discard the partial graph before cleanup.
The application owns capture, instantiation and replay. Keep the session
reserved and the allocations at fixed addresses until every launch finishes
and all graphs and executables have been destroyed.

Warmup, reset, and new sessions
-------------------------------

Each session owns its feedback state and loads its initial values when opened.
Saved initial tensors must match the port's dtype and shape, including any size
bounds and step. A private input with no producer or saved value gets a zero
tensor at its largest admitted shape. An unbounded private input requires a
saved value.

* **Warmup:** Run the pipeline once with synthetic public inputs and discard
  the results, then keep the feedback and default inputs held before the call,
  even if the run fails. Use it after opening a session to trigger first-run work,
  such as Warp module compilation, without advancing feedback. Inputs use each
  port's dtype and largest admitted shape on the execution device.
  Floating-point values are uniform in [-1, 1) from a fixed seed; integer and
  boolean inputs are zero, since they often index or mask other data. Warmup
  requires concrete or bounded public input shapes. Sessions using
  :ref:`runtime-cuda-graph-replay` require real inputs for the first run.

* **Reset:** Restore captured feedback and default inputs without rereading files,
  reloading models, or changing retained outputs. Fixed-shape feedback keeps
  its existing buffers. Other sessions are unaffected. With CUDA graph replay,
  reset retains the capture and requires the same input/output buffers.
* **New session:** Share loaded models and construction options, but start with
  independent feedback initialized to the captured values. The source session's
  current feedback is not copied. Sessions that replay ONNX nodes as CUDA graphs
  reject this operation; open an independent session instead.

Mutable state inside a backend model may remain shared between sessions;
none of these operations resets it.

.. _runtime-feedback-values:

Setting feedback values
-----------------------

Feedback starts from the values captured at export, or zeros when the bundle has
none. To start from other values, or to change feedback between runs, set the
input that receives feedback by its ``node/port`` name.

* **Copying:** The session copies the value to the execution device before the
  call returns, from CPU or CUDA memory, so the caller can reuse or free it.
  The copy never changes the captured values or other sessions. The next run
  reads it, later runs advance from it as usual, and reset restores the
  captured value.
* **Requirements:** The value must match the input's declared dtype and shape,
  and is borrowed like a run input. Python waits for the producer's stream.
* **Errors:** Names that aren't feedback inputs fail with ``NotFound``, and
  mismatched values fail with ``InvalidArgument``. A failed call keeps the
  current value.

These snippets assume a session whose ``policy/hidden`` input receives feedback
as a ``float32`` tensor with four elements.

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         # Replace the exported initial value before the first run.
         session.set_feedback("policy/hidden", np.ones(4, np.float32))

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         // Replace the exported initial value before the first run.
         std::array<float, 4> ones{1.0f, 1.0f, 1.0f, 1.0f};
         int64_t four = 4;
         DLTensor hidden{ones.data(), {kDLCPU, 0}, 1, {kDLFloat, 32, 1}, &four, nullptr, 0};
         auto status = session.SetFeedback("policy/hidden", hidden);

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         // Replace the exported initial value before the first run.
         session.set_feedback("policy/hidden", BorrowedTensor::cpu(&[1.0f32; 4], &[4])?)?;

Errors
------

Error reporting follows the language interface:

* **Python:** Bundle and execution errors expose ``code``, ``phase``, and
  ``message``; ``BundleError`` also includes ``path``. Argument and protocol
  errors use standard Python exceptions. In ``leapp-rt`` 0.1.0, re-entering
  a closed session can raise ``lrt.RuntimeError`` without the three diagnostic
  fields. Use ``str(exc)`` to read its message, ``session is closed``.
* **C++:** Operational failures return ``Status`` with code, phase, and message.
  Failed calls preserve result destinations. Allocation failures and Rust
  panics are not recoverable status errors.
* **Rust:** ``BundleError`` and ``RuntimeError`` expose code, phase, and a source
  chain.

Feedback rollback does not cover caller-owned output-buffer contents or mutable
state inside a backend model.
