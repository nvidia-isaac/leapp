========================
API reference (leapp-rt)
========================

.. spelling:word-list::

   leapp

Use ``leapp-rt`` to inspect a LEAPP bundle and run its models. Python and Rust use
``lrt``. In C++, include ``<leapp/runtime.h>`` and use the ``lrt`` namespace.

.. code-block:: python

   import lrt

   bundle = lrt.Bundle.open("sample_pipeline/sample_pipeline.yaml")
   print(bundle.pipeline_inputs())

Bundle inspection
=================

.. _api-lrt-bundle-open:

``lrt.Bundle.open()``
---------------------

Open and validate an exported LEAPP bundle for inspection.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         lrt.Bundle.open(path: str | PathLike[str]) -> Bundle

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         static Status Open(const std::filesystem::path& path, Bundle* bundle);

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn open(path: impl AsRef<Path>) -> Result<Self, BundleError>;

Parameters
~~~~~~~~~~

* ``path`` is the YAML file. Keep its referenced models and initial-value files
  accessible through session construction.

Returns
~~~~~~~

An immutable ``Bundle`` whose getters can be used before loading models. C++ writes
the handle to an empty destination and returns a ``Status``. Loading or validation
errors carry a phase and diagnostic.

.. _api-lrt-bundle-yaml-path:

``lrt.Bundle.yaml_path()``
--------------------------

Look up the source of the bundle.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         bundle.yaml_path() -> PathLike[str]

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         const std::filesystem::path& yaml_path() const;

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn yaml_path(&self) -> &Path;

Returns
~~~~~~~

The filesystem path to the bundle YAML.

.. _api-lrt-bundle-model-names:

``lrt.Bundle.model_names()``
----------------------------

List the models in the bundle.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         bundle.model_names() -> list[str]

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         const std::vector<std::string>& model_names() const;

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn model_names(&self) -> Vec<&str>;

Returns
~~~~~~~

Model names in declaration order.

.. _api-lrt-bundle-model-io:

``lrt.Bundle.model_io()``
-------------------------

Inspect the ports of one model, including internal ports.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         bundle.model_io(model_name: str) -> tuple[list[str], list[str]] | None

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         const ModelIO* model_io(std::string_view node) const;

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn model_io(&self, node: &str) -> Option<(Vec<&str>, Vec<&str>)>;

Parameters
~~~~~~~~~~

* ``node`` (Python ``model_name``) is the name from ``model_names()``.

Returns
~~~~~~~

Input names followed by output names, both unqualified and in declaration order. An
existing model with no ports has two empty lists. A missing model yields ``None`` or
C++ ``nullptr``.

.. _api-lrt-bundle-pipeline-inputs:

``lrt.Bundle.pipeline_inputs()``
--------------------------------

List the inputs exposed to a session caller.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         bundle.pipeline_inputs() -> dict[str, PortSpec | None]

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         const PortMap& pipeline_inputs() const;

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn pipeline_inputs(&self) -> &[PortRef];

Returns
~~~~~~~

Python returns a dictionary keyed by qualified name. C++ returns an ordered
``PortMap``. Each entry carries an optional ``PortSpec``. Rust returns a slice of
``PortRef`` in declaration order.

.. _api-lrt-bundle-pipeline-outputs:

``lrt.Bundle.pipeline_outputs()``
---------------------------------

List the outputs exposed to a session caller.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         bundle.pipeline_outputs() -> dict[str, PortSpec | None]

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         const PortMap& pipeline_outputs() const;

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn pipeline_outputs(&self) -> &[PortRef];

Returns
~~~~~~~

The same representation as ``pipeline_inputs()``, in output declaration order. Use
these qualified names for result lookup and caller-supplied output buffers.

.. _api-lrt-bundle-input-info:

``lrt.Bundle.input_info()``
---------------------------

Look up the descriptor of a model input.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         bundle.input_info(node: str, port: str) -> PortSpec | None

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         const PortSpec* input_info(std::string_view node, std::string_view port) const;

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn input_info(&self, node: &str, port: &str) -> Option<&PortSpec>;

Parameters
~~~~~~~~~~

* ``node`` names the model.
* ``port`` is the unqualified input name.

Returns
~~~~~~~

The first matching ``PortSpec``, or ``None`` (C++ ``nullptr``) when absent. A public
port can be declared even when its descriptor is unresolved.

.. _api-lrt-bundle-output-info:

``lrt.Bundle.output_info()``
----------------------------

Look up the descriptor of a model output.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         bundle.output_info(node: str, port: str) -> PortSpec | None

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         const PortSpec* output_info(std::string_view node, std::string_view port) const;

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn output_info(&self, node: &str, port: &str) -> Option<&PortSpec>;

Parameters
~~~~~~~~~~

* ``node`` names the model.
* ``port`` is the unqualified output name.

Returns
~~~~~~~

The first matching ``PortSpec``, or ``None`` (C++ ``nullptr``) when absent.

.. _api-lrt-bundle-model-parameters:

``lrt.Bundle.model_parameters()``
---------------------------------

Inspect the original exported backend parameters.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         bundle.model_parameters(node: str) -> dict[str, Any] | None

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         const Metadata* model_parameters(std::string_view node) const;

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn model_parameters(&self, node: &str) -> Option<&Metadata>;

Parameters
~~~~~~~~~~

* ``node`` names the model.

Returns
~~~~~~~

The model’s parameter mapping, preserving original backend names and paths. A
missing model yields ``None`` or C++ ``nullptr``.

.. _api-lrt-bundle-model-metadata:

``lrt.Bundle.model_metadata()``
-------------------------------

Read one model’s descriptive metadata.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         bundle.model_metadata(node: str) -> dict[str, Any] | None

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         const Metadata* model_metadata(std::string_view node) const;

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn model_metadata(&self, node: &str) -> Option<&Metadata>;

Parameters
~~~~~~~~~~

* ``node`` names the model.

Returns
~~~~~~~

The model metadata mapping, or ``None`` (C++ ``nullptr``) if the model is absent.

.. _api-lrt-bundle-pipeline-configs:

``lrt.Bundle.pipeline_configs()``
---------------------------------

Inspect configuration values declared on the pipeline.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         bundle.pipeline_configs() -> dict[str, Any]

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         const Metadata& pipeline_configs() const;

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn pipeline_configs(&self) -> &Metadata;

Returns
~~~~~~~

The pipeline configuration mapping.

.. _api-lrt-bundle-pipeline-metadata:

``lrt.Bundle.pipeline_metadata()``
----------------------------------

Inspect metadata declared on the pipeline.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         bundle.pipeline_metadata() -> dict[str, Any]

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         const Metadata& pipeline_metadata() const;

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn pipeline_metadata(&self) -> &Metadata;

Returns
~~~~~~~

The pipeline’s semantic metadata mapping.

.. _api-lrt-bundle-metadata:

``lrt.Bundle.metadata()``
-------------------------

Inspect the bundle’s top-level metadata.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         bundle.metadata() -> dict[str, Any]

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         const Metadata& metadata() const;

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn metadata(&self) -> &Metadata;

Returns
~~~~~~~

The top-level metadata mapping.

.. _api-lrt-bundle-system-information:

``lrt.Bundle.system_information()``
-----------------------------------

Inspect information recorded about the export environment.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         bundle.system_information() -> dict[str, Any]

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         const Metadata& system_information() const;

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn system_information(&self) -> &Metadata;

Returns
~~~~~~~

The bundle’s system information mapping.

``Bundle.is_valid()`` (C++)
---------------------------

Check whether a C++ handle holds a bundle. Default construction creates an empty handle.

Signature
~~~~~~~~~

.. code-block:: cpp

   Bundle() = default;
   bool is_valid() const;

Returns
~~~~~~~

``true`` after a successful ``Bundle::Open``. Getter references remain valid while
any copy retains the bundle. See :doc:`/runtime/bundle` for inspection examples.

Ports and metadata
==================

``PortRef``, ``PortSpec``, and metadata values
----------------------------------------------

A ``PortRef`` identifies a public port. A ``PortSpec`` describes a single model
input or output. Metadata can contain nested values.

Fields and methods
~~~~~~~~~~~~~~~~~~

* ``PortRef.node`` and ``PortRef.port`` identify the model and its unqualified port.
  ``name()`` returns the qualified ``node/port`` key.
* ``PortSpec.name``, ``dtype``, ``shape``, ``tensor_type``, and ``metadata``
  describe a port. An empty shape denotes a scalar, ``0`` an empty extent, and
  ``-1`` a dynamic dimension.
* Python’s ``MetadataMapping.entries`` and C++’s ``Metadata::Mapping`` retain
  key/value pairs when the mapping needs a lossless representation. Rust uses
  ``Metadata`` and ``MetadataValue``.

Types
~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      ``PortSpec.dtype`` is a lowercase dtype string. Metadata uses Python scalars,
      lists, and dictionaries. A mapping with unhashable keys is exposed as ordered
      ``MetadataMapping.entries`` pairs.

      .. literalinclude:: ../../../packages/leapp-rt/bindings/python/python/lrt/_native.pyi
         :language: python
         :pyobject: PortRef

      .. literalinclude:: ../../../packages/leapp-rt/bindings/python/python/lrt/_native.pyi
         :language: python
         :pyobject: PortSpec

      .. literalinclude:: ../../../packages/leapp-rt/bindings/python/python/lrt/_native.pyi
         :language: python
         :pyobject: MetadataMapping

   .. tab-item:: C++
      :sync: cpp

      ``PortMap`` is an ordered vector. A ``ModelIO`` holds separate ``inputs`` and
      ``outputs`` lists. ``Metadata::Find`` borrows a value by string key and
      returns ``nullptr`` if absent.

      .. literalinclude:: ../../../packages/leapp-rt/bindings/cxx/include/leapp/bundle.h
         :language: cpp
         :start-at: struct PortRef
         :end-before: /// @brief Shared immutable

      .. literalinclude:: ../../../packages/leapp-rt/bindings/cxx/include/leapp/metadata.h
         :language: cpp
         :start-at: struct Metadata {
         :end-before: }  // namespace

      .. literalinclude:: ../../../packages/leapp-rt/src/engines/native/backends/include/leapp/data_type.h
         :language: cpp
         :start-at: enum class DataType
         :end-before: }  // namespace

   .. tab-item:: Rust
      :sync: rust

      ``Metadata`` is an ordered map from strings to ``MetadataValue`` (a YAML
      value). ``PortRef`` implements ``Display`` and ``TryFrom<String>`` for
      qualified names.

      .. code-block:: rust

         pub type Metadata = IndexMap<String, MetadataValue>;
         pub use yaml_serde::Value as MetadataValue;

         pub struct PortRef { pub node: String, pub port: String }
         impl PortRef { pub fn name(&self) -> String; }

         pub struct PortSpec {
             pub name: String,
             pub dtype: DataType,
             pub shape: Vec<i64>,
             pub tensor_type: String,
             pub metadata: Metadata,
         }

         pub enum DataType {
             Float16, Float32, Float64, Bfloat16, Int8, Int16, Int32, Int64,
             Uint8, Uint16, Uint32, Uint64, Bool,
         }

Session configuration
=====================

``lrt.SessionOptions``
----------------------

Choose an engine, execution device, output placement, and backend options before
opening a session. The defaults use the native engine on the CPU.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         lrt.SessionOptions(
             device="cpu", output_device=None, output_overrides={}, engine="native",
             options={}, node_options={}, cuda_graph_replay=set(), cuda_streams={},
         )

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         lrt::SessionOptions options{};

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         let options = lrt::SessionOptions::default();

Parameters
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 21 32 47

   * - Setting
     - Binding fields
     - Meaning and default
   * - Engine
     - ``engine``
     - Selects the runtime engine. Python takes a string. C++ and Rust use
       ``EngineKind``.
   * - Execution device
     - ``device``, plus ``device_id`` in C++
     - CPU or a CUDA device. In Python use ``"cpu"`` or ``"cuda:0"`` for GPU 0.
   * - Default output location
     - Python ``output_device``, C++ ``output_location``, Rust
       ``output_placement.default_location``
     - Unset preserves backend storage. Request CPU, pinned CPU, or a CUDA device
       to place returned outputs there. Python spells pinned memory ``"pinned"``.
   * - Per-output locations
     - Python and C++ ``output_overrides``, Rust ``output_placement.overrides``
     - Map qualified output names to destinations. An unset value for a name
       preserves its backend location even if a default destination is set.
   * - Backend options
     - ``options``, ``node_options``
     - String-valued defaults and per-node overrides, both initially empty.
       For accepted keys and precedence, see :ref:`runtime-node-options`.
   * - CUDA graph replay
     - ``cuda_graph_replay``
     - Names of nodes to capture, initially empty. See :ref:`runtime-cuda-graph-replay`
       for buffer requirements.
   * - Caller-owned CUDA streams
     - ``cuda_streams``
     - Maps device IDs to :ref:`caller-owned streams <runtime-cuda-streams>`
       for the native engine. An empty map uses runtime-managed streams.

Field types
~~~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      ``lrt.SessionOptions`` is a frozen ``dataclass``. Each collection starts empty.

      .. literalinclude:: ../../../packages/leapp-rt/bindings/python/python/lrt/__init__.py
         :language: python
         :start-at:     device: str = "cpu"
         :end-at: cuda_streams:
         :dedent: 4

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         struct CUstream_st;

         enum class EngineKind { kTriton, kNative };
         enum class ExecutionDevice { kCpu, kCuda };
         enum class MemoryType : uint8_t { kCpu, kPinnedCpu, kCuda };
         struct MemoryLocation {
           MemoryType type = MemoryType::kCpu;
           uint32_t device_id = 0;
           bool operator==(const MemoryLocation&) const = default;
         };

         struct SessionOptions {
           EngineKind engine;  // Defaults to kNative.
           ExecutionDevice device = ExecutionDevice::kCpu;
           uint32_t device_id = 0;
           std::optional<MemoryLocation> output_location;
           std::unordered_map<std::string, std::optional<MemoryLocation>> output_overrides;
           std::unordered_map<std::string, std::string> options;
           std::unordered_map<std::string, std::unordered_map<std::string, std::string>> node_options;
           std::vector<std::string> cuda_graph_replay;
           std::unordered_map<uint32_t, CUstream_st*> cuda_streams;
         };

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub enum EngineKind { Native, Triton }
         pub enum ExecutionDevice { Cpu, Cuda { device_id: u32 } }
         pub enum MemoryLocation { Cpu, PinnedCpu, Cuda { device_id: u32 } }

         pub struct OutputPlacement {
             pub default_location: Option<MemoryLocation>,
             pub overrides: HashMap<String, Option<MemoryLocation>>,
         }

         pub struct SessionOptions {
             pub device: ExecutionDevice,
             pub output_placement: OutputPlacement,
             pub engine: EngineKind,
             pub options: HashMap<String, String>,
             pub node_options: HashMap<String, HashMap<String, String>>,
             pub cuda_graph_replay: HashSet<String>,
             pub cuda_streams: HashMap<u32, CudaStream>,
         }

Behavior
~~~~~~~~

Each construction gets fresh empty collections. A session captures its options when
opened. Peers inherit those settings. See :doc:`/runtime/session_options` for
per-node provider settings, CUDA graph replay, and engine caching.

Session execution
=================

In C++, ``Session`` is a move-only handle. Default construction creates an empty
destination for ``Open`` or ``NewSession``. Destruction releases its resources.

.. code-block:: cpp

   Session();
   ~Session();
   Session(Session&&) noexcept;
   Session& operator=(Session&&) noexcept;

.. _api-lrt-session-open:

``lrt.Session.open()``
----------------------

Load the bundle’s models and initialize one session.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         lrt.Session.open(bundle: Bundle, options: SessionOptions | None = None) -> Session

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         static Status Open(const Bundle& bundle, const SessionOptions& options, Session* session);

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn open(bundle: &Bundle, options: SessionOptions) -> Result<Self, RuntimeError>;

Parameters
~~~~~~~~~~

* ``bundle`` is an open ``Bundle``.
* ``options`` selects the engine, device, output locations, and backend settings.
  Omit it in Python to use defaults. In C++ pass ``SessionOptions{}``, and in Rust
  pass ``SessionOptions::default()``.

Returns
~~~~~~~

A session with its own feedback state. C++ writes into an empty destination and
returns a ``Status``. Keep model artifacts available until the call completes.

.. _api-lrt-session-bundle:

``lrt.Session.bundle()``
------------------------

Inspect the bundle associated with this session.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         session.bundle() -> Bundle

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         const Bundle& bundle() const;

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn bundle(&self) -> &Bundle;

Returns
~~~~~~~

A retained bundle in Python or a borrowed reference in C++ and Rust. The description
remains available after close.

.. _api-lrt-session-run:

``lrt.Session.run()``
---------------------

Execute one inference step and wait for it to finish.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         session.run(inputs: Mapping[str, Any], *, outputs: Mapping[str, Any] | None = None) -> RunResult

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         Status Run(std::span<const NamedTensor> inputs, RunResult* result,
                    std::span<const NamedTensor> outputs = {});
         Status Run(std::initializer_list<NamedTensor> inputs, RunResult* result,
                    std::initializer_list<NamedTensor> outputs = {});

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn run(
             &mut self,
             inputs: &HashMap<&str, BorrowedTensor<'_>>,
         ) -> Result<RunResult, RuntimeError>;
         pub fn run_into(
             &mut self,
             inputs: &HashMap<&str, BorrowedTensor<'_>>,
             buffers: &mut HashMap<&str, OutputBuffer<'_>>,
         ) -> Result<RunResult, RuntimeError>;

Parameters
~~~~~~~~~~

* ``inputs`` supplies every public input, keyed by qualified ``node/port`` name. Use
  tensors with the declared dtype, shape, and required device. Keep the storage
  ready, alive, and unmodified until return.
* ``outputs`` (optional in Python and C++) supplies writable destinations. In Rust
  use ``run_into`` with ``buffers``. Buffers must match their ports and must not
  overlap each other or the inputs. Native caller buffers must be on the
  execution device. For :ref:`runtime-cuda-graph-replay`, supply every public
  output of each enabled node and keep its bound buffers at stable addresses
  until the session closes.

Returns
~~~~~~~

A ``RunResult`` containing only the outputs allocated by the runtime. Read supplied
outputs from their buffers. A successful call advances explicit feedback. If the
call fails, explicit feedback is preserved and supplied buffer contents are
unspecified.

.. _api-lrt-pack-string:

Pack a string input
-------------------

Give the packer an open bundle, a qualified input name, and the text. It reads
the fixed width of the exported string port and returns an owned CPU
``uint8`` tensor shaped ``[1, 8 + max_bytes]``. Empty strings are valid.
A UTF-8 string longer than ``max_bytes`` fails to pack.

* Python returns a NumPy array from ``lrt.pack_string(bundle: Bundle, port: str,
  text: str) -> NDArray[np.uint8]``.
* C++ returns ``Status`` from ``lrt::PackString(const Bundle& bundle,
  std::string_view port, std::string_view text, ManagedTensor* tensor)``.
  On success the destination owns the CPU tensor. Failure preserves it.
* Rust returns ``Result<PackedString, RuntimeError>`` from
  ``lrt::pack_string(bundle: &Bundle, port: &str, text: &str)``. ``as_tensor()``
  and ``as_bytes()`` borrow the packed storage. ``into_bytes()`` consumes the
  owner and returns its ``Vec<u8>``.

Pass the packed tensor alongside the other inputs in the tensor map. For native
CUDA execution, copy it to the execution device before running the session.
If the node uses CUDA graph replay, update the same device buffer in place
between runs.

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         port = "policy/instruction"
         instruction = lrt.pack_string(bundle, port, "Open the lid")
         result = session.run({"policy/image": image, port: instruction})

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         const auto port = "policy/instruction";
         lrt::ManagedTensor instruction;
         auto status = lrt::PackString(bundle, port, "Open the lid", &instruction);
         if (!status.ok()) {
           return status;
         }
         return session.Run({{"policy/image", &image},
                             {port, &instruction->dl_tensor}}, &result);

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         let port = "policy/instruction";
         let instruction = lrt::pack_string(&bundle, port, "Open the lid")?;
         let inputs = HashMap::from([
             ("policy/image", image),
             (port, instruction.as_tensor()),
         ]);
         let result = session.run(&inputs)?;

.. _api-lrt-session-warmup:

``lrt.Session.warmup()``
------------------------

Trigger first-run work with synthetic public inputs.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         session.warmup() -> None

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         Status Warmup();

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn warmup(&mut self) -> Result<(), RuntimeError>;

Behavior
~~~~~~~~

Runs once, discards outputs, and preserves the preceding feedback. Requires concrete
or bounded public input shapes. For CUDA graph replay, use real inputs for the first
run.

.. _api-lrt-session-set-feedback:

``lrt.Session.set_feedback()``
------------------------------

Replace the feedback value used on the next run.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         session.set_feedback(name: str, value: Any) -> None

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         Status SetFeedback(std::string_view name, const DLTensor& value);

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn set_feedback(
             &mut self,
             name: &str,
             value: BorrowedTensor<'_>,
         ) -> Result<(), RuntimeError>;

Parameters
~~~~~~~~~~

* ``name`` is the qualified feedback input name.
* ``value`` must match the feedback port’s declared dtype and shape and remain valid
  until return.

Behavior
~~~~~~~~

Copies the supplied value to the execution device. A later reset restores the
captured initial value.

.. _api-lrt-session-reset:

``lrt.Session.reset()``
-----------------------

Restore the session’s initial feedback and default inputs.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         session.reset() -> None

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         Status Reset();

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn reset(&mut self) -> Result<(), RuntimeError>;

Behavior
~~~~~~~~

Reuses the loaded models. Retained results and other sessions keep their state. A
session with CUDA graph replay retains its capture.

.. _api-lrt-session-new-session:

``lrt.Session.new_session()``
-----------------------------

Create a peer over the same loaded models and options.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         session.new_session() -> Session

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         Status NewSession(Session* session) const;

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn new_session(&self) -> Result<Self, RuntimeError>;

Returns
~~~~~~~

A session with independent feedback initialized to the captured values. Replaying an ONNX node as a CUDA graph requires an
independently opened session. A direct ``trt`` node supports peers with shared
engines and an independent execution context and capture per peer. See
:ref:`runtime-cuda-graph-replay`. C++ writes the peer into the destination on
success.

.. _api-lrt-session-close:

``lrt.Session.close()``
-----------------------

Release this session’s execution resources.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         session.close() -> None
         session.__enter__() -> Session
         session.__exit__(ty, value, traceback) -> None

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         Status Close();

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn close(&mut self);

Behavior
~~~~~~~~

Python and C++ wait for an active call. Closing leaves peer sessions and retained
results usable. In Python, ``__enter__()`` returns the open session and
``__exit__()`` calls ``close()``. Rust also exposes ``is_open() -> bool``.

``Session::is_open()`` (Rust)
-----------------------------

Check whether the session still owns its execution resources.

Signature
~~~~~~~~~

.. code-block:: rust

   pub fn is_open(&self) -> bool;

Returns
~~~~~~~

``true`` for an open session and ``false`` after close. See
:doc:`/runtime/session_functions` for lifecycle examples.

Results and tensor memory
=========================

``RunResult`` lookup
--------------------

Look up a runtime-allocated output by its qualified name.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         result[name] -> DLPackOutput
         result.__getitem__(name: str) -> DLPackOutput

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         Status GetTensor(std::string_view name, ManagedTensor* tensor) const;

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn get(&self, name: &str) -> Option<&SharedTensor>;

Parameters
~~~~~~~~~~

* ``name`` is a qualified public output such as ``control/joint_targets``.
* In C++, ``tensor`` receives a fresh managed DLPack lease on success.

Returns
~~~~~~~

Python returns a ``DLPackOutput`` and raises ``KeyError`` for an absent name. C++
returns a ``Status`` and preserves the destination on failure. Rust borrows a
``SharedTensor`` or returns ``None``. Allocated outputs can outlive their session.

``RunResult`` enumeration
-------------------------

Inspect the allocated outputs in declaration order.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. code-block:: python

         result.keys() -> tuple[str, ...]
         len(result)  # result.__len__()

   .. tab-item:: C++
      :sync: cpp

      .. code-block:: cpp

         RunResult() = default;
         bool is_valid() const;
         std::vector<std::string_view> names() const;

   .. tab-item:: Rust
      :sync: rust

      .. code-block:: rust

         pub fn iter(&self) -> impl Iterator<Item = (&str, &SharedTensor)>;

Returns
~~~~~~~

Python returns names or an output count. C++ returns borrowed names valid while a
copy retains the result. Its ``is_valid()`` distinguishes an initialized result from
an empty handle. Rust iterates over borrowed name/tensor pairs. Outputs written to
caller-owned buffers are omitted.

``lrt.DLPackOutput`` (Python)
-----------------------------

Share returned storage with a DLPack consumer such as NumPy, PyTorch, or CuPy.

Signature
~~~~~~~~~

.. literalinclude:: ../../../packages/leapp-rt/bindings/python/python/lrt/_native.pyi
   :language: python
   :pyobject: DLPackOutput

Parameters
~~~~~~~~~~

* ``stream`` identifies the consumer stream, when supplied.
* ``max_version`` selects the newest DLPack version the consumer accepts. A value of
  at least ``(1, 0)`` requests a versioned capsule.
* ``dl_device`` optionally requests a destination device. The producer supports
  export on the existing device.
* ``copy`` accepts ``None`` or ``False``. A forced copy or a cross-device request
  raises ``BufferError``.

Returns
~~~~~~~

``__dlpack_device__()`` returns the device type and ID. ``__dlpack__()`` returns a
fresh capsule retaining the allocation. Use ``numpy.from_dlpack(result[name])`` for
a CPU result, or the corresponding framework function for a GPU result.

``NamedTensor`` and ``ManagedTensor`` (C++)
-------------------------------------------

Borrow caller-owned tensors for inference and retain runtime outputs using RAII.

Types
~~~~~

.. code-block:: cpp

   struct NamedTensor { std::string_view name; const DLTensor* tensor; };
   struct DLPackDeleter {
     void operator()(DLManagedTensorVersioned* tensor) const noexcept;
   };
   using ManagedTensor = std::unique_ptr<DLManagedTensorVersioned, DLPackDeleter>;

Behavior
~~~~~~~~

Keep the name, descriptor, shape, strides, and allocation alive through
``Session::Run``. A returned ``ManagedTensor`` invokes its deleter on destruction.
``release()`` transfers responsibility for calling that deleter exactly once.
For :ref:`runtime-cuda-graph-replay`, retain bound allocations at stable
addresses until the session closes. See
:doc:`/runtime/memory` for examples.

``lrt::dlpack::BorrowedTensor`` (Rust)
--------------------------------------

Borrow an input descriptor and its storage for a bounded lifetime.

Signature
~~~~~~~~~

.. code-block:: rust

   impl<'a> BorrowedTensor<'a> {
       pub fn cpu<T: CpuElement>(values: &'a [T], shape: &'a [i64]) -> Result<Self, &'static str>;
       pub fn as_cpu_slice<T: CpuElement>(self) -> Result<&'a [T], &'static str>;
       pub unsafe fn new(descriptor: &'a DLTensor) -> Self;
       pub fn descriptor(&self) -> &DLTensor;
   }

Behavior
~~~~~~~~

``cpu(values, shape)`` checks the contiguous CPU slice length. ``as_cpu_slice<T>``
checks element type, layout, and host accessibility. ``descriptor()`` exposes the
borrowed descriptor. Raw construction with ``new`` requires valid, ready storage and
immutable metadata for the borrow.

``lrt::dlpack::OutputBuffer`` (Rust)
------------------------------------

Borrow a writable destination for ``Session::run_into``.

Signature
~~~~~~~~~

.. code-block:: rust

   impl<'a> OutputBuffer<'a> {
       pub fn cpu<T: CpuElement>(values: &'a mut [T], shape: &'a [i64]) -> Result<Self, &'static str>;
       pub unsafe fn new(descriptor: &'a DLTensor) -> Result<Self, crate::RuntimeError>;
       pub fn descriptor(&self) -> &DLTensor;
   }

Behavior
~~~~~~~~

``cpu(values, shape)`` borrows a contiguous mutable CPU slice. The unsafe ``new``
accepts a compatible raw descriptor. Keep its metadata valid and its storage ready
and exclusively writable through the call. ``descriptor()`` borrows the descriptor.

``lrt::dlpack::SharedTensor`` (Rust)
------------------------------------

Retain an allocation and share its ownership across clones.

Signature
~~~~~~~~~

.. code-block:: rust

   impl SharedTensor {
       pub fn to_cpu_vec<T: CpuElement>(&self) -> Result<Vec<T>, String>;
       pub unsafe fn new(
           owner: ManagedTensor,
           copy_to_cpu: Option<Box<CopyToCpu>>,
       ) -> Result<Self, &'static str>;
       pub fn descriptor(&self) -> &DLTensor;
       pub unsafe fn borrow(&self) -> BorrowedTensor<'_>;
       pub fn export(&self, versioned: bool) -> ManagedTensor;
   }

Behavior
~~~~~~~~

``to_cpu_vec<T>`` returns an independent copy. Call it before exposing storage with
``descriptor()`` or ``export(versioned)``. Either exposure disables later safe CPU
copies across all clones. ``export`` creates a new owned lease. The unsafe
``borrow()`` requires ready storage, no mutations, and completion of all work within
the borrow.

For unsafe ``new(owner, copy_to_cpu)``, the caller guarantees that:

* The descriptor uses a supported ABI and remains unchanged. The producer
  permits metadata access and final deletion on any thread.
* Storage permits writable exports, is initialized and ready for reads, and
  is written only through descriptors or exports exposed by this owner.
  Unsafe access must never race with a CPU copy.
* A supplied ``CopyToCpu`` retains its source, copies exactly the descriptor's
  contiguous bytes, and completes all transfer work before returning. It must
  never expose the allocation or re-enter the owner. Without the callback,
  safe copies require host-accessible storage.

``lrt::dlpack::ManagedTensor`` (Rust)
-------------------------------------

Adopt or transfer an owned DLPack lease.

Signature
~~~~~~~~~

.. code-block:: rust

   impl ManagedTensor {
       pub unsafe fn from_legacy(ptr: *mut DLManagedTensor) -> Option<Self>;
       pub unsafe fn from_versioned(ptr: *mut DLManagedTensorVersioned) -> Option<Self>;
       pub fn descriptor(&self) -> Result<&DLTensor, &'static str>;
       pub fn flags(&self) -> Result<u64, &'static str>;
       pub fn into_raw(self) -> (*mut std::ffi::c_void, bool);
   }

Behavior
~~~~~~~~

``from_legacy`` and ``from_versioned`` take exclusive ownership of a valid producer
pointer. A null pointer yields ``None``. Keep its descriptor and allocation valid
until the deleter runs. ``descriptor()`` checks the ABI. ``flags()`` returns
producer flags or zero for legacy leases. Dropping the owner invokes the deleter.
``into_raw()`` transfers the obligation to the caller and returns the raw pointer
and a versioned flag.

``CpuElement`` and ``CopyToCpu`` (Rust)
---------------------------------------

Typed CPU helpers use ``CpuElement::DTYPE`` for the DLPack element type. The sealed
trait is implemented for signed and unsigned 8-, 16-, 32-, and 64-bit integers, plus
``f32`` and ``f64``.

Signature
~~~~~~~~~

.. code-block:: rust

   // Associated constant on CpuElement
   const DTYPE: DLDataType;

   pub type CopyToCpu = dyn Fn(&mut [u8]) -> Result<(), String> + Send + Sync;

``lrt::CudaStream`` (Rust)
--------------------------

Borrow a caller-owned CUDA stream for native execution.

Signature
~~~~~~~~~

.. code-block:: rust

   pub unsafe fn from_raw(stream: *mut c_void) -> Self;
   pub fn as_raw(self) -> *mut c_void;

Parameters
~~~~~~~~~~

* ``stream`` is a CUDA stream in the device’s primary context. Null selects the
  legacy default stream. Keep the stream live through initialization and until all
  sessions using it have closed.

Returns
~~~~~~~

``as_raw`` returns the borrowed handle, with null normalized to the legacy default
stream.

Raw DLPack ABI
--------------

``lrt::dlpack::sys`` exposes the DLPack 1.0 ABI declarations, re-exported from
``lrt::dlpack``. C++ includes them from ``<dlpack/dlpack.h>``.

.. dropdown:: Raw DLPack ABI types, constants, and fields

   .. literalinclude:: ../../../packages/leapp-rt/src/dlpack/sys.rs
      :language: rust
      :start-at: pub type DLDeviceType

Error handling
==============

``BundleError``, ``RuntimeError``, and ``Status``
-------------------------------------------------

Use the code to handle a category of failure. The phase and diagnostic identify the
operation that failed. Python and Rust bundle errors also expose the source path.

Signature
~~~~~~~~~

.. tab-set::

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../../packages/leapp-rt/bindings/python/python/lrt/_native.pyi
         :language: python
         :pyobject: BundleError

      .. literalinclude:: ../../../packages/leapp-rt/bindings/python/python/lrt/_native.pyi
         :language: python
         :pyobject: RuntimeError

      .. literalinclude:: ../../../packages/leapp-rt/bindings/python/python/lrt/__init__.py
         :language: python
         :pyobject: ErrorCode

   .. tab-item:: C++
      :sync: cpp

      ``Status{}`` represents success. Check ``ok()``, then read ``code()``,
      ``phase()``, and ``message()`` for diagnostics.

      .. code-block:: cpp

         enum class ErrorCode { kOk, kInvalidArgument, kNotFound, kUnsupported, kIoError, kInternal };
         class [[nodiscard]] Status {
          public:
           Status() = default;
           Status(ErrorCode code, std::string phase, std::string message);
           bool ok() const;
           ErrorCode code() const;
           const std::string& phase() const;
           const std::string& message() const;
         };

   .. tab-item:: Rust
      :sync: rust

      Both error types implement ``Display`` and ``std::error::Error``. Use
      ``source()`` to inspect the cause chain and ``to_string()`` for a diagnostic.

      .. code-block:: rust

         pub enum ErrorCode { Ok, InvalidArgument, NotFound, Unsupported, Io, Internal }

         impl BundleError {
             pub fn code(&self) -> ErrorCode;
             pub fn phase(&self) -> &'static str;
             pub fn path(&self) -> &Path;
             pub fn message(&self) -> String;
         }

         impl RuntimeError {
             pub fn code(&self) -> ErrorCode;
             pub fn phase(&self) -> &'static str;
         }

Error codes
~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 12 30 58

   * - Value
     - Python ``ErrorCode``
     - Meaning
   * - 0
     - ``OK``
     - Success.
   * - 1
     - ``INVALID_ARGUMENT``
     - Invalid input, configuration, or bundle contents.
   * - 2
     - ``NOT_FOUND``
     - A requested file or named resource could not be found.
   * - 3
     - ``UNSUPPORTED``
     - The requested operation or configuration is unsupported.
   * - 4
     - ``IO``
     - An I/O operation failed.
   * - 5
     - ``INTERNAL``
     - An internal runtime failure occurred.

Behavior
~~~~~~~~

Python raises ``BundleError`` for bundle failures and ``RuntimeError`` for execution
failures. It can also raise standard argument and protocol exceptions. C++ returns
``Status`` and uses ``ok()`` to indicate success. Rust returns ``Result`` and both
error types implement ``std::error::Error``.

Worked example
==============

After exporting :doc:`the sample pipeline </getting_started>`, run this from the
directory containing ``sample_pipeline/``. Read the output through DLPack after the
session closes.

.. code-block:: python

   import lrt
   import numpy as np

   bundle = lrt.Bundle.open("sample_pipeline/sample_pipeline.yaml")
   inputs = {
       "control/joint_pos": np.zeros(6, dtype=np.float32),
       "control/joint_vel": np.zeros(6, dtype=np.float32),
       "control/orientation": np.array([1, 0, 0, 0], dtype=np.float32),
       "control/cmd_vel": np.array([0.5, 0, 0.1], dtype=np.float32),
   }

   with lrt.Session.open(bundle, lrt.SessionOptions(device="cpu")) as session:
       result = session.run(inputs)

   targets = np.from_dlpack(result["control/joint_targets"])
   print(targets)

For the C++ and Rust versions, see :doc:`/runtime/getting_started`.
