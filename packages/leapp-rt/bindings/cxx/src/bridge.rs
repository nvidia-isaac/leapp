// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{bundle::*, session::*};

#[cxx::bridge(namespace = "lrt::detail")]
pub mod ffi {
    struct StatusData {
        code: i32,
        phase: String,
        message: String,
    }

    enum EngineKind {
        Triton,
        Native,
    }

    enum Dtype {
        Bool,
        Uint8,
        Uint16,
        Uint32,
        Uint64,
        Int8,
        Int16,
        Int32,
        Int64,
        Float16,
        Bfloat16,
        Float32,
        Float64,
    }

    enum Memory {
        Cpu,
        Pinned,
        Cuda,
    }

    struct Location {
        memory: Memory,
        device: u32,
        present: bool,
    }

    enum MetadataKind {
        Null,
        Bool,
        Int,
        Uint,
        Float,
        String,
        Sequence,
        Mapping,
    }

    // Preorder nodes carry immediate child counts; mappings alternate key/value nodes.
    struct MetadataNode {
        kind: MetadataKind,
        boolean: bool,
        integer: i64,
        unsigned_integer: u64,
        number: f64,
        text: String,
        children: usize,
    }

    struct PortData {
        present: bool,
        name: String,
        dtype: Dtype,
        shape: Vec<i64>,
        tensor_type: String,
        metadata: Vec<MetadataNode>,
    }

    struct PortName {
        node: String,
        port: String,
    }

    struct ModelIoData {
        present: bool,
        inputs: Vec<String>,
        outputs: Vec<String>,
    }

    enum MetadataField {
        Root,
        System,
        Configs,
        Pipeline,
        Parameters,
        Model,
    }

    struct MetadataData {
        present: bool,
        nodes: Vec<MetadataNode>,
    }

    // Only the address of the standard DLTensor crosses this private bridge.
    struct Input {
        name: Vec<u8>,
        descriptor: usize,
    }

    struct Placement {
        name: Vec<u8>,
        location: Location,
    }

    struct Parameter {
        key: Vec<u8>,
        value: Vec<u8>,
    }

    struct NodeOptions {
        node: Vec<u8>,
        parameters: Vec<Parameter>,
    }

    struct ReplayNode {
        name: Vec<u8>,
    }

    struct DeviceStream {
        device: u32,
        address: usize,
    }

    extern "Rust" {
        type BundleHandle;

        fn bundle_new() -> Box<BundleHandle>;

        fn bundle_pack_string(
            bundle: &BundleHandle,
            port: &[u8],
            text: &[u8],
            bytes: &mut Vec<u8>,
        ) -> StatusData;

        fn bundle_open(path: &[u8], output: &mut BundleHandle) -> StatusData;

        fn bundle_path(bundle: &BundleHandle) -> Vec<u8>;

        fn bundle_models(bundle: &BundleHandle) -> Vec<String>;

        fn bundle_model_io(bundle: &BundleHandle, node: &[u8]) -> ModelIoData;

        fn bundle_ports(bundle: &BundleHandle, inputs: bool) -> Vec<PortName>;

        fn bundle_port(bundle: &BundleHandle, node: &[u8], port: &[u8], input: bool) -> PortData;

        fn bundle_metadata(
            bundle: &BundleHandle,
            field: MetadataField,
            node: &[u8],
        ) -> MetadataData;

        type SessionHandle;
        fn engine_default() -> EngineKind;
        fn session_new() -> Box<SessionHandle>;
        #[allow(clippy::too_many_arguments)]
        unsafe fn session_open(
            bundle: &BundleHandle,
            engine: EngineKind,
            location: Location,
            output_location: Location,
            overrides: &[Placement],
            options: &[Parameter],
            node_options: &[NodeOptions],
            cuda_graph_replay: &[ReplayNode],
            cuda_streams: &[DeviceStream],
            output: &mut SessionHandle,
        ) -> StatusData;
        fn session_close(session: &SessionHandle) -> StatusData;
        fn session_duplicate(session: &SessionHandle, output: &mut SessionHandle) -> StatusData;

        fn session_reset(session: &SessionHandle) -> StatusData;

        // C++ guarantees that the value references a ready, readable tensor until return.
        unsafe fn session_set_feedback(
            session: &SessionHandle,
            name: &[u8],
            value: usize,
        ) -> StatusData;
        fn session_warmup(session: &SessionHandle) -> StatusData;

        // C++ retains storage through completion, including all captured launches.
        unsafe fn session_run(
            session: &SessionHandle,
            inputs: &[Input],
            buffers: &[Input],
            synchronize: bool,
            output: &mut ResultHandle,
        ) -> StatusData;

        type ResultHandle;

        fn result_new() -> Box<ResultHandle>;

        fn result_names(result: &ResultHandle) -> Vec<String>;

        fn result_tensor(result: &ResultHandle, name: &[u8], output: &mut usize) -> StatusData;

    }
}
