#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

import torch
import json
from typing import Tuple
from leapp.backends.export_backend import (
    ExportBackend,
    prepare_tensors_for_export,
    SimplifiedONNXProgram,
)
from leapp.utils.logging import _get_logger
from leapp.utils.shape_contracts import get_shape_contract
from leapp.utils.shape_export import build_onnx_dynamic_axes, export_shape_program
from leapp.backends._onnxscript_compat import patch_onnxscript_matcher
import os
import onnx
from onnx import AttributeProto, TensorProto, helper
from onnx import numpy_helper
import tempfile

from torch.onnx import _constants
from leapp.leapp_graph.custom_operator_registry import warp_operator


class ONNXExportBackend(ExportBackend):
    def get_backend_metadata(self):
        metadata = {}
        metadata["opset_version"] = getattr(
            self, "opset_version", _constants.ONNX_DEFAULT_OPSET
        )
        return metadata

    def get_backend_model_type(self):
        return "onnx"

    def _get_onnx_model(self, onnx_program):
        """Get the ONNX model proto from an ONNX program."""
        model_proto = getattr(onnx_program, "model_proto", None)
        if model_proto is not None:
            # dynamo export returns ONNXProgram with model_proto
            return model_proto
        else:
            # SimplifiedONNXProgram - load from file
            model_path = os.path.join(
                onnx_program._source_dir, onnx_program._source_filename
            )
            return onnx.load(model_path)

    def _get_actual_onnx_inputs(self, onnx_model):
        """Get actual input names from ONNX model, excluding initializers (constants)."""
        # Initializers are constants baked into the model - exclude them
        initializer_names = {init.name for init in onnx_model.graph.initializer}

        # Return only true dynamic inputs
        return [
            inp.name
            for inp in onnx_model.graph.input
            if inp.name not in initializer_names
        ]

    def _handle_duplicate_io_names(self):
        """Rename overlapping input/output names for ONNX's flat I/O namespace."""
        input_names = [td.name for td in self.node_context.inputs]
        output_names = [td.name for td in self.node_context.outputs]
        overlaps = sorted(set(input_names) & set(output_names))
        if not overlaps:
            return
        if hasattr(self.node_context, "utf8_layout"):
            raise ValueError(
                f"{self.node_context.name}: String tensor input/output names must be distinct: {overlaps}"
            )

        _get_logger().info(
            f"[{self.node_context.name}] Renaming overlapping ONNX input/output names: {overlaps}"
        )
        used_names = set(input_names) | set(output_names)
        for name in overlaps:
            new_input_name = f"{name}_in"
            new_output_name = f"{name}_out"
            if new_input_name in used_names or new_output_name in used_names:
                _get_logger().fatal(
                    f"[{self.node_context.name}] Cannot resolve overlapping ONNX I/O name '{name}' "
                    f"because '{new_input_name}' or '{new_output_name}' is already in use.",
                    error_type=ValueError,
                )
            self.node_context.change_input_name(name, new_input_name)
            self.node_context.change_output_name(name, new_output_name)
            used_names.remove(name)
            used_names.add(new_input_name)
            used_names.add(new_output_name)

    def _sync_inputs_with_onnx(self, onnx_program, *, model_proto=None):
        """Sync inputs with what ONNX actually exported.

        ONNX export can remove unused inputs (constant folding, dead code elimination).
        This is allowed and we update node_context.inputs accordingly.

        However, if ONNX renames inputs (which happens with identity/passthrough functions
        when using onnx-dynamo), we raise an error and suggest using onnx-torchscript instead.
        """
        onnx_model = (
            self._get_onnx_model(onnx_program) if model_proto is None else model_proto
        )

        expected_input_names = set(td.name for td in self.node_context.inputs)
        actual_input_names = self._get_actual_onnx_inputs(onnx_model)
        actual_input_set = set(actual_input_names)

        # Check for removed inputs (this is OK - ONNX optimized them away)
        removed_inputs = [
            td.name
            for td in self.node_context.inputs
            if td.name not in actual_input_set
        ]

        # Check for renamed/new inputs (this is NOT OK - we can't track them)
        renamed_inputs = [
            name for name in actual_input_names if name not in expected_input_names
        ]

        if renamed_inputs:
            _get_logger().fatal(
                f"[{self.node_context.name}] ONNX export renamed inputs: {renamed_inputs}. "
                "This typically happens with identity/passthrough functions with onnx-dynamo. "
                "This usecase is not supported by LEAPP, please: \n"
                "1. use the onnx-torchscript export backend instead\n"
                "2. use a different backend, such as torch-script or torch-trace \n"
                "3. remove the inputs that are not used in the computation or directly returned as output",
                error_type=ValueError,
            )

        if removed_inputs:
            _get_logger().warning(
                f"[{self.node_context.name}] ONNX export optimized away {len(removed_inputs)} inputs: {removed_inputs}. "
                f"These inputs were unused or became constants. Updating node to match."
            )
            # Track trimmed inputs
            self.node_context.trimmed_inputs.update(removed_inputs)

            # Filter inputs to only keep actual ONNX inputs (preserving order)
            self.node_context.inputs = [
                td for td in self.node_context.inputs if td.name in actual_input_set
            ]

    def load(self, model_path: str, sha256sum: str):
        self._load_onnx(model_path, sha256sum)

    @staticmethod
    def _fix_scalar_slice_inputs(model: onnx.ModelProto) -> int:
        """Fix scalar initializers used as Slice starts/ends/axes/steps.

        The ONNX spec requires Slice inputs (starts, ends, axes, steps) to be
        1-D tensors.  However, the dynamo-based ONNX exporter sometimes reuses
        scalar (0-D) initializers that are also shared with Gather nodes (which
        *do* need scalars).  This creates an invalid Slice node.

        The fix creates **new** 1-D copies of the scalar initializer for each
        affected Slice input, leaving the original scalar untouched for other
        consumers (Gather, etc.).

        Modifies the model proto in-place.
        """
        init_map = {init.name: init for init in model.graph.initializer}
        num_fixed = 0

        for node in model.graph.node:
            if node.op_type != "Slice":
                continue
            for i in range(1, len(node.input)):  # skip input[0] (data)
                inp_name = node.input[i]
                if inp_name in init_map:
                    arr = numpy_helper.to_array(init_map[inp_name])
                    if arr.ndim == 0:
                        role = (
                            ["data", "starts", "ends", "axes", "steps"][i]
                            if i < 5
                            else f"input_{i}"
                        )
                        new_name = f"{inp_name}_1d_{node.name}_{role}"
                        new_tensor = numpy_helper.from_array(
                            arr.reshape(1), name=new_name
                        )
                        model.graph.initializer.append(new_tensor)
                        node.input[i] = new_name
                        num_fixed += 1

        if num_fixed > 0:
            _get_logger().debug(
                f"Fixed {num_fixed} scalar Slice initializer(s) "
                f"(ONNX exporter bug: shared scalar initializers between Gather and Slice nodes)"
            )

    @staticmethod
    def _set_onnx_string_attr(node: onnx.NodeProto, name: str, value: str) -> None:
        for attr in node.attribute:
            if attr.name == name:
                attr.s = value.encode("utf-8")
                attr.type = AttributeProto.STRING
                return
        node.attribute.append(helper.make_attribute(name, value))

    def _embed_warp_bundles(self, model: onnx.ModelProto) -> int:
        """Finalize ``WrpRunner`` ONNX nodes with live I/O metadata from segments.

        WRPB bytes are embedded at trace time as ``get_attr`` bundle inputs.
        This pass patches each node's post-prune ``runtime_metadata``.
        """
        from leapp.leapp_graph.custom_operator_registry.warp_operator.bundle import (
            iter_warp_segments_from_graph,
        )

        segments = iter_warp_segments_from_graph(self.node_context.graph)
        if not segments:
            return 0

        wrp_nodes = [
            node
            for node in model.graph.node
            if node.op_type == warp_operator.ONNX_WRP_OP_TYPE
            and node.domain == warp_operator.ONNX_WRP_DOMAIN
        ]

        if len(wrp_nodes) != len(segments):
            _get_logger().fatal(
                f"[{self.node_context.name}] WrpRunner node count "
                f"({len(wrp_nodes)}) does not match saved Warp segments "
                f"({len(segments)}); cannot correlate bundles.",
                error_type=ValueError,
            )

        embedded = 0
        for node, segment in zip(wrp_nodes, segments):
            op_node = (
                segment.marker_proxy.node if segment.marker_proxy is not None else None
            )
            if op_node is None:
                _get_logger().fatal(
                    f"[{self.node_context.name}] Saved Warp segment has no marker node; "
                    "cannot patch runtime metadata.",
                    error_type=ValueError,
                )
            runtime_metadata = op_node.args[1]

            self._set_onnx_string_attr(node, "runtime_metadata", runtime_metadata)

            embedded += 1
            _get_logger().debug(
                f"[{self.node_context.name}] Finalized Warp runner metadata "
                f"on node '{node.name}'."
            )

        if embedded:
            has_custom_opset = any(
                opset.domain == warp_operator.ONNX_WRP_DOMAIN
                for opset in model.opset_import
            )
            if not has_custom_opset:
                model.opset_import.append(
                    helper.make_opsetid(
                        warp_operator.ONNX_WRP_DOMAIN,
                        warp_operator.ONNX_WRP_OPSET,
                    )
                )

        return embedded

    def _validate_shape_contracts(self, model):
        initializers = {value.name for value in model.graph.initializer}
        inputs = [
            value for value in model.graph.input if value.name not in initializers
        ]
        for descriptions, values in (
            (self.node_context.inputs, inputs),
            (self.node_context.outputs, model.graph.output),
        ):
            expected_names = [desc.name for desc in descriptions]
            if [value.name for value in values] != expected_names:
                _get_logger().fatal(
                    f"{self.node_context.name}: ONNX artifact ports do not match {expected_names}",
                    error_type=ValueError,
                )
            for desc, value in zip(descriptions, values):
                tensor_type = value.type.tensor_type
                if not tensor_type.HasField("shape"):
                    continue
                contract = get_shape_contract(desc)
                dimensions = tensor_type.shape.dim
                name = f"{self.node_context.name}/{desc.name}"
                if len(dimensions) != len(contract["shape"]):
                    _get_logger().fatal(
                        f"{name}: ONNX artifact rank contradicts shape contract",
                        error_type=ValueError,
                    )
                for axis, (expected, actual) in enumerate(
                    zip(contract["shape"], dimensions)
                ):
                    # ONNX symbols are opaque names, not executable shape expressions.
                    if expected is None or not actual.HasField("dim_value"):
                        continue
                    size = actual.dim_value
                    if isinstance(expected, str):
                        bounds = contract["dimension_ranges"][expected]
                        compatible = bounds["min"] == bounds["max"] == size
                    else:
                        compatible = expected == size
                    if not compatible:
                        _get_logger().fatal(
                            f"{name}: ONNX artifact dimension {axis} is fixed at {size}, "
                            f"contradicting shape contract {expected}",
                            error_type=ValueError,
                        )

    def save(self, save_path: str) -> Tuple[str, str, str]:
        onnx_path = os.path.join(save_path, f"{self.node_context.name}.onnx")

        # Use ONNXProgram's save method
        self.compiled_model.save(
            onnx_path,
            include_initializers=True,
            keep_initializers_as_inputs=False,
        )

        if hasattr(self.node_context, "shape_program"):
            self._validate_shape_contracts(
                onnx.load(onnx_path, load_external_data=False)
            )

        # Validate model (skip for large models as it can fail with protobuf limits)
        skip_validation = self.backend_params.get("skip_validation", False)
        if not skip_validation:
            try:
                # Try to check model, but don't fail the export if validation fails
                onnx.checker.check_model(onnx_path)
            except Exception as e:
                _get_logger().error(
                    f"ONNX model validation warning (model still saved): {e}"
                )

        md5sum, sha256sum = self._verify_model_location_and_get_hash(onnx_path)

        return onnx_path, md5sum, sha256sum

    def compile(self, m: torch.nn.Module) -> SimplifiedONNXProgram:
        raise NotImplementedError(
            "TorchExportBackend does not support compilation, please use torch-script or torch-trace instead"
        )
        return None


class ONNXTorchScriptExportBackend(ONNXExportBackend):
    def compile(self, m: torch.nn.Module):
        m = m.eval()
        self._handle_duplicate_io_names()

        # Optionally pre-script the module before ONNX export
        # This is useful when using traced models as environment constants
        if self.backend_params.get("prescript", False):
            m = torch.jit.script(m)

        # Get flat tensor values directly from inputs (not input_formats which preserves nested structure)
        input_values = tuple(
            [tensor_desc.value for tensor_desc in self.node_context.inputs]
        )
        # Clone tensors to escape inference mode (inference tensors can't participate in autograd)
        input_values = prepare_tensors_for_export(input_values)

        # Create temp directory manually (not context manager) so we can control its lifetime
        tmpdir = tempfile.mkdtemp()
        save_path = os.path.join(tmpdir, "model.onnx")
        self.opset_version = self.backend_params.get(
            "opset_version", _constants.ONNX_DEFAULT_OPSET
        )

        torch.onnx.export(
            m,
            input_values,
            save_path,
            dynamo=False,
            dynamic_axes=build_onnx_dynamic_axes(self.node_context),
            input_names=[tensor_desc.name for tensor_desc in self.node_context.inputs],
            output_names=[
                tensor_desc.name for tensor_desc in self.node_context.outputs
            ],
            verbose=_get_logger().is_verbose(),
            report=self.backend_params.get("report", False),
            opset_version=self.opset_version,
        )

        # Create program from file path
        # Temp dir will be cleaned up when program is deleted
        onnx_program = SimplifiedONNXProgram(save_path, temp_dir=tmpdir)

        # Sync inputs with what ONNX actually exported
        # (ONNX can remove unused inputs during optimization)
        self._sync_inputs_with_onnx(onnx_program)

        self.compiled_model = onnx_program
        self.compiled_module = m


class ONNXDynamoExportBackend(ONNXExportBackend):
    @staticmethod
    def _fix_integer_sort_ties(model: onnx.ModelProto) -> None:
        """Restore ONNX's lower-index-first tie rule for full int64 sorts.

        ORT CUDA TopK can permute equal keys. For ascending full sorts on a
        statically sized last axis, sort unique (equal-key group, input index)
        pairs instead. Group IDs avoid overflow from packing the original keys,
        which may span the entire int64 range. This adds one extra TopK.
        """
        graph = model.graph
        types = {
            value.name: value.type.tensor_type
            for value in (*graph.input, *graph.value_info)
        }
        initializers = {value.name: value for value in graph.initializer}
        used_names = set(initializers) | set(types)
        for node in graph.node:
            used_names.update(node.input)
            used_names.update(node.output)

        nodes = []
        for node_index, node in enumerate(graph.node):
            nodes.append(node)
            if node.op_type != "TopK" or node.domain not in ("", "ai.onnx"):
                continue
            attrs = {
                attr.name: helper.get_attribute_value(attr) for attr in node.attribute
            }
            tensor_type = types.get(node.input[0])
            k = initializers.get(node.input[1])
            if (
                tensor_type is None
                or tensor_type.elem_type != TensorProto.INT64
                or not tensor_type.shape.dim
                or attrs.get("axis", -1) not in (-1, len(tensor_type.shape.dim) - 1)
                or attrs.get("largest", 1) != 0
                or attrs.get("sorted", 1) != 1
                or k is None
                or list(k.dims) != [1]
            ):
                continue
            size = tensor_type.shape.dim[-1].dim_value
            if size < 2 or size * size - 1 > 2**63 - 1:
                continue
            if numpy_helper.to_array(k).item() != size:
                continue

            prefix = f"leapp_sort_{node_index}_"
            while any(name.startswith(prefix) for name in used_names):
                prefix += "_"

            def constant(suffix, dims, values):
                name = prefix + suffix
                graph.initializer.append(
                    helper.make_tensor(name, TensorProto.INT64, dims, values)
                )
                return name

            def emit(op, inputs, suffix, **attributes):
                output = prefix + suffix
                nodes.append(helper.make_node(op, inputs, [output], **attributes))
                return output

            values, indices = node.output
            raw_indices = prefix + "raw_indices"
            node.output[1] = raw_indices
            previous = emit(
                "Gather",
                [values, constant("previous_positions", [size], [0, *range(size - 1)])],
                "previous_values",
                axis=-1,
            )
            equal = emit("Equal", [values, previous], "equal")
            boundaries = emit("Not", [equal], "boundaries")
            flags = emit("Cast", [boundaries], "flags", to=TensorProto.INT64)
            groups = emit("CumSum", [flags, constant("axis", [], [-1])], "groups")
            offsets = emit("Mul", [groups, constant("size", [], [size])], "offsets")
            packed = emit("Add", [offsets, raw_indices], "packed")
            permutation = prefix + "permutation"
            nodes.append(
                helper.make_node(
                    "TopK",
                    [packed, node.input[1]],
                    [prefix + "sorted_packed", permutation],
                    axis=-1,
                    largest=0,
                    sorted=1,
                )
            )
            nodes.append(
                helper.make_node(
                    "GatherElements", [raw_indices, permutation], [indices], axis=-1
                )
            )
        del graph.node[:]
        graph.node.extend(nodes)

    @staticmethod
    def _fix_gathernd_int32_indices(model: onnx.ModelProto) -> int:
        """Replace constant INT32 GatherND indices with per-node INT64 copies.

        This is a temporary workaround for a PyTorch ONNX Dynamo exporter bug.
        Remove it once the exporter emits spec-compliant INT64 GatherND indices.

        The dynamo ONNX exporter can lower valid PyTorch advanced indexing to a
        standard-domain GatherND node while retaining an INT32 index initializer.
        ONNX GatherND requires INT64 indices.  Keep the original initializer for
        any other consumers and rewire only the affected GatherND input.

        Modifies the model proto in-place.
        """
        init_map = {init.name: init for init in model.graph.initializer}
        used_names = set(init_map)
        num_fixed = 0

        for node_index, node in enumerate(model.graph.node):
            if (
                node.op_type != "GatherND"
                or node.domain not in ("", "ai.onnx")
                or len(node.input) < 2
            ):
                continue

            indices = init_map.get(node.input[1])
            if indices is None or indices.data_type != TensorProto.INT32:
                continue

            new_name = f"{indices.name}_int64_gathernd_{node_index}"
            while new_name in used_names:
                new_name += "_"
            new_indices = numpy_helper.from_array(
                numpy_helper.to_array(indices).astype("int64"),
                name=new_name,
            )
            model.graph.initializer.append(new_indices)
            node.input[1] = new_name
            used_names.add(new_name)
            num_fixed += 1

        if num_fixed:
            _get_logger().debug(
                f"Fixed {num_fixed} GatherND INT32 index initializer(s) "
                "(ONNX dynamo exporter bug)."
            )

        return num_fixed

    @staticmethod
    def _canonicalize_type_as(module):
        """Avoid Dynamo renaming a constant initializer through a no-op cast.

        Tensor.to(other) preserves type_as dtype, device, and no-copy semantics.
        Prepare a separate graph so FX/PT2 capture retains its original form.
        """
        if not isinstance(module, torch.fx.GraphModule):
            return module

        def is_constant_type_as(node):
            matches = (node.op == "call_method" and node.target == "type_as") or (
                node.op == "call_function"
                and node.target
                in (
                    torch.Tensor.type_as,
                    torch.ops.aten.type_as,
                    torch.ops.aten.type_as.default,
                )
            )
            if not matches:
                return False
            source = node.args[0] if node.args else node.kwargs["self"]
            return isinstance(source, torch.fx.Node) and source.op == "get_attr"

        if not any(is_constant_type_as(node) for node in module.graph.nodes):
            return module
        graph = torch.fx.Graph()
        values = {}
        for original in module.graph.nodes:
            node = graph.node_copy(original, values.__getitem__)
            values[original] = node
            if is_constant_type_as(node):
                source = node.args[0] if node.args else node.kwargs["self"]
                other = node.args[1] if len(node.args) > 1 else node.kwargs["other"]
                node.op, node.target = "call_method", "to"
                node.args, node.kwargs = (source, other), {}
        return torch.fx.GraphModule(module, graph)

    @staticmethod
    def _clone_aliased_outputs(module) -> bool:
        """Give each output its own value; return whether the graph changed."""
        # Dynamo names shared ONNX values in place, losing input or output names.
        if not isinstance(module, torch.fx.GraphModule):
            return False
        output = next(node for node in module.graph.nodes if node.op == "output")
        seen = set()
        cloned = False

        def separate(node):
            nonlocal cloned
            if node.op == "placeholder" or node in seen:
                cloned = True
                return module.graph.call_function(torch.clone, (node,))
            seen.add(node)
            return node

        with module.graph.inserting_before(output):
            output.args = torch.fx.node.map_arg(output.args, separate)
        module.recompile()
        return cloned

    def compile(self, m: torch.nn.Module):
        m = m.eval()
        original = m
        m = self._canonicalize_type_as(m)
        aliased_outputs = self._clone_aliased_outputs(m)
        try:
            patch_onnxscript_matcher()
        except Exception as error:
            _get_logger().info(f"Skipping ONNXScript matcher workaround: {error}")
        self._handle_duplicate_io_names()
        # Get flat tensor values directly from inputs (not input_formats which preserves nested structure)
        input_values = tuple(
            [tensor_desc.value for tensor_desc in self.node_context.inputs]
        )
        # Clone tensors to escape inference mode (inference tensors can't participate in autograd)
        input_values = prepare_tensors_for_export(input_values)
        self.opset_version = self.backend_params.get(
            "opset_version", _constants.ONNX_DEFAULT_OPSET
        )
        text_node = hasattr(self.node_context, "utf8_layout")
        translations = {}
        program = getattr(self.node_context, "shape_program", None)
        if text_node:
            from leapp.utils.shape_export import build_torch_dynamic_shapes
            from .string.tokenizer import onnx_translation, register_operator

            self.opset_version = 20
            program = torch.export.export(
                m,
                input_values,
                strict=False,
                dynamic_shapes=build_torch_dynamic_shapes(self.node_context),
            )
            translations[register_operator()] = onnx_translation
        if program is not None and all(
            n.op in {"placeholder", "output"} for n in program.graph.nodes
        ):
            _get_logger().fatal(
                f"{self.node_context.name}: onnx-dynamo cannot export a variable "
                "node that returns its inputs unchanged; use another backend",
                error_type=ValueError,
            )
        if program is not None and (m is not original or aliased_outputs):
            # Export the prepared graph with the same input constraints.
            program = export_shape_program(self.node_context, m)
        onnx_program = torch.onnx.export(
            program if program is not None else m,
            input_values,
            None,  # no need to save the model
            dynamo=True,
            input_names=[tensor_desc.name for tensor_desc in self.node_context.inputs],
            output_names=[
                tensor_desc.name for tensor_desc in self.node_context.outputs
            ],
            custom_translation_table=translations,
            verify=self.backend_params.get("verify", False),
            optimize=self.backend_params.get("optimize", True),
            verbose=_get_logger().is_verbose(),
            report=self.backend_params.get("report", False),
            opset_version=self.opset_version,
        )

        # Capture proto once — model_proto may be a property that rebuilds on
        # each access, so sync, fix and save from the same object.
        model_proto = onnx_program.model_proto
        self._sync_inputs_with_onnx(onnx_program, model_proto=model_proto)

        # Fix scalar Slice initializers on the in-memory proto before saving
        # (ONNX exporter bug: shared scalar initializers between Gather and Slice nodes).
        self._fix_scalar_slice_inputs(model_proto)
        self._fix_gathernd_int32_indices(model_proto)
        self._fix_integer_sort_ties(model_proto)
        self._embed_warp_bundles(model_proto)

        if text_node:
            properties = {item.key: item.value for item in model_proto.metadata_props}
            properties["leapp.string"] = json.dumps(self.node_context.text_definition)
            onnx.helper.set_model_props(model_proto, properties)

        # Wrap in SimplifiedONNXProgram so validation uses controlled
        # ORT session options (ORT_ENABLE_BASIC avoids graph-opt corruption).
        tmpdir = tempfile.mkdtemp()
        tmp_path = os.path.join(tmpdir, f"{self.node_context.name}.onnx")

        PROTOBUF_LIMIT = (
            1.5 * 1024 * 1024 * 1024
        )  # 1.5 GB — headroom below 2 GB protobuf limit
        estimated_size = sum(
            numpy_helper.to_array(init).nbytes for init in model_proto.graph.initializer
        )
        if estimated_size > PROTOBUF_LIMIT:
            data_filename = f"{self.node_context.name}.onnx.data"
            onnx.save(
                model_proto,
                tmp_path,
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location=data_filename,
                size_threshold=1024,
                convert_attribute=True,
            )
        else:
            onnx.save(model_proto, tmp_path)

        self.compiled_model = SimplifiedONNXProgram(tmp_path, temp_dir=tmpdir)
        self.compiled_module = m
