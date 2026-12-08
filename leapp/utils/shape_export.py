#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Lower input domains and extract independent output bounds at compile time."""

import math

import sympy
import torch
from torch.utils._sympy.value_ranges import ValueRanges, bound_sympy

from leapp.utils.logging import _get_logger
from leapp.utils.shape_contracts import (
    build_declared_shape_contract,
    get_shape_contract,
    has_variable_inputs,
    inherit_shape_contract,
    size_bounds,
    size_domain_contains,
    validate_shape_contract,
)


def build_torch_dynamic_shapes(node):
    dimensions = {}
    result = []
    for desc in node.inputs:
        contract = get_shape_contract(desc)
        axes = {}
        for index, symbol in enumerate(contract["shape"]):
            if not isinstance(symbol, str):
                continue
            minimum, maximum, step = size_bounds(contract, index)
            if symbol not in dimensions:
                offset = minimum % step
                root = torch.export.Dim(
                    symbol,
                    min=(minimum - offset) // step,
                    max=(maximum - offset) // step,
                )
                dimensions[symbol] = step * root + offset
            axes[index] = dimensions[symbol]
        result.append(axes)
    return tuple(result)


def build_onnx_dynamic_axes(node):
    """Return ONNX ``dynamic_axes`` naming each symbolic dimension, or None."""
    axes = {}
    for desc in node.inputs + node.outputs:
        dimensions = {
            i: size
            for i, size in enumerate(get_shape_contract(desc)["shape"])
            if isinstance(size, str)
        }
        if dimensions:
            axes[desc.name] = dimensions
    return axes or None


def _describe_assignments(node) -> str:
    """Name the node's indexed writes, which index the captured layout."""
    if not node.assignment_sites:
        return ""
    return (
        " Indexed assignment and copy_() into a tensor with a variable "
        "dimension are unsupported; if a write at "
        f"{', '.join(node.assignment_sites[:3])} targets one, build the result "
        "with torch.where() instead."
    )


def _reject_dimensions_fixed_by_writes(node):
    """Reject a variable input dimension that write normalization fixed.

    Normalizing in-place writes exports the graph once more. That export may
    replace a size with the captured value without reporting it, whichever
    operation in the node required the fixed size.
    """
    for desc in node.inputs:
        fixed = getattr(desc, "write_fixed_dimensions", ())
        for index, size in enumerate(get_shape_contract(desc)["shape"]):
            if isinstance(size, str) and index in fixed:
                _get_logger().fatal(
                    f"{node.name}/{desc.name}: dimension {index} is variable, but the "
                    f"node only works at size {desc.shape[index]}; the size was "
                    "fixed while its in-place writes were "
                    f"normalized.{_describe_assignments(node)}",
                    error_type=ValueError,
                )


def export_shape_program(node, module=None) -> torch.export.ExportedProgram:
    """Export ``module`` (default: the node's graph) under the declared domain."""
    unsupported = [
        d.name for d in node.inputs + node.outputs if not d.dynamic_array_supported
    ]
    if unsupported:
        _get_logger().fatal(
            f"{node.name}: variable dimensions on Warp ports are unsupported: "
            f"{unsupported}",
            error_type=TypeError,
        )
    from leapp.backends.export_backend import prepare_tensors_for_export

    # ExecuTorch reads inputs in the layout of the examples, and its runtime
    # passes contiguous tensors.
    values = tuple(
        value.contiguous() if isinstance(value, torch.Tensor) else value
        for value in prepare_tensors_for_export([d.value for d in node.inputs])
    )
    # Legacy ONNX uses this program's bounds and checks its saved interface separately.
    try:
        program = torch.export.export(
            (node.m if module is None else module).eval(),
            values,
            dynamic_shapes=build_torch_dynamic_shapes(node),
            **node.export_backend.export_kwargs(),
        )
    # torch.export reports constraint failures through several exception types.
    except Exception as exc:  # noqa: BLE001 -- exporter constraint exceptions vary by Torch version
        _get_logger().fatal(
            f"{node.name}: cannot honor requested variable-axis domain; use a "
            "nondegenerate example and inspect compiler "
            f"constraints.{_describe_assignments(node)} "
            "A size may have been fixed by a Python conversion, by indexing a "
            f"constant tensor, or by a factory LEAPP does not trace: {exc}",
            error_type=ValueError,
            cause=exc,
        )
    return program


def _infer_output_bounds(node, program, *, value_dependent=False):
    """Use the exporter's SymPy expressions and range evaluator; persist only domains."""
    by_name = {n.name: n for n in program.graph.nodes}
    inputs = [
        s for s in program.graph_signature.input_specs if s.kind.name == "USER_INPUT"
    ]
    ranges = dict(program.range_constraints)
    identities = {}
    for desc, spec in zip(node.inputs, inputs):
        contract = get_shape_contract(desc)
        actual = by_name[spec.arg.name].meta["val"].shape
        for index, symbol in enumerate(contract["shape"]):
            if not isinstance(symbol, str):
                continue
            if not isinstance(actual[index], torch.SymInt):
                raise ValueError(  # noqa: TRY004 -- a fixed integer violates the declared domain
                    f"{node.name}/{desc.name}: requested variable axis became static"
                )
            expr = actual[index].node.expr
            roots = list(expr.free_symbols)
            if len(roots) != 1:
                raise ValueError(
                    f"{node.name}: unsupported compiler input dimension {expr}"
                )
            root = roots[0]
            coefficient, offset = expr.coeff(root), expr.subs(root, 0)
            minimum, maximum, _ = size_bounds(contract, index)
            lower = sympy.ceiling((minimum - offset) / coefficient)
            upper = sympy.floor((maximum - offset) / coefficient)
            compiler = program.range_constraints.get(root)
            # torch.export assumes variable sizes are at least 2 (0/1
            # specialization), so a lower bound raised to at most 2 is its
            # default, not a requirement of the model. Bounds are in units of
            # the root symbol, so with a step this tolerates a larger raise.
            if compiler is not None and (
                (compiler.lower > 2 and compiler.lower > lower)
                or compiler.upper < upper
            ):
                raise ValueError(
                    f"{node.name}/{desc.name}: cannot honor requested variable-axis domain [{minimum}, {maximum}]; compiler narrowed it to {compiler}"
                )
            ranges[root] = ValueRanges(lower, upper)
            identities[expr] = symbol
    outputs = [
        s for s in program.graph_signature.output_specs if s.kind.name == "USER_OUTPUT"
    ]
    if len(outputs) != len(node.outputs):
        raise ValueError("Exported user-output count does not match node ports")
    for desc, spec in zip(node.outputs, outputs):
        value = by_name[spec.arg.name].meta.get("val")
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{node.name}/{desc.name}: unknown output rank/type")
        shape, domains = [], {}
        for index, dimension in enumerate(value.shape):
            if not isinstance(dimension, torch.SymInt):
                shape.append(int(dimension))
                continue
            expr = dimension.node.expr
            if value_dependent and (
                not expr.free_symbols <= ranges.keys()
                or not bound_sympy(expr, ranges).upper.is_Integer
            ):
                # A text-dependent size uses the port's declared bounds.
                axes = getattr(desc.semantics, "axes", None) or []
                if index >= len(axes) or not getattr(axes[index], "is_variable", 0):
                    raise ValueError(
                        f"{node.name}/{desc.name}: dimension {index} depends on "
                        "the input text; declare its sizes with TensorSemantics, "
                        "for example axes=[None, leapp.Axis(size=(1, 512))], or "
                        "Axis(size=(n, n)) for a fixed padded width"
                    )
                declared = build_declared_shape_contract(desc, node.name)
                shape.append(declared["shape"][index])
                if isinstance(shape[-1], str):
                    domains[shape[-1]] = declared["dimension_ranges"][shape[-1]]
                continue
            if not expr.free_symbols <= ranges.keys():
                raise ValueError(
                    f"{node.name}/{desc.name}: cannot derive output bounds for a data-dependent dimension"
                )
            domain = bound_sympy(expr, ranges)
            if (
                not domain.lower.is_Integer
                or not domain.upper.is_Integer
                or domain.lower < 0
            ):
                raise ValueError(
                    f"{node.name}/{desc.name}: cannot derive finite nonnegative output bounds for {expr}"
                )
            if domain.lower == domain.upper:
                shape.append(int(domain.lower))
                continue
            step = 1
            try:
                polynomial = sympy.Poly(expr, *sorted(expr.free_symbols, key=str))
                if polynomial.total_degree() == 1:
                    step = (
                        math.gcd(
                            *(
                                abs(int(c))
                                for powers, c in polynomial.terms()
                                if any(powers)
                            )
                        )
                        or 1
                    )
            except sympy.PolynomialError:
                pass
            symbol = identities.setdefault(
                expr, f"__leapp_output_{node.name.encode().hex()}_{len(identities)}"
            )
            shape.append(symbol)
            domains[symbol] = {"min": int(domain.lower), "max": int(domain.upper)}
            if step != 1:
                domains[symbol]["step"] = step
        inferred = {"shape": shape}
        if domains:
            inferred["dimension_ranges"] = domains
        for index, axis in enumerate(getattr(desc.semantics, "axes", None) or []):
            if axis is None:
                continue
            if isinstance(shape[index], str) and axis.names is not None:
                raise ValueError(
                    "Inferred variable output axis cannot have fixed exhaustive names"
                )
            if axis.is_variable and not size_domain_contains(
                size_bounds(inferred, index), axis.size_bounds
            ):
                raise ValueError(
                    f"{desc.name}: axis {index} length declaration conflicts with inferred contract"
                )
        desc.shape_contract = inferred
    for _, inputs, outputs in node._build_validation_examples():
        for desc, value in zip(
            node.inputs + node.outputs, list(inputs) + list(outputs)
        ):
            validate_shape_contract(
                get_shape_contract(desc), value.shape, name=f"{node.name}/{desc.name}"
            )


def prepare_shape_contracts(node, *, value_dependent=False):
    """Build the node's input contracts and, if any is variable, infer its outputs."""
    output_requested = any(
        axis is not None
        and axis.is_variable
        and axis.size_bounds[0] != axis.size_bounds[1]
        for desc in node.outputs
        for axis in (getattr(desc.semantics, "axes", None) or [])
    )
    if not (has_variable_inputs(node) or output_requested or value_dependent):
        return
    for desc in node.inputs:
        if desc.has_source and desc.source_node.node_index < node.node_index:
            source = next(
                (d for d in desc.source_node.outputs if d.port == desc.port), None
            )
            if source is None:
                _get_logger().fatal(
                    f"Missing producer port for {node.name}/{desc.name}",
                    error_type=ValueError,
                )
            inherit_shape_contract(source, desc, node.name)
        else:
            desc.shape_contract = build_declared_shape_contract(desc, node.name)
    if not node.exports_model:
        for desc in node.outputs:
            desc.shape_contract = build_declared_shape_contract(desc, node.name)
        return
    if (
        value_dependent
        or output_requested
        or any(
            isinstance(size, str)
            for d in node.inputs
            for size in get_shape_contract(d)["shape"]
        )
    ):
        if not node.export_backend.supports_variable_shapes:
            _get_logger().fatal(
                f"{node.name}: variable axes are unsupported by the {node.backend} "
                "export backend",
                error_type=ValueError,
            )
        # Functionalization drops this marker, which is safe: torch.export
        # re-traces the size reads as symbolic sizes the legacy exporter keeps.
        if node.backend == "onnx-torchscript" and any(
            n.meta.get("leapp_numpy_size") for n in node.m.graph.nodes
        ):
            _get_logger().fatal(
                f"{node.name}: a NumPy operation reads a variable size, which the "
                "onnx-torchscript backend freezes; use onnx-dynamo or pt2",
                error_type=ValueError,
            )
        for desc in node.inputs:
            # A later producer is checked once its output contract is known.
            if (
                desc.has_source
                and desc.source_node.node_index >= node.node_index
                and any(
                    isinstance(size, str) for size in get_shape_contract(desc)["shape"]
                )
            ):
                _get_logger().fatal(
                    f"{node.name}/{desc.name}: Variable feedback-state shapes are "
                    "outside the current variable-shape subset",
                    error_type=ValueError,
                )
        _reject_dimensions_fixed_by_writes(node)
        node.shape_program = export_shape_program(node)
        _infer_output_bounds(node, node.shape_program, value_dependent=value_dependent)


def validate_feedback_shape_contracts(nodes):
    """Reject a variable shape carried over a feedback edge or a state update.

    ``prepare_shape_contracts`` sees a consumer before its later producer, so
    an edge into a consumer with no variable input of its own is checked here,
    once every contract is known.
    """
    for node in nodes:
        for desc in node.inputs:
            if not (desc.has_source and desc.source_node.node_index >= node.node_index):
                continue
            source = next(
                (d for d in desc.source_node.outputs if d.port == desc.port), None
            )
            if source is not None and any(
                isinstance(size, str) for size in get_shape_contract(source)["shape"]
            ):
                _get_logger().fatal(
                    f"{desc.source_node.name}/{source.name} -> {node.name}/{desc.name}: "
                    "Variable feedback-state shapes are outside the current "
                    "variable-shape subset",
                    error_type=ValueError,
                )
        for state, update in node.state_feedback_pairs():
            if any(
                isinstance(size, str) for size in get_shape_contract(update)["shape"]
            ):
                _get_logger().fatal(
                    f"{node.name}/{state.name}: Variable feedback-state shapes are "
                    "outside the current variable-shape subset",
                    error_type=ValueError,
                )
