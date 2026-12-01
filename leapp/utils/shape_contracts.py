#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Per-port size domains, YAML normalization, and boundary validation."""

import copy
import json
import math
from dataclasses import replace
from typing import TypedDict

from leapp.utils.logging import _get_logger
from leapp.utils.yaml_utils import CompactYamlList


class _DimensionBounds(TypedDict):
    min: int
    max: int


class DimensionRange(_DimensionBounds, total=False):
    step: int


class ShapeContract(TypedDict, total=False):
    shape: list[int | str | None]
    dimension_ranges: dict[str, DimensionRange]


def has_variable_axis_declaration(desc):
    """Whether the port's semantics declare a variable axis."""
    axes = getattr(desc.semantics, "axes", None) or []
    return any(a is not None and a.is_variable for a in axes)


def has_variable_inputs(node, seen=None):
    """Whether an input of the node, or of any producer, declares a variable axis."""
    seen = set() if seen is None else seen
    if id(node) in seen:
        return False
    seen.add(id(node))
    return any(
        has_variable_axis_declaration(d)
        or (d.has_source and has_variable_inputs(d.source_node, seen))
        for d in node.inputs
    )


def get_shape_contract(desc) -> ShapeContract:
    """Return the port's contract; without one, the captured shape is fixed."""
    if hasattr(desc, "shape_contract"):
        return desc.shape_contract
    return {"shape": list(desc.shape)}


def size_bounds(contract, index):
    """Return the first size, last admitted size, and step of one dimension."""
    dimension = contract["shape"][index]
    if isinstance(dimension, int):
        return dimension, dimension, 1
    bounds = contract["dimension_ranges"][dimension]
    first, step = bounds["min"], bounds.get("step", 1)
    return first, first + (bounds["max"] - first) // step * step, step


def size_domain_contains(offered, accepted):
    """Whether every offered size is admitted by the receiving dimension."""
    lo, hi, step = offered
    minimum, maximum, stride = accepted
    return (
        minimum <= lo <= hi <= maximum
        and (lo - minimum) % stride == 0
        and (lo == hi or step % stride == 0)
    )


def serialize_shape_axes(desc, axes):
    """Add independent bounds to variable axes without modifying semantic metadata."""
    contract = get_shape_contract(desc)
    axes = copy.deepcopy(axes)
    if any(isinstance(size, str) for size in contract["shape"]):
        axes.extend([None] * (len(contract["shape"]) - len(axes)))
    for index, dimension in enumerate(contract["shape"]):
        if isinstance(dimension, str):
            minimum, maximum, step = size_bounds(contract, index)
            axes[index] = {
                **(axes[index] or {}),
                "size": CompactYamlList(
                    [minimum, maximum] + ([step] if step != 1 else [])
                ),
            }
        elif index < len(axes) and axes[index] and "size" in axes[index]:
            axes[index].pop("size")
            axes[index] = axes[index] or None
    return axes


def declares_variable_axis(description) -> bool:
    """Whether a serialized shape marks a variable dimension with -1."""
    shape = description["shape"]
    return -1 in (json.loads(shape) if isinstance(shape, str) else shape)


def parse_shape_contract(description) -> ShapeContract:
    """Read per-port bounds; local symbols are never shared between ports."""
    raw_shape = description["shape"]
    shape = list(json.loads(raw_shape) if isinstance(raw_shape, str) else raw_shape)
    if any(type(size) is not int or size < -1 for size in shape):
        raise ValueError("shape must contain nonnegative integers or -1")
    axes = description.get("axes") or []
    ranges: dict[str, DimensionRange] = {}
    for index, dimension in enumerate(shape):
        if dimension != -1:
            continue
        size = (axes[index] or {}).get("size") if index < len(axes) else None
        if not isinstance(size, (list, tuple)) or not 1 <= len(size) <= 3:
            raise ValueError(f"Variable dimension {index} requires an axis size range")
        if any(type(value) is not int for value in size):
            raise ValueError("Axis size range must contain integers")
        minimum, maximum = (1, size[0]) if len(size) == 1 else size[:2]
        step = size[2] if len(size) == 3 else 1
        if minimum < 0 or maximum < minimum or step < 1:
            raise ValueError("Axis size range requires 0 <= min <= max and step > 0")
        symbol = f"axis_{index}"
        shape[index] = symbol
        ranges[symbol] = {"min": minimum, "max": maximum}
        if step != 1:
            ranges[symbol]["step"] = step
    result: ShapeContract = {"shape": shape}
    if ranges:
        result["dimension_ranges"] = ranges
    validate_shape_contract(result, get_capture_shape(description))
    return result


def get_shape_contract_version(specifications: list[ShapeContract]) -> int:
    """Return 2 when a public size range uses a step, else 1."""
    return (
        2
        if any(
            any("step" in b for b in s.get("dimension_ranges", {}).values())
            for s in specifications
        )
        else 1
    )


def build_declared_shape_contract(
    desc, prefix: str, *, only_declared: bool = False
) -> ShapeContract:
    """Build axis length constraints, optionally ignoring undeclared dimensions."""
    shape = [None] * len(desc.shape) if only_declared else list(desc.shape)
    ranges: dict[str, DimensionRange] = {}
    for i, axis in enumerate(getattr(desc.semantics, "axes", None) or []):
        if axis is None or not axis.is_variable:
            continue
        minimum, maximum, step = axis.size_bounds
        # A one-size domain is fixed, even when explicitly declared.
        if minimum == maximum:
            shape[i] = minimum
            continue
        symbol = f"__leapp_axis_{prefix.encode().hex()}_{desc.name.encode().hex()}_{i}"
        bounds = {"min": minimum, "max": maximum}
        if step != 1:
            bounds["step"] = step
        ranges[symbol] = bounds
        shape[i] = symbol
    result: ShapeContract = {"shape": shape}
    if ranges:
        result["dimension_ranges"] = ranges
    validate_shape_contract(result, desc.shape, name=desc.name)
    return result


def validate_shape_contract(contract, actual, *, name="tensor"):
    """Validate one tensor against its own rank, fixed sizes, bounds, and step."""
    if len(actual) != len(contract["shape"]):
        raise ValueError(
            f"{name}: expected rank {len(contract['shape'])}, got {len(actual)}"
        )
    for index, (dimension, size) in enumerate(zip(contract["shape"], actual)):
        if dimension is None:
            continue
        if isinstance(dimension, int):
            if size != dimension:
                raise ValueError(
                    f"{name}: expected fixed dimension {dimension}, got {size}"
                )
            continue
        minimum, maximum, step = size_bounds(contract, index)
        if not minimum <= size <= maximum:
            raise ValueError(
                f"{name}: dimension {index} must be in [{minimum}, {maximum}], got {size}"
            )
        if (size - minimum) % step:
            raise ValueError(
                f"{name}: dimension {index} must follow step {step} from {minimum}, got {size}"
            )


def get_capture_shape(specification):
    """Return concrete allocation sizes, using example_shape for variable ports."""
    shape = specification["shape"]
    shape = json.loads(shape) if isinstance(shape, str) else shape
    if -1 not in shape:
        return shape
    example = specification.get("example_shape")
    if (
        not isinstance(example, (list, tuple))
        or len(example) != len(shape)
        or any(type(size) is not int or size < 0 for size in example)
        or any(
            expected != -1 and expected != actual
            for expected, actual in zip(shape, example)
        )
    ):
        raise ValueError(
            "Variable shape requires a concrete example_shape matching its rank and fixed dimensions"
        )
    return example


def inherit_shape_contract(source, target, prefix):
    """Inherit undeclared axes and check explicit consumer domains for containment."""
    offered = get_shape_contract(source)
    if len(offered["shape"]) != len(target.shape):
        raise ValueError("Connected ranks conflict")
    requested = build_declared_shape_contract(target, prefix)
    result = copy.deepcopy(offered)
    for index, axis in enumerate(getattr(target.semantics, "axes", None) or []):
        if axis is None:
            continue
        if axis.names is not None and isinstance(offered["shape"][index], str):
            raise ValueError(
                "Inherited variable axis cannot have fixed exhaustive names"
            )
        if axis.is_variable:
            if not size_domain_contains(
                size_bounds(offered, index), size_bounds(requested, index)
            ):
                raise ValueError(
                    f"{target.name}: axis {index} length declaration conflicts with producer bounds"
                )
            if size_bounds(offered, index) == size_bounds(requested, index):
                continue
            dimension = requested["shape"][index]
            result["shape"][index] = dimension
            if isinstance(dimension, str):
                result.setdefault("dimension_ranges", {})[dimension] = requested[
                    "dimension_ranges"
                ][dimension]
    used = {d for d in result["shape"] if isinstance(d, str)}
    if "dimension_ranges" in result:
        result["dimension_ranges"] = {
            s: b for s, b in result["dimension_ranges"].items() if s in used
        }
    target.shape_contract = result


def _declared_axis_bounds(semantics):
    return [
        a.size_bounds if a is not None and a.is_variable else None
        for a in getattr(semantics, "axes", None) or []
    ]


def merge_alias_axis_lengths(desc, semantics, alias):
    """Intersect explicit alias declarations while preserving the port's metadata."""
    previous = desc.semantics
    old, new = _declared_axis_bounds(previous), _declared_axis_bounds(semantics)
    if not any(limit is not None for limit in old + new):
        if previous is None and semantics is not None:
            desc.init_semantics(replace(semantics, name=None))
        return
    declarations = dict(
        getattr(desc, "_axis_length_declarations", {name: old for name in desc.aliases})
    )
    declarations[alias] = new
    axes = list(getattr(previous, "axes", None) or [None] * len(desc.shape))
    for index, incoming in enumerate(getattr(semantics, "axes", None) or []):
        if incoming is None or not incoming.is_variable:
            continue
        existing = axes[index]
        bounds = incoming.size_bounds
        if existing is not None and existing.is_variable:
            offered = existing.size_bounds
            if offered == bounds:
                continue
            minimum, maximum = max(offered[0], bounds[0]), min(offered[1], bounds[1])
            step = math.lcm(offered[2], bounds[2])
            # Both declarations admit this captured length, so it anchors their
            # common progression without solving symbolic relationships.
            example = desc.shape[index]
            minimum += (example - minimum) % step
            maximum -= (maximum - example) % step
            if minimum > maximum:
                raise ValueError(
                    f"{desc.name}/{alias}: alias size bounds do not overlap"
                )
            bounds = (minimum, maximum, step if minimum != maximum else 1)
            _get_logger().warning(
                f"Aliased inputs '{desc.name}' and '{alias}' have different size "
                f"bounds on axis {index}: {offered} and {incoming.size_bounds}; "
                f"using intersected size bounds {bounds}"
            )
        axes[index] = replace(
            existing if existing is not None else incoming, size=bounds
        )
    desc.init_semantics(
        replace(
            previous if previous is not None else semantics, axes=axes, name=desc.name
        )
    )
    desc._axis_length_declarations = declarations


def validate_reentry_variable_axes(metadata, descriptions):
    """Reject a re-entry that changes a port's variable declarations.

    Re-entry may add metadata; changing the accepted shapes needs a new capture.
    """
    for desc in descriptions:
        for name in desc.aliases:
            current = metadata.get(name)
            if current is None:
                continue
            old = getattr(desc, "_axis_length_declarations", {}).get(
                name, _declared_axis_bounds(desc.semantics)
            )
            new = _declared_axis_bounds(current)
            if old != new and any(limit is not None for limit in old + new):
                _get_logger().fatal(
                    f"{name}: length declarations changed on re-entry; recapture the node",
                    error_type=ValueError,
                )
