#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import inspect
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

import leapp
from leapp import (
    Axis,
    AxisKind,
    ExpressionFrame,
    Kind,
    TensorSemantics,
)
from leapp.leapp import _MANAGER as annotate
from leapp.leapp_graph.leapp_node import LeappNode
from leapp.utils.tensor_description import TensorDescription


@pytest.mark.parametrize("axis_kind", [AxisKind.SYSTEM, "system"])
def test_system_axis_yaml(axis_kind):
    ref = torch.zeros(2, 3)
    annotation = leapp.joint_position(
        "q",
        ref,
        axes=[
            Axis(axis_kind, names=["machine0", "machine1"]),
            Axis(AxisKind.ELEMENT, names=["joint0", "joint1", "joint2"]),
        ],
    )
    entry = yaml.safe_load(yaml.dump(TensorDescription("q", ref, annotation).dict()))
    assert entry["axes"] == [
        {"kind": "system", "names": ["machine0", "machine1"]},
        {"kind": "element", "names": ["joint0", "joint1", "joint2"]},
    ]
    assert entry["shape"] == [2, 3]


def test_partial_and_custom_axes_yaml():
    ref = torch.zeros(2, 3, 4, 5)
    annotation = TensorSemantics(
        "tokens",
        ref,
        kind="embedding",
        axes=[Axis(names=["a", "b"]), Axis("token"), None, Axis(AxisKind.COMPONENT)],
    )
    entry = yaml.safe_load(
        yaml.dump(TensorDescription("tokens", ref, annotation).dict())
    )
    assert entry["axes"] == [
        {"names": ["a", "b"]},
        {"kind": "token"},
        None,
        {"kind": "component"},
    ]
    assert entry["kind"] == "embedding"
    assert entry["shape"] == [2, 3, 4, 5]
    assert "is_setpoint" not in entry


@pytest.mark.parametrize("axes", [[], [None, None], [Axis(names=["a"])]])
def test_axis_shape_mismatch(axes):
    with pytest.raises(ValueError):
        TensorSemantics("x", torch.zeros(2), axes=axes)


@pytest.mark.parametrize("period", [0, -1, float("nan"), float("inf"), True])
def test_invalid_time_period(period):
    with pytest.raises(ValueError):
        Axis("time", period_ms=period)


def test_time_axis_metadata_and_constraints():
    metadata = leapp.joint_effort(
        "actions",
        torch.zeros(4, 2),
        axes=[Axis(AxisKind.TIME, period_ms=100), Axis(AxisKind.ELEMENT)],
    ).to_dict()
    assert metadata["axes"][0] == {"kind": "time", "period_ms": 100}
    with pytest.raises(ValueError, match="requires period_ms"):
        Axis("time")
    with pytest.raises(ValueError, match="only valid for a time axis"):
        Axis("token", period_ms=100)
    with pytest.raises(ValueError, match="at most one time"):
        TensorSemantics(
            "x",
            torch.zeros(2, 2),
            axes=[Axis("time", period_ms=1), Axis("time", period_ms=2)],
        )


@pytest.mark.parametrize(
    "expressed_in, expected",
    [
        (ExpressionFrame.SELF, {"selector": "self"}),
        (ExpressionFrame.REFERENCE, {"selector": "reference"}),
        ("self", {"frame": "self"}),
        ("world", {"frame": "world"}),
    ],
)
def test_expression_selector_is_distinct_from_frame_name(expressed_in, expected):
    annotation = leapp.frame_twist(
        "v", torch.zeros(6), reference="base", expressed_in=expressed_in
    )
    assert annotation.to_dict()["spatial"]["expressed_in"] == expected


@pytest.mark.parametrize("kind", [Kind.FRAME_TWIST, Kind.FRAME_WRENCH])
def test_direct_spatial_defaults(kind):
    assert (
        TensorSemantics("x", torch.zeros(6), kind=kind).to_dict()["spatial"][
            "expressed_in"
        ]
        is None
    )


@pytest.mark.parametrize(
    "kind",
    [
        Kind.FRAME_POSE,
        "frame/position",
        Kind.FRAME_ORIENTATION,
        Kind.FRAME_WRENCH,
        "frame/force_application_position",
        "custom_quantity",
        None,
    ],
)
@pytest.mark.parametrize(
    "expression, expected",
    [
        ("base", {"frame": "base"}),
        (ExpressionFrame.SELF, {"selector": "self"}),
    ],
)
def test_generic_spatial_metadata_survives_yaml_export(kind, expression, expected):
    ref = torch.zeros(3)
    annotation = TensorSemantics(
        "value",
        ref,
        kind=kind,
        reference="base",
        expressed_in=expression,
    )
    entry = yaml.safe_load(
        yaml.dump(TensorDescription("value", ref, annotation).dict())
    )
    assert entry["spatial"] == {"reference": "base", "expressed_in": expected}


def test_spatial_helper_signatures_and_required_arguments():
    ref = torch.zeros(6)
    with pytest.raises(TypeError):
        leapp.frame_pose("pose", ref, reference="world", expressed_in="world")
    with pytest.raises(TypeError):
        leapp.frame_wrench("w", ref, reference="world")
    with pytest.raises(ValueError, match="cannot use REFERENCE"):
        leapp.frame_wrench("w", ref, expressed_in=ExpressionFrame.REFERENCE)
    assert leapp.frame_twist("v", ref).to_dict()["spatial"] == {
        "reference": None,
        "expressed_in": None,
    }
    assert leapp.frame_twist("v", ref, expressed_in=None).to_dict()["spatial"] == {
        "reference": None,
        "expressed_in": None,
    }
    assert (
        leapp.frame_twist("v", ref, expressed_in=ExpressionFrame.REFERENCE).reference
        is None
    )
    assert leapp.frame_pose("p", torch.zeros(7)).to_dict()["spatial"] == {
        "reference": None
    }


@pytest.mark.parametrize("axis_kind", [AxisKind.COMPONENT, "component"])
def test_helper_checks_components_beyond_generic_constructor(axis_kind):
    axes = [Axis(axis_kind, names=["r", "g", "b"])]
    ref = torch.zeros(3)
    TensorSemantics("v", ref, kind=Kind.FRAME_TWIST, axes=axes, reference="base")
    with pytest.raises(ValueError, match="components"):
        leapp.frame_twist("v", ref, axes=axes, reference="base")
    # An unspecified layout remains valid.
    assert leapp.frame_twist("v", ref, reference="base").axes is None


HELPER_COMPONENTS = [
    (leapp.point_cloud, ["x", "y", "z"]),
    (leapp.force_application_position, ["x", "y", "z"]),
    (leapp.frame_pose, ["x", "y", "z", "qx", "qy", "qz", "qw"]),
    (leapp.frame_position, ["x", "y", "z"]),
    (leapp.frame_orientation, ["qx", "qy", "qz", "qw"]),
    (leapp.frame_twist, ["x", "y", "z", "angular_x", "angular_y", "angular_z"]),
    (leapp.frame_linear_velocity, ["x", "y", "z"]),
    (leapp.frame_angular_velocity, ["angular_x", "angular_y", "angular_z"]),
]


@pytest.mark.parametrize("helper, components", HELPER_COMPONENTS)
@pytest.mark.parametrize("selection", ["reordered", "subset", "single", "empty"])
def test_helpers_preserve_component_subsets_and_order(helper, components, selection):
    names = {
        "reordered": components[::-1],
        "subset": components[::2],
        "single": components[-1:],
        "empty": [],
    }[selection]
    annotation = helper(
        "value", torch.zeros(len(names)), axes=[Axis("component", names=names)]
    )
    assert annotation.to_dict()["axes"][0]["names"] == names


@pytest.mark.parametrize("helper, components", HELPER_COMPONENTS)
@pytest.mark.parametrize("invalid", ["duplicate", "unknown"])
def test_helpers_reject_duplicate_and_unknown_components(helper, components, invalid):
    names = [components[0], components[0] if invalid == "duplicate" else "unknown"]
    with pytest.raises(ValueError, match="components"):
        helper("value", torch.zeros(len(names)), axes=[Axis("component", names=names)])


@pytest.mark.parametrize(
    "helper, names",
    [
        (leapp.frame_twist, ["vx", "vy", "vz", "wx", "wy", "wz"]),
        (leapp.frame_linear_velocity, ["vx", "vy", "vz"]),
        (leapp.frame_angular_velocity, ["wx", "wy", "wz"]),
    ],
)
def test_velocity_helpers_reject_old_component_names(helper, names):
    with pytest.raises(ValueError, match="components"):
        helper("value", torch.zeros(len(names)), axes=[Axis("component", names=names)])


# Kind.STRING's helper, leapp.string(), takes a Python string rather than a tensor.
TENSOR_KINDS = [kind for kind in Kind if kind is not Kind.STRING]


@pytest.mark.parametrize("kind", TENSOR_KINDS)
def test_all_kinds_have_public_helpers(kind):
    helper = getattr(leapp, kind.name.lower())
    assert (
        inspect.signature(helper).parameters["ref"].default is inspect.Parameter.empty
    )
    with pytest.raises(TypeError, match="ref"):
        helper("value")
    kwargs = (
        {"reference": "base"}
        if "reference" in inspect.signature(helper).parameters
        else {}
    )
    annotation = helper("value", torch.zeros(1), **kwargs)
    assert annotation.kind == kind
    assert annotation.axes is None
    assert annotation.is_setpoint is None


@pytest.mark.parametrize(
    "ref",
    [torch.zeros(3, 4, 5, dtype=torch.uint8), np.zeros((3, 4, 5), dtype=np.uint8)],
)
def test_image_preserves_tensor_dtype_and_partial_axes(ref):
    annotation = leapp.image(
        "camera", ref, axes=[Axis("component", names=["r", "g", "b"]), None, None]
    )
    assert annotation.ref is ref
    entry = TensorDescription("camera", ref, annotation).dict()
    assert entry["dtype"] == "uint8"
    assert entry["shape"] == [3, 4, 5]


@pytest.mark.parametrize(
    "factory",
    [TensorSemantics, *[getattr(leapp, k.name.lower()) for k in TENSOR_KINDS]],
)
@pytest.mark.parametrize(
    "kwargs", [{}, {"is_setpoint": None}, {"is_setpoint": False}, {"is_setpoint": True}]
)
def test_optional_setpoint_yaml(factory, kwargs):
    ref = torch.zeros(1)
    annotation = factory("value", ref, **kwargs)
    entry = yaml.safe_load(
        yaml.dump(TensorDescription("value", ref, annotation).dict())
    )
    expected = kwargs.get("is_setpoint")
    assert annotation.is_setpoint is expected
    if expected is None:
        assert "is_setpoint" not in entry
    else:
        assert entry["is_setpoint"] is expected


def test_setpoint_updates_preserve_false_and_clear_with_none():
    annotation = leapp.joint_position("q", torch.zeros(1), is_setpoint=True)
    annotation.update({"is_setpoint": False})
    assert annotation.to_dict()["is_setpoint"] is False
    annotation.update({"is_setpoint": None})
    assert "is_setpoint" not in annotation.to_dict()


@pytest.mark.parametrize("value", [0, 1, "false", "true", [], {}])
def test_setpoint_rejects_non_boolean_values(value):
    with pytest.raises(TypeError, match="boolean or None"):
        TensorSemantics("x", torch.zeros(1), is_setpoint=value)


def test_setpoint_is_boolean_and_not_overridable_in_extra():
    with pytest.raises(TypeError, match="boolean"):
        TensorSemantics("x", torch.zeros(1), is_setpoint="false")
    with pytest.raises(ValueError, match="rather than extra"):
        TensorSemantics(
            "x", torch.zeros(1), kind=Kind.JOINT_POSITION, extra={"is_setpoint": True}
        )


def test_warp_image_metadata_without_native_export_runtime():
    wp = pytest.importorskip("warp")
    ref = wp.zeros((3, 2, 2), dtype=wp.uint8, device="cpu")
    annotation = leapp.image(
        "camera", ref, axes=[Axis("component", names=["r", "g", "b"]), None, None]
    )
    entry = TensorDescription("camera", ref, annotation).dict()
    assert entry["dtype"] == "uint8"
    assert entry["shape"] == [3, 2, 2]


def test_update_preserves_spatial_defaults_and_custom_metadata():
    annotation = leapp.frame_twist("v", torch.zeros(6), reference="base")
    annotation.update({"axes": [Axis("component")], "description": "measured"})
    assert annotation.to_dict()["spatial"]["expressed_in"] is None
    assert annotation.to_dict()["description"] == "measured"
    with pytest.raises(TypeError, match="kind must"):
        TensorSemantics("x", torch.zeros(1), kind=42, axes=[None])


@pytest.mark.parametrize("expression", [ExpressionFrame.SELF, None, "base"])
def test_force_application_position(expression):
    axes = [
        Axis(AxisKind.ELEMENT, names=["tool"]),
        Axis(AxisKind.COMPONENT, names=["z", "x", "y"]),
    ]
    annotation = leapp.force_application_position(
        "point", torch.zeros(1, 3), axes=axes, expressed_in=expression
    )
    assert annotation.kind == Kind.FORCE_APPLICATION_POSITION
    assert annotation.expressed_in == expression
    with pytest.raises(ValueError, match="REFERENCE"):
        leapp.force_application_position(
            "point", torch.zeros(1, 3), expressed_in=ExpressionFrame.REFERENCE
        )
    axes[1] = Axis(AxisKind.COMPONENT, names=["vx", "vy", "vz"])
    with pytest.raises(ValueError, match="components"):
        leapp.force_application_position("point", torch.zeros(1, 3), axes=axes)


@pytest.mark.parametrize(
    "helper", [leapp.frame_twist, leapp.frame_wrench, leapp.force_application_position]
)
def test_omission_and_none_both_mean_world(helper):
    ref = torch.zeros(3)
    assert (
        helper("value", ref).to_dict()
        == helper("value", ref, expressed_in=None).to_dict()
    )
    assert helper("value", ref).expressed_in is None
    assert (
        helper("value", ref, expressed_in=ExpressionFrame.SELF).expressed_in
        is ExpressionFrame.SELF
    )
    assert helper("value", ref, expressed_in="world").to_dict()["spatial"][
        "expressed_in"
    ] == {"frame": "world"}


@pytest.mark.parametrize("kind", [*leapp.InputKindEnum, *leapp.OutputKindEnum])
def test_existing_enum_yaml_is_preserved(kind):
    ref = torch.zeros(2)
    annotation = TensorSemantics("q", ref, kind, ["hip", "knee"], {"units": "rad"})
    entry = yaml.safe_load(yaml.dump(TensorDescription("q", ref, annotation).dict()))
    assert entry == {
        "name": "q",
        "dtype": "float32",
        "shape": [2],
        "type": "tensor",
        "kind": kind.value,
        "element_names": [["hip", "knee"]],
        "units": "rad",
    }


def test_existing_constructor_and_temporal_update_are_preserved():
    annotation = TensorSemantics(
        "actions",
        torch.zeros(2, 3),
        leapp.OutputKindEnum.JOINT_TORQUES,
        [leapp.TemporalAxis(20), ["hip", "knee", "ankle"]],
        {"units": "Nm"},
    )
    annotation.update({"description": "commands"})
    assert annotation.to_dict() == {
        "kind": leapp.OutputKindEnum.JOINT_TORQUES,
        "element_names": ["__temporal_axis__", ["hip", "knee", "ankle"]],
        "temporal_period_ms": 20,
        "units": "Nm",
        "description": "commands",
    }
    params = inspect.signature(TensorSemantics).parameters
    for name in ("axes", "is_setpoint", "reference", "expressed_in"):
        assert params[name].kind == inspect.Parameter.KEYWORD_ONLY


@pytest.mark.parametrize("kind", ["frame/twist", "frame/custom", "", 42, None])
def test_existing_custom_metadata_is_not_reinterpreted(kind):
    extra = {"axes": "custom", "spatial": {"custom": True}, "is_setpoint": "custom"}
    annotation = TensorSemantics("x", torch.zeros(1), kind=kind, extra=extra.copy())
    expected = dict(extra)
    if kind is not None:
        expected["kind"] = kind
    assert annotation.to_dict() == expected
    annotation.update({"reference": "custom"})
    assert annotation.to_dict() == {**expected, "reference": "custom"}
    assert annotation.reference is None


def test_legacy_extra_keys_remain_extra_during_update():
    annotation = TensorSemantics("x", torch.zeros(1))
    metadata = {"axes": "custom", "is_setpoint": "custom", "expressed_in": "custom"}
    annotation.update(metadata)
    assert annotation.extra == metadata
    assert annotation.to_dict() == metadata


def test_axis_formats_are_mutually_exclusive():
    with pytest.raises(ValueError, match="either element_names or axes"):
        TensorSemantics(
            "x", torch.zeros(1), element_names=["joint"], axes=[Axis("element")]
        )


def test_existing_enums_can_use_experimental_axes():
    annotation = TensorSemantics(
        "q",
        torch.zeros(1),
        kind=leapp.InputKindEnum.JOINT_POSITION,
        axes=[Axis(AxisKind.ELEMENT, names=["joint"])],
    )
    entry = TensorDescription("q", annotation.ref, annotation).dict()
    assert entry["kind"] == "state/joint/position"
    assert entry["axes"] == [{"kind": "element", "names": ["joint"]}]


def _node_port_semantics(node, direction, index=0):
    port = node.get_description()[direction][index]
    return {
        key: value
        for key, value in port.items()
        if key not in {"name", "dtype", "shape", "type"}
    }


@pytest.fixture
def semantic_session(tmp_path):
    leapp.start("semantics", save_path=str(tmp_path))
    try:
        yield tmp_path / "semantics"
    finally:
        if leapp.ExportManager.is_interpret_graph_enabled():
            leapp.stop()
        annotate.reset_nodes()


def _capture_semantic_policy(backend="jit"):
    x = leapp.annotate.input_tensors("policy", {"state": torch.tensor([1.0, 2.0])})
    leapp.annotate.output_tensors("policy", {"action": x * 2}, export_with=backend)


def test_metadata_without_values_validates_intrinsic_rules():
    assert TensorSemantics("value").ref is None
    with pytest.raises(TypeError, match="traceable"):
        TensorSemantics("value", ref=[1, 2])
    with pytest.raises(ValueError, match="at most one time"):
        TensorSemantics("value", axes=[Axis("time", period_ms=1)] * 2)
    with pytest.raises(TypeError, match="Axis or None"):
        TensorSemantics("value", axes=[{}])


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"ref": torch.zeros(1), "kind": Kind.STRING}, "requires a Python string"),
        ({"ref": "text", "kind": Kind.IMAGE}, "must use Kind.STRING"),
        ({"ref": "text", "axes": [Axis(size=(3, 4))]}, "max_bytes"),
        ({"kind": "string", "axes": [None, Axis("element", size=(8,))]}, "max_bytes"),
        ({"ref": "text", "extra": {"kind": "prompt"}}, "kind in extra"),
        # Strings still serialize the shared fields, so check them too.
        ({"ref": "text", "is_setpoint": "false"}, "is_setpoint"),
        ({"ref": "text", "expressed_in": 5}, "expressed_in"),
        ({"ref": "text", "extra": {"axes": 1}}, "rather than extra"),
    ],
)
def test_string_kind_is_reserved_for_python_strings(kwargs, error):
    """String declarations fail where they are written, not during capture."""
    with pytest.raises((TypeError, ValueError), match=error):
        TensorSemantics("prompt", **kwargs)


@pytest.mark.parametrize(
    "direction,name,kwargs",
    [
        ("inputs", "state", {"kind": Kind.STRING}),
        ("outputs", "action", {"kind": Kind.STRING}),
        # extra is serialized last, so it must not smuggle the kind in.
        ("inputs", "state", {"extra": {"kind": "string"}}),
    ],
)
def test_string_kind_is_rejected_on_tensor_ports(
    semantic_session, direction, name, kwargs
):
    """Without a ref, only the captured port shows a declaration is misplaced."""
    _capture_semantic_policy()
    leapp.annotate.set_semantics(
        "policy", **{direction: [TensorSemantics(name, **kwargs)]}
    )
    leapp.stop()
    with pytest.raises(ValueError, match="reserved for string inputs"):
        leapp.compile_graph(visualize=False)


@pytest.mark.parametrize(
    "direction,name",
    [
        ("inputs", "typo"),
        ("outputs", "typo"),
        ("states", "typo"),
        ("inputs", "action"),
        ("outputs", "state"),
        ("states", "state"),
    ],
)
def test_semantics_require_registered_ports_by_default(
    semantic_session, direction, name
):
    _capture_semantic_policy()
    node = annotate.nodes["policy"]
    original = node.get_description()
    with pytest.raises(
        ValueError,
        match="Invalid (input|output) port name.*allow_unregistered_ports=True",
    ):
        leapp.annotate.set_semantics(
            "policy", **{direction: [TensorSemantics(name, kind=Kind.JOINT_VELOCITY)]}
        )
    assert node.get_description() == original


def test_semantics_require_a_registered_node_by_default(semantic_session):
    with pytest.raises(
        ValueError,
        match="Invalid output port name 'action'.*'policy'.*allow_unregistered_ports=True",
    ):
        leapp.annotate.set_semantics("policy", outputs=[TensorSemantics("action")])
    assert not annotate.nodes
    leapp.annotate.set_semantics("policy", inputs=[], outputs=[], states=[])
    assert not annotate.nodes


@pytest.mark.parametrize("value", [None, 0, 1, "true", "false"])
def test_allow_unregistered_ports_requires_boolean(semantic_session, value):
    with pytest.raises(TypeError, match="allow_unregistered_ports must be a boolean"):
        leapp.annotate.set_semantics("policy", allow_unregistered_ports=value)


def test_predefined_semantics_do_not_register_ports_or_disable_later_checks(
    semantic_session,
):
    leapp.annotate.set_semantics(
        "policy",
        outputs=[TensorSemantics("action", kind=Kind.JOINT_EFFORT)],
        allow_unregistered_ports=True,
    )
    with pytest.raises(ValueError, match="Invalid output port name"):
        leapp.annotate.set_semantics(
            "policy", outputs=[TensorSemantics("action", kind=Kind.JOINT_POSITION)]
        )
    node = annotate.nodes["policy"]
    assert not node.inputs and not node.outputs
    entries = node._semantics["outputs"]
    original = entries["action"]
    _capture_semantic_policy()
    assert annotate.nodes["policy"] is node
    assert node._semantics["outputs"] is entries
    assert entries["action"] is original
    assert node.outputs[0].semantics is None
    assert _node_port_semantics(node, "outputs") == {"kind": Kind.JOINT_EFFORT}
    earlier_description = node.get_description()
    leapp.annotate.set_semantics(
        "policy", outputs=[TensorSemantics("action", kind=Kind.JOINT_POSITION)]
    )
    assert _node_port_semantics(node, "outputs") == {"kind": Kind.JOINT_POSITION}
    assert earlier_description["outputs"][0]["kind"] == "joint/effort"
    assert node.outputs[0].semantics is None


@pytest.mark.parametrize("when", ["before", "registered", "captured", "stopped"])
def test_set_semantics_before_compilation(semantic_session, when):
    source_name = "observation.state"
    inputs = [
        TensorSemantics(
            source_name,
            kind=Kind.JOINT_POSITION,
            axes=[Axis("element", names=["a", "b"])],
        )
    ]
    outputs = [
        TensorSemantics(
            "action", kind=Kind.JOINT_EFFORT, axes=[Axis("element", names=["a", "b"])]
        )
    ]

    def set_metadata():
        leapp.annotate.set_semantics(
            "policy",
            inputs=inputs,
            outputs=outputs,
            allow_unregistered_ports=when in ("before", "registered"),
        )

    if when == "before":
        set_metadata()
        node = annotate.nodes["policy"]
        assert not node.inputs and not node.outputs
    x = leapp.annotate.input_tensors("policy", {source_name: torch.tensor([1.0, 2.0])})
    if when == "registered":
        set_metadata()
    leapp.annotate.output_tensors("policy", {"action": x * 2}, export_with="jit")
    if when == "captured":
        set_metadata()
    leapp.stop()
    if when == "stopped":
        set_metadata()
    assert leapp.compile_graph(visualize=False)
    path = semantic_session / "semantics.yaml"
    description = yaml.safe_load(path.read_text())["models"]["policy"]
    assert description["inputs"][0]["name"] == source_name
    assert description["inputs"][0]["kind"] == "joint/position"
    assert description["outputs"][0]["kind"] == "joint/effort"
    assert description["outputs"][0]["axes"] == [
        {"kind": "element", "names": ["a", "b"]}
    ]
    assert inputs[0].ref is None and outputs[0].ref is None
    runtime = leapp.InferenceManager(str(path))
    fresh = torch.tensor([-3.0, 7.0])
    torch.testing.assert_close(
        runtime({f"policy/{source_name}": fresh})["policy/action"], fresh * 2
    )


@pytest.mark.parametrize("allow_unregistered_ports", [False, True])
def test_replacement_is_atomic_and_preserves_other_ports(
    semantic_session, allow_unregistered_ports
):
    leapp.annotate.set_semantics(
        "policy",
        inputs=[TensorSemantics("state", kind=Kind.JOINT_POSITION)],
        outputs=[
            TensorSemantics("action", kind=Kind.JOINT_EFFORT, extra={"units": "Nm"})
        ],
        allow_unregistered_ports=True,
    )
    _capture_semantic_policy()
    node = annotate.nodes["policy"]
    original = node.get_description()
    with pytest.raises(ValueError, match="label count"):
        leapp.annotate.set_semantics(
            "policy",
            inputs=[TensorSemantics("state", kind=Kind.JOINT_VELOCITY)],
            outputs=[
                TensorSemantics(
                    "action", kind=Kind.JOINT_POSITION, axes=[Axis(names=["wrong"])]
                )
            ],
            allow_unregistered_ports=allow_unregistered_ports,
        )
    assert node.get_description() == original
    leapp.annotate.set_semantics(
        "policy", outputs=[TensorSemantics("action", kind=Kind.JOINT_POSITION)]
    )
    assert _node_port_semantics(node, "inputs") == {"kind": Kind.JOINT_POSITION}
    assert _node_port_semantics(node, "outputs") == {"kind": Kind.JOINT_POSITION}
    # Replacement clears omitted fields, including a formerly declared kind.
    leapp.annotate.set_semantics("policy", outputs=[TensorSemantics("action")])
    assert _node_port_semantics(node, "outputs") == {}
    leapp.annotate.set_semantics("policy", inputs=[], outputs=[])
    assert _node_port_semantics(node, "inputs") == {"kind": Kind.JOINT_POSITION}


@pytest.mark.parametrize(
    "bad",
    [
        {"outputs": [TensorSemantics()]},
        {"outputs": [TensorSemantics(" ")]},
        {"outputs": [TensorSemantics("action"), TensorSemantics("action")]},
        {
            "outputs": [
                TensorSemantics("action", kind=Kind.JOINT_POSITION, is_setpoint=True)
            ]
        },
        {"outputs": [TensorSemantics("action", extra={"shape": [99]})]},
        {"inputs": [TensorSemantics("state")], "states": [TensorSemantics("state")]},
    ],
)
def test_invalid_named_semantics_leave_store_unchanged(semantic_session, bad):
    leapp.annotate.set_semantics(
        "policy",
        outputs=[TensorSemantics("action", kind=Kind.JOINT_EFFORT)],
        allow_unregistered_ports=True,
    )
    with pytest.raises(ValueError):
        leapp.annotate.set_semantics("policy", **bad, allow_unregistered_ports=True)
    _capture_semantic_policy()
    assert _node_port_semantics(annotate.nodes["policy"], "outputs") == {
        "kind": Kind.JOINT_EFFORT
    }


def test_deferred_shape_validation_and_unused_names(semantic_session, caplog):
    leapp.annotate.set_semantics(
        "policy",
        inputs=[TensorSemantics("state", axes=[Axis(names=["wrong"])])],
        allow_unregistered_ports=True,
    )
    with pytest.raises(ValueError, match="label count"):
        leapp.annotate.input_tensors("policy", {"state": torch.zeros(2)})
    leapp.annotate.set_semantics(
        "policy",
        inputs=[TensorSemantics("state", kind=Kind.JOINT_POSITION)],
        allow_unregistered_ports=True,
    )
    _capture_semantic_policy()
    leapp.annotate.set_semantics(
        "policy", outputs=[TensorSemantics("typo")], allow_unregistered_ports=True
    )
    leapp.stop()
    assert leapp.compile_graph(visualize=False)
    assert "Unused outputs semantics in 'policy'" in caplog.text
    assert "['typo']" in caplog.text


def test_bound_wrappers_share_store_without_retaining_refs(semantic_session):
    annotation = leapp.joint_position(
        "state", torch.zeros(2), axes=[Axis(names=["a", "b"])]
    )
    leapp.annotate.set_semantics(
        "policy", inputs=[annotation], allow_unregistered_ports=True
    )
    annotation.axes[0].names[0] = "mutated"
    x = leapp.annotate.input_tensors("policy", {"state": torch.ones(2)})
    node = annotate.nodes["policy"]
    assert node.inputs[0].semantics is None
    assert node._semantics["inputs"]["state"].ref is None
    assert node._semantics["inputs"]["state"].axes[0].names == ["a", "b"]
    annotate.nodes["policy"].set_semantics(
        outputs=[TensorSemantics("action", kind=Kind.JOINT_POSITION)],
        allow_unregistered_ports=True,
    )
    leapp.annotate.output_tensors(
        "policy", leapp.joint_effort("action", x + 1), export_with="jit"
    )
    assert _node_port_semantics(annotate.nodes["policy"], "outputs") == {
        "kind": Kind.JOINT_EFFORT
    }
    leapp.annotate.set_semantics(
        "policy", outputs=[TensorSemantics("action", kind=Kind.JOINT_VELOCITY)]
    )
    assert _node_port_semantics(annotate.nodes["policy"], "outputs") == {
        "kind": Kind.JOINT_VELOCITY
    }


def test_raw_reentry_preserves_explicit_replacements(semantic_session):
    for index in range(2):
        if index:
            leapp.annotate.set_semantics(
                "policy", outputs=[TensorSemantics("action", kind=Kind.JOINT_VELOCITY)]
            )
        x = leapp.annotate.input_tensors("policy", {"state": torch.ones(2) * index})
        leapp.annotate.output_tensors("policy", {"action": x * 2}, export_with="jit")
    assert _node_port_semantics(annotate.nodes["policy"], "outputs") == {
        "kind": Kind.JOINT_VELOCITY
    }


@pytest.mark.parametrize("when", ["before", "registered"])
def test_semantics_resolve_adopted_input_names(semantic_session, when):
    data = torch.tensor([1.0, 2.0])
    alias = data.detach()
    annotation = TensorSemantics("alias", kind=Kind.JOINT_POSITION)
    if when == "before":
        leapp.annotate.set_semantics(
            "policy", inputs=[annotation], allow_unregistered_ports=True
        )
    traced = leapp.annotate.input_tensors("policy", {"buffer": data})
    leapp.annotate.input_tensors("policy", {"alias": alias})
    if when == "registered":
        leapp.annotate.set_semantics("policy", inputs=[annotation])
    leapp.annotate.output_tensors("policy", {"action": traced * 2}, export_with="jit")
    node = annotate.nodes["policy"]
    assert [port.name for port in node.inputs] == ["buffer"]
    assert node.inputs[0].semantics is None
    assert _node_port_semantics(node, "inputs") == {"kind": Kind.JOINT_POSITION}
    if when == "before":
        assert set(node._semantics["inputs"]) == {"alias"}
    leapp.annotate.set_semantics(
        "policy", inputs=[TensorSemantics("buffer", kind=Kind.JOINT_VELOCITY)]
    )
    assert set(node._semantics["inputs"]) == {"buffer"}
    leapp.stop()
    assert leapp.compile_graph(visualize=False)
    path = semantic_session / "semantics.yaml"
    port = yaml.safe_load(path.read_text())["models"]["policy"]["inputs"][0]
    assert port["name"] == "buffer" and port["kind"] == "joint/velocity"
    runtime = leapp.InferenceManager(str(path))
    fresh = torch.tensor([7.0, -4.0])
    torch.testing.assert_close(
        runtime({"policy/buffer": fresh})["policy/action"], fresh * 2
    )


def test_duplicate_predefinitions_for_adopted_names_are_rejected(semantic_session):
    data = torch.ones(2)
    alias = data.detach()
    leapp.annotate.set_semantics(
        "policy",
        inputs=[TensorSemantics("buffer"), TensorSemantics("alias")],
        allow_unregistered_ports=True,
    )
    leapp.annotate.input_tensors("policy", {"buffer": data})
    with pytest.raises(ValueError, match="Duplicate semantics for port 'buffer'"):
        leapp.annotate.input_tensors("policy", {"alias": alias})


def test_live_semantics_use_declared_names_after_export_renaming():
    node = LeappNode("policy")
    node.add_input("a", "a", torch.zeros(2))
    node.add_input("b", "b", torch.ones(2))
    node.set_semantics(
        inputs=[
            TensorSemantics("a", kind=Kind.JOINT_POSITION),
            TensorSemantics("b", kind=Kind.JOINT_VELOCITY),
        ]
    )
    node.inputs[0].change_name("b")
    node.inputs[1].change_name("c")
    descriptions = node.get_description()["inputs"]
    assert [(port["name"], port["kind"]) for port in descriptions] == [
        ("b", "joint/position"),
        ("c", "joint/velocity"),
    ]
    assert set(node._semantics["inputs"]) == {"a", "b"}
    assert all(port.semantics is None for port in node.inputs)


def test_visualization_reads_current_node_semantics():
    pytest.importorskip("leapp_visualization")
    from leapp.leapp_graph.visualization_adapter import build_visual_graph

    node = LeappNode("policy")
    node.add_input("state", "state", torch.ones(2))
    for kind in (Kind.JOINT_POSITION, Kind.JOINT_VELOCITY):
        node.set_semantics(inputs=[TensorSemantics("state", kind=kind)])
        visual = build_visual_graph({"policy": node}, [], [], [], [])
        assert visual.nodes[0].inputs[0].kind == kind.value
    assert node.inputs[0].semantics is None


def test_semantics_for_baked_module_buffers_remain_in_store(semantic_session):
    class Normalizer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", torch.tensor([1.0, 2.0]))

        def forward(self, observation):
            return observation - self.mean

    model = Normalizer()
    for index in range(2):
        observation = leapp.annotate.input_tensors(
            "policy", {"obs": torch.full((2,), float(index + 1))}
        )
        leapp.annotate.module("policy", model)
        if index == 0:
            leapp.annotate.set_semantics(
                "policy", inputs=[TensorSemantics("mean", kind=Kind.JOINT_POSITION)]
            )
            node = annotate.nodes["policy"]
            original = node._semantics["inputs"]["mean"]
        leapp.annotate.output_tensors(
            "policy",
            TensorSemantics("mean", model(observation), kind=Kind.JOINT_VELOCITY),
            export_with="jit",
        )
    assert node._semantics["inputs"]["mean"] is original
    assert [port.name for port in node.inputs] == ["obs"]
    leapp.stop()
    assert leapp.compile_graph(visualize=False)
    path = semantic_session / "semantics.yaml"
    description = yaml.safe_load(path.read_text())["models"]["policy"]
    assert [port["name"] for port in description["inputs"]] == ["obs"]
    assert description["outputs"][0]["name"] == "mean"
    assert description["outputs"][0]["kind"] == "joint/velocity"
    runtime = torch.jit.load(str(semantic_session / "policy.pt"), map_location="cpu")
    fresh = torch.tensor([7.0, -4.0])
    torch.testing.assert_close(runtime(fresh), fresh - model.mean)


@pytest.mark.parametrize("value", [torch.zeros(3), torch.zeros(2, dtype=torch.float64)])
def test_pruned_input_name_does_not_bypass_output_validation(value):
    node = LeappNode("policy")
    node.add_output("mean", "mean", torch.zeros(2))
    node.trimmed_inputs.add("mean")
    node.validate_input_and_update_sources("mean", "mean", value)
    with pytest.raises(Exception, match="description has changed"):
        node.reentry_validate_outputs({"mean": value})


def test_semantic_reentry_skips_pruned_inputs(semantic_session):
    for index, kind in enumerate((Kind.JOINT_POSITION, Kind.JOINT_VELOCITY)):
        state, unused = leapp.annotate.input_tensors(
            "policy",
            [
                TensorSemantics("state", torch.full((2,), float(index)), kind=kind),
                TensorSemantics("unused", torch.zeros(2), kind=Kind.JOINT_POSITION),
            ],
        )
        leapp.annotate.output_tensors(
            "policy", {"action": state * 2}, export_with="jit"
        )

    node = annotate.nodes["policy"]
    assert [port.name for port in node.inputs] == ["state"]
    assert set(node._semantics["inputs"]) == {"state", "unused"}
    assert _node_port_semantics(node, "inputs") == {"kind": Kind.JOINT_VELOCITY}
    with pytest.raises(ValueError, match="Invalid input port name 'unused'"):
        leapp.annotate.set_semantics("policy", inputs=[TensorSemantics("unused")])
    leapp.stop()
    assert leapp.compile_graph(visualize=False)
    path = semantic_session / "semantics.yaml"
    inputs = yaml.safe_load(path.read_text())["models"]["policy"]["inputs"]
    assert [(port["name"], port["kind"]) for port in inputs] == [
        ("state", "joint/velocity")
    ]
    runtime = leapp.InferenceManager(str(path))
    fresh = torch.tensor([7.0, -4.0])
    torch.testing.assert_close(
        runtime({"policy/state": fresh})["policy/action"], fresh * 2
    )


def test_state_only_node_and_state_metadata_replacements(semantic_session):
    leapp.annotate.set_semantics(
        "policy",
        states=[TensorSemantics("memory", kind=Kind.JOINT_POSITION)],
        allow_unregistered_ports=True,
    )
    for index in range(2):
        memory = leapp.annotate.state_tensors(
            "policy", {"memory": torch.ones(2) * index}
        )
        leapp.annotate.update_state("policy", {"memory": memory + 1})
        leapp.annotate.output_tensors("policy", {}, export_with="jit")
    node = annotate.nodes["policy"]
    assert (
        _node_port_semantics(node, "inputs")
        == _node_port_semantics(node, "outputs")
        == {"kind": Kind.JOINT_POSITION}
    )
    leapp.annotate.set_semantics(
        "policy", states=[TensorSemantics("memory", kind=Kind.JOINT_VELOCITY)]
    )
    assert (
        _node_port_semantics(node, "inputs")
        == _node_port_semantics(node, "outputs")
        == {"kind": Kind.JOINT_VELOCITY}
    )
    leapp.stop()
    assert leapp.compile_graph(visualize=False)
    path = semantic_session / "semantics.yaml"
    runtime = leapp.InferenceManager(str(path))
    description = yaml.safe_load(path.read_text())
    assert description["models"]["policy"]["inputs"][0]["kind"] == "joint/velocity"
    assert description["models"]["policy"]["outputs"][0]["kind"] == "joint/velocity"
    assert description["pipeline"]["feedback_flow"] == {
        "policy/memory": ["policy/memory"]
    }
    runtime({})
    state = runtime.value_dict["policy"]["memory"]
    torch.testing.assert_close(state, torch.ones_like(state))


def test_state_annotations_support_bound_semantics(semantic_session):
    memory = leapp.annotate.state_tensors(
        "policy", leapp.joint_position("memory", torch.zeros(2))
    )
    with pytest.raises(
        ValueError,
        match=r"State tensors \['memory'\] in node 'policy'.*update_state\(\).*input_tensors\(\)",
    ):
        leapp.annotate.output_tensors(
            "policy", {"action": memory + 1}, export_with="jit"
        )
    leapp.annotate.update_state("policy", leapp.joint_velocity("memory", memory + 1))
    leapp.annotate.output_tensors("policy", {}, export_with="jit")
    node = annotate.nodes["policy"]
    assert _node_port_semantics(node, "inputs") == {"kind": Kind.JOINT_POSITION}
    assert _node_port_semantics(node, "outputs") == {"kind": Kind.JOINT_VELOCITY}


def test_new_session_resets_semantics_after_compilation(semantic_session):
    """Reusing a node name in a new session must not inherit prior metadata."""
    leapp.annotate.set_semantics(
        "policy",
        inputs=[TensorSemantics("state", kind=Kind.JOINT_POSITION)],
        outputs=[TensorSemantics("action", kind=Kind.JOINT_EFFORT)],
        allow_unregistered_ports=True,
    )
    _capture_semantic_policy()
    leapp.stop()
    assert leapp.compile_graph(visualize=False)
    path = semantic_session / "semantics.yaml"
    original = path.read_bytes()
    assert (
        yaml.safe_load(original)["models"]["policy"]["outputs"][0]["kind"]
        == "joint/effort"
    )

    leapp.start("second_semantics", save_path=str(semantic_session.parent))
    leapp.annotate.set_semantics(
        "policy",
        outputs=[TensorSemantics("action", kind=Kind.JOINT_VELOCITY)],
        allow_unregistered_ports=True,
    )
    _capture_semantic_policy()
    node = annotate.nodes["policy"]
    assert _node_port_semantics(node, "inputs") == {}
    assert _node_port_semantics(node, "outputs") == {"kind": Kind.JOINT_VELOCITY}
    leapp.stop()
    assert leapp.compile_graph(visualize=False)
    second_path = semantic_session.parent / "second_semantics" / "second_semantics.yaml"
    assert (
        yaml.safe_load(second_path.read_text())["models"]["policy"]["outputs"][0][
            "kind"
        ]
        == "joint/velocity"
    )
    assert path.read_bytes() == original


def test_precompiled_semantics_load_in_fresh_process(semantic_session):
    leapp.annotate.set_semantics(
        "policy",
        inputs=[TensorSemantics("state", kind=Kind.JOINT_POSITION)],
        outputs=[
            TensorSemantics(
                "action",
                kind=Kind.FRAME_TWIST,
                reference="base",
                expressed_in=ExpressionFrame.SELF,
            )
        ],
        allow_unregistered_ports=True,
    )
    _capture_semantic_policy()
    leapp.stop()
    assert leapp.compile_graph(visualize=False)
    path = semantic_session / "semantics.yaml"
    model = semantic_session / "policy.pt"
    original_yaml, original_model = path.read_bytes(), model.read_bytes()
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys, torch, leapp
runtime = leapp.InferenceManager(sys.argv[1])
node = runtime.nodes['policy']
assert node.input_descriptions[0]['kind'] == 'joint/position'
assert node.output_descriptions[0]['spatial'] == {'reference': 'base', 'expressed_in': {'selector': 'self'}}
fresh = torch.tensor([11., -3.])
torch.testing.assert_close(runtime({'policy/state': fresh})['policy/action'], fresh * 2)
""",
            str(path),
        ],
        check=True,
    )
    assert path.read_bytes() == original_yaml
    assert model.read_bytes() == original_model


def test_precompiled_semantics_survive_onnx_port_renaming(semantic_session):
    leapp.annotate.set_semantics(
        "policy",
        inputs=[TensorSemantics("q", kind=Kind.JOINT_POSITION)],
        outputs=[TensorSemantics("q", kind=Kind.JOINT_EFFORT)],
        allow_unregistered_ports=True,
    )
    q = leapp.annotate.input_tensors("policy", {"q": torch.ones(2)})
    leapp.annotate.output_tensors(
        "policy", {"q": q * 2}, export_with="onnx-torchscript"
    )
    node = annotate.nodes["policy"]
    assert _node_port_semantics(node, "inputs") != _node_port_semantics(node, "outputs")
    leapp.stop()
    assert leapp.compile_graph(visualize=False)
    path = semantic_session / "semantics.yaml"
    description = yaml.safe_load(path.read_text())["models"]["policy"]
    assert description["inputs"][0]["name"] == "q_in"
    assert description["inputs"][0]["kind"] == "joint/position"
    assert description["outputs"][0]["name"] == "q_out"
    assert description["outputs"][0]["kind"] == "joint/effort"
    assert "aliases" not in description["inputs"][0]
    assert "aliases" not in description["outputs"][0]
    runtime = leapp.InferenceManager(str(path))
    fresh = torch.tensor([7.0, -3.0])
    torch.testing.assert_close(
        runtime({"policy/q_in": fresh})["policy/q_out"], fresh * 2
    )


def test_pt2_metadata_roundtrip_in_fresh_process(tmp_path):
    # PyTorch's PT2 exporter initializes its CUDA profiler. Keep that process
    # separate from the Warp CUPTI subscriptions used by other tests.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import pathlib, sys, torch, leapp
leapp.start('pt2_semantics', save_path=sys.argv[1], global_patching=False)
leapp.annotate.set_semantics('policy', outputs=[leapp.TensorSemantics('action', kind=leapp.Kind.JOINT_POSITION)], allow_unregistered_ports=True)
x = leapp.annotate.input_tensors('policy', {'state': torch.ones(2)})
leapp.annotate.output_tensors('policy', {'action': x * 2}, export_with='pt2')
leapp.stop()
leapp.annotate.set_semantics('policy', outputs=[leapp.TensorSemantics('action', kind=leapp.Kind.JOINT_EFFORT)])
assert leapp.compile_graph(visualize=False)
directory = pathlib.Path(sys.argv[1]) / 'pt2_semantics'
runtime = leapp.InferenceManager(str(directory / 'pt2_semantics.yaml'))
assert runtime.nodes['policy'].output_descriptions[0]['kind'] == 'joint/effort'
fresh = torch.tensor([7., -3.])
torch.testing.assert_close(runtime({'policy/state': fresh})['policy/action'], fresh * 2)
""",
            str(tmp_path),
        ],
        check=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )


def test_set_semantics_on_method_node(semantic_session):
    @leapp.annotate.method(node_name="policy", export_with="jit")
    def policy(state):
        action = state * 2
        return action

    leapp.annotate.set_semantics(
        "policy",
        inputs=[TensorSemantics("state", kind=Kind.JOINT_POSITION)],
        outputs=[TensorSemantics("action", kind=Kind.JOINT_EFFORT)],
        allow_unregistered_ports=True,
    )
    policy(torch.ones(2))
    leapp.stop()
    assert leapp.compile_graph(visualize=False)
    description = yaml.safe_load((semantic_session / "semantics.yaml").read_text())
    assert description["models"]["policy"]["outputs"][0]["kind"] == "joint/effort"


def test_semantics_only_node_is_ignored_at_compile(semantic_session, caplog):
    leapp.annotate.set_semantics(
        "ghost", outputs=[TensorSemantics("action")], allow_unregistered_ports=True
    )
    _capture_semantic_policy()
    leapp.stop()
    assert leapp.compile_graph(visualize=False)
    assert "Unused outputs semantics in 'ghost'" in caplog.text
    description = yaml.safe_load((semantic_session / "semantics.yaml").read_text())
    assert list(description["models"]) == ["policy"]


def test_semantics_for_buffer_states_baked_as_constants_are_unused(
    semantic_session, caplog
):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("h", torch.zeros(3))

        def forward(self, observation):
            return observation + self.h

    model = Model()
    observation = leapp.annotate.input_tensors("policy", {"obs": torch.ones(3)})
    leapp.annotate.set_semantics(
        "policy",
        states=[TensorSemantics("h", kind=Kind.JOINT_POSITION)],
        allow_unregistered_ports=True,
    )
    leapp.annotate.module("policy", model)
    leapp.annotate.output_tensors(
        "policy", {"action": model(observation)}, export_with="jit"
    )
    leapp.stop()
    assert leapp.compile_graph(visualize=False)
    assert "Unused outputs semantics in 'policy'" in caplog.text
    path = semantic_session / "semantics.yaml"
    description = yaml.safe_load(path.read_text())["models"]["policy"]
    assert [port["name"] for port in description["inputs"]] == ["obs"]
    assert [port["name"] for port in description["outputs"]] == ["action"]
