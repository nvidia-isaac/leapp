# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU regressions for Warp boundaries: Torch consumers and traced carriers."""

from unittest import mock

import numpy as np
import pytest
import torch
import warp as wp

from leapp.export_manager import ExportManager
from leapp.leapp_graph.datatypes import as_traced
from leapp.leapp_graph.datatypes.warp import TracedWpArray
from leapp.leapp_graph.datatypes.warp.patching import WarpPatchBackend
from leapp.leapp_graph.datatypes.warp.session import WarpTraceSession
from leapp.leapp_graph.traced_node import TracedTensorNode
from leapp.leapp_graph.warp_op import WarpOp


def test_no_active_segment_skips_call_stack_collection():
    backend = WarpPatchBackend()
    backend._session = WarpTraceSession()
    with mock.patch(
        "leapp.leapp_graph.datatypes.warp.patching.get_caller_stack_identity"
    ) as collect_stack:
        backend.close_warp_segment()
    collect_stack.assert_not_called()


@pytest.fixture
def pending_output():
    wp.init()
    node = TracedTensorNode("boundary")
    tensor = node.create_input(torch.arange(6.0).reshape(2, 3), "values")
    array = as_traced(wp.from_torch(tensor.tensor), "values", node, proxy=tensor.proxy)
    backend = WarpPatchBackend()
    session = backend._session = WarpTraceSession()
    with mock.patch.object(ExportManager().patcher, "warp", backend):
        operation = WarpOp(node, session=session, capture=False)
        operation.begin(None)
        segment = operation.segment
        segment.add_input_ref(array)
        segment.add_output_ref(array)
        segment.add_event({"kind": "warp_call", "qualname": "warp.launch"})
        # Discovery only needs the boundary references. Simulate a kernel's
        # eager write without requiring CUDA/APIC on the unit-test machine.
        tensor.tensor.add_(7)
        yield node, tensor, segment, session
        session.close_warp_segment(requester=session.owner_token)


@pytest.mark.parametrize(
    "consume",
    [
        lambda x: x.reshape(3, 2),
        lambda x: x.view(3, 2),
        lambda x: x.transpose(0, 1),
        lambda x: x[:, 1:],
        lambda x: x + 2,
        lambda x: torch.cat([x, x], dim=0),
        lambda x: x.detach(),
        lambda x: x[:],
        lambda x: x.contiguous(),
    ],
    ids=[
        "reshape",
        "view",
        "transpose",
        "slice",
        "add",
        "nested_args",
        "detach",
        "full_slice",
        "contiguous",
    ],
)
def test_torch_consumer_uses_finalized_warp_output(pending_output, consume):
    node, tensor, segment, session = pending_output
    result = consume(tensor)

    assert session.active_segment is None
    assert segment.marker_proxy is not None
    # Stable native handles carry an ordered mutation before normalization.
    # The compiled output must retain its dependency on the runner.
    node.compile_trace({"out": result})
    assert any("warp_runner" in str(n.target) for n in node.m.graph.nodes)
    node.graph.lint()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda x: x.copy_(torch.zeros(2, 3)),
        lambda x: x.__setitem__((slice(None), 0), 0.0),
    ],
    ids=["copy", "setitem"],
)
def test_torch_write_closes_segment_before_mutating_storage(pending_output, mutate):
    _, tensor, _, session = pending_output
    operation = session.active_warp_op
    terminate = operation.terminate

    def check_before_close(*args, **kwargs):
        torch.testing.assert_close(tensor.tensor, torch.arange(6.0).reshape(2, 3) + 7)
        return terminate(*args, **kwargs)

    with mock.patch.object(
        operation, "terminate", side_effect=check_before_close
    ) as close:
        mutate(tensor)
    close.assert_called_once()


def test_internal_torch_work_does_not_close_paused_segment(pending_output):
    _, tensor, segment, session = pending_output
    with session.pause():
        tensor.reshape(3, 2)
    assert session.active_segment is segment


@wp.kernel
def _double_in_place(values: wp.array(dtype=wp.float32)):
    i = wp.tid()
    values[i] = 2.0 * values[i]


def test_traced_carrier_keeps_native_gradient_semantics():
    """Warp treats an in-place-promoted carrier as its parent ``wp.array``.

    The carrier itself is the kernel argument, so its gradient descriptor and
    storage are Warp's own; a raw boundary alias would diverge from them.
    """
    wp.init()
    node = TracedTensorNode("gradients")

    def doubled_twice_gradient(promote):
        values = wp.array(
            [1.0, 2.0, 3.0], dtype=wp.float32, device="cpu", requires_grad=True
        )
        grad_ptr = values.grad.ptr
        if promote:
            TracedWpArray.make_traced_in_place(values, "values", node)
        tape = wp.Tape()
        with tape:
            for _ in range(2):
                wp.launch(_double_in_place, dim=3, inputs=[values], device="cpu")
        tape.backward(grads={values: wp.ones(3, dtype=wp.float32, device="cpu")})
        assert values.grad.ptr == grad_ptr
        return values.numpy(), values.grad.numpy()

    raw_values, raw_grad = doubled_twice_gradient(promote=False)
    traced_values, traced_grad = doubled_twice_gradient(promote=True)
    np.testing.assert_array_equal(traced_values, raw_values)
    np.testing.assert_array_equal(traced_grad, raw_grad)
    np.testing.assert_array_equal(traced_grad, [4.0, 4.0, 4.0])


def test_torch_boundary_respects_explicit_owner(pending_output):
    _, tensor, segment, session = pending_output
    session.owner_token = object()
    tensor.reshape(3, 2)
    assert session.active_segment is segment
