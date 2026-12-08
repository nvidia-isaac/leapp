#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Shared helpers for warp-lang functional and unit tests."""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import unittest
from pathlib import Path

import warp as wp
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WARP_BUILD_SCRIPT = _REPO_ROOT / "scripts" / "leapp-build-warp-runtime"
_WARP_RUNTIME_DIR = (
    _REPO_ROOT
    / "leapp"
    / "leapp_graph"
    / "custom_operator_registry"
    / "warp_operator"
    / "runtime"
)
_WARP_ONNX_CUSTOM_OP_LIB = (
    _WARP_RUNTIME_DIR / "build" / "libleapp_wrp_onnx_custom_op.so"
)
_WARP_PT2_CUSTOM_OP_LIB = (
    _WARP_RUNTIME_DIR / "build" / "libleapp_wrp_torch_custom_op.so"
)


def _build_warp_custom_op_libraries() -> None:
    subprocess.run(
        [
            sys.executable,
            str(_WARP_BUILD_SCRIPT),
            "--build-dir",
            str(_WARP_RUNTIME_DIR / "build"),
        ],
        check=True,
    )


def ensure_warp_onnx_custom_op_library() -> str:
    """Return the Warp ONNX custom-op library path, building it if needed."""
    if not _WARP_ONNX_CUSTOM_OP_LIB.is_file():
        _build_warp_custom_op_libraries()
    if not _WARP_ONNX_CUSTOM_OP_LIB.is_file():
        raise FileNotFoundError(
            f"Warp ONNX custom op library was not built: {_WARP_ONNX_CUSTOM_OP_LIB}"
        )
    return str(_WARP_ONNX_CUSTOM_OP_LIB)


def ensure_warp_pt2_custom_op_library() -> str:
    """Return the Warp PT2 custom-op library path, building it if needed."""
    if not _WARP_PT2_CUSTOM_OP_LIB.is_file():
        _build_warp_custom_op_libraries()
    if not _WARP_PT2_CUSTOM_OP_LIB.is_file():
        raise FileNotFoundError(
            f"Warp PT2 custom op library was not built: {_WARP_PT2_CUSTOM_OP_LIB}"
        )
    return str(_WARP_PT2_CUSTOM_OP_LIB)


class WarpTestCase(unittest.TestCase):
    """Base unittest class that configures the Warp runtime adapters for tests.

    TODO: Remove once the custom ops are always prebuilt and discovered
    automatically; warp tests can then inherit LEAPPFunctionalTestBase only.
    """

    DEVICE = "cuda"

    def _launch_add(self, values, value):
        output = wp.empty_like(values)
        wp.launch(
            self.kernels.add_scalar,
            dim=values.size,
            inputs=[values, wp.float32(value)],
            outputs=[output],
            device=values.device,
        )
        return output

    def _launch_increment_in_place(self, values):
        wp.launch(
            self.kernels.increment_in_place,
            dim=values.size,
            inputs=[values],
            device=values.device,
        )
        return values

    def _launch_manual_add(self, values, value, node_name=None):
        from leapp.leapp import _MANAGER as annotate

        if node_name is None:
            node_name = self.NODE_NAME
        with annotate.warp_op(node_name, device=values.device):
            output = self._launch_add(values, value)
        return output

    def _torch_roundtrip(self, values, value):
        tensor = wp.to_torch(values)
        tensor = tensor + value
        return wp.from_torch(tensor)

    def _numpy_roundtrip(self, values, value):
        array = values.numpy()
        array = array + value
        return wp.from_numpy(array, device=values.device)

    def _run_single_node_operation(self, operation, export_with="onnx", **start_kwargs):
        import leapp
        from leapp.leapp import _MANAGER as annotate

        leapp.start(name=self.TEST_GRAPH_NAME, **start_kwargs)
        source = wp.array(
            [1.0, 2.0, 3.0],
            dtype=wp.float32,
            device=self.DEVICE,
        )

        for _ in range(2):
            values = annotate.input_tensors(self.NODE_NAME, {"in_a": source})
            output = operation(values)
            annotate.output_tensors(
                self.NODE_NAME,
                {"out_a": output},
                export_with=export_with,
            )

        node = annotate.get_nodes()[self.NODE_NAME]
        leapp.stop()
        return node

    def _assert_compiled_segments(self, node, expected_segments):
        self.assertFalse(node.has_pending_warp_segments)
        self.verify_node_io(node, inputs=1, outputs=1)
        self.assertEqual(len(node.warp_segments), expected_segments)
        self.assertEqual(
            [segment.runner_name for segment in node.warp_segments],
            [f"warp_segment_{index}" for index in range(expected_segments)],
        )
        self.assertTrue(
            all(segment.apic_graph is not None for segment in node.warp_segments)
        )
        self.verify_all_models_exist(self.NODE_NAME)
        self._assert_exported_warp_segments(self.NODE_NAME, expected_segments)

    def _assert_exported_warp_segments(self, node_name, expected_segments):
        """The YAML counts the runners embedded in the exported model.

        Functionalization rebuilds the graph and drops LEAPP node metadata,
        so a metadata-based count reported 0 for embedded segments.
        """
        yaml_path = Path(self.TEST_GRAPH_NAME) / f"{self.TEST_GRAPH_NAME}.yaml"
        config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        self.assertEqual(
            config["models"][node_name]["parameters"]["warp_segments"],
            expected_segments,
        )

    class kernels:
        @wp.kernel
        def add_scalar(
            src: wp.array(dtype=wp.float32),
            value: wp.float32,
            dst: wp.array(dtype=wp.float32),
        ):
            i = wp.tid()
            dst[i] = src[i] + value

        @wp.kernel
        def divide_in_place(
            data: wp.array(dtype=wp.float32),
            divisor: wp.float32,
        ):
            i = wp.tid()
            data[i] = data[i] / divisor

        @wp.kernel
        def sum_into(
            src: wp.array(dtype=wp.float32),
            total: wp.array(dtype=wp.float32),
        ):
            wp.atomic_add(total, 0, src[wp.tid()])

        @wp.kernel
        def increment_in_place(data: wp.array(dtype=wp.float32)):
            i = wp.tid()
            data[i] = data[i] + 1.0

        @wp.kernel
        def mutate_both_in_place(
            a: wp.array(dtype=wp.float32),
            b: wp.array(dtype=wp.float32),
        ):
            # Two independently allocated arguments written by one launch, so
            # each has to receive its own segment output.
            i = wp.tid()
            a[i] = a[i] + 1.0
            b[i] = b[i] * 2.0

        @wp.kernel
        def average_three(
            a: wp.array(dtype=wp.float32),
            b: wp.array(dtype=wp.float32),
            c: wp.array(dtype=wp.float32),
            out: wp.array(dtype=wp.float32),
        ):
            i = wp.tid()
            out[i] = (a[i] + b[i] + c[i]) / 3.0

        @wp.kernel
        def scale_and_split(
            data: wp.array(dtype=wp.float32),
            out_sum: wp.array(dtype=wp.float32),
            out_diff: wp.array(dtype=wp.float32),
        ):
            i = wp.tid()
            original = data[i]
            scaled = original / 2.0
            data[i] = scaled
            out_sum[i] = scaled + original
            out_diff[i] = original - scaled

    @classmethod
    def setUpClass(cls):
        os.environ["LEAPP_WARP_ONNX_CUSTOM_OP_LIBRARY"] = (
            ensure_warp_onnx_custom_op_library()
        )
        os.environ["LEAPP_WARP_PT2_CUSTOM_OP_LIBRARY"] = (
            ensure_warp_pt2_custom_op_library()
        )
        # Most Warp entry points initialize the runtime on first use, but the
        # Torch conversions read it directly, so a test whose first Warp call is
        # ``wp.from_torch`` would fail on an uninitialized runtime.
        wp.init()

    def setUp(self):
        # Reclaim earlier tests' garbage here, while freeing device memory is
        # still legal. CUDA rejects a free once a stream is capturing, and the
        # Warp backend turns Torch's caching allocator off, so a CUDA tensor
        # collected inside a capture region frees for real and terminates the
        # process from a destructor. Nothing a Warp test allocates itself is
        # reclaimed that way; the garbage arrives from whichever tests ran
        # before, which is why the failures move around with test order.
        gc.collect()
        super().setUp()
