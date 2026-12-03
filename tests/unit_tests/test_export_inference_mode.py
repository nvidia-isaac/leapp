#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

import tempfile
import unittest
from unittest import mock

import torch
import leapp

from leapp.backends.export_backend import prepare_tensors_for_export
from leapp.leapp_graph.leapp_node import LeappNode
from leapp.utils.logging import _get_logger


class TestExportInferenceMode(unittest.TestCase):
    def test_functionalization_mixed_inference_constants_replay(self):
        """Export outside inference capture must preserve every saved-model output."""
        temporal = torch.nn.Parameter(torch.arange(6.0).reshape(1, 3, 2))
        with torch.inference_mode():
            bias = temporal[:, :2, :]
            weight = torch.tensor([[[1.0, -2.0], [3.0, 1.0]]])
            lower, upper = torch.tensor(-4.0), torch.tensor(4.0)
        self.assertTrue(bias.requires_grad)
        self.assertTrue(weight.is_inference())
        original_bias, original_weight = bias.detach().clone(), weight.clone()

        def compute(x):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                x = x + 0  # Capture an enabled scope without changing FP32 precision.
                with torch.autocast("cpu", enabled=False):
                    raw = torch.bmm(x + bias, weight)
                    clipped = torch.clamp(raw, lower, upper)
                    return {"clipped": clipped, "raw": raw, "sum": raw.sum()}

        for backend in ("pt2", "onnx"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as tmpdir:
                leapp.start("mixed_inference", save_path=tmpdir)
                try:
                    with torch.inference_mode():
                        x = leapp.annotate.input_tensors(
                            "policy", {"x": torch.ones(1, 2, 2)}
                        )
                        outputs = compute(x)
                    with torch.enable_grad():
                        leapp.annotate.output_tensors(
                            "policy", outputs, export_with=backend
                        )
                        self.assertTrue(torch.is_grad_enabled())
                finally:
                    leapp.stop()
                with torch.enable_grad():
                    leapp.compile_graph(
                        visualize=False, validate=True, strict=True, rtol=0, atol=0
                    )
                    self.assertTrue(torch.is_grad_enabled())
                manager = leapp.InferenceManager(
                    f"{tmpdir}/mixed_inference/mixed_inference.yaml"
                )
                for fresh in (
                    torch.full((1, 2, 2), -2.0),
                    torch.tensor([[[2.0, -3.0], [-1.0, 4.0]]]),
                ):
                    device = manager.nodes["policy"].device
                    actual = manager.run_policy({"policy/x": fresh.to(device)})
                    actual = {key: value.cpu() for key, value in actual.items()}
                    with torch.inference_mode():
                        expected = compute(fresh)
                    self.assertEqual(set(actual), {f"policy/{key}" for key in expected})
                    for key, value in expected.items():
                        torch.testing.assert_close(
                            actual[f"policy/{key}"], value, rtol=0, atol=0
                        )
        torch.testing.assert_close(bias, original_bias)
        torch.testing.assert_close(weight, original_weight)

    def test_validate_pt2_inference_buffer(self):
        """PT2 validation can restore buffers allocated during inference mode."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _get_logger().configure(tmpdir, verbose=False)

            class Policy(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    with torch.inference_mode():
                        self.register_buffer("gain", torch.arange(1.0, 5.0))

                def forward(self, x):
                    return x * self.gain

            node = LeappNode("inference_buffer")
            node.setup_backend("pt2", {})
            node.m = Policy()
            sample = torch.ones(2, 4)
            node.add_input("x", "x", sample)
            with torch.inference_mode():
                node.add_output("y", "y", node.m(sample))
            node.compile_model()
            self.assertTrue(
                any(b.is_inference() for b in node.compiled_model.buffers())
            )
            self.assertEqual(node.validate_compiled_model(), (True, None))
            self.assertFalse(torch.is_inference_mode_enabled())
            fresh = sample + 3
            with torch.no_grad():
                torch.testing.assert_close(node.compiled_model(fresh), node.m(fresh))

    def test_prepare_inputs_escapes_inference_mode(self):
        for ambient_mode in (False, True):
            for original_clone in (False, True):
                with self.subTest(
                    ambient_mode=ambient_mode, original_clone=original_clone
                ):
                    with torch.inference_mode():
                        tensor = torch.tensor([1.0, 2.0])
                    if original_clone:
                        tensor.original_clone = tensor.clone
                    marker = object()
                    with torch.inference_mode(ambient_mode):
                        prepared, unchanged = prepare_tensors_for_export(
                            (tensor, marker)
                        )
                        self.assertFalse(prepared.is_inference())
                        self.assertEqual(
                            torch.is_inference_mode_enabled(), ambient_mode
                        )
                    self.assertTrue(tensor.is_inference())
                    self.assertNotEqual(prepared.data_ptr(), tensor.data_ptr())
                    torch.testing.assert_close(prepared, tensor)
                    self.assertIs(unchanged, marker)

    def test_compile_reports_inference_tensor_errors(self):
        messages = (
            "Inference tensors cannot be saved for backward.",
            "Setting requires_grad=True on inference tensor outside InferenceMode is not allowed.",
            "unrelated export failure",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            _get_logger().configure(tmpdir, verbose=False)
            for backend, target in (
                ("onnx-dynamo", "torch.onnx.export"),
                ("pt2", "torch.export.export"),
            ):
                node = LeappNode("inference_test")
                node.setup_backend(backend, {})
                node.m = torch.nn.Identity()
                for message in messages:
                    for chain in (None, "__cause__", "__context__"):
                        with self.subTest(
                            backend=backend, message=message, chain=chain
                        ):
                            original = RuntimeError(message)
                            error = original
                            if chain:
                                error = RuntimeError("export wrapper failed")
                                setattr(error, chain, original)
                            # An unavailable workaround must not hide export errors.
                            with (
                                mock.patch(target, side_effect=error) as export,
                                mock.patch(
                                    "leapp.backends.onnx_export_backend.patch_onnxscript_matcher",
                                    side_effect=ImportError("matcher API unavailable"),
                                ),
                            ):
                                with self.assertLogs("leapp", level="ERROR") as logs:
                                    with self.assertRaises(RuntimeError) as caught:
                                        node.compile_model()
                            export.assert_called_once()
                            self.assertIs(caught.exception.__cause__, error)
                            diagnostic = str(caught.exception)
                            self.assertIn(node.name, diagnostic)
                            if message != "unrelated export failure":
                                self.assertIn(node.backend, diagnostic)
                                self.assertIn("torch.inference_mode()", diagnostic)
                                self.assertIn("torch.no_grad()", diagnostic)
                                self.assertIn("Recreate", diagnostic)
                                self.assertIn("FATAL:leapp:", logs.output[0])
                                self.assertIn(diagnostic, logs.output[0])
                            else:
                                self.assertEqual(
                                    diagnostic,
                                    f"Error compiling model {node.name}: {error}",
                                )
                                self.assertNotIn(
                                    "torch.inference_mode()", logs.output[0]
                                )

    def test_compile_reports_errors_that_need_more_than_a_message(self):
        class TwoArgumentError(Exception):
            def __init__(self, message, kind):
                super().__init__(message)

        with tempfile.TemporaryDirectory() as tmpdir:
            _get_logger().configure(tmpdir, verbose=False)
            node = LeappNode("two_argument_test")
            node.setup_backend("pt2", {})
            node.m = torch.nn.Identity()
            error = TwoArgumentError("nvcc not found", None)
            expected = f"Error compiling model {node.name}: nvcc not found"
            with mock.patch("torch.export.export", side_effect=error) as export:
                with self.assertLogs("leapp", level="ERROR") as logs:
                    with self.assertRaises(RuntimeError) as caught:
                        node.compile_model()
            export.assert_called_once()
            self.assertIn(expected, logs.output[-1])
            self.assertIs(caught.exception.__cause__, error)
            self.assertEqual(str(caught.exception), expected)
