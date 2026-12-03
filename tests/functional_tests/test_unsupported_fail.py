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
import functools
import os
import tempfile
import unittest
from unittest import mock
import torch
import leapp
from leapp.leapp import _MANAGER as annotate
from leapp.leapp_graph.datatypes import promote_in_place
from leapp.leapp_graph.leapp_node import LeappNode
from leapp.utils.diagnostics import (
    _HIDDEN_STATE_HINT,
    _REENTRY_VALIDATION_HINT,
    _REPLAY_ROUNDING_HINT,
    _ROUNDING_HINT,
    _TF32_HINT,
    export_error_hint,
    mismatch_type,
    validation_hint,
)
from leapp.utils.logging import _get_logger
from .base import LEAPPFunctionalTestBase


def _force_boundary_source(source, target):
    """Make target resolve to source's node output without being an exact copy.

    This is what mirror_leapp_tags() does minus its equality check, so a test
    can build a deliberately incompatible connection.
    """
    promoted = promote_in_place(target, source.name, source.context_obj, source.proxy)
    promoted.output_port = source.output_port
    return promoted


# ---------------------------------------------------------------------------
# Module-level helpers for caller identity tests
# ---------------------------------------------------------------------------


def _helper_path_a(name, tensor):
    return annotate.input_tensors(name, {"input": tensor})


def _helper_path_b(name, tensor):
    return annotate.input_tensors(name, {"input": tensor})


def _shared_helper(name, tensor):
    return annotate.input_tensors(name, {"input": tensor})


class _BasePipeline:
    def annotate_input(self, tensor):
        return annotate.input_tensors("func", {"input": tensor})


class _PipelineA(_BasePipeline):
    def run(self, tensor):
        return self.annotate_input(tensor)


class _PipelineB(_BasePipeline):
    def run(self, tensor):
        return self.annotate_input(tensor)


def _timing_decorator(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)

    return wrapper


def _raw_annotate(tensor):
    return annotate.input_tensors("func", {"input": tensor})


_decorated_annotate = _timing_decorator(_raw_annotate)


class TestUnsupportedFail(LEAPPFunctionalTestBase):
    """Unit tests to see if unsupported io is properly handled"""

    def test_input_tensors_bare_tensor_fails(self):
        """Bare tensors must be wrapped in a dict or TensorSemantics."""
        with self.assertRaises(TypeError) as exc:
            annotate.input_tensors("func", torch.tensor([1.0, 2.0, 3.0]))
        self.assertIn("does not accept a bare tensor", str(exc.exception))

    def test_output_tensors_bare_tensor_fails(self):
        """Bare traced outputs must be wrapped in a dict or TensorSemantics."""
        leapp.start(name=self.TEST_GRAPH_NAME)

        try:
            traced = annotate.input_tensors(
                "func", {"input": torch.tensor([1.0, 2.0, 3.0])}
            )
            with self.assertRaises(TypeError) as exc:
                annotate.output_tensors("func", traced + 1.0, export_with="jit")
            self.assertIn("does not accept a bare tensor", str(exc.exception))
        finally:
            leapp.stop()

    def test_static_outputs_bare_tensor_fails(self):
        """Bare static outputs must be wrapped in a dict or TensorSemantics."""
        leapp.start(name=self.TEST_GRAPH_NAME)

        try:
            traced = annotate.input_tensors(
                "func", {"input": torch.tensor([1.0, 2.0, 3.0])}
            )
            with self.assertRaises(TypeError) as exc:
                annotate.output_tensors(
                    "func",
                    {"output": traced + 1.0},
                    static_outputs=torch.tensor([4.0, 5.0, 6.0]),
                    export_with="jit",
                )
            self.assertIn("does not accept a bare tensor", str(exc.exception))
        finally:
            leapp.stop()

    def test_input_tensors_top_level_raw_list_fails(self):
        """Top-level raw collections must be named via a dict."""
        with self.assertRaises(TypeError) as exc:
            annotate.input_tensors(
                "func",
                [
                    torch.tensor([1.0, 2.0, 3.0]),
                    torch.tensor([4.0, 5.0, 6.0]),
                ],
            )
        self.assertIn("expects either a dict of named tensors", str(exc.exception))

    def test_output_tensors_top_level_raw_list_fails(self):
        """Top-level raw output collections must be named via a dict."""
        leapp.start(name=self.TEST_GRAPH_NAME)

        try:
            traced = annotate.input_tensors(
                "func", {"input": torch.tensor([1.0, 2.0, 3.0])}
            )
            outputs = [traced + 1.0, traced + 2.0]
            with self.assertRaises(TypeError) as exc:
                annotate.output_tensors("func", outputs, export_with="jit")
            self.assertIn("expects either a dict of named tensors", str(exc.exception))
        finally:
            leapp.stop()

    def test_validation_message_uses_sample_index(self):
        """Validation logs should label cached replay failures as sample N."""
        leapp.start(name=self.TEST_GRAPH_NAME, save_path=self.TEST_GRAPH_NAME)

        for value in (1.0, 2.0):
            traced = annotate.input_tensors(
                "func", {"input": torch.tensor([value, value + 1.0])}
            )
            annotate.output_tensors("func", {"output": traced + 1.0}, export_with="jit")

        leapp.stop()

        annotate.nodes["func"].outputs[0].cached_values[0] += 10.0
        results = leapp.compile_graph(visualize=False, validate=True, strict=False)

        self.assertFalse(results["func"])

        log_path = _get_logger().path
        with open(log_path) as f:
            log_text = f.read()

        self.assertIn("sample 1: Mismatch detected", log_text)
        self.assertNotIn("cached[0]", log_text)

    def test_validation_error_hint_when_only_sample_zero_passes(self):
        """Strict validation should hint at inlined constants when sample 0 passes but re-entry fails."""
        leapp.start(name=self.TEST_GRAPH_NAME, save_path=self.TEST_GRAPH_NAME)

        for value in (1.0, 2.0):
            traced = annotate.input_tensors(
                "func", {"input": torch.tensor([value, value + 1.0])}
            )
            annotate.output_tensors("func", {"output": traced + 1.0}, export_with="jit")

        leapp.stop()

        annotate.nodes["func"].outputs[0].cached_values[0] += 10.0

        with self.assertRaises(Exception) as exc:
            leapp.compile_graph(visualize=False, validate=True, strict=True)

        message = str(exc.exception)
        self.assertIn("Model validation failed", message)
        self.assertIn("inlined as a constant", message)
        self.assertIn("annotate.input_tensors()", message)

    def test_output_tensors_without_prior_input_tensors(self):
        """Calling output_tensors before input_tensors should raise a clear error."""
        leapp.start(name=self.TEST_GRAPH_NAME)

        try:
            annotate.output_tensors(
                "orphan_node",
                {"output": torch.tensor([1.0, 2.0, 3.0])},
                export_with="jit",
            )
            self.fail("Expected an exception")
        except Exception as e:
            self.assertIn(
                "input_tensors() was never called for it",
                str(e),
            )
        finally:
            leapp.stop()

    def test_reentry_output_shape_change_fails(self):
        """Re-entering a node with a changed output shape should be rejected."""
        try:
            leapp.start(name=self.TEST_GRAPH_NAME)

            for idx in range(2):
                traced = annotate.input_tensors(
                    "shape_node", {"input": torch.tensor([1.0, 2.0, 3.0])}
                )
                output = traced + 1.0 if idx == 0 else traced.reshape(1, 3)
                annotate.output_tensors(
                    "shape_node", {"output": output}, export_with="jit"
                )

            leapp.stop()
            self.fail("Expected an exception")
        except Exception as e:
            try:
                leapp.stop()
            except Exception:
                pass
            self.assertIn("Reentering shape_node", str(e))
            self.assertIn("description has changed", str(e))

    def test_same_output_sent_twice_to_one_node_fails(self):
        """One node output cannot feed two inputs of the same consumer."""

        @annotate.method()
        def funcA(inputA: torch.Tensor):
            return inputA

        @annotate.method()
        def funcB(inputB: torch.Tensor, inputC: torch.Tensor):
            return inputB + inputC

        leapp.start(name=self.TEST_GRAPH_NAME)
        retvalA = funcA(torch.tensor([1, 2, 3]))
        funcB(retvalA, retvalA)
        leapp.stop()

        try:
            leapp.compile_graph()
        except Exception as e:
            self.assertIn(
                "unsupported use of sending the same tensor multiple times to the same node",
                str(e),
            )
            self.assertIn("funcB", str(e))
            return
        self.fail("Expected an exception")

    def test_function_name_overlap(self):
        node_name = "funcA"

        @annotate.method(node_name=node_name)
        def func(inputA: torch.Tensor):
            return inputA

        @annotate.method(node_name=node_name)
        def func_copy(inputA: torch.Tensor):
            return inputA

        leapp.start(name=self.TEST_GRAPH_NAME)

        try:
            return_value = func(torch.tensor([1, 2, 3]))
            func_copy(return_value)
        except Exception as e:
            leapp.stop()
            expected = "Cannot reuse a node name from a different call site."
            self.assertIn(expected, str(e))
            return

        leapp.stop()
        self.fail("Expected an exception")

    def test_io_reconciliation_name_overlap(self):
        @annotate.method()
        def funcA(input: torch.Tensor):
            detections = annotate.register_buffer("funcA", torch.zeros(input.shape))
            # some processing
            return detections

        @annotate.method()
        def funcB(detections):
            retval = detections
            # some processing
            return retval

        @annotate.method()
        def funcC(input, detections):
            retval = input + detections
            return retval

        leapp.start(name=self.TEST_GRAPH_NAME)
        detections = funcA(torch.tensor([1.0, 2.0, 3.0]))
        funcB(detections)
        funcC(detections, torch.tensor([1.0, 2.0, 3.0]))
        leapp.stop()
        try:
            leapp.compile_graph()
        except Exception as e:
            self.assertEqual(
                str(e),
                "Error requesting input name change for funcC/input: detections is already in use",
            )

    def test_mirror_leapp_tags_data_mismatch(self):
        """Test mirror_leapp_tags with various data mismatch scenarios"""

        @annotate.method(export_with="jit")
        def funcA(inputA: torch.Tensor):
            return inputA * 2.0

        @annotate.method(export_with="jit")
        def funcB(inputA: torch.Tensor):
            return inputA, inputA + 1.0

        leapp.start(name=self.TEST_GRAPH_NAME)

        # Test 1: Tensors with at least one element that is not equal
        # This should log an error but not raise an exception
        out_funcA = funcA(torch.tensor([1.0, 2.0, 3.0]))
        wrong_buffer = torch.tensor([1.0, 2.0, 4.0])  # Last element is wrong
        try:
            annotate.mirror_leapp_tags(
                out_funcA, wrong_buffer
            )  # Logs error, doesn't raise
            self.fail("Expected an exception")
        except Exception as e:
            self.assertIn("source and target do not match", str(e))

        # Test 2: List of tensors with one element wrong
        # This should log an error but not raise an exception
        out1, out2 = funcB(torch.tensor([1.0, 2.0, 3.0]))
        source_list = [out1, out2]
        target_list = [
            out1.clone(),
            torch.tensor([1.0, 2.0, 99.0]),
        ]  # Second tensor is wrong
        try:
            annotate.mirror_leapp_tags(
                source_list, target_list
            )  # Logs error, doesn't raise
            self.fail("Expected an exception")
        except Exception as e:
            self.assertIn("source and target do not match", str(e))

        # Test 3: Lists with different number of elements
        # The exact-match check rejects this before any state is transferred
        source_list2 = [out1, out2]
        target_list2 = [out1.clone()]  # Missing one element
        try:
            annotate.mirror_leapp_tags(source_list2, target_list2)
            self.fail("Expected an exception")
        except Exception as e:
            self.assertIn("source and target do not match", str(e))

        # Test 4: Dicts with different keys
        # This should log an error but not raise an exception
        source_dict = {"a": out_funcA, "b": out_funcA + 1.0}
        target_dict = {
            "a": out_funcA.clone(),
            "c": (out_funcA + 1.0).clone(),
        }  # 'b' vs 'c'
        try:
            annotate.mirror_leapp_tags(
                source_dict, target_dict
            )  # Logs error, doesn't raise
            self.fail("Expected an exception")
        except Exception as e:
            self.assertIn("source and target do not match", str(e))

        leapp.stop()

    def test_reentrant_tracing_method_inside_method(self):
        """Test that nested method decorators are properly rejected.

        Calling one @annotate.method from within another should fail
        because the tracing lock is already acquired.
        """

        @annotate.method()
        def inner_func(inputA: torch.Tensor):
            return inputA * 2.0

        @annotate.method()
        def outer_func(inputA: torch.Tensor):
            # This should fail - calling another annotated method while tracing
            result = inner_func(inputA)
            return result

        leapp.start(name=self.TEST_GRAPH_NAME)

        try:
            outer_func(torch.tensor([1.0, 2.0, 3.0]))
            leapp.stop()
            self.fail("Expected an exception for re-entrant tracing")
        except Exception as e:
            leapp.stop()
            # The error should mention that we're trying to set up a new trace
            self.assertIn("Mixing active contexts is not allowed", str(e))

    def test_reentrant_tracing_using_traced_tensors(
        self,
    ):  # TODO: these both need to fail
        try:
            leapp.start(name=self.TEST_GRAPH_NAME)
            tensors = annotate.input_tensors(
                "func", {"inputA": torch.tensor([1.0, 2.0, 3.0])}
            )
            tensors += 100
            input = torch.tensor([1.0, 2.0, 3.0])

            @annotate.method()
            def inner_func(inputA: torch.Tensor):
                return inputA + tensors

            output_tensors = inner_func(input)
            annotate.output_tensors(
                "func", {"outputA": output_tensors}, export_with="jit"
            )
            leapp.stop()
            self.fail("Expected an exception")
        except Exception as e:
            self.assertIn("detected multiple TracedTensor contexts", str(e))
            self.assertIn("output_tensors() to finalize", str(e))

    def test_passing_traced_tensor_to_method(self):
        try:

            @annotate.method()
            def inner_func(inputA: torch.Tensor):
                return inputA + 5

            leapp.start(name=self.TEST_GRAPH_NAME)
            tensors = annotate.input_tensors(
                "func", {"inputA": torch.tensor([1.0, 2.0, 3.0])}
            )
            tensors += 100
            output_tensors = inner_func(tensors)
            annotate.output_tensors(
                "func", {"outputA": output_tensors}, export_with="jit"
            )
            leapp.stop()
            self.fail("Expected an exception")
        except Exception as e:
            self.assertIn("Mixing active contexts is not allowed", str(e))

    def test_cross_context_traced_tensor_usage(self):
        """Basic test: addition of two TracedTensors from different contexts."""
        try:
            leapp.start(name=self.TEST_GRAPH_NAME)
            tensor1 = annotate.input_tensors(
                "func1", {"inputA": torch.tensor([1.0, 2.0, 3.0])}
            )
            tensor2 = annotate.input_tensors(
                "func2", {"inputB": torch.tensor([1.0, 2.0, 3.0])}
            )
            output_tensors = tensor1 + tensor2
            annotate.output_tensors(
                "func1", {"outputA": output_tensors}, export_with="jit"
            )
            leapp.stop()
            self.fail("Expected an exception")
        except Exception as e:
            self.assertIn("detected multiple TracedTensor contexts", str(e))
            self.assertIn("output_tensors() to finalize", str(e))

    def test_cross_context_torch_cat_list(self):
        """Test torch.cat with a list containing TracedTensors from different contexts."""
        try:
            leapp.start(name=self.TEST_GRAPH_NAME)
            tensor1 = annotate.input_tensors(
                "func1", {"inputA": torch.tensor([1.0, 2.0, 3.0])}
            )
            tensor2 = annotate.input_tensors(
                "func2", {"inputB": torch.tensor([4.0, 5.0, 6.0])}
            )
            # torch.cat takes a list of tensors - should detect cross-context in the list
            output_tensors = torch.cat([tensor1, tensor2], dim=0)
            leapp.stop()
            self.fail("Expected an exception for cross-context torch.cat")
        except Exception as e:
            self.assertIn("detected multiple TracedTensor contexts", str(e))
            self.assertIn("output_tensors() to finalize", str(e))

    def test_cross_context_torch_stack(self):
        """Test torch.stack with tensors from different contexts."""
        try:
            leapp.start(name=self.TEST_GRAPH_NAME)
            tensor1 = annotate.input_tensors(
                "func1", {"inputA": torch.tensor([1.0, 2.0, 3.0])}
            )
            tensor2 = annotate.input_tensors(
                "func2", {"inputB": torch.tensor([4.0, 5.0, 6.0])}
            )
            # torch.stack also takes a list
            output_tensors = torch.stack([tensor1, tensor2], dim=0)
            leapp.stop()
            self.fail("Expected an exception for cross-context torch.stack")
        except Exception as e:
            self.assertIn("detected multiple TracedTensor contexts", str(e))
            self.assertIn("output_tensors() to finalize", str(e))

    def test_cross_context_matmul(self):
        """Test matrix multiplication with TracedTensors from different contexts."""
        try:
            leapp.start(name=self.TEST_GRAPH_NAME)
            tensor1 = annotate.input_tensors(
                "func1", {"inputA": torch.tensor([[1.0, 2.0], [3.0, 4.0]])}
            )
            tensor2 = annotate.input_tensors(
                "func2", {"inputB": torch.tensor([[5.0, 6.0], [7.0, 8.0]])}
            )
            # Matrix multiplication with two explicit args
            output_tensors = torch.matmul(tensor1, tensor2)
            leapp.stop()
            self.fail("Expected an exception for cross-context torch.matmul")
        except Exception as e:
            self.assertIn("detected multiple TracedTensor contexts", str(e))
            self.assertIn("output_tensors() to finalize", str(e))

    def test_cross_context_torch_add_with_alpha(self):
        """Test torch.add with alpha kwarg - mixing contexts in positional args."""
        try:
            leapp.start(name=self.TEST_GRAPH_NAME)
            tensor1 = annotate.input_tensors(
                "func1", {"inputA": torch.tensor([1.0, 2.0, 3.0])}
            )
            tensor2 = annotate.input_tensors(
                "func2", {"inputB": torch.tensor([4.0, 5.0, 6.0])}
            )
            # torch.add(input, other, alpha=1) - tests kwargs handling
            output_tensors = torch.add(tensor1, tensor2, alpha=2.0)
            leapp.stop()
            self.fail("Expected an exception for cross-context torch.add with alpha")
        except Exception as e:
            self.assertIn("detected multiple TracedTensor contexts", str(e))
            self.assertIn("output_tensors() to finalize", str(e))

    def test_cross_context_three_contexts(self):
        """Test detection with three different contexts mixed together."""
        try:
            leapp.start(name=self.TEST_GRAPH_NAME)
            tensor1 = annotate.input_tensors(
                "func1", {"inputA": torch.tensor([1.0, 2.0, 3.0])}
            )
            tensor2 = annotate.input_tensors(
                "func2", {"inputB": torch.tensor([4.0, 5.0, 6.0])}
            )
            tensor3 = annotate.input_tensors(
                "func3", {"inputC": torch.tensor([7.0, 8.0, 9.0])}
            )
            # Mix all three contexts
            output_tensors = torch.cat([tensor1, tensor2, tensor3], dim=0)
            leapp.stop()
            self.fail("Expected an exception for three cross-contexts")
        except Exception as e:
            self.assertIn("detected multiple TracedTensor contexts", str(e))
            self.assertIn("output_tensors() to finalize", str(e))

    def test_cross_context_torch_where(self):
        """Test torch.where with condition, x, y from different contexts."""
        try:
            leapp.start(name=self.TEST_GRAPH_NAME)
            # condition from one context
            cond_tensor = annotate.input_tensors(
                "cond_ctx", {"cond": torch.tensor([True, False, True])}
            )
            # x from another context
            x_tensor = annotate.input_tensors(
                "x_ctx", {"x": torch.tensor([1.0, 2.0, 3.0])}
            )
            # y is a regular tensor (should be fine)
            y_tensor = torch.tensor([10.0, 20.0, 30.0])
            # torch.where(condition, x, y) - two TracedTensors from different contexts
            output_tensors = torch.where(cond_tensor, x_tensor, y_tensor)
            leapp.stop()
            self.fail("Expected an exception for cross-context torch.where")
        except Exception as e:
            self.assertIn("detected multiple TracedTensor contexts", str(e))
            self.assertIn("output_tensors() to finalize", str(e))

    def test_annotate_multiple_parallel_inputs_with_same_name(self):
        try:
            leapp.start(name=self.TEST_GRAPH_NAME)
            output_tensors = []
            for i in range(10):
                tensor1 = annotate.input_tensors(
                    "func_combined", {"input": torch.tensor([1.0, 2.0, 3.0])}
                )
                tensor1 += i
                output_tensors.append(tensor1)

            annotate.output_tensors(
                "func_combined", {"outputs": output_tensors}, export_with="jit"
            )

            leapp.stop()
            leapp.compile_graph(visualize=False)
            self.fail("Expected an exception")

        except Exception as e:
            self.assertIn("Duplicate i/o name", str(e))
            self.assertIn(
                "Each input/output in the same node must have a unique name", str(e)
            )

    def test_output_tensors_with_non_traced_tensor(self):
        """Test that passing non-TracedTensors to output_tensors raises the correct error.

        This happens when the user doesn't use the returned TracedTensors from input_tensors()
        in their computations.
        """
        try:
            leapp.start(name=self.TEST_GRAPH_NAME)

            # Get traced tensors but don't use them
            traced_input = annotate.input_tensors(
                "func", {"input": torch.tensor([1.0, 2.0, 3.0])}
            )

            # Create a completely new tensor (not derived from traced_input)
            # This is the user error - they should be using traced_input
            untraced_output = torch.tensor([4.0, 5.0, 6.0])

            # This should fail because untraced_output is not a TracedTensor
            annotate.output_tensors(
                "func", {"output": untraced_output}, export_with="jit"
            )

            leapp.stop()
            self.fail("Expected an exception")

        except Exception as e:
            self.assertIn("non-traced tensors", str(e))

    def test_traced_tensor_as_static_output_fails(self):
        """Test that using a TracedTensor (derived from input) as a static output fails.

        Static outputs should be constant tensors that are NOT derived from inputs.
        If a user accidentally marks a computed tensor as static, it should error.
        """
        try:
            leapp.start(name=self.TEST_GRAPH_NAME)

            # Create input and trace it
            input_tensor = torch.tensor([1.0, 2.0, 3.0])
            traced_input = annotate.input_tensors("func", {"input": input_tensor})

            # Compute a tensor from the traced input
            computed_tensor = traced_input + 1.0  # This is a TracedTensor

            # Create a proper output
            proper_output = traced_input * 2.0

            # User error: trying to use a TracedTensor as a static output
            # This should fail because static outputs must be raw tensors
            annotate.output_tensors(
                "func",
                {"output": proper_output},
                static_outputs={
                    "bad_static": computed_tensor
                },  # Error: TracedTensor not allowed
                export_with="jit",
            )

            leapp.stop()
            self.fail("Expected an exception when using TracedTensor as static output")

        except Exception as e:
            error_msg = str(e)
            self.assertIn("static output 'bad_static'", error_msg)
            self.assertIn("TracedTensor", error_msg)

    def test_input_tensors_after_output_tensors_same_node(self):
        """Test that calling input_tensors after output_tensors for the same node fails."""
        try:
            leapp.start(name=self.TEST_GRAPH_NAME)
            traced = annotate.input_tensors(
                "func", {"input": torch.tensor([1.0, 2.0, 3.0])}
            )
            result = traced + 1.0
            annotate.output_tensors("func", {"output": result}, export_with="jit")
            annotate.input_tensors("func", {"input2": torch.tensor([4.0, 5.0, 6.0])})
            leapp.stop()
            self.fail(
                "Expected an exception for input_tensors after output_tensors on same node"
            )
        except Exception as e:
            leapp.stop()
            self.assertIn(
                "Cannot reuse a node name from a different call site.", str(e)
            )

    def test_input_tensors_after_method_same_name(self):
        """Test that calling input_tensors with a name already used by a method fails."""

        @annotate.method(export_with="jit")
        def funcA(inputA: torch.Tensor):
            return inputA + 1.0

        try:
            leapp.start(name=self.TEST_GRAPH_NAME)
            funcA(torch.tensor([1.0, 2.0, 3.0]))
            annotate.input_tensors("funcA", {"input2": torch.tensor([4.0, 5.0, 6.0])})
            leapp.stop()
            self.fail(
                "Expected an exception for input_tensors reusing a method node name"
            )
        except Exception as e:
            leapp.stop()
            self.assertIn(
                "Cannot reuse a node name from a different call site.", str(e)
            )

    def test_expected_fail_connection_shape_mismatch(self):
        """Shape mismatch should fail at compile_graph edge compatibility validation."""
        try:
            leapp.start(name=self.TEST_GRAPH_NAME)

            source_input = annotate.input_tensors(
                "source_node", {"x": torch.tensor([1.0, 2.0, 3.0])}
            )
            source_output = source_input + 1.0
            annotate.output_tensors(
                "source_node", {"y": source_output}, export_with="jit"
            )

            # mutate shape after output_tensors and before next input_tensors,
            # while keeping the source identity so the connection is still established
            mutated = _force_boundary_source(
                source_output, source_output.clone().reshape(1, 3)
            )

            target_input = annotate.input_tensors("target_node", {"y": mutated})
            target_output = target_input + 2.0
            annotate.output_tensors(
                "target_node", {"z": target_output}, export_with="jit"
            )

            leapp.stop()
            leapp.compile_graph(visualize=False)
            self.fail("Expected an exception for shape mismatch")
        except Exception as e:
            try:
                leapp.stop()
            except Exception:
                pass
            self.assertIn("Shape mismatch in pipeline connection", str(e))

    def test_expected_fail_connection_dtype_mismatch(self):
        """Dtype mismatch should fail at compile_graph edge compatibility validation."""
        try:
            leapp.start(name=self.TEST_GRAPH_NAME)

            source_input = annotate.input_tensors(
                "source_node", {"x": torch.tensor([1.0, 2.0, 3.0])}
            )
            source_output = source_input + 1.0
            annotate.output_tensors(
                "source_node", {"y": source_output}, export_with="jit"
            )

            # mutate dtype after output_tensors and before next input_tensors,
            # while keeping the source identity so the connection is still established
            mutated = _force_boundary_source(
                source_output, source_output.clone().to(torch.int32)
            )

            target_input = annotate.input_tensors("target_node", {"y": mutated})
            target_output = target_input + 2
            annotate.output_tensors(
                "target_node", {"z": target_output}, export_with="jit"
            )

            leapp.stop()
            leapp.compile_graph(visualize=False)
            self.fail("Expected an exception for dtype mismatch")
        except Exception as e:
            try:
                leapp.stop()
            except Exception:
                pass
            self.assertIn("Dtype mismatch in pipeline connection", str(e))

    def test_expected_fail_feedback_connection_shape_mismatch(self):
        """Feedback edge mismatch should fail during compatibility validation."""
        try:
            leapp.start(name=self.TEST_GRAPH_NAME)

            obs = torch.tensor([1.0, 2.0, 3.0])
            feedback_next = torch.tensor([0.0, 0.0, 0.0])

            # run twice from identical call sites to establish a feedback edge
            source_carrier = None
            for _ in range(2):
                obs_traced, fb_traced = annotate.input_tensors(
                    "node_a", {"obs": obs, "fb": feedback_next}
                )
                a_out = obs_traced + fb_traced
                annotate.output_tensors("node_a", {"a_out": a_out}, export_with="jit")

                c_in = annotate.input_tensors("node_c", {"a_out": a_out})
                c_out = c_in.reshape(1, 3)  # source output descriptor shape is [1, 3]
                annotate.output_tensors("node_c", {"fb_out": c_out}, export_with="jit")

                # mutate value between output_tensors and next input_tensors
                # keep the source identity to create a feedback connection into node_a/fb
                if source_carrier is None:
                    source_carrier = c_out
                feedback_next = _force_boundary_source(
                    source_carrier, c_out.reshape(3).clone()
                )

            leapp.stop()
            leapp.compile_graph(visualize=False)
            self.fail("Expected an exception for feedback shape mismatch")
        except Exception as e:
            try:
                leapp.stop()
            except Exception:
                pass
            self.assertIn("Shape mismatch in pipeline connection", str(e))

    # -------------------------------------------------------------------
    # Caller identity tests — verify normalized annotation-origin detection
    # -------------------------------------------------------------------

    def test_caller_identity_wrapper_indirection(self):
        """Two different helpers calling input_tensors for the same node
        should be detected as different call sites."""
        try:
            leapp.start(name=self.TEST_GRAPH_NAME)
            inp = _helper_path_a("func", torch.tensor([1.0, 2.0, 3.0]))
            result = inp + 1.0
            annotate.output_tensors("func", {"output": result}, export_with="onnx")
            _helper_path_b("func", torch.tensor([4.0, 5.0, 6.0]))
            leapp.stop()
            self.fail("Expected an exception for wrapper indirection")
        except Exception as e:
            leapp.stop()
            self.assertIn(
                "Cannot reuse a node name from a different call site.", str(e)
            )

    def test_caller_identity_same_helper_different_caller(self):
        """A single helper called from two different lines in user code
        should now be accepted because the helper itself is the origin."""
        leapp.start(name=self.TEST_GRAPH_NAME)
        inp = _shared_helper("func", torch.tensor([1.0]))
        result = inp + 1.0
        annotate.output_tensors("func", {"output": result}, export_with="onnx")
        _shared_helper("func", torch.tensor([2.0]))
        leapp.stop()

    def test_caller_identity_same_path_in_loop(self):
        """The same helper called from the same line in a loop should be
        accepted — the stack trace is identical on every iteration."""
        leapp.start(name=self.TEST_GRAPH_NAME)
        for i in range(3):
            inp = _shared_helper("func", torch.tensor([float(i)]))
            result = inp + 1.0
            annotate.output_tensors("func", {"output": result}, export_with="onnx")
        leapp.stop()

    def test_caller_identity_conditional_branching(self):
        """input_tensors called from different if/else branches (different
        lines) should be detected as different call sites."""
        try:
            leapp.start(name=self.TEST_GRAPH_NAME)
            if True:
                inp = annotate.input_tensors("func", {"input": torch.tensor([1.0])})
            else:
                inp = annotate.input_tensors("func", {"input": torch.tensor([1.0])})
            result = inp + 1.0
            annotate.output_tensors("func", {"output": result}, export_with="onnx")
            if False:
                annotate.input_tensors("func", {"input": torch.tensor([2.0])})
            else:
                annotate.input_tensors("func", {"input": torch.tensor([2.0])})
            leapp.stop()
            self.fail("Expected an exception for conditional branching")
        except Exception as e:
            leapp.stop()
            self.assertIn(
                "Cannot reuse a node name from a different call site.", str(e)
            )

    def test_caller_identity_functools_partial(self):
        """A functools.partial binding called from two different lines
        should be detected as different call sites."""
        try:
            leapp.start(name=self.TEST_GRAPH_NAME)
            input_func = functools.partial(annotate.input_tensors, "func")
            inp = input_func({"input": torch.tensor([1.0])})
            result = inp + 1.0
            annotate.output_tensors("func", {"output": result}, export_with="onnx")
            input_func({"input": torch.tensor([2.0])})
            leapp.stop()
            self.fail("Expected an exception for functools.partial")
        except Exception as e:
            leapp.stop()
            self.assertIn(
                "Cannot reuse a node name from a different call site.", str(e)
            )

    def test_caller_identity_class_hierarchy(self):
        """A base-class method called through different subclass methods
        should now be accepted because the annotation anchor is shared."""
        leapp.start(name=self.TEST_GRAPH_NAME)
        a = _PipelineA()
        b = _PipelineB()
        inp = a.run(torch.tensor([1.0]))
        result = inp + 1.0
        annotate.output_tensors("func", {"output": result}, export_with="onnx")
        b.run(torch.tensor([2.0]))
        leapp.stop()

    def test_caller_identity_decorator_adds_frame(self):
        """Calling a raw function vs its decorated version should be
        accepted when the decorated path resolves to the same anchor."""
        leapp.start(name=self.TEST_GRAPH_NAME)
        inp = _raw_annotate(torch.tensor([1.0]))
        result = inp + 1.0
        annotate.output_tensors("func", {"output": result}, export_with="onnx")
        _decorated_annotate(torch.tensor([2.0]))
        leapp.stop()

    def test_caller_identity_lambda_vs_named(self):
        """input_tensors called through a named helper vs a lambda should
        be detected as different call sites."""
        try:
            leapp.start(name=self.TEST_GRAPH_NAME)
            inp = _shared_helper("func", torch.tensor([1.0]))
            result = inp + 1.0
            annotate.output_tensors("func", {"output": result}, export_with="onnx")

            def via_lambda(t):
                return annotate.input_tensors("func", {"input": t})

            via_lambda(torch.tensor([2.0]))
            leapp.stop()
            self.fail("Expected an exception for lambda vs named function")
        except Exception as e:
            leapp.stop()
            self.assertIn(
                "Cannot reuse a node name from a different call site.", str(e)
            )


class _DiagnosticCounter(torch.nn.Module):
    def __init__(self, registered):
        super().__init__()
        if registered:
            self.register_buffer("counter", torch.zeros(1))
        else:
            self.counter = torch.zeros(1)

    def forward(self, x):
        self.counter.add_(1)
        return x + self.counter


class TestDiagnostics(unittest.TestCase):
    """Check diagnostic selection on CPU without exporting a backend."""

    @staticmethod
    def _validation_node(
        model, *, initial_output=2.0, cached_output=4.0, dtype=torch.float32
    ):
        node = LeappNode("diagnostics")
        node._max_cached_io = 1
        inputs = node.add_input("x", "x", torch.tensor([1.0]))
        outputs = node.add_output(
            "y", "y", torch.tensor(initial_output, dtype=dtype).reshape(-1)
        )
        inputs[0].cached_values[0] = torch.tensor([2.0])
        outputs[0].cached_values[0] = torch.tensor(cached_output, dtype=dtype).reshape(
            -1
        )
        node._cache_write_idx = 1
        node.export_backend.compiled_model = model
        return node

    def test_validation_hint_preserves_buffer_restoration_and_replay_precedence(self):
        """A hidden counter overrides the re-entry hint even when a cached sample
        fails. A registered counter is restored for replay and must not produce
        the hidden-state hint.
        """
        for registered in (True, False):
            for cached_output in (4.0, 10.0):
                with self.subTest(registered=registered, cached_output=cached_output):
                    node = self._validation_node(
                        _DiagnosticCounter(registered), cached_output=cached_output
                    )
                    passed, hint = node.validate_compiled_model()
                    self.assertIs(passed, registered and cached_output == 4.0)
                    if not registered:
                        self.assertIn("keeps state between calls", hint)
                        self.assertIn("execution is nondeterministic", hint)
                        self.assertNotIn("inlined as a constant", hint)
                    elif cached_output != 4.0:
                        self.assertIn("inlined as a constant", hint)
                        self.assertNotIn("keeps state between calls", hint)
                    else:
                        self.assertIsNone(hint)

    def test_initial_validation_failure_has_no_reentry_hint(self):
        node = self._validation_node(_DiagnosticCounter(True), initial_output=10.0)
        self.assertEqual(node.validate_compiled_model(), (False, None))

    @mock.patch.dict(os.environ)
    def test_validation_has_rounding_hints_when_every_sample_misses_a_little(self):
        """Small misses get the TF32 hint on a GPU unless NVIDIA_TF32_OVERRIDE is
        0, then the rounding hint, alone or after the re-entry hint. The model
        gives 2 and 4."""
        os.environ.pop("NVIDIA_TF32_OVERRIDE", None)
        tf32 = (_TF32_HINT, _ROUNDING_HINT)
        rounding = (_ROUNDING_HINT,)
        reentry = _REENTRY_VALIDATION_HINT
        for initial_output, cached_output, dtype, override, gpu, hints in (
            (2.01, 4.01, torch.float32, None, True, tf32),
            (2.01, 4.01, torch.float32, "1", True, tf32),
            (2.0, 4.01, torch.float32, None, True, (reentry, *tf32)),
            (2.01, 4.01, torch.float32, None, False, rounding),
            (2.01, 4.0, torch.float32, None, True, tf32),
            (2.01, 4.01, torch.float32, "0", True, rounding),
            (2.03, 4.06, torch.float32, None, True, None),
            (10.0, 10.0, torch.float32, None, True, None),
            (2.01, 10.5, torch.float32, None, True, None),
            (2.0, 10.0, torch.float32, None, True, (reentry,)),
            (2, 5, torch.int64, None, True, (reentry,)),
            (2.01, 4.01, torch.float16, None, True, tf32),
            (2.01, 4.01, torch.float16, None, False, rounding),
            (2.03, 4.06, torch.float16, None, True, None),
            (2.015625, 4.03125, torch.bfloat16, None, True, tf32),
            (2.0, 4.09375, torch.bfloat16, None, True, (reentry, *tf32)),
            (2.0, 4.125, torch.bfloat16, None, True, (reentry,)),
            (2.125, 4.25, torch.bfloat16, None, True, None),
            (2.01, 4.01, torch.float64, None, True, tf32),
            (3, 5, torch.int64, None, True, None),
        ):
            with self.subTest(
                initial=initial_output,
                cached=cached_output,
                dtype=dtype,
                override=override,
                gpu=gpu,
            ):
                node = self._validation_node(
                    lambda x: (2 * x).to(dtype),
                    initial_output=initial_output,
                    cached_output=cached_output,
                    dtype=dtype,
                )
                with (
                    mock.patch.dict(
                        os.environ,
                        {} if override is None else {"NVIDIA_TF32_OVERRIDE": override},
                    ),
                    mock.patch("torch.cuda.is_available", return_value=gpu),
                ):
                    self.assertEqual(
                        node.validate_compiled_model(),
                        (False, hints and " ".join(hints)),
                    )
        self.assertIn("NVIDIA_TF32_OVERRIDE=0 before starting Python", _TF32_HINT)
        self.assertIn("ONNX Runtime", _ROUNDING_HINT)
        self.assertNotIn("LEAPP does not record", _ROUNDING_HINT)
        self.assertIn(
            "For such math, try float32 without torch.autocast", _ROUNDING_HINT
        )
        self.assertIn("real bug", _ROUNDING_HINT)

    @mock.patch.dict(os.environ)
    @mock.patch("torch.cuda.is_available", return_value=True)
    def test_rounding_hint_bounds_use_the_largest_values_of_the_output(self, _):
        """A miss is small up to a hundredth (bfloat16: 3 hundredths) of the
        output's largest absolute value, and up to a tenth of the largest
        absolute value that misses or 10 times atol."""
        os.environ.pop("NVIDIA_TF32_OVERRIDE", None)
        both = _TF32_HINT + " " + _ROUNDING_HINT
        for exported, captured, dtype, hint in (
            ([100.0, 50.0, 10.0], [100.6, 50.6, 10.6], torch.float32, both),
            ([100.0, 50.0, 10.0], [101.5, 51.5, 11.5], torch.float32, None),
            ([100.0, 50.0, 10.0], [101.5, 51.5, 11.5], torch.float16, None),
            ([100.0, 50.0, 10.0], [101.5, 51.5, 11.5], torch.bfloat16, both),
            ([100.0, 50.0, 10.0], [104.0, 54.0, 14.0], torch.bfloat16, None),
            ([100.0, 0.0, 1.0], [100.0, 0.0, 1.09], torch.float32, both),
            ([100.0, 0.0, 1.0], [100.0, 0.0, 1.2], torch.float32, None),
            ([100.0, 0.0, 1.0], [100.0, 0.0, 1.0625], torch.float16, both),
            ([100.0, 0.0, 1.0], [100.0, 0.0, 1.25], torch.float16, None),
            ([100.0, 0.0, 1.0], [100.0, 0.0, 1.25], torch.bfloat16, None),
            ([100.0, 0.0], [100.6, 0.05], torch.float32, both),
            ([1000.5, 1.0], [1000.0, 1.5], torch.float32, None),
            ([1000.0, 1.0], [1000.0, 1.5], torch.bfloat16, None),
            ([10.009, 0.0501], [10.0, 0.05], torch.float32, both),
            ([1000.5, 1.00390625], [1000.0, 1.0], torch.float16, both),
            ([100.0, 7.6e-5], [100.0, 5.6e-5], torch.float32, both),
            ([100.0, 5e-4], [100.0, 0.0], torch.float32, None),
            ([1.015, 1.002], [1.0, 1.0], torch.float32, None),
            ([101.5, 1.002], [100.0, 1.0], torch.float32, None),
            ([100.0, 50.0, 10.0], [100.6, 50.6, 11.2], torch.float32, None),
            ([1000.0, 1.09, 0.0011], [1000.0, 1.0, 0.001], torch.float32, both),
            (
                [1000.0, 1.05, 0.0, 0.0, 0.0],
                [1000.0, 1.0, 0.01, 0.01, 0.01],
                torch.float32,
                both,
            ),
            ([-100.0, -50.0, -10.0], [-100.6, -50.6, -10.6], torch.float32, both),
            ([100.10005], [100.0], torch.float32, both),
            ([100.0, 50.0, 10.0], [100.6, 50.6, 10.6], torch.float16, both),
            ([100.625], [100.0], torch.float16, both),
            ([2052.0], [2048.0], torch.float16, both),
            ([100.0, 50.0, 10.0], [100.6, 50.6, 10.6], torch.float64, both),
            ([100.0, 50.0, 10.0], [101.5, 51.5, 11.5], torch.float64, None),
            ([100.12, 1.3], [100.0, 1.0], torch.float32, both),
            ([100.0, 5e-5], [100.0, 0.0], torch.float32, both),
            ([100.0, 3e-4], [100.0, 0.0], torch.float32, None),
            ([201], [200], torch.int64, None),
        ):
            with self.subTest(exported=exported, captured=captured, dtype=dtype):
                node = self._validation_node(
                    lambda x: torch.tensor(exported, dtype=dtype),
                    initial_output=captured,
                    cached_output=captured,
                    dtype=dtype,
                )
                self.assertEqual(node.validate_compiled_model(), (False, hint))

    @mock.patch.dict(os.environ)
    @mock.patch("torch.cuda.is_available", return_value=True)
    def test_rounding_hints_follow_the_given_tolerance_and_every_output(self, _):
        """The bounds use the given rtol and atol. NaN or a large miss in one
        output keeps the hints out; an integer miss, or a miss between whole
        numbers in a float output, does not."""
        os.environ.pop("NVIDIA_TF32_OVERRIDE", None)
        both = _TF32_HINT + " " + _ROUNDING_HINT
        for exported, captured, rtol, atol, hint in (
            ([100.0, 0.005], [100.0, 0.0], 1e-3, 1e-3, both),
            ([100.5, 1.0], [100.0, 1.15], 1e-2, 1e-5, None),
        ):
            with self.subTest(rtol=rtol, atol=atol):
                node = self._validation_node(
                    lambda x: torch.tensor(exported),
                    initial_output=captured,
                    cached_output=captured,
                )
                self.assertEqual(
                    node.validate_compiled_model(rtol=rtol, atol=atol), (False, hint)
                )
        for a, b, b_dtype, hint in (
            (float("nan"), 2.01, torch.float32, None),
            (1.2, 2.01, torch.float32, None),
            (1.005, 3, torch.int64, both),
            (1.0, 3, torch.int64, None),
            (1.2, 3, torch.int64, None),
            (1.005, 3.0, torch.float32, both),
            (1.0, 3.0, torch.float32, None),
            (1.005, 3.5, torch.float32, None),
            (1.005, 300.0, torch.bfloat16, None),
        ):
            with self.subTest(a=a, b=b, b_dtype=b_dtype):
                node = LeappNode("two_outputs")
                node.add_input("x", "x", torch.tensor([1.0]))
                node.add_output("a", "a", torch.tensor([1.0]))
                node.add_output("b", "b", torch.tensor([2], dtype=b_dtype))
                node.export_backend.compiled_model = lambda x: (
                    torch.tensor([a]),
                    torch.tensor([b], dtype=b_dtype),
                )
                self.assertEqual(node.validate_compiled_model(), (False, hint))
        self.assertEqual(
            mismatch_type(
                torch.tensor([0.5, 3.0]), torch.tensor([0.5, 2.0]), rtol=1e-3, atol=1e-5
            ),
            "integer",
        )

    @mock.patch.dict(os.environ)
    @mock.patch("torch.cuda.is_available", return_value=True)
    def test_validation_has_no_rounding_hints_for_nan_inf_or_bad_outputs(self, _):
        """NaN, Inf, a wrong shape or a wrong output count in one sample keeps the
        rounding hints out, and in the replay leaves the hidden-state hint alone."""
        os.environ.pop("NVIDIA_TF32_OVERRIDE", None)
        hidden = _HIDDEN_STATE_HINT
        for dtype in (torch.float32, torch.float16):
            for wrong in (
                torch.tensor([float("nan")]),
                torch.tensor([float("inf")]),
                torch.tensor([2.0, 2.0]),
                (torch.tensor([2.0]), torch.tensor([2.0])),
            ):
                with self.subTest(dtype=dtype, wrong=wrong, sample=1):
                    outputs = iter((torch.tensor([2.01], dtype=dtype), wrong))
                    node = self._validation_node(lambda x: next(outputs), dtype=dtype)
                    self.assertEqual(node.validate_compiled_model(), (False, None))
                with self.subTest(dtype=dtype, wrong=wrong, sample="replay"):
                    outputs = iter(
                        (
                            torch.tensor([2.0], dtype=dtype),
                            torch.tensor([4.01], dtype=dtype),
                            wrong,
                        )
                    )
                    node = self._validation_node(lambda x: next(outputs), dtype=dtype)
                    node.backend = "jit-script"
                    self.assertEqual(node.validate_compiled_model(), (False, hidden))
        for replay, mismatches in (
            ({"tolerance"}, {"NaN/Inf"}),
            ({"tolerance"}, {"shape"}),
            ({"tolerance"}, {"output count"}),
            ({"tolerance"}, {"value"}),
            ({"tolerance", "NaN/Inf"}, set()),
            ({"tolerance", "shape"}, set()),
            ({"tolerance", "value"}, set()),
        ):
            with self.subTest(replay=replay, mismatches=mismatches, sample="replay"):
                self.assertEqual(
                    validation_hint(
                        {0: True},
                        replay_mismatches=replay,
                        mismatches=mismatches,
                        backend="jit-script",
                    ),
                    hidden,
                )
        for mismatches in ({"tolerance", "NaN/Inf"}, {"tolerance", "value"}):
            with self.subTest(mismatches=mismatches, sample="two samples"):
                self.assertIsNone(
                    validation_hint(
                        {0: False, 1: False},
                        replay_mismatches=set(),
                        mismatches=mismatches,
                    )
                )

    @mock.patch.dict(os.environ)
    @mock.patch("torch.cuda.is_available")
    def test_replay_rounding_hint_only_for_a_small_jit_script_replay_miss(self, gpu):
        """Only a jit-script node whose replay, or a later sample after sample 0
        passed, misses a little, with no larger miss, gets the call-to-call
        sentence. Samples give 2 and 4."""
        os.environ.pop("NVIDIA_TF32_OVERRIDE", None)
        hidden = (_HIDDEN_STATE_HINT,)
        replay_hints = (_HIDDEN_STATE_HINT, _REPLAY_ROUNDING_HINT)
        reentry = (_REENTRY_VALIDATION_HINT, _TF32_HINT, _ROUNDING_HINT)
        reentry_jit = (*reentry, _REPLAY_ROUNDING_HINT)
        for backend, sample_1, replay, dtype, has_gpu, hints in (
            ("jit-script", 4.01, 2.0, torch.float32, True, reentry_jit),
            ("jit-trace", 4.01, 2.0, torch.float32, True, reentry),
            ("jit-script", 4.0, 2.01, torch.float32, True, replay_hints),
            ("jit-script", 4.01, 2.01, torch.float32, True, replay_hints),
            ("jit-script", 4.0, 2.01, torch.float16, False, replay_hints),
            ("jit-script", 4.0, 2.01, torch.bfloat16, True, replay_hints),
            ("jit-script", 10.5, 2.01, torch.float16, True, hidden),
            ("jit-script", 4.0, 3.5, torch.float32, True, hidden),
            ("jit-trace", 4.0, 2.01, torch.float16, True, hidden),
            ("jit-trace", 4.01, 2.01, torch.float32, True, hidden),
            ("exported-program", 4.0, 2.01, torch.float16, True, hidden),
            ("onnx-dynamo", 4.0, 2.01, torch.float32, True, hidden),
            ("onnx-torchscript", 4.0, 2.01, torch.float32, True, hidden),
            (None, 4.0, 2.01, torch.float32, True, hidden),
        ):
            with self.subTest(
                backend=backend, sample_1=sample_1, replay=replay, dtype=dtype
            ):
                gpu.return_value = has_gpu
                outputs = iter((2.0, sample_1, replay))
                node = self._validation_node(
                    lambda x: torch.tensor([next(outputs)], dtype=dtype), dtype=dtype
                )
                node.backend = backend
                self.assertEqual(
                    node.validate_compiled_model(), (False, " ".join(hints))
                )
        for replay, mismatches in (
            ({"tolerance"}, set()),
            ({"tolerance"}, {"tolerance", "integer"}),
            ({"tolerance", "integer"}, set()),
        ):
            with self.subTest(replay=replay, mismatches=mismatches):
                self.assertEqual(
                    validation_hint(
                        {0: True},
                        replay_mismatches=replay,
                        mismatches=mismatches,
                        backend="jit-script",
                    ),
                    " ".join(replay_hints),
                )
        self.assertEqual(
            validation_hint(
                {0: True},
                replay_mismatches={"integer"},
                mismatches=set(),
                backend="jit-script",
            ),
            _HIDDEN_STATE_HINT,
        )
        for mismatches in ({"value"}, {"tolerance", "value"}, {"NaN/Inf"}, {"integer"}):
            with self.subTest(reentry=mismatches):
                self.assertEqual(
                    validation_hint(
                        {0: True, 1: False},
                        replay_mismatches=set(),
                        mismatches=mismatches,
                        backend="jit-script",
                    ),
                    _REENTRY_VALIDATION_HINT,
                )
        gpu.return_value = True
        self.assertEqual(
            validation_hint(
                {0: False, 1: False},
                replay_mismatches=set(),
                mismatches={"tolerance"},
                backend="jit-script",
            ),
            f"{_TF32_HINT} {_ROUNDING_HINT}",
        )
        self.assertIn("jit-script", _REPLAY_ROUNDING_HINT)
        self.assertIn("after its first call", _REPLAY_ROUNDING_HINT)

    def test_validation_rejects_output_shape_mismatches(self):
        """Reject broadcast-equal shapes and incompatible shapes before comparing values."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _get_logger().configure(tmpdir, verbose=False)
            for source_shape, exported_shape in (
                ((1, 2), (2,)),
                ((1, 2), (3, 2)),
                ((), (1,)),
                ((1, 2), (3,)),
            ):
                with self.subTest(source=source_shape, exported=exported_shape):
                    node = LeappNode("shape_validation")
                    node.add_output("y", "y", torch.ones(source_shape))
                    exported = torch.ones(exported_shape)
                    node.export_backend.compiled_model = lambda: exported
                    with self.assertLogs("leapp", level="ERROR") as logs:
                        self.assertEqual(
                            node._sample_mismatches(
                                "sample 0", [], (node.outputs[0].value,), 1e-3, 1e-5
                            ),
                            {"shape"},
                        )
                    message = "\n".join(logs.output)
                    self.assertIn(
                        "shape_validation/y sample 0: Shape mismatch", message
                    )
                    self.assertIn(f"got {exported_shape}", message)
                    self.assertIn(f"expected {source_shape}", message)

    @mock.patch.dict(os.environ)
    @mock.patch("torch.cuda.is_available", return_value=True)
    def test_larger_tolerance_cannot_hide_output_shape_mismatch(self, _):
        """A numerical miss on another output must not hide a broadcast-equal shape error."""
        os.environ.pop("NVIDIA_TF32_OVERRIDE", None)
        node = LeappNode("shape_validation")
        node.add_output("shape", "shape", torch.ones(1, 2, dtype=torch.float16))
        node.add_output("value", "value", torch.ones(1, dtype=torch.float16))
        node.export_backend.compiled_model = lambda: (
            torch.ones(2, dtype=torch.float16),
            torch.tensor([1.0078125], dtype=torch.float16),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            _get_logger().configure(tmpdir, verbose=False)
            for rtol in (1e-3, 0.02):
                with self.subTest(rtol=rtol):
                    with self.assertLogs("leapp", level="ERROR") as logs:
                        self.assertEqual(
                            node.validate_compiled_model(rtol=rtol), (False, None)
                        )
                    self.assertIn(
                        "shape_validation/shape sample 0: Shape mismatch",
                        "\n".join(logs.output),
                    )

    def test_export_error_hint_terminates_cyclic_exception_chains(self):
        for chain in ("__cause__", "__context__"):
            with self.subTest(chain=chain):
                outer = RuntimeError("export wrapper failed")
                inner = RuntimeError("unrelated failure")
                setattr(outer, chain, inner)
                setattr(inner, chain, outer)
                self.assertIsNone(
                    export_error_hint(outer, node_name="policy", backend="pt2")
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
