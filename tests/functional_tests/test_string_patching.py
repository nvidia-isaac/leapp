# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Patched capture through native export and the ordinary bundle scheduler."""

from contextlib import nullcontext
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch

import leapp
from leapp.leapp_graph.datatypes.primitives import utf8
from leapp.leapp_graph.datatypes.primitives.traced_string import StringCaptureError


def make_tokenizer():
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(
            {"[UNK]": 0, "[PAD]": 1, "hello": 2, "world": 3, "你好": 4},
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        padding_side="left",
        model_input_names=["input_ids", "attention_mask"],
    )


tokenizer = pytest.fixture(make_tokenizer, name="tokenizer")


@pytest.fixture
def native_runtime():
    from leapp.text_runtime import resolve_library

    try:
        resolve_library("onnx")
        resolve_library("pt2")
    except FileNotFoundError as error:
        pytest.skip(str(error))


@pytest.fixture
def native_tokenizer():
    from leapp.text_runtime import resolve_library

    try:
        resolve_library("pt2")
    except FileNotFoundError as error:
        pytest.skip(str(error))


def token_outputs(outputs, size=(1, 32)):
    """Declare the text-dependent width of each tokenizer output."""
    axes = [None, leapp.Axis(size=size)]
    return [leapp.TensorSemantics(name, v, axes=axes) for name, v in outputs.items()]


def replay_text_fx(node, sample):
    return node.m(torch.from_numpy(utf8.pack(sample, node.inputs[0].shape[1] - 8)))


def capture_tokenizer_pair(backend):
    """Capture independent inputs, callback lowering, and tokenizer options."""
    from copy import deepcopy
    from tokenizers import models
    from transformers.tokenization_utils_base import PaddingStrategy, TruncationStrategy
    from transformers.utils import TensorType

    tokenizer = make_tokenizer()
    alternate = deepcopy(tokenizer)
    alternate.backend_tokenizer.model = models.WordLevel(
        {"[UNK]": 0, "[PAD]": 1, "hello": 3, "world": 2, "你好": 4}, unk_token="[UNK]"
    )
    bounded = dict(
        padding=PaddingStrategy.MAX_LENGTH,
        truncation=TruncationStrategy.LONGEST_FIRST,
        max_length=4,
        return_tensors=TensorType.PYTORCH,
    )

    def pipeline(left, right):
        text = re.sub("!", "", "".join([left, right]).strip().lower())
        options = {"padding": True, "return_tensors": "pt"}
        return {
            **tokenizer(text, **options),
            "alternate_ids": alternate(text, **options)["input_ids"],
            "bounded_ids": tokenizer(text=text, **bounded)["input_ids"],
        }

    def remove_bang(text, **options):
        codes, valid = text.codepoints()
        return text.filter(valid & (codes != ord("!")))

    patch = leapp.regex_sub_patch({"!": remove_bang})
    assert "leapp.leapp_graph.datatypes.primitives.string_patching" not in sys.modules
    originals = (str.join, str.lower, re.sub, type(tokenizer).__call__)
    leapp.start("patch_text", save_path=".", patching=[patch])
    try:
        leapp.annotate.set_semantics(
            "tokenizer",
            inputs=[
                leapp.string("left", max_bytes=24),
                leapp.string("right", max_bytes=32),
            ],
            allow_unregistered_ports=True,
        )
        left, right = leapp.annotate.input_tensors(
            "tokenizer", {"left": "HELLO!", "right": "HELLO!"}
        )
        leapp.annotate.output_tensors(
            "tokenizer",
            token_outputs(pipeline(left, right)),
            export_with=backend,
        )
    finally:
        leapp.stop()
    assert (str.join, str.lower, re.sub, type(tokenizer).__call__) == originals
    assert all(
        leapp.compile_graph(visualize=False, validate=True, strict=True).values()
    )
    samples = [
        ("WORLD!", " HELLO"),
        ("", "你好"),
        ("hello world hello", " world hello"),
    ]
    Path("expected.json").write_text(
        json.dumps(
            [
                (
                    left,
                    right,
                    {
                        name: value.tolist()
                        for name, value in pipeline(left, right).items()
                    },
                )
                for left, right in samples
            ]
        )
    )


def replay_tokenizer_pair():
    import importlib.abc

    class NoTokenizerPython(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split(".")[0] in {"transformers", "tokenizers"}:
                raise AssertionError("Python tokenizer imported during replay")

    sys.meta_path.insert(0, NoTokenizerPython())
    manager = leapp.InferenceManager("patch_text/patch_text.yaml")
    bundle = manager.leapp_description
    assert "custom leapp operators" not in bundle
    assert "custom_operators" not in bundle["models"]["tokenizer"]["parameters"]
    assert bundle["system information"]["leapp config version"] == "1.5"
    assert manager.inputs == ["tokenizer/left", "tokenizer/right"]
    assert manager.nodes["tokenizer"].input_shapes == [[1, 32], [1, 40]]
    assert [port["kind"] for port in bundle["models"]["tokenizer"]["inputs"]] == [
        "string",
        "string",
    ]
    for left, right, expected in json.loads(Path("expected.json").read_text()):
        actual = manager.run_policy({"tokenizer/left": left, "tokenizer/right": right})
        for name, value in expected.items():
            assert actual["tokenizer/" + name].tolist() == value
    # Empty text yields no tokens, outside the declared widths.
    with pytest.raises(ValueError, match=r"must be in \[1, 32\], got 0"):
        manager.run_policy({"tokenizer/left": "", "tokenizer/right": ""})
    with pytest.raises(ValueError, match="exceeds its 24-byte capacity"):
        manager.run_policy({"tokenizer/left": "h" * 25, "tokenizer/right": ""})


@pytest.mark.parametrize("backend", ["onnx", "pt2"])
def test_module_level_capture_exports_once_and_replays_changed_inputs(
    tmp_path, backend, native_runtime
):
    """Cold callback capture and fresh-process replay of two tokenizers and call settings."""
    pytest.importorskip("tokenizers")
    pytest.importorskip("transformers")
    repo = str(Path(__file__).resolve().parents[2])
    paths = [repo, os.environ.get("PYTHONPATH")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, paths)))
    if backend == "onnx":
        env["LEAPP_TEXT_PT2_RUNTIME_LIBRARY"] = str(tmp_path / "unavailable.so")
    for operation in (
        f"capture_tokenizer_pair({backend!r})",
        "replay_tokenizer_pair()",
    ):
        code = f"from tests.functional_tests.test_string_patching import *; {operation}"
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("backend", ["pt2", "onnx"])
def test_undeclared_token_width_rejects_export(
    tmp_path, tokenizer, backend, native_runtime
):
    """Reject a tokenizer output size that has no declared bounds.

    Runtimes size buffers and check connections from axis bounds, so this
    must fail at compile time. Each backend reads exported shapes separately.
    A padded width declared as one size passes; semantics without axes do not.
    """
    leapp.start("undeclared", save_path=str(tmp_path), global_patching=False)
    try:
        text = leapp.annotate.input_tensors("tokenizer", {"text": "hello world"})
        fixed = tokenizer(text, padding="max_length", max_length=4, return_tensors="pt")
        ids = tokenizer(text, padding=True, return_tensors="pt")["input_ids"]
        leapp.annotate.output_tensors(
            "tokenizer",
            [
                leapp.TensorSemantics(
                    "fixed", fixed["input_ids"], axes=[None, leapp.Axis(size=(4, 4))]
                ),
                leapp.TensorSemantics("ids", ids),
            ],
            export_with=backend,
        )
    finally:
        leapp.stop()
    with pytest.raises(ValueError, match="ids: dimension 1 is data-dependent"):
        leapp.compile_graph(visualize=False, strict=True)


@pytest.mark.parametrize(
    "kind,options,backend,error",
    [
        (None, {}, "onnx-torchscript", "cannot export the native tokenizer"),
        (None, {"return_offsets_mapping": True}, "onnx", "depends on a failed capture"),
        (leapp.Kind.JOINT_POSITION, {}, "onnx", "reserved for string inputs"),
    ],
)
def test_live_tokenizer_node_rejects_what_it_cannot_export(
    tmp_path, tokenizer, kind, options, backend, error
):
    """A tokenizer that survives pruning rejects unsupported backends and options.

    String capture accepts any backend, so the unused-input case above can use
    JIT; the registry still guards the tokenizer itself. An unsupported option is
    recorded at capture and rejected once an output depends on it. A tensor kind
    declared ahead of a string port is kept, so compile rejects the mismatch.
    """
    with pytest.raises((NotImplementedError, ValueError), match=error):
        leapp.start("rejected", save_path=str(tmp_path), global_patching=False)
        try:
            leapp.annotate.set_semantics(
                "tokenizer",
                inputs=[leapp.TensorSemantics("text", kind=kind)],
                allow_unregistered_ports=True,
            )
            text = leapp.annotate.input_tensors("tokenizer", {"text": "hello world"})
            encoded = tokenizer(
                text, padding="max_length", max_length=4, return_tensors="pt", **options
            )
            leapp.annotate.output_tensors(
                "tokenizer",
                token_outputs({"ids": encoded["input_ids"]}, size=(4, 4)),
                export_with=backend,
            )
        finally:
            leapp.stop()
        leapp.compile_graph(visualize=False, strict=True)


def test_reentry_replays_tokenizer_outputs_through_mutation(
    tmp_path, tokenizer, native_tokenizer
):
    """Re-entry runs eagerly; the first capture replays changed input through FX."""
    from leapp.leapp_graph.datatypes.primitives.string_patching import plain
    from leapp.export_manager import ExportManager

    samples = ("hello", "world hello")
    expected = [tokenizer(text, return_tensors="pt")["input_ids"] for text in samples]
    leapp.start("origins", save_path=str(tmp_path), global_patching=False)
    try:
        for index, sample in enumerate(samples):
            text = leapp.annotate.input_tensors("tokens", {"text": sample})
            assert (type(text) is str) == bool(index)
            value = tokenizer(text, return_tensors="pt")["input_ids"]
            value.add_(10)
            torch.testing.assert_close(plain(value), expected[index] + 10)
            leapp.annotate.output_tensors("tokens", token_outputs({"ids": value}))
    finally:
        leapp.stop()
    node = ExportManager().nodes["tokens"]
    fresh = "你好 world hello"
    actual = replay_text_fx(node, fresh)
    expected = tokenizer(fresh, return_tensors="pt")["input_ids"]
    torch.testing.assert_close(actual, expected + 10)


@pytest.mark.parametrize("change", ["dtype", "rank", "array-kind", "extent"])
def test_reentry_validates_unused_numeric_inputs(tmp_path, change):
    """Pruning an unused input must not remove its capture-time type contract.

    Public re-entry checks the original declaration even after FX has removed
    the unused string and numeric placeholders; same-rank extents may vary.
    """
    import numpy as np

    changed = {
        "dtype": torch.ones(2, dtype=torch.float64),
        "rank": torch.ones(1, 2),
        "array-kind": np.ones(2, dtype=np.float32),
        "extent": torch.ones(3),
    }[change]

    def record(unused):
        _, _, value = leapp.annotate.input_tensors(
            "mixed", {"text": "unused", "unused": unused, "value": torch.ones(2)}
        )
        return leapp.annotate.output_tensors("mixed", {"result": value + 1})

    leapp.start("input_schema", save_path=str(tmp_path), global_patching=False)
    try:
        record(torch.ones(2))
        with (
            nullcontext()
            if change == "extent"
            else pytest.raises(StringCaptureError, match="changed its input schema")
        ):
            torch.testing.assert_close(record(changed), torch.full((2,), 2.0))
    finally:
        leapp.stop()


def test_stop_restores_methods_after_application_failure(tmp_path):
    """Cover inferred dispatch rejection/recovery and lifecycle patch restoration.

    Unit patch tests do not exercise the public manager's input-type selection.
    """
    original = str.join
    leapp.start("incomplete", save_path=str(tmp_path), global_patching=False)
    try:
        with pytest.raises(StringCaptureError, match="scalar strings or tensors"):
            leapp.annotate.input_tensors("invalid", {"image": 1, "text": "hello"})
        assert str.join is original
        _, value = leapp.annotate.input_tensors(
            "complete", {"text": "hello", "x": torch.ones(1)}
        )
        installed = str.join
        assert installed is not original
        leapp.annotate.output_tensors("complete", {"y": value + 1})
        assert str.join is installed
        assert " ".join(["ordinary", "text"]) == "ordinary text"
        text = leapp.annotate.input_tensors("text", {"text": "hello"})
        assert str.join is installed
        with pytest.raises(StringCaptureError):
            bool(text)
    finally:
        leapp.stop()
    assert str.join is original
    assert leapp.annotate.input_tensors("passthrough", {"text": ""}) == ""
    image = torch.ones(1)
    raw_image, raw_text = leapp.annotate.input_tensors(
        "passthrough_mixed", {"image": image, "text": "hello"}
    )
    assert raw_image is image and raw_text == "hello"
    with pytest.raises(Exception, match="never completed"):
        leapp.compile_graph(visualize=False)


def test_string_size_declarations_are_checked_at_capture_boundaries(tmp_path):
    """Check leapp.string declarations through the public annotation API.

    Unit tests cover the helper alone. This covers TensorSemantics string
    dispatch for input_tensors and annotate.method, and the boundary
    rejections that need no export.
    """

    def record(max_bytes, sample="hello"):
        _, value = leapp.annotate.input_tensors(
            "sized",
            [
                leapp.string("text", sample, max_bytes=max_bytes),
                leapp.TensorSemantics("value", torch.ones(2)),
            ],
        )
        return leapp.annotate.output_tensors("sized", {"result": value + 1})

    @leapp.annotate.method(node_name="method")
    def method(prompt, value):
        return {"result": value + 1}

    # Without capture, the declaration passes the string through unchanged.
    assert (
        leapp.annotate.input_tensors("raw", leapp.string("text", "hi", max_bytes=2))
        == "hi"
    )
    leapp.start("declared", save_path=str(tmp_path), global_patching=False)
    try:
        with pytest.raises(
            StringCaptureError, match="5 UTF-8 bytes; its capacity is 4"
        ):
            record(4)
        hand_written = [None, leapp.Axis(size=(1, 8))]
        with pytest.raises(StringCaptureError, match=r"leapp\.string"):
            leapp.annotate.input_tensors(
                "hand", leapp.TensorSemantics("text", "hi", axes=hand_written)
            )
        record(8)
        torch.testing.assert_close(record(8, "world"), torch.full((2,), 2.0))
        with pytest.raises(StringCaptureError, match="capacity cannot change"):
            record(16)
        # The port takes the TensorSemantics name; the argument still binds.
        result = method(leapp.string("text", "hello", max_bytes=8), torch.ones(2))
        torch.testing.assert_close(result["result"], torch.full((2,), 2.0))
        _, value = leapp.annotate.input_tensors(
            "removed", {"text": "hi", "value": torch.ones(1)}
        )
        with pytest.raises(StringCaptureError, match="utf8_capacity was removed"):
            leapp.annotate.output_tensors(
                "removed", {"result": value + 1}, backend_params={"utf8_capacity": 8}
            )
    finally:
        leapp.stop()


def test_deferred_string_semantics_bind_on_input_registration(tmp_path):
    """Verify deferred metadata on an actual string port during annotation."""
    from leapp.export_manager import ExportManager

    leapp.start("deferred_string", save_path=str(tmp_path))
    try:
        leapp.annotate.set_semantics(
            "mixed",
            inputs=[leapp.string("prompt", max_bytes=8)],
            allow_unregistered_ports=True,
        )
        _, number = leapp.annotate.input_tensors(
            "mixed",
            [
                leapp.TensorSemantics("prompt", "hello"),
                leapp.TensorSemantics("number", torch.ones(2)),
            ],
        )
        node = ExportManager().nodes["mixed"]
        prompt = node.get_io_description_by_name("prompt", node.inputs)
        assert prompt is not None
        assert node.get_port_semantics("inputs", prompt) == {"kind": "string"}
        leapp.annotate.output_tensors(
            "mixed", {"result": number + 1}, export_with="pt2"
        )
    finally:
        leapp.stop()


@pytest.mark.parametrize("backend", ["onnx", "pt2", "jit-trace"])
def test_unused_string_operations_need_no_native_runtime(
    tmp_path, monkeypatch, backend
):
    """Pruning must remove dead text and native dependencies before backend loading.

    Unlike capture-only units, this checks automatic string dispatch from the
    public method decorator, its exporter selection, nested output naming, and
    serialized replay with neither native adapter installed.
    """
    from leapp import text_runtime

    def unavailable(*args, **kwargs):
        raise AssertionError("Pruned text operations requested a native runtime")

    monkeypatch.setattr(text_runtime, "resolve_library", unavailable)

    @leapp.annotate.method(node_name="mixed", export_with=backend)
    def compute(text, value):
        text.title()
        return {"result": value + 2}

    leapp.start("pruned_text", save_path=str(tmp_path), global_patching=False)
    try:
        compute("hello", torch.arange(3.0))
    finally:
        leapp.stop()
    assert all(
        leapp.compile_graph(visualize=False, validate=True, strict=True).values()
    )
    manager = leapp.InferenceManager(str(tmp_path / "pruned_text/pruned_text.yaml"))
    assert manager.inputs == ["mixed/value"]
    value, expected = torch.tensor([5.0, 7.0, 11.0]), torch.tensor([7.0, 9.0, 13.0])
    if backend == "pt2":
        device = manager.nodes["mixed"].device
        value, expected = value.to(device), expected.to(device)
    actual = manager.run_policy({"mixed/value": value})
    # As for tensor methods, a returned dictionary is named after output1.
    torch.testing.assert_close(actual["mixed/output1_result"], expected)


def test_omitted_string_default_keeps_numeric_method_on_jit_path(tmp_path):
    """An omitted string argument stays constant through method capture and export."""
    from leapp.export_manager import ExportManager

    @leapp.annotate.method(export_with="jit")
    def compute(value: torch.Tensor = torch.tensor([1.0, 2.0, 3.0]), mode="identity"):
        if mode == "sum":
            return value.sum()
        return value

    leapp.start("ordinary_defaults", save_path=str(tmp_path))
    try:
        compute()
    finally:
        leapp.stop()
    assert not ExportManager().nodes["compute"].inputs
    assert leapp.compile_graph(visualize=False, strict=True)["compute"]
    model = torch.jit.load(str(tmp_path / "ordinary_defaults/compute.pt"))
    torch.testing.assert_close(model(), torch.tensor([1.0, 2.0, 3.0]))


def test_string_method_replays_tuple_with_defaults_and_reordered_keywords(tmp_path):
    """Defaults stay local, even when the same named ports re-enter in a different order.

    The first capture receives its tensor before the string, so an ordinary
    tensor input precedes the string capture on the same node.
    """

    @leapp.annotate.method(export_with="pt2")
    def compute(text, value, *, shift=1, scale=torch.tensor(2.0)):
        text.lower()
        scaled = value * scale
        shifted = value + shift
        return scaled, shifted

    leapp.start("method_defaults", save_path=str(tmp_path), global_patching=False)
    try:
        # Re-entry comes from the same call site, as for tensor methods.
        for arguments in (
            {"value": torch.tensor([2.0]), "text": "first"},
            {"text": "second", "value": torch.tensor([3.0])},
        ):
            compute(**arguments)
    finally:
        leapp.stop()
    assert all(
        leapp.compile_graph(visualize=False, validate=True, strict=True).values()
    )
    manager = leapp.InferenceManager(
        str(tmp_path / "method_defaults/method_defaults.yaml")
    )
    assert manager.inputs == ["compute/value"]
    device = manager.nodes["compute"].device
    actual = manager.run_policy({"compute/value": torch.tensor([4.0], device=device)})
    assert actual["compute/scaled"].tolist() == [8.0]
    assert actual["compute/shifted"].tolist() == [5.0]


def test_unused_prompt_preserves_ordinary_onnx_port_aliases(tmp_path):
    """Numeric port names still follow the regular ONNX collision rules."""
    leapp.start("overlap", save_path=str(tmp_path), global_patching=False)
    try:
        _, value = leapp.annotate.input_tensors(
            "mixed", {"text": "unused", "value": torch.ones(1)}
        )
        leapp.annotate.output_tensors("mixed", {"value": value + 1}, export_with="onnx")
    finally:
        leapp.stop()
    assert all(
        leapp.compile_graph(visualize=False, validate=True, strict=True).values()
    )
    manager = leapp.InferenceManager(str(tmp_path / "overlap/overlap.yaml"))
    assert manager.inputs == ["mixed/value_in"]
    assert manager.outputs == ["mixed/value_out"]
    actual = manager.run_policy({"mixed/value_in": torch.tensor([2.0])})
    torch.testing.assert_close(actual["mixed/value_out"].cpu(), torch.tensor([3.0]))


@pytest.mark.parametrize(
    "operation,used",
    [
        pytest.param(
            lambda text: re.sub("!", "", text, count=1), False, id="dead-callback"
        ),
        pytest.param(
            lambda text: make_tokenizer()(
                text, return_offsets_mapping=True, return_tensors="pt"
            ),
            False,
            id="dead-tokenizer-option",
        ),
        pytest.param(lambda text: re.sub("unregistered", "", text), True, id="direct"),
        pytest.param(lambda text: text.split()[0].lower(), True, id="downstream"),
    ],
)
def test_unsupported_dependencies_are_pruned_or_rejected_by_fx(
    tmp_path, tokenizer, operation, used, native_tokenizer
):
    """Check string/nonstring failures across capture, pruning and the FX bridge.

    Unused calls must allow changed-input replay; direct and downstream uses
    must reach lowering rejection rather than becoming capture-time constants.
    """
    from leapp.leapp import _MANAGER

    def remove_bang(text, *, replacement, count, flags):
        if replacement or count or flags:
            raise ValueError("unsupported regex options")
        codes, valid = text.codepoints()
        return text.filter(valid & (codes != ord("!")))

    rejection = (
        nullcontext()
        if not used
        else pytest.raises(
            (ValueError, StringCaptureError, NotImplementedError),
            match="unsupported|Unregistered",
        )
    )
    with rejection:
        patch = leapp.regex_sub_patch({"!": remove_bang})
        leapp.start("unsupported", save_path=str(tmp_path), patching=[patch])
        try:
            text = leapp.annotate.input_tensors("tokenizer", {"text": "hello"})
            result = operation(text)
            if not used:
                result = text.lower()
            encoded = tokenizer(result, padding=True, return_tensors="pt")
            leapp.annotate.output_tensors("tokenizer", dict(encoded.items()))
        finally:
            leapp.stop()
        node = _MANAGER.nodes["tokenizer"]
        ids, mask = replay_text_fx(node, "WORLD")
        assert ids.tolist() == [[3]] and mask.tolist() == [[1]]
        # The dead call's lowering stays out of the exported module.
        assert not any(isinstance(child, utf8._RegexSub) for child in node.m.modules())


def test_regex_callback_rejects_wrong_exported_values(
    tmp_path, tokenizer, native_runtime
):
    """Check callback contracts and exported parity against the eager reference.

    Unit tests cannot catch a valid tensor lowering that exports successfully
    but changes the application's token IDs or sequence length.
    """

    def incorrect_lowering(string, *, replacement, count, flags):
        return string

    patch = leapp.regex_sub_patch({r"[^\w\s]": incorrect_lowering})
    leapp.start("bad_patch", save_path=str(tmp_path), patching=[patch], max_cached_io=3)
    try:
        # The first two observations agree. The third must still be validated.
        for sample in ("hello", "world", "hello!"):
            text = leapp.annotate.input_tensors("tokenizer", {"text": sample})
            encoded = tokenizer(re.sub(r"[^\w\s]", "", text), return_tensors="pt")
            leapp.annotate.output_tensors(
                "tokenizer", token_outputs(encoded), export_with="onnx"
            )
    finally:
        leapp.stop()
    with pytest.raises(Exception, match="Model validation failed"):
        leapp.compile_graph(visualize=False, validate=True, strict=True)


def test_numeric_shapes_and_fixed_feedback_alongside_unused_prompt(tmp_path):
    """Tensor-dependent shapes and fixed state keep their contracts with string annotations."""
    leapp.start("mixed_state", save_path=str(tmp_path), global_patching=False)
    try:
        for sample in ("hello", "world"):
            _, x = leapp.annotate.input_tensors(
                "policy",
                [
                    leapp.string("prompt", sample, max_bytes=8),
                    leapp.TensorSemantics(
                        "x", torch.ones(3), axes=[leapp.Axis(size=(2, 8))]
                    ),
                ],
            )
            state = leapp.annotate.state_tensors("policy", {"count": torch.zeros(1)})
            leapp.annotate.update_state("policy", {"count": state + x.sum().reshape(1)})
            leapp.annotate.output_tensors("policy", {"y": x + state}, export_with="pt2")
    finally:
        leapp.stop()
    assert all(
        leapp.compile_graph(visualize=False, validate=True, strict=True).values()
    )
    manager = leapp.InferenceManager(str(tmp_path / "mixed_state/mixed_state.yaml"))
    assert manager.feedback_inputs == ["policy/count"]
    device = manager.nodes["policy"].device
    first = manager({"policy/x": torch.ones(2, device=device)})["policy/y"]
    second = manager({"policy/x": torch.ones(4, device=device)})["policy/y"]
    torch.testing.assert_close(first.cpu(), torch.ones(2))
    torch.testing.assert_close(second.cpu(), torch.full((4,), 3.0))


@pytest.mark.parametrize(
    "backend,device",
    [
        ("onnx", "cpu"),
        ("pt2", "cpu"),
        pytest.param(
            "onnx",
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
        pytest.param(
            "pt2",
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
def test_mixed_node_traces_tokenizer_and_tensor_computation(
    tmp_path, tokenizer, backend, device, native_runtime, monkeypatch
):
    """Replay mixed capture with interleaved image work and two independent token widths."""
    # Exercise a split across both exporters with small, readable inputs.
    monkeypatch.setattr(utf8, "_TRANSLATION_WIDTH", 6)
    projection = torch.nn.Linear(2, 2).eval().to(device)

    def compute(text, pixels, scale):
        visual = pixels * scale
        visual.add_(1)
        visual = visual.sum().reshape(1)
        # The replacement chain must lower before the visual mutation triggers
        # functionalization, and its buffers must survive both export backends.
        prompt = text.strip().lower().replace("x", "hello!").replace("!", " world")
        tokens = tokenizer(prompt, padding=True, return_tensors="pt")
        ids = tokens["input_ids"]
        features = torch.stack(
            (ids.sum(dim=1).float().to(pixels.device) / (ids.shape[1] + 1), visual),
            dim=1,
        )
        mask = tokenizer("prefix " + text, return_tensors="pt")["attention_mask"]
        return projection(features), ids, mask

    variable_pixels = leapp.Axis(size=(2, 8))
    leapp.start("mixed", save_path=str(tmp_path), global_patching=False)
    try:
        for text, number in [(" HELLO WORLD ", 1.0), ("你好", 2.0)]:
            pixels = leapp.annotate.input_tensors(
                "image",
                leapp.TensorSemantics(
                    "pixels", torch.arange(3.0, device=device), axes=[variable_pixels]
                ),
            )
            pixels = leapp.annotate.output_tensors(
                "image", {"pixels": pixels + 1}, export_with="pt2"
            )
            text, pixels, scale = leapp.annotate.input_tensors(
                "fusion",
                [
                    leapp.string("text", text, max_bytes=128),
                    leapp.TensorSemantics("pixels", pixels),
                    leapp.TensorSemantics(
                        "__leapp_utf8_0_bytes", torch.tensor(number, device=device)
                    ),
                ],
            )
            result, ids, mask = compute(text, pixels, scale)
            result, ids, mask = leapp.annotate.output_tensors(
                "fusion",
                [
                    leapp.TensorSemantics("result", result),
                    *token_outputs({"ids": ids}, size=(1, 16)),
                    *token_outputs({"mask": mask}, size=(2, 17)),
                ],
                export_with=backend,
            )
            result, ids, mask = leapp.annotate.input_tensors(
                "consumer", {"projection": result, "ids": ids, "mask": mask}
            )
            result = (
                result * 2
                + ids.shape[1]
                + mask.sum(dim=1, keepdim=True).to(result.device)
            )
            leapp.annotate.output_tensors(
                "consumer",
                {"result": result, "observed_ids": ids.clone()},
                export_with=backend,
            )
    finally:
        leapp.stop()
    assert all(
        leapp.compile_graph(visualize=False, validate=True, strict=True).values()
    )
    manager = leapp.InferenceManager(str(tmp_path / "mixed/mixed.yaml"))
    assert set(manager.inputs) == {
        "image/pixels",
        "fusion/text",
        "fusion/__leapp_utf8_0_bytes",
    }
    runtime = manager.nodes["fusion"].device if backend == "pt2" else device
    for text, number in [("world hello 你好", -2.0), ("x", 0.0), ("你好", 3.0)]:
        pixels = torch.arange(2.0 if number < 0 else 5.0, device=device) + number
        scale = torch.tensor(number, device=device)
        expected, ids, mask = compute(text, pixels + 1, scale)
        actual = manager.run_policy(
            {
                "image/pixels": pixels.to(runtime),
                "fusion/text": text,
                "fusion/__leapp_utf8_0_bytes": scale.to(runtime),
            }
        )
        if backend == "pt2" and torch.cuda.is_available():
            assert manager.value_dict["consumer"]["projection"].is_cuda
            assert actual["consumer/result"].is_cuda
            assert manager.value_dict["consumer"]["ids"].is_cuda
        torch.testing.assert_close(
            actual["consumer/result"].cpu(),
            expected.cpu() * 2 + ids.shape[1] + mask.sum(1, keepdim=True),
        )
        torch.testing.assert_close(actual["consumer/observed_ids"].cpu(), ids.cpu())

    with pytest.raises(ValueError, match=r"must be in \[1, 16\]"):
        manager.run_policy(
            {
                "image/pixels": torch.arange(3.0, device=runtime),
                "fusion/text": "hello " * 17,
                "fusion/__leapp_utf8_0_bytes": torch.tensor(1.0, device=runtime),
            }
        )


@pytest.mark.skip(reason="InferenceManager does not yet execute PT2 nodes on CUDA")
def test_native_tokenizer_replays_pt2_on_cuda():
    """Replay a PT2 tokenizer node on CUDA through the native kernel.

    Covers the native library's CUDA kernel and standalone schema, which the
    mixed-node test reaches only through the current PT2 input-device handling.
    """


def test_regex_options_are_captured_per_call(tmp_path, tokenizer, native_tokenizer):
    """Keep distinct options when multiple captured calls share a callback."""
    from leapp.export_manager import ExportManager

    def replace_a(text, *, replacement, count, flags):
        codes, valid = text.codepoints()
        selected = valid & (
            (codes == ord("a")) | (bool(flags & re.IGNORECASE) & (codes == ord("A")))
        )
        if count:
            selected = selected & (selected.to(torch.int64).cumsum(1) <= count)
        if not replacement:
            return text.filter(~selected)
        return leapp.Utf8Text(
            torch.where(selected, ord(replacement), text.data),
            text.lengths,
            text.capacity,
            text.scalar,
        )

    def pipeline(text):
        texts = {
            "first": re.sub("a", "h", text, 1, re.IGNORECASE),
            "all": re.sub(pattern="a", repl="w", string=text, flags=re.ASCII),
            "delete": re.sub("a", "", text),
        }
        return {
            name: tokenizer(value, padding=True, return_tensors="pt")["input_ids"]
            for name, value in texts.items()
        }

    patch = leapp.regex_sub_patch({"a": replace_a})
    leapp.start("regex_options", save_path=str(tmp_path), patching=[patch])
    try:
        text = leapp.annotate.input_tensors("tokenizer", {"text": "Aello aorld a"})
        leapp.annotate.output_tensors("tokenizer", pipeline(text))
    finally:
        leapp.stop()
    node = ExportManager().nodes["tokenizer"]
    for sample in ("aello Aello aorld", "你好"):
        actual = replay_text_fx(node, sample)
        for result, expected in zip(actual, pipeline(sample).values(), strict=True):
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
