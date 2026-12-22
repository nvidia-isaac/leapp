# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""String capture: CPython patches, tokenizer discovery, and native tokenizer parity."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
import json
import re

import pytest
import torch
import leapp

from leapp import Axis, Kind, TensorSemantics, regex_sub_patch, string
from leapp.leapp_graph.custom_operator_registry.tokenizer_operator import (
    call_stock,
    validate_options,
)
from leapp.leapp_graph.datatypes.primitives import utf8
from leapp.leapp_graph.datatypes.primitives.string_patching import (
    Patches,
    observes,
    plain,
    reference,
)
from leapp.leapp_graph.datatypes.patching import TracingPatcher
from leapp.leapp_graph.datatypes.primitives.traced_string import (
    StringCapture,
    StringCaptureError,
)
from leapp.leapp_graph.traced_node import TracedTensorNode


@pytest.mark.parametrize(
    "backend,environment",
    [("onnx", "LEAPP_TEXT_RUNTIME_LIBRARY"), ("pt2", "LEAPP_TEXT_PT2_RUNTIME_LIBRARY")],
)
def test_native_runtime_is_resolved_from_the_deployment_environment(
    tmp_path, monkeypatch, backend, environment
):
    from leapp.text_runtime import library_name, resolve_library

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("LEAPP_OPERATOR_BUILD_DIR", raising=False)
    monkeypatch.delenv(environment, raising=False)
    installed = tmp_path / "leapp/text-runtime/release" / library_name(backend)
    with pytest.raises(FileNotFoundError, match="leapp-build-operators tokenizer"):
        resolve_library(backend)
    installed.parent.mkdir(parents=True)
    installed.touch()
    assert resolve_library(backend) == installed.resolve()

    override = tmp_path / library_name(backend)
    monkeypatch.setenv(environment, str(override))
    with pytest.raises(FileNotFoundError, match=environment):
        resolve_library(backend)
    override.touch()
    assert resolve_library(backend) == override.resolve()


def test_string_helper_binds_a_value_or_defers_it():
    """The public helper and the capture-side reader agree on one layout."""
    from leapp.leapp_graph.datatypes.primitives.utf8 import declared_capacity

    declared = string("prompt", "猫", max_bytes=7)
    assert isinstance(declared, TensorSemantics)
    assert (declared.name, declared.ref, declared.kind) == (
        "prompt",
        "猫",
        Kind.STRING,
    )
    assert declared_capacity(declared, "node/prompt") == 7
    deferred = string("prompt")
    assert deferred.ref is None
    assert deferred.kind is Kind.STRING
    # A Python string or the bundle's "string" literal selects the reserved kind.
    for implicit in (
        TensorSemantics("text", ""),
        TensorSemantics("text", kind="string"),
    ):
        assert implicit.kind is Kind.STRING
    assert declared_capacity(deferred, "node/prompt") == 4096
    assert declared_capacity(TensorSemantics("text", ""), "node/text") == 4096
    assert declared_capacity(None, "node/text") == 4096


@pytest.mark.parametrize("max_bytes", [0, -1, 2.0, True], ids=repr)
def test_string_helper_requires_a_positive_integer(max_bytes):
    with pytest.raises(ValueError, match="positive integer"):
        string("prompt", max_bytes=max_bytes)


def test_string_helper_requires_a_string_value():
    with pytest.raises(TypeError, match="Python string"):
        string("prompt", torch.tensor(1))
    with pytest.raises(TypeError, match="unexpected keyword argument 'kind'"):
        string("prompt", "hello", kind="instruction")


@pytest.mark.parametrize(
    "axes",
    [
        pytest.param([], id="empty"),
        pytest.param([None, None], id="undeclared"),
        pytest.param([Axis(size=(8,))], id="byte-axis-only"),
        pytest.param([None, Axis(size=(1, 8))], id="min-max"),
        pytest.param([None, Axis("bytes", size=(8,))], id="kind"),
        pytest.param([Axis(), Axis(size=(8,))], id="leading-axis"),
    ],
)
def test_hand_written_string_axes_are_rejected(axes):
    from leapp.leapp_graph.datatypes.primitives.utf8 import declared_capacity

    with pytest.raises(StringCaptureError, match=r"leapp\.string"):
        declared_capacity(TensorSemantics("text", "", axes=axes), "node/text")


@contextmanager
def capture(session=None, **inputs):
    """Open a capture on ``session``'s patcher, or on a fresh one it restores."""
    patcher = session or TracingPatcher()
    region = StringCapture(TracedTensorNode("text"))
    originals = dict(str.__dict__)
    original_sub = re.sub
    original_pattern_sub = re.Pattern.sub
    original_encoder = json.JSONEncoder.encode
    try:
        yield region, region.open(inputs, {}, patcher), patcher
    finally:
        if session is not None:
            region.close(patcher)
        else:
            patcher.uninstall()
            assert re.sub is original_sub
            assert re.Pattern.sub is original_pattern_sub
            assert json.JSONEncoder.encode is original_encoder
            assert all(str.__dict__[name] is value for name, value in originals.items())


@pytest.mark.parametrize("sample", ["", "\x00你好🤖"], ids=["empty", "multibyte-nul"])
def test_string_uses_shared_carrier_and_structure_helpers(sample):
    from leapp.leapp_graph.datatypes import TracedData

    with capture(text=sample) as (region, inputs, _):
        value = inputs["text"]
        assert isinstance(value, TracedData) and value.context_obj is region.node
        nested = {"text": [value, (value, 7)]}
        assert TracedData.unwrap_traced_data(nested) == {"text": [sample, (sample, 7)]}
        assert TracedData.extract_proxy(nested) == {
            "text": [value.proxy, (value.proxy, 7)]
        }
        packed = value.tensor
        text = utf8.unpack(packed)
        assert utf8.decode(text.data, text.lengths) == [sample]
        packed.fill_(255)
        assert not torch.equal(value.tensor, packed)
        assert reference(region, value._new("independent", proxy=None)) is None


def test_reusing_string_in_another_capture_rejects():
    patcher = TracingPatcher()
    patcher.install(patching=[regex_sub_patch({"!": lambda text, **options: text})])
    try:
        with capture(patcher, text="hello") as (_, inputs, _):
            saved = inputs["text"]
        with capture(patcher, text="world"):
            for use in (str.lower, lambda text: re.sub("!", "", text)):
                with pytest.raises(StringCaptureError, match="another capture"):
                    use(saved)
    finally:
        patcher.uninstall()


@pytest.mark.parametrize(
    "operation,expected",
    [
        (lambda s: s.strip().lower(), "hello world"),
        (lambda s: str.lower(s), " hello world "),
        (lambda s: s.replace("HELLO", "你好", 1), " 你好 WORLD "),
        (lambda s: "|".join([s, "🤖"]), " HELLO WORLD |🤖"),
        (lambda s: s.join(["a", "b"]), "a HELLO WORLD b"),
        (lambda s: "prefix" + s + "suffix", "prefix HELLO WORLD suffix"),
        (lambda s: re.sub(r"[^\w\s]", "", s), " HELLO WORLD "),
    ],
)
def test_methods_and_literal_receivers_preserve_eager_behavior(operation, expected):
    with capture(text=" HELLO WORLD ") as (region, inputs, _):
        result = operation(inputs["text"])
        assert plain(result) == expected
        assert observes(region, result)


def test_json_dumps_replays_changed_strings_with_python_formatting():
    """Compare serialized bytes before tokenization can hide escaping errors."""

    class ContextEncoder(json.JSONEncoder):
        pass

    def prompt(goal, label):
        return (
            json.dumps({"goal": goal}, ensure_ascii=False, separators=(",", ":")),
            json.dumps(
                {"z": [goal, 1.5, None, True], "a": (label, "@leapp@0@leapp@")},
                sort_keys=True,
                indent=2,
            ),
            json.dumps(goal),
        )

    with capture(goal="same", label="same") as (region, inputs, _):
        # Static calls must ignore unrelated, possibly cyclic encoder state.
        encoder = ContextEncoder()
        encoder.context = {}
        encoder.context["parent"] = encoder.context
        assert json.JSONEncoder.encode(self=encoder, o="fixed") == '"fixed"'
        outputs = prompt(**inputs)
        node = region.node
        node.graph.output(tuple(output.proxy.node for output in outputs))
    module = torch.fx.GraphModule(node.tracer.root, node.graph)
    controls = "".join(map(chr, range(32)))
    for goal, label in (
        ('走🤖"\\/\x7f' + controls, "مرحبا"),
        ("", "café"),
        ("\0" * 256, ""),
    ):
        packed = [torch.from_numpy(utf8.pack(value, 256)) for value in (goal, label)]
        actual = module(*packed)
        assert tuple(utf8.decode(t.data, t.lengths)[0] for t in actual) == prompt(
            goal, label
        )


def test_json_replacements_bound_the_whole_chain_and_preserve_utf8():
    """Check the raw bytes and worst-case bound before tokenization can hide errors."""
    characters = '\\"' + "".join(map(chr, range(32)))
    rules = [(c, json.dumps(c)[1:-1]) for c in characters]
    with capture(text="sample") as (region, inputs, _):
        escaped = inputs["text"]
        for old, new in rules:
            escaped = escaped.replace(old, new)
        node = region.node
        node.graph.output(escaped.proxy.node)
    node._prune_graph([escaped.proxy.node])
    module = torch.fx.GraphModule(node.tracer.root, node.graph)
    assert sum(isinstance(m, utf8.ByteTranslation) for m in module.modules()) == 1
    samples = ["", characters + "你好🤖", "\x00" * 256]
    result = module(torch.from_numpy(utf8.pack(samples, 256)))
    assert result.capacity == 1536
    assert utf8.decode(result.data, result.lengths) == [
        json.dumps(sample, ensure_ascii=False)[1:-1] for sample in samples
    ]


def test_replacement_chains_preserve_shared_values_and_matching_boundaries():
    def transform(text):
        shared = text.replace("a", "ab").replace("b", "猫!", -2)
        limited = shared.replace("!", "x", 1)
        return (
            shared,
            shared.replace("!", "!!"),
            limited.replace("x", "xy").replace("y", ""),
            shared.replace("猫!", "z").replace("", "-").replace("猫", "n"),
        )

    with capture(text="a") as (region, inputs, _):
        outputs = transform(inputs["text"])
        node = region.node
        leaves = tuple(output.proxy.node for output in outputs)
        node.graph.output(leaves)
    node._prune_graph(leaves)
    module = torch.fx.GraphModule(node.tracer.root, node.graph)
    for sample in ("", "aa!xy", "猫!b"):
        results = module(torch.from_numpy(utf8.pack(sample, 32)))
        assert [t.capacity for t in results[:2]] == [32 * 5, 32 * 6]
        assert tuple(utf8.decode(t.data, t.lengths)[0] for t in results) == transform(
            sample
        )


@pytest.mark.parametrize(
    "rules, widths",
    [
        pytest.param([("a", "aa")] * 13, [2, 4096], id="split-doublings"),
        pytest.param([("a", "bb"), ("b", "猫" * 1366)], [2, 4098], id="long-literal"),
        pytest.param([("a", "b" * 10000), ("b", "")], [1], id="deleted-literal"),
        pytest.param([("a", "")] + [("a", "aa")] * 34, [1], id="unreachable-row"),
        pytest.param(
            [("a", ""), ("b", "c" * 4097)] + [("a", "aa")] * 34,
            [4097],
            id="unreachable-across-long-literal",
        ),
        pytest.param(
            [("a", "aa")] * 13 + [("b", "c" * 4097), ("a", "")],
            [4097],
            id="deleted-across-long-literal",
        ),
    ],
)
def test_replacement_groups_preserve_order_and_expansion(rules, widths):
    def transform(text):
        for old, new in rules:
            text = text.replace(old, new)
        return text

    with capture(text="") as (region, inputs, _):
        output = transform(inputs["text"]).proxy.node
        node = region.node
        node.graph.output(output)
    node._prune_graph([output])
    module = torch.fx.GraphModule(node.tracer.root, node.graph)
    assert [
        m.width for m in module.modules() if isinstance(m, utf8.ByteTranslation)
    ] == widths
    samples = ["a", "b", ""]
    result = module(torch.from_numpy(utf8.pack(samples, 1)))
    assert utf8.decode(result.data, result.lengths) == list(map(transform, samples))


def test_user_regex_replacement_takes_precedence_over_automatic_capture():
    from leapp.leapp_graph.datatypes.patching import FunctionPatch

    original = re.sub
    patcher = TracingPatcher()
    patcher.install(
        patching=[FunctionPatch(re, "sub", lambda p, r, s: s.replace(p, r))]
    )
    try:
        with capture(patcher, text="a.b") as (region, inputs, _):
            # Python's re.sub would treat "." as a wildcard and return "___".
            result = re.sub(".", "_", inputs["text"])
            assert plain(result) == "a_b"
            source = reference(region, inputs["text"]).node
            assert source in reference(region, result).node.all_input_nodes
    finally:
        patcher.uninstall()
    assert re.sub is original


def test_saved_method_and_calls_from_other_threads():
    with capture(text=" HELLO ") as (region, inputs, _):
        method = inputs["text"].lower
        result = method()
        assert observes(region, result) and plain(result) == " hello "
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(lambda: " NORMAL ".strip()).result() == "NORMAL"


@pytest.mark.parametrize(
    "operation",
    [
        bool,
        len,
        lambda s: s[0],
        lambda s: s == "x",
        lambda s: s in {"stop"},
        lambda s: {"stop": True}.get(s),
        lambda s: re.fullmatch("stop", s) is None,
        lambda s: re.compile("stop").search(s) is None,
        repr,
        ascii,
        lambda s: f"prefix{s!r}",
        lambda s: "prefix%r" % s,
        lambda s: bool(s.startswith("h")),
        lambda s: int(s.find("h")),
        lambda s: list(s.split()),
    ],
)
def test_control_rejection_survives_application_exception_handler(operation):
    with capture(text="hello") as (region, inputs, patcher):
        with pytest.raises(StringCaptureError, match="unsupported"):
            operation(inputs["text"])
        with (
            pytest.raises(StringCaptureError, match="unsupported"),
            region.output_boundary({}, None, {}, patcher),
        ):
            pytest.fail("Capture accepted an unsupported text dependency")


def test_overlapping_capture_rejects_without_restoring_active_patches():
    with capture(text="HELLO") as (region, inputs, _):
        other = Patches()
        with ThreadPoolExecutor(max_workers=1) as pool:
            with pytest.raises(RuntimeError, match="Concurrent"):
                pool.submit(other.install).result()
        other.restore()
        result = inputs["text"].lower()
        assert observes(region, result) and plain(result) == "hello"
    with capture(text="WORLD") as (region, inputs, _):
        assert plain(inputs["text"].lower()) == "world"


def test_partial_installation_restores_already_replaced_methods(monkeypatch):
    patches = Patches()
    original_replace = patches._replace
    originals = dict(str.__dict__)
    replaced = []

    def replace(owner, name, wrapper):
        if name == "upper":
            raise RuntimeError("installation failed")
        original_replace(owner, name, wrapper)
        replaced.append(name)

    monkeypatch.setattr(patches, "_replace", replace)
    with pytest.raises(RuntimeError, match="installation failed"):
        patches.install()
    assert replaced, "the failure must follow at least one replacement"
    assert all(str.__dict__[name] is value for name, value in originals.items())


def test_already_executed_literal_call_uses_replacement_and_restores():
    def combine(left, right):
        return "".join([left, right])

    for _ in range(1000):
        assert combine("a", "b") == "ab"
    with capture(left="same", right="same") as (region, inputs, _):
        result = combine(*inputs.values())
        assert observes(region, result)
        assert plain(result) == "samesame"
    assert type(combine("c", "d")) is str


def test_generator_argument_is_rejected_before_execution():
    consumed = []
    with capture(text="hello") as (region, inputs, _):

        def parts():
            consumed.append(True)
            yield inputs["text"]

        with pytest.raises(StringCaptureError, match="generator"):
            # The literal receiver is not tracked, so a generator would hide
            # its dependencies. A traced separator makes the rejection explicit.
            inputs["text"].join(parts())
    assert not consumed


@pytest.fixture
def tokenizer_factory():
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")

    def make(wrapper="PreTrainedTokenizerFast", hello_id=2):
        backend = tokenizers.Tokenizer(
            tokenizers.models.WordLevel(
                {"[UNK]": 0, "[PAD]": 1, "hello": hello_id, "world": 5 - hello_id},
                unk_token="[UNK]",
            )
        )
        backend.normalizer = tokenizers.normalizers.BertNormalizer(lowercase=False)
        backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
        wrapper = (
            getattr(transformers, wrapper) if isinstance(wrapper, str) else wrapper
        )
        return wrapper(
            tokenizer_object=backend,
            unk_token="[UNK]",
            pad_token="[PAD]",
            model_input_names=["input_ids", "attention_mask"],
        )

    return make


@pytest.mark.parametrize("wrapper", ["PreTrainedTokenizerFast", "BertTokenizerFast"])
def test_tokenizer_capture_ignores_plain_calls_and_restores_hooks(
    tokenizer_factory, wrapper
):
    tokenizer = tokenizer_factory(wrapper)
    # Transformers 5 adds Bert's special tokens; compare with the eager call.
    expected = tokenizer("hello world", return_tensors="pt")["input_ids"].tolist()
    original = type(tokenizer).__call__
    with capture(text="hello world") as (region, inputs, _):
        ordinary = tokenizer("hello", return_tensors="pt")["input_ids"]
        assert not observes(region, ordinary)
        encoded = tokenizer(text=inputs["text"], return_tensors="pt")
        assert observes(region, encoded["input_ids"])
        assert encoded["input_ids"].tolist() == expected
    assert type(tokenizer).__call__ is original


def test_indexing_observer_preserves_stock_tokenizer_validation(tokenizer_factory):
    """LEAPP's observer is accepted; application tokenizer code still rejects."""
    tokenizer = tokenizer_factory()
    patcher = TracingPatcher()
    patcher.install()
    try:
        with capture(patcher, text="hello world") as (region, inputs, _):
            encoded = tokenizer(inputs["text"], return_tensors="pt")
            assert observes(region, encoded["input_ids"])

        def foreign_tokenizer(receiver):
            return {"input_ids": torch.ones(1, 1, dtype=torch.int64)}

        with pytest.raises(
            StringCaptureError, match="outside the Hugging Face fast path"
        ):
            call_stock(foreign_tokenizer, tokenizer, (), {})
    finally:
        patcher.uninstall()


def test_worker_string_operations_reject_without_poisoning_capture(tmp_path):
    leapp.start("threaded_strings", save_path=str(tmp_path))
    try:
        text, x = leapp.annotate.input_tensors(
            "node", {"text": "Hello", "x": torch.ones(1)}
        )
        context = copy_context()
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(lambda: "native".upper()).result() == "NATIVE"
            recursive = []
            recursive.append(recursive)
            assert pool.submit("{}".format, recursive).result() == "[[...]]"
            for operation in (
                lambda: text.lower(),
                lambda: "-".join(["prefix", text]),
                lambda: json.dumps({"names": [text]}),
                lambda: len(text),
                lambda: text + "!",
                lambda: context.run(text.lower),
            ):
                with pytest.raises(RuntimeError, match="same Python thread"):
                    pool.submit(operation).result()
                assert text.capture.error is None
        assert text.lower().native == "hello"
        leapp.annotate.output_tensors("node", {"result": x + 1})
    finally:
        leapp.stop()


# Only code that runs during the call matters. Transformers 5 dropped
# _switch_to_input_mode from the fast base but still calls a subclass's version;
# decode is overridden but never runs while encoding.
@pytest.mark.parametrize(
    "method",
    [
        None,
        "decode",
        "__call__",
        "_convert_encoding",
        "_switch_to_input_mode",
        "decorated",
    ],
)
def test_discovery_accepts_inherited_wrappers_and_rejects_python_overrides(
    tokenizer_factory, method
):
    import logging
    import sys

    from transformers import PreTrainedTokenizerFast

    class ApplicationTokenizer(PreTrainedTokenizerFast):
        pass

    if method:
        from functools import wraps

        target_method = "_encode_plus" if method == "decorated" else method

        def override(self, *args, **kwargs):
            # Transformers 5 has no base _switch_to_input_mode to delegate to.
            parent = getattr(super(ApplicationTokenizer, self), target_method, None)
            return parent(*args, **kwargs) if parent else None

        if method == "decorated":
            override = wraps(getattr(PreTrainedTokenizerFast, target_method))(override)
        setattr(ApplicationTokenizer, target_method, override)

    original = PreTrainedTokenizerFast.__call__
    profiler = sys.getprofile()
    tokenizer = tokenizer_factory(ApplicationTokenizer)
    application_call = ApplicationTokenizer.__call__
    if method in (None, "decode"):
        # An application log handler runs during the call but cannot change it.
        class Handler(logging.Handler):
            def emit(self, record):
                messages.append(record.getMessage())

        messages, handler = [], Handler()
        tokenizer.model_max_length = 1  # HF warns about the two-token sequence.
        logging.getLogger("transformers").addHandler(handler)
        try:
            with capture(text="hello world") as (region, inputs, _):
                encoded = tokenizer(inputs["text"], padding=True, return_tensors="pt")
                assert observes(region, encoded["input_ids"])
        finally:
            logging.getLogger("transformers").removeHandler(handler)
        assert messages
    else:
        # The error names the application function that ran, even when wrapped.
        with pytest.raises(
            StringCaptureError, match=r"test_string_patching\..*explicit adapter"
        ):
            with capture(text="hello world") as (region, inputs, _):
                tokenizer(inputs["text"], padding=True, return_tensors="pt")
    assert PreTrainedTokenizerFast.__call__ is original
    assert ApplicationTokenizer.__call__ is application_call
    assert sys.getprofile() is profiler


def test_official_wrapper_with_python_preprocessing_requires_adapter(tokenizer_factory):
    tokenizer = tokenizer_factory("CodeLlamaTokenizerFast")
    # A plain sample would not exercise Code Llama's Python infilling branch.
    # Reject its override even when captured samples happen to match backend JSON.
    with pytest.raises(StringCaptureError, match="explicit adapter"):
        with capture(text="hello") as (region, inputs, _):
            tokenizer(inputs["text"], return_tensors="pt")


def test_slow_tokenizer_requires_adapter():
    transformers = pytest.importorskip("transformers")
    # BertTokenizer is fast in Transformers 5; ByT5 is Python-only in both majors.
    tokenizer = transformers.ByT5Tokenizer()
    with pytest.raises(StringCaptureError, match="slow/Python"):
        with capture(text="hello") as (region, inputs, _):
            tokenizer(inputs["text"], return_tensors="pt")


# Native tokenizer parity across algorithms and independent call options.


@pytest.fixture
def algorithm_tokenizer_factory():
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")

    def make(algorithm="wordpiece", **defaults):
        if algorithm == "wordpiece":
            words = [
                "[UNK]",
                "[PAD]",
                "[CLS]",
                "[SEP]",
                "[MASK]",
                "hello",
                "world",
                "##s",
                "cafe",
                "你",
                "好",
                "robot",
                "!",
                "long",
            ]
            backend = tokenizers.Tokenizer(
                tokenizers.models.WordPiece(
                    dict(zip(words, range(len(words)))), unk_token="[UNK]"
                )
            )
            backend.normalizer = tokenizers.normalizers.BertNormalizer(lowercase=True)
            backend.pre_tokenizer = tokenizers.pre_tokenizers.BertPreTokenizer()
            backend.post_processor = tokenizers.processors.TemplateProcessing(
                single="[CLS] $A [SEP]",
                special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
            )
            tokenizer = transformers.BertTokenizerFast(
                tokenizer_object=backend, **defaults
            )
        elif algorithm == "bpe":
            backend = tokenizers.Tokenizer(tokenizers.models.BPE(unk_token="<unk>"))
            backend.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(
                add_prefix_space=True
            )
            backend.train_from_iterator(
                ["hello world café", "机器人 🤖", "hello worlds!", "long robot"] * 3,
                tokenizers.trainers.BpeTrainer(
                    vocab_size=300,
                    show_progress=False,
                    initial_alphabet=tokenizers.pre_tokenizers.ByteLevel.alphabet(),
                    special_tokens=["<unk>", "<pad>", "<s>", "</s>", "<mask>"],
                ),
            )
            # Tokenizers 0.23 renamed the cls keyword; pass (sep, cls) by position.
            backend.post_processor = tokenizers.processors.RobertaProcessing(
                ("</s>", 3), ("<s>", 2), add_prefix_space=True
            )
            # Use the class AutoTokenizer loads. Transformers 5 still exports a
            # legacy RobertaTokenizerFast whose _encode_plus override is rejected.
            roberta = transformers.RobertaTokenizer
            if not issubclass(roberta, transformers.PreTrainedTokenizerFast):
                roberta = transformers.RobertaTokenizerFast
            tokenizer = roberta(
                tokenizer_object=backend, add_prefix_space=True, **defaults
            )
        else:
            vocabulary = [("<unk>", 0.0), ("<pad>", 0.0), ("</s>", 0.0)]
            vocabulary += [
                (char, -3.0) for char in sorted(set("▁hello worldscafé!你好robotlong"))
            ]
            vocabulary += [("hello", -1.0), ("world", -1.0)]
            backend = tokenizers.Tokenizer(
                tokenizers.models.Unigram(vocabulary, unk_id=0)
            )
            backend.normalizer = tokenizers.normalizers.NFKC()
            backend.pre_tokenizer = tokenizers.pre_tokenizers.Metaspace()
            backend.post_processor = tokenizers.processors.TemplateProcessing(
                single="$A </s>", special_tokens=[("</s>", 2)]
            )
            tokenizer = transformers.T5TokenizerFast(
                tokenizer_object=backend, extra_ids=0, **defaults
            )
        tokenizer.add_tokens(
            [
                tokenizers.AddedToken(
                    "<robot>", lstrip=True, rstrip=True, normalized=False
                )
            ]
        )
        return tokenizer

    return make


@pytest.fixture
def native_tokenize(monkeypatch):
    from leapp.leapp_graph.custom_operator_registry.tokenizer_operator import (
        load_runtime,
    )
    from leapp.text_runtime import resolve_library

    try:
        resolve_library("pt2")
    except FileNotFoundError as error:
        pytest.skip(str(error))
    operation = load_runtime()
    # FX replay must execute the native Torch kernel without an ONNX session.
    import onnxruntime as ort

    def no_onnx_session(*args, **kwargs):
        raise AssertionError("Native Torch replay constructed an ONNX session")

    monkeypatch.setattr(ort, "InferenceSession", no_onnx_session)
    return operation


def compare(tokenizer, native_tokenize, options, samples):
    configuration = None
    special = validate_options(options)
    for text in samples:
        # Each option set and official wrapper must stay on the stock fast path.
        expected = call_stock(type(tokenizer).__call__, tokenizer, (text,), options)
        if configuration is None:
            configuration = tokenizer.backend_tokenizer.to_str()
        data, lengths = utf8.encode(text, 256)
        results = native_tokenize(
            torch.from_numpy(data), torch.from_numpy(lengths), configuration, special
        )
        actual = dict(zip(("input_ids", "attention_mask", "token_type_ids"), results))
        for name, value in expected.items():
            torch.testing.assert_close(
                actual[name], torch.as_tensor(value), rtol=0, atol=0
            )


@pytest.mark.parametrize("algorithm", ["wordpiece", "bpe", "unigram"])
def test_native_algorithms_preserve_normalizers_added_tokens_and_processors(
    algorithm_tokenizer_factory, native_tokenize, algorithm
):
    tokenizer = algorithm_tokenizer_factory(algorithm)
    compare(
        tokenizer,
        native_tokenize,
        {"padding": True, "return_tensors": "pt"},
        [
            ["HELLO worlds!", "café 你好", ""],
            ["hello  <robot>   world", "ＨＥＬＬＯ cafe\u0301 🤖", "long robot!"],
        ],
    )


@pytest.mark.parametrize(
    "options,defaults",
    [
        pytest.param({"padding": False}, {}, id="unpadded"),
        pytest.param(
            {"padding": "max_length", "max_length": 8}, {}, id="fixed-padding"
        ),
        pytest.param(
            dict(padding="max_length", truncation=True),
            dict(model_max_length=6),
            id="model-default",
        ),
        pytest.param(
            dict(padding="max_length", truncation=True),
            {},
            id="unbounded-model-default",
        ),
        pytest.param(dict(truncation="only_first", max_length=5), {}, id="only-first"),
        pytest.param(dict(max_length=5), {}, id="implicit-truncation"),
        pytest.param(dict(truncation=True, max_length=6, stride=1), {}, id="stride"),
        pytest.param(
            dict(padding=True, truncation=True, max_length=5),
            dict(truncation_side="left"),
            id="left-truncation",
        ),
        pytest.param(
            dict(padding=True, pad_to_multiple_of=8),
            dict(padding_side="left"),
            id="left-padding-multiple",
        ),
        pytest.param(
            dict(padding=True, padding_side="right"),
            dict(padding_side="left"),
            id="call-padding-side",
        ),
        pytest.param(
            dict(
                padding=True,
                add_special_tokens=False,
                return_token_type_ids=False,
                return_attention_mask=False,
            ),
            {},
            id="ids-only-no-specials",
        ),
        pytest.param(
            dict(padding=True, return_tensors="np", return_token_type_ids=True),
            {},
            id="numpy",
        ),
    ],
)
def test_native_call_options(
    algorithm_tokenizer_factory, native_tokenize, options, defaults
):
    # Options are independent of vocabulary algorithms; exercise them once with
    # a processor that inserts special tokens, which affect truncation lengths.
    tokenizer = algorithm_tokenizer_factory(**defaults)
    samples = ["hello", "hello world long robot hello worlds!", ""]
    if options.get("padding") is True or (
        options.get("padding") == "max_length"
        and options.get("truncation")
        and (defaults.get("model_max_length") or options.get("max_length"))
    ):
        samples = [["hello", samples[1]], ["", "worlds! <robot>"]]
    compare(tokenizer, native_tokenize, {"return_tensors": "pt", **options}, samples)


def test_no_pad_token_needed_without_padding(
    algorithm_tokenizer_factory, native_tokenize
):
    tokenizer = algorithm_tokenizer_factory()
    tokenizer.pad_token = None
    compare(tokenizer, native_tokenize, {"return_tensors": "pt"}, ["hello", ""])


@pytest.mark.parametrize(
    "option",
    [
        "is_split_into_words",
        "return_overflowing_tokens",
        "return_offsets_mapping",
        "return_special_tokens_mask",
        "return_length",
        "split_special_tokens",
    ],
)
def test_unimplemented_call_semantics_rejected(option):
    with pytest.raises(StringCaptureError, match=option):
        validate_options({"return_tensors": "pt", option: True})


@pytest.mark.parametrize("options", [{}, {"padding": "max_length", "max_length": 3}])
def test_ragged_outputs_require_padding_or_truncation(
    algorithm_tokenizer_factory, native_tokenize, options
):
    tokenizer = algorithm_tokenizer_factory()
    text = ["hello", "hello world long robot"]
    configuration = tokenizer.backend_tokenizer.to_str()
    special = validate_options({"return_tensors": "pt", **options})
    data, lengths = utf8.encode(text, 64)
    with pytest.raises(RuntimeError, match="padding"):
        native_tokenize(
            torch.from_numpy(data), torch.from_numpy(lengths), configuration, special
        )
