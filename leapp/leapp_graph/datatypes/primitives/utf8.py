# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded UTF-8 values implemented with ordinary tensor operations.

Lengths count bytes, never code points. Padding is not a terminator. Kernels
only operate on valid UTF-8 inputs; encode() enforces this at Python boundaries
and the native tokenizer checks its tensor inputs again.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import re

import numpy as np
import torch

from leapp.utils.enums import Kind
from leapp.utils.semantics import Axis, TensorSemantics

from .traced_string import StringCaptureError


@dataclass
class Text:
    """Bounded UTF-8 tensor value passed to user string lowerings.

    ``data`` is uint8 [batch, capacity]; ``lengths`` is int64 [batch] in bytes.
    ``scalar`` distinguishes one logical string from a batch of strings.
    """

    data: object
    lengths: object
    capacity: int
    scalar: bool = False

    def codepoints(self):
        """Return (codes, valid), both [batch, capacity], at UTF-8 start bytes.

        Only positions selected by ``valid`` represent characters. Padding and
        continuation-byte positions must not contribute to a computation.
        """
        code, valid, _ = characters(self)
        return code, valid

    def filter(self, keep):
        """Retain whole characters selected by a bool mask at start bytes."""
        _, valid = self.codepoints()
        starts = torch.cumsum(valid.to(torch.int64), dim=1)
        retained = (
            torch.zeros_like(starts[:, :1])
            .expand(-1, self.capacity + 1)
            .clone()
            .scatter_add(1, starts, (keep & valid).to(torch.int64))
        )
        byte_keep = (torch.gather(retained, 1, starts) > 0) & (
            torch.arange(self.capacity, device=self.data.device)[None, :]
            < self.lengths[:, None]
        )
        data, lengths = compact(self.data.to(torch.int64), byte_keep, self.capacity)
        return Text(data, lengths, self.capacity, self.scalar)


DEFAULT_CAPACITY = 4096


def string(
    name: str,
    value: str | None = None,
    *,
    max_bytes: int = DEFAULT_CAPACITY,
) -> TensorSemantics:
    """Declare a named string input with a UTF-8 byte limit.

    Pass a string value to annotate an input, or omit it for
    ``annotate.set_semantics()``. Empty strings fit any positive limit.
    """
    if value is not None and not isinstance(value, str):
        raise TypeError("string() value must be a Python string or None")
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("string() max_bytes must be a positive integer")
    return TensorSemantics(
        name, value, kind=Kind.STRING, axes=[None, Axis(size=(max_bytes,))]
    )


def declared_capacity(semantics, name):
    """Read the byte capacity from a string input declaration."""
    axes = getattr(semantics, "axes", None)
    if axes is None:
        return DEFAULT_CAPACITY
    size = getattr(axes[-1], "size", None) if axes else None
    if (
        len(axes) != 2
        or axes[0] is not None
        or not isinstance(size, tuple)
        or len(size) != 1
        or axes[1] != Axis(size=size)
    ):
        raise StringCaptureError(
            f"{name}: declare string inputs with leapp.string(name, value, max_bytes=...)"
        )
    return size[0]


def encode(value, capacity):
    values = [value] if type(value) is str else value
    if not values or any(type(item) is not str for item in values):
        raise ValueError("UTF-8 inputs require a nonempty batch of strings")
    encoded = [item.encode("utf-8", errors="strict") for item in values]
    if any(len(item) > capacity for item in encoded):
        raise ValueError(f"UTF-8 input exceeds its {capacity}-byte capacity")
    data = np.zeros((len(values), capacity), dtype=np.uint8)
    for index, item in enumerate(encoded):
        data[index, : len(item)] = np.frombuffer(item, dtype=np.uint8)
    return data, np.asarray([len(item) for item in encoded], dtype=np.int64)


def pack(value, capacity):
    """Encode each boundary row as an eight-byte little-endian length and bytes."""
    data, lengths = encode(value, capacity)
    header = lengths.astype("<i8").view(np.uint8).reshape(-1, 8)
    return np.concatenate((header, data), axis=1)


def unpack(tensor, scalar=False):
    """Restore callback fields using portable tensor arithmetic inside the graph."""
    weights = tensor.new_tensor([256**index for index in range(8)], dtype=torch.int64)
    lengths = (tensor[:, :8].to(torch.int64) * weights).sum(dim=1)
    return Text(tensor[:, 8:], lengths, tensor.shape[1] - 8, scalar)


def decode(data, lengths):
    """Boundary/debug helper; never emitted into a graph."""
    return [
        bytes(row[: int(length)].tolist()).decode("utf-8", errors="strict")
        for row, length in zip(data, lengths)
    ]


def compact(values, valid, capacity):
    """Stable byte compaction into a statically bounded buffer."""
    positions = torch.cumsum(valid.to(torch.int64), dim=1) - 1
    output = torch.zeros_like(values[:, :1]).expand(-1, capacity).clone()
    output = torch.scatter_add(
        output,
        1,
        torch.clamp(positions, min=0, max=capacity - 1),
        torch.where(valid, values, 0),
    )
    return output.to(torch.uint8), valid.sum(dim=1)


def concatenate(left, right):
    capacity = left.capacity + right.capacity
    batch = (left.lengths + right.lengths).shape[0]
    values = torch.cat(
        (left.data.expand(batch, -1), right.data.expand(batch, -1)), dim=1
    ).to(torch.int64)
    valid = torch.cat(
        (
            (
                torch.arange(left.capacity, device=left.data.device)[None, :]
                < left.lengths[:, None]
            ).expand(batch, -1),
            (
                torch.arange(right.capacity, device=right.data.device)[None, :]
                < right.lengths[:, None]
            ).expand(batch, -1),
        ),
        dim=1,
    )
    data, lengths = compact(values, valid, capacity)
    return Text(data, lengths, capacity, left.scalar and right.scalar)


def characters(text):
    data = text.data.to(torch.int64)
    positions = torch.arange(text.capacity, device=text.data.device)[None, :]
    valid = (positions < text.lengths[:, None]) & ((data & 0xC0) != 0x80)
    width = torch.where(
        data < 0x80, 1, torch.where(data < 0xE0, 2, torch.where(data < 0xF0, 3, 4))
    )
    code = data & torch.where(
        width == 1,
        0x7F,
        torch.where(width == 2, 0x1F, torch.where(width == 3, 0x0F, 0x07)),
    )
    for offset in range(1, 4):
        following = (
            data[
                :,
                torch.clamp(
                    torch.arange(text.capacity, device=text.data.device) + offset,
                    max=text.capacity - 1,
                ),
            ]
            & 0x3F
        )
        code = torch.where(width > offset, code * 64 + following, code)
    return code.clamp(0, 0x10FFFF), valid, width


@lru_cache(maxsize=1)
def _tables():
    # Freeze CPython's case mappings and contextual sigma properties at export.
    lower, upper = {}, {}
    flags = np.zeros((0x110000, 1), dtype=np.uint8)
    for code in range(0x110000):
        if 0xD800 <= code <= 0xDFFF:
            continue
        char = chr(code)
        for mapping, mapped in ((lower, char.lower()), (upper, char.upper())):
            if mapped != char:
                mapping[char] = mapped.encode("utf-8")
        ignorable = ("AΣ" + char + ".").lower()[1] == "ς" and (
            "AΣ" + char + "A"
        ).lower()[1] == "σ"
        flags[code, 0] = (
            (char.islower() or char.isupper() or char.istitle())
            | (ignorable << 1)
            | (char.isspace() << 2)
        )

    def pages(array):
        unique, indices = np.unique(
            array.reshape(-1, 256 * array.shape[1]), axis=0, return_inverse=True
        )
        return torch.from_numpy(indices.copy()), torch.from_numpy(
            unique.reshape(-1, array.shape[1]).copy()
        ).to(torch.int64)

    mappings = {}
    for mode, mapping in (("lower", lower), ("upper", upper)):
        maximum = max(4, max(map(len, mapping.values())))
        array = np.full((0x110000, maximum + 1), -1, dtype=np.int16)
        for key, encoded in mapping.items():
            array[ord(key)] = [
                len(encoded),
                *encoded,
                *([0] * (maximum - len(encoded))),
            ]
        expansion = max(
            Fraction(len(value), len(key.encode("utf-8")))
            for key, value in mapping.items()
        )
        mappings[mode] = (
            *pages(array),
            maximum,
            (expansion.numerator, expansion.denominator),
        )
    return mappings, pages(flags)


class Unicode(torch.nn.Module):
    def __init__(self):
        super().__init__()
        mappings, (flag_pages, flags) = _tables()
        self.maximum, self.expansion = {}, {}
        for mode, (pages, values, maximum, expansion) in mappings.items():
            self.register_buffer(mode + "_pages", pages)
            self.register_buffer(mode + "_bytes", values)
            self.maximum[mode], self.expansion[mode] = maximum, expansion
        self.register_buffer("flag_pages", flag_pages)
        self.register_buffer("flags", flags)

    def lookup(self, code, name):
        pages = self.flag_pages if name == "flags" else getattr(self, name + "_pages")
        values = self.flags if name == "flags" else getattr(self, name + "_bytes")
        return values.to(code.device)[
            pages.to(code.device)[code // 256] * 256 + code % 256
        ]

    def transform(self, text, mode, chars=None):
        code, valid, width = characters(text)
        if mode in ("strip", "lstrip", "rstrip"):
            if chars is None:
                nonspace = valid & ((self.lookup(code, "flags")[..., 0] & 4) == 0)
            else:
                # Constants describe a set of code points, not a substring.
                # Keep intermediate storage linear in the input capacity.
                nonspace = valid
                for char in dict.fromkeys(chars):
                    nonspace = nonspace & (code != ord(char))
            keep = valid
            if mode != "rstrip":
                keep = keep & (torch.cumsum(nonspace.to(torch.int64), 1) > 0)
            if mode != "lstrip":
                keep = keep & (
                    torch.flip(
                        torch.cumsum(torch.flip(nonspace.to(torch.int64), [1]), 1),
                        [1],
                    )
                    > 0
                )
            return text.filter(keep)
        if mode not in ("lower", "upper"):
            raise ValueError(f"Unsupported Unicode transformation: {mode}")

        mapped = self.lookup(code, mode)
        maximum = self.maximum[mode]
        sigma = None
        # Final_Sigma: find adjacent non-ignorable code points by segment ID,
        # using prefix sums/gather rather than a host loop or quadratic matrix.
        if mode == "lower":
            flags = self.lookup(code, "flags")[..., 0]
            significant = valid & ((flags & 2) == 0)
            segments = torch.cumsum(significant.to(torch.int64), 1)
            cased = ((flags & 1) != 0) & significant
            buckets = (
                torch.zeros_like(segments[:, :1])
                .expand(-1, text.capacity + 2)
                .clone()
                .scatter_add(1, segments, cased.to(torch.int64))
            )
            before = (
                torch.gather(buckets, 1, segments - significant.to(torch.int64)) > 0
            )
            after = torch.gather(buckets, 1, segments + 1) > 0
            sigma = (code == 0x03A3) & before & ~after
        # Unchanged scalars retain their exact original UTF-8 byte sequence.
        original = torch.stack(
            [
                text.data[
                    :,
                    torch.clamp(
                        torch.arange(text.capacity, device=text.data.device) + offset,
                        max=text.capacity - 1,
                    ),
                ].to(torch.int64)
                for offset in range(maximum)
            ],
            dim=2,
        )
        use_mapping = mapped[..., 0] >= 0
        output_width = torch.where(use_mapping, mapped[..., 0], width)
        values = torch.where(use_mapping[..., None], mapped[..., 1:], original)
        if sigma is not None:
            sigma_bytes = torch.tensor(
                [0xCF, 0x82] + [0] * (maximum - 2),
                dtype=torch.int64,
                device=text.data.device,
            )
            values = torch.where(sigma[..., None], sigma_bytes, values)
        byte_valid = valid[..., None] & (
            torch.arange(maximum, device=text.data.device)[None, None, :]
            < output_width[..., None]
        )
        numerator, denominator = self.expansion[mode]
        capacity = (text.capacity * numerator + denominator - 1) // denominator
        data, lengths = compact(values.flatten(1), byte_valid.flatten(1), capacity)
        return Text(data, lengths, capacity, text.scalar)


def _nonoverlapping(match, size, limit):
    """Select the first ``limit`` greedy matches using binary successor jumps.

    Each candidate points to the first candidate after its consumed bytes.
    Doubling these jumps selects every requested match in logarithmically many
    tensor steps, with linear buffers and no capacity-sized unrolled scan.
    """
    capacity = match.shape[1]
    positions = torch.arange(capacity, device=match.device)[None, :]
    ordinal = torch.cumsum(match.to(torch.int64), dim=1)
    locations = (
        torch.zeros_like(ordinal[:, :1])
        .expand(-1, capacity + 1)
        .clone()
        .scatter_add(1, ordinal, torch.where(match, positions + 1, 0))
    )
    locations = torch.where(locations > 0, locations - 1, capacity)
    # Rank zero is unused. All ranks past the final match map to a sentinel.
    end = (locations + size - 1).clamp(max=capacity - 1)
    successor = (torch.gather(ordinal, 1, end) + 1).clamp(max=capacity)
    selected = torch.ones_like(ordinal[:, :1]).expand(-1, limit)
    offsets = torch.arange(limit, device=match.device)[None, :]
    for bit in range((limit - 1).bit_length()):
        selected = torch.where(
            (offsets & (1 << bit)) != 0,
            torch.gather(successor, 1, selected),
            selected,
        )
        if (1 << (bit + 1)) < limit:
            successor = torch.gather(successor, 1, successor)
    selected = torch.gather(locations, 1, selected)
    result = torch.zeros_like(locations).scatter_add(
        1, selected, (selected < capacity).to(torch.int64)
    )
    return result[:, :capacity] > 0


def _insert(output, destinations, match, new, limit):
    """Fill disjoint constant insertions without a capacity-by-new-length array."""
    capacity = output.shape[1]
    events = torch.zeros_like(output).scatter_add(
        1, destinations.clamp(0, capacity - 1), match.to(torch.int64)
    )
    starts = (
        torch.zeros_like(output[:, :1])
        .expand(-1, limit + 1)
        .clone()
        .scatter_add(
            1,
            torch.cumsum(match.to(torch.int64), dim=1),
            torch.where(match, destinations, 0),
        )
    )
    which = torch.cumsum(events, dim=1)
    offset = torch.arange(capacity, device=output.device)[None, :] - torch.gather(
        starts, 1, which
    )
    inserted = (which > 0) & (offset >= 0) & (offset < len(new))
    replacement = torch.tensor(list(new), dtype=torch.int64, device=output.device)
    return torch.where(inserted, replacement[offset.clamp(0, len(new) - 1)], output)


def replace(text, old, new, count=-1):
    old, new = old.encode("utf-8"), new.encode("utf-8")
    if count == 0 or old == new or len(old) > text.capacity:
        return text
    size = len(old)
    limit = text.capacity // size if size else text.capacity + 1
    if count >= 0:
        limit = min(count, limit)
    capacity = text.capacity + limit * max(0, len(new) - size)
    positions = torch.arange(text.capacity + (not size), device=text.data.device)[
        None, :
    ]
    unchanged = positions < text.lengths[:, None]
    data = text.data.to(torch.int64)
    if size:
        match = positions + size <= text.lengths[:, None]
        for offset, byte in enumerate(old):
            match = match & (
                data[:, (positions[0] + offset).clamp(max=text.capacity - 1)] == byte
            )
        if count != 1 and any(old[:i] == old[-i:] for i in range(1, size)):
            match = _nonoverlapping(match, size, limit)
    else:
        # Insert between code points and once at the end, including empty input.
        _, valid = text.codepoints()
        match = torch.nn.functional.pad(valid, (0, 1)) | (
            positions == text.lengths[:, None]
        )
        data = torch.nn.functional.pad(data, (0, 1))

    if count >= 0:
        match = match & (match.long().cumsum(1) <= limit)
    if size:
        starts = match.long().cumsum(1)
        ends = torch.nn.functional.pad(starts, (size, 0))[:, : text.capacity]
        unchanged = unchanged & (starts == ends)

    inserted = match.long() * len(new)
    widths = unchanged.long() + inserted
    destinations = widths.cumsum(1) - widths
    output = torch.zeros_like(text.lengths[:, None]).expand(-1, capacity).clone()
    output = output.scatter_add(
        1,
        (destinations + inserted).clamp(max=capacity - 1),
        torch.where(unchanged, data, 0),
    )
    if new:
        output = _insert(output, destinations, match, new, limit)
    return Text(output.to(torch.uint8), widths.sum(1), capacity, text.scalar)


_TRANSLATION_WIDTH = 4096  # Target at most 1 MiB for 256 padded rows.


def _live_replacements(rules):
    """Remove unreachable matches and deleted bytes before splitting the chain."""
    absent = set()
    live = []
    for old, new in rules:
        byte = ord(old)
        if byte in absent:
            continue
        encoded = new.encode("utf-8")
        live.append((byte, encoded))
        absent.add(byte)
        absent.difference_update(encoded)

    # A deletion can cancel expansions even across a group boundary.
    deleted = set()
    for byte, encoded in reversed(live):
        if deleted:
            encoded = bytes(b for b in encoded if b not in deleted)
        if encoded:
            deleted.discard(byte)
        else:
            deleted.add(byte)
        yield byte, encoded


def compose_replacements(rules):
    """Yield translation tables from the end of the chain towards the input."""
    identity = [bytes([byte]) for byte in range(256)]
    rows = identity.copy()
    for old, new in _live_replacements(rules):
        # Each byte in new already has all later replacements applied. If
        # composing would grow past the target, start a group with new itself.
        limit = max(_TRANSLATION_WIDTH, len(new))
        row = bytearray()
        for byte in new:
            part = rows[byte]
            if len(row) + len(part) > limit:
                yield rows
                rows = identity.copy()
                row = new
                break
            row.extend(part)
        rows[old] = row
    yield rows


class ByteTranslation(torch.nn.Module):
    """Translate each UTF-8 byte independently, then drop padding and deletions."""

    def __init__(self, rows):
        super().__init__()
        self.width = max(map(len, rows))
        padded = bytearray().join(row.ljust(self.width, b"\0") for row in rows)
        table = torch.frombuffer(padded, dtype=torch.uint8).reshape(256, self.width)
        self.register_buffer("table", table)
        self.register_buffer("widths", torch.tensor(list(map(len, rows))))

    def forward(self, source):
        device = source.data.device
        indices = source.data.long()
        values = self.table.to(device)[indices]
        widths = self.widths.to(device)[indices]
        used = torch.arange(source.capacity, device=device) < source.lengths[:, None]
        valid = used[..., None] & (
            torch.arange(self.width, device=device) < widths[..., None]
        )
        capacity = source.capacity * self.width
        data, lengths = compact(values.flatten(1).long(), valid.flatten(1), capacity)
        return Text(data, lengths, capacity, source.scalar)


# Modules and helpers executed by captured FX graphs.


def text(value, device=None):
    if isinstance(value, Text):
        return value
    if type(value) is str:
        # Use torch rather than encode()'s NumPy, so export can trace literal text.
        encoded = list(value.encode("utf-8"))
        data = torch.tensor([encoded or [0]], dtype=torch.uint8, device=device)
        lengths = torch.tensor([len(encoded)], dtype=torch.int64, device=device)
        return Text(data, lengths, data.shape[1], True)
    if isinstance(value, (list, tuple)) and value:
        devices = [item.data.device for item in value if isinstance(item, Text)]
        device = devices[0] if devices else device
        items = [text(item, device=device) for item in value]
        if any(not item.scalar for item in items):
            raise StringCaptureError(
                "Nested text batches require paired-input semantics"
            )
        capacity = max(item.capacity for item in items)
        return Text(
            torch.cat(
                [
                    torch.nn.functional.pad(item.data, (0, capacity - item.capacity))
                    for item in items
                ]
            ),
            torch.cat([item.lengths for item in items]),
            capacity,
        )
    raise StringCaptureError("Expected a string or a nonempty batch of strings")


class TextOperations(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.unicode = Unicode()

    def forward(self, operation, receiver, *args, **kwargs):
        if not kwargs:
            if operation == "add" and len(args) == 1:
                other = args[0]
                anchor = receiver if isinstance(receiver, Text) else other
                device = anchor.data.device if isinstance(anchor, Text) else None
                return concatenate(
                    text(receiver, device=device), text(other, device=device)
                )
            if (
                operation == "join"
                and len(args) == 1
                and isinstance(args[0], (list, tuple))
            ):
                parts = args[0]
                devices = [part.data.device for part in parts if isinstance(part, Text)]
                device = (
                    receiver.data.device
                    if isinstance(receiver, Text)
                    else (devices[0] if devices else None)
                )
                result = text(parts[0] if parts else "", device=device)
                for part in parts[1:]:
                    result = concatenate(result, text(receiver, device=device))
                    result = concatenate(result, text(part, device=device))
                return result
            if operation in ("lower", "upper") and not args:
                return self.unicode.transform(text(receiver), operation)
            if operation in ("strip", "lstrip", "rstrip") and (
                not args
                or (len(args) == 1 and (args[0] is None or type(args[0]) is str))
            ):
                return self.unicode.transform(text(receiver), operation, *args)
            if (
                operation == "replace"
                and len(args) in (2, 3)
                and all(type(item) is str for item in args[:2])
                and (len(args) == 2 or type(args[2]) is int)
            ):
                return replace(text(receiver), *args)
        raise StringCaptureError(
            "unsupported call; supply a FunctionPatch with supported string operations"
        )


def unsupported(operation, *dependencies):
    raise StringCaptureError(f"unsupported call: {operation}")


# Application-supplied regex implementations.

_SUB = re.sub


class _RegexSub(torch.nn.Module):
    def __init__(self, implementations):
        super().__init__()
        self.implementations = dict(implementations)
        for index, value in enumerate(self.implementations.values()):
            if isinstance(value, torch.nn.Module):
                # Registered modules export their buffers with the graph.
                self.add_module(f"implementation_{index}", value)

    def forward(self, pattern, repl, string, count=0, flags=0):
        if type(pattern) is not str or type(repl) is not str:
            raise TypeError("regex_sub_patch requires string patterns and replacements")
        if type(count) is not int:
            raise TypeError("regex_sub_patch count must be a constant integer")
        if not isinstance(flags, int) or isinstance(flags, bool):
            raise TypeError(
                "regex_sub_patch flags must be a constant integer or RegexFlag"
            )
        if pattern not in self.implementations:
            raise ValueError(
                "Unregistered re.sub call: pattern must match a regex_sub_patch registration"
            )
        if not isinstance(string, Text):
            raise TypeError("regex_sub_patch requires a captured Utf8Text argument")
        result = self.implementations[pattern](
            string, replacement=repl, count=count, flags=int(flags)
        )
        if not isinstance(result, Text):
            raise StringCaptureError("regex_sub_patch callback must return Utf8Text")
        return result


def regex_sub_patch(implementations: Mapping[str, Callable[..., Text]]):
    """Implement ``re.sub`` for constant patterns with experimental tensor callbacks.

    ``implementations`` maps each pattern to ``callback(text, *, replacement,
    count, flags) -> Utf8Text`` built from exportable tensor operations; an
    ``nn.Module`` callback can hold buffers. LEAPP has no regex engine, so each
    callback implements or rejects its call's options. Python's ``re.sub``
    still computes capture-time values. Pass the returned patch to
    ``leapp.start(patching=[...])``.
    """
    from leapp.leapp_graph.datatypes.patching import FunctionPatch

    if not isinstance(implementations, Mapping) or not implementations:
        raise TypeError(
            "regex_sub_patch requires a nonempty {pattern: callback} mapping"
        )
    for pattern, implementation in implementations.items():
        if type(pattern) is not str:
            raise TypeError("regex_sub_patch patterns must be strings")
        if not callable(implementation):
            raise TypeError("regex_sub_patch callbacks must be callable")
    lowering = _RegexSub(implementations)

    def lower(node, args, kwargs):
        from .string_patching import capture_call

        return capture_call(
            node,
            "re.sub",
            _SUB,
            args,
            kwargs,
            factory=lambda result, keywords: lowering,
        )

    def capture_regex(*args, **kwargs):
        from .string_patching import intercept

        return intercept(_SUB, lower)(*args, **kwargs)

    return FunctionPatch(re, "sub", capture_regex)
