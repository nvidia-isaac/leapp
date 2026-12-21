# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lower dynamic JSON string fields using the standard encoder's formatting."""

import json
import re

import torch

from .utf8 import ByteTranslation, Text, characters, compact, concatenate, text


class _AsciiEscape(torch.nn.Module):
    """Emit JSON ASCII escapes, including UTF-16 pairs above U+FFFF."""

    def __init__(self, ascii_rows):
        super().__init__()
        self.register_buffer("digits", torch.tensor(list(b"0123456789abcdef")))
        self.register_buffer("widths", torch.tensor(list(map(len, ascii_rows))))
        self.register_buffer(
            "ascii_bytes",
            torch.tensor([list(row.ljust(6, b"\0")) for row in ascii_rows]),
        )

    def forward(self, source):
        code, valid, _ = characters(source)
        digits = self.digits.to(code.device)

        def escape(unit):
            return torch.stack(
                [
                    torch.full_like(unit, ord("\\")),
                    torch.full_like(unit, ord("u")),
                    *(digits[(unit // scale) % 16] for scale in (4096, 256, 16, 1)),
                ],
                dim=2,
            )

        pair = code > 0xFFFF
        first = torch.where(pair, 0xD800 + (code - 0x10000) // 1024, code)
        second = 0xDC00 + code % 1024
        index = code.clamp(max=127)
        prefix = torch.where(
            (code < 128)[..., None],
            self.ascii_bytes.to(code.device)[index],
            escape(first),
        )
        values = torch.cat((prefix, escape(second)), dim=2)
        widths = torch.where(
            code < 128, self.widths.to(code.device)[index], torch.where(pair, 12, 6)
        )
        keep = valid[..., None] & (
            torch.arange(12, device=code.device) < widths[..., None]
        )
        # A two-unit escape consumes four input bytes. C0 controls cost the most.
        capacity = source.capacity * 6
        data, lengths = compact(values.flatten(1), keep.flatten(1), capacity)
        return Text(data, lengths, capacity, source.scalar)


class JsonEncode(torch.nn.Module):
    """Interleave constant JSON fragments and escaped runtime strings."""

    def __init__(self, template, marker, ensure_ascii):
        super().__init__()
        parts = re.split(f"{marker}([0-9]+){marker}", template)
        self.fragments = parts[::2]
        self.slots = tuple(map(int, parts[1::2]))
        rows = [
            json.dumps(chr(byte), ensure_ascii=ensure_ascii)[1:-1].encode("utf-8")
            for byte in range(128)
        ]
        if ensure_ascii:
            self.escape = _AsciiEscape(rows)
        else:
            rows.extend(bytes([byte]) for byte in range(128, 256))
            self.escape = ByteTranslation(rows)

    def forward(self, *inputs):
        device = inputs[0].data.device
        result = text(self.fragments[0], device=device)
        for slot, fragment in zip(self.slots, self.fragments[1:]):
            result = concatenate(result, self.escape(inputs[slot]))
            result = concatenate(result, text(fragment, device=device))
        return result
