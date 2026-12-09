===========================
Experimental regex patching
===========================

.. _api-regex-sub-patch:

``leapp.regex_sub_patch()``
===========================

``leapp.regex_sub_patch({pattern: callback, ...})`` returns a ``FunctionPatch``.
Pass it to ``leapp.start(patching=[patch])`` to capture ``re.sub`` calls with the
registered patterns.

The callback receives ``text, *, replacement, count, flags``. It implements the
substitution with tensor operations and returns a ``leapp.Utf8Text`` value. LEAPP
exports those operations so the graph can process new text at replay. Compiled
patterns and callable replacements are unsupported. An unregistered pattern
blocks export when a declared output depends on it. Callbacks can be
``torch.nn.Module`` instances with buffers.

``leapp.Utf8Text``
==================

The callback receives a ``leapp.Utf8Text`` value. Its ``data`` tensor contains
``uint8[batch, capacity]`` UTF-8 bytes, and its ``lengths`` tensor contains one
``int64`` byte length per row. ``capacity`` is the byte capacity per row, and
``scalar`` indicates one logical string. The methods work on whole Unicode
code points.

* ``codepoints()`` returns character codes and a Boolean mask, both shaped
  ``[batch, capacity]``. The mask selects the first byte of each code point.
* ``filter(keep)`` takes a Boolean mask of the same shape. It keeps the selected
  code points, updates the byte lengths, and returns a new ``leapp.Utf8Text``
  with the same capacity.
