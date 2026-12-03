# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

"""Public command failures and diagnostic redaction."""

import json
import re


class LlmError(Exception):
    """Carry a stable error code, operator-facing message and JSON details."""

    def __init__(self, code, message, **details):
        super().__init__(message)
        self.code = code
        self.details = details


_SECRET = re.compile(
    r"(?:api[-_]?key|token|authorization|password|secret)$", re.I
)
_INLINE = re.compile(
    r"""(?ix)
    ( (?:[\w-]*[-_])?(?:api[-_]?key|(?:access[-_])?token|
        password|authorization|secret) ["']?\s*[:=]\s* )
    (?: "(?:[^"\\]|\\.)*" | '(?:[^'\\]|\\.)*'
        | (?:bearer\s+)?[^\s,;]+ )
    """
)
_FLAG = re.compile(
    r"(?i)(--[\w-]*(?:api-key|token|password|secret)\s+)"
    r"(?:\"[^\"]*\"|'[^']*'|\S+)"
)


def redact(value):
    """Mask diagnostic secrets while preserving public references and argv."""
    if isinstance(value, dict):
        return {
            k: "[redacted]" if _SECRET.search(k) else redact(v)
            for k, v in value.items()
        }
    if isinstance(value, (tuple, list)):
        result = []
        mask_next = False
        for item in value:
            result.append("[redacted]" if mask_next else redact(item))
            mask_next = (
                isinstance(item, str)
                and item.startswith("-")
                and "=" not in item
                and _SECRET.search(item) is not None
            )
        return result
    if isinstance(value, str):
        if value.lstrip().startswith(("{", "[")):
            try:
                data = json.loads(value)
            except ValueError:
                pass
            else:
                clean = redact(data)
                return value if clean == data else json.dumps(clean)
        return _FLAG.sub(r"\1[redacted]", _INLINE.sub(r"\1[redacted]", value))
    return value
