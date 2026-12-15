"""Safe output for scripts that touch private evaluation data.

Only numbers, booleans, None and short strings without white space can pass.
This keeps prompt and reply text out of logs, tool results and chat.
Error messages never contain the rejected value.
"""

from __future__ import annotations

import json
import math
import os
import re
import stat
import sys
from pathlib import Path
from typing import Any

SAFE_STRING = re.compile(r"^[A-Za-z0-9_.:/+=-]{0,64}$")
MAX_DEPTH = 8


class PrivateLeakError(ValueError):
    """Raised when output could contain private text. The value is never shown."""


def _check(obj: Any, path: str, depth: int) -> None:
    if depth > MAX_DEPTH:
        raise PrivateLeakError(f"too deep at {path}")
    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, int):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise PrivateLeakError("non-finite number")
        return
    if isinstance(obj, str):
        if not SAFE_STRING.fullmatch(obj):
            raise PrivateLeakError(f"unsafe string at {path} (length {len(obj)})")
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            if not isinstance(key, str) or not SAFE_STRING.fullmatch(key):
                raise PrivateLeakError(f"unsafe key at {path}")
            _check(value, f"{path}.{key}", depth + 1)
        return
    if isinstance(obj, (list, tuple)):
        for index, value in enumerate(obj):
            _check(value, f"{path}[{index}]", depth + 1)
        return
    raise PrivateLeakError(f"unsupported type {type(obj).__name__} at {path}")


def check_safe(obj: Any) -> None:
    """Raise PrivateLeakError if obj is not safe to show."""
    _check(obj, "$", 0)


def safe_emit(obj: Any, stream=None) -> None:
    """Print obj as one JSON line after the safety check."""
    check_safe(obj)
    print(json.dumps(obj, sort_keys=True, allow_nan=False), file=stream or sys.stdout, flush=True)


def check_private_dir(path: str | os.PathLike) -> Path:
    """Return the path if it is a directory that only the owner can access."""
    p = Path(path).expanduser()
    if not p.is_dir():
        raise PrivateLeakError("private directory is missing")
    mode = stat.S_IMODE(p.stat().st_mode)
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise PrivateLeakError(f"private directory mode is {oct(mode)}, expected 0o700")
    return p


def safe_exception(exc: BaseException, row_id: str | None = None) -> dict:
    """Describe an exception without its message, which can contain data."""
    out = {"error": type(exc).__name__}
    if row_id is not None:
        check_safe(row_id)
        out["id"] = row_id
    return out

