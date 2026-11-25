"""Small helpers shared by the command-line scripts (presentation only).

Nothing here touches documents, embeddings, or the database: these helpers
detect an interactive terminal, convert argument values, and format values
for display.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from uuid import UUID


def stdin_is_interactive() -> bool:
    """True when stdin is a real terminal that a person can answer prompts in.

    On Windows the ``NUL`` device (``< NUL``, or ``</dev/null`` in Git Bash)
    reports ``isatty() == True``, so a console handle is also required there.
    """
    stdin = sys.stdin
    if stdin is None or not stdin.isatty():
        return False
    if os.name != "nt":
        return True
    try:
        import ctypes
        import msvcrt

        handle = msvcrt.get_osfhandle(stdin.fileno())
        mode = ctypes.c_uint32()
        return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)))
    except (AttributeError, OSError, ValueError):
        return False


def document_id_argument(value: str) -> UUID:
    """``argparse`` type for a document UUID (usage error when invalid)."""
    try:
        return UUID(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a document UUID (got {value!r})") from None


def plural(count: int, noun: str) -> str:
    """Return ``noun`` for a count of one, otherwise ``noun + 's'``."""
    return noun if count == 1 else f"{noun}s"


def format_settings(strategy: str, chunk_size: int, overlap: int) -> str:
    """Describe chunk settings, e.g. ``overlap, size 1000, overlap 200``."""
    text = f"{strategy}, size {chunk_size}"
    return f"{text}, overlap {overlap}" if strategy == "overlap" else text


def format_timestamp(value: datetime) -> str:
    """A timestamp in local time to the minute, e.g. ``2026-11-25 14:57``."""
    return value.astimezone().strftime("%Y-%m-%d %H:%M")
