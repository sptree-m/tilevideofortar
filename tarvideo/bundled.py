"""Locations for executables shipped beside the frozen application."""
from __future__ import annotations

from pathlib import Path
import sys


def default_ffmpeg() -> str:
    """Use the shipped tool when frozen; source installs keep PATH lookup.

    Return the bundled path even if an incomplete extraction omitted it, so a
    broken installation fails clearly instead of selecting an unrelated tool.
    An explicit --ffmpeg value overrides the parser's default normally.
    """
    if getattr(sys, "frozen", False):
        return str(Path(sys.executable).resolve().parent / "bin" / "ffmpeg")
    return "ffmpeg"
