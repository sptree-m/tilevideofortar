"""Keep bundled Python libraries out of external tools' loader search path."""

from __future__ import annotations

import os
import sys


def external_command_env() -> dict[str, str]:
    """Return a private environment for system FFmpeg/ffprobe/NVIDIA tools.

    PyInstaller's Linux bootloader prepends its bundle to LD_LIBRARY_PATH and
    saves an existing value as LD_LIBRARY_PATH_ORIG. Restore only that loader
    variable for children. The running Python process still needs its bundled
    libraries, and user PATH/CUDA settings must keep their original meaning.
    """
    environment = os.environ.copy()
    if getattr(sys, "frozen", False):
        if "LD_LIBRARY_PATH_ORIG" in environment:
            environment["LD_LIBRARY_PATH"] = environment["LD_LIBRARY_PATH_ORIG"]
        else:
            environment.pop("LD_LIBRARY_PATH", None)
    return environment
