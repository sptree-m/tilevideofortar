"""Locations for executables shipped beside the frozen application."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys


_ENCODERS = ("av1-nvenc", "hevc-nvenc", "svt-av1", "h264")


@dataclass(frozen=True)
class FFmpegProfile:
    """A declared tool pair and the codecs eligible for automatic selection."""

    id: str
    ffmpeg: str
    ffprobe: str | None
    encoders: tuple[str, ...]
    bundled: bool


def default_ffmpeg() -> str:
    """Use the shipped tool when frozen; source installs keep PATH lookup.

    Return the bundled path even if an incomplete extraction omitted it, so a
    broken installation fails clearly instead of selecting an unrelated tool.
    An explicit --ffmpeg value overrides the parser's default normally.
    """
    if getattr(sys, "frozen", False):
        return str(Path(sys.executable).resolve().parent / "bin" / "ffmpeg")
    return "ffmpeg"


def ffmpeg_profiles(
    ffmpeg: str | None = None, *, allow_bundled: bool = True,
) -> list[FFmpegProfile]:
    """Discover declared bundles without replacing missing tools from PATH.

    Actual executable and matching-tool validation belongs to the encoder
    layer. Explicit CLI arguments disable bundle exploration through
    ``allow_bundled=False``, including an explicit path equal to the default.
    Source installs keep the configured PATH/custom-tool behavior.
    """
    default = default_ffmpeg()
    selected = default if ffmpeg is None else str(ffmpeg)
    if getattr(sys, "frozen", False) and allow_bundled and selected == default:
        binary_directory = Path(default).parent
        return [
            FFmpegProfile(
                id="modern", ffmpeg=default,
                ffprobe=str(binary_directory / "ffprobe"),
                encoders=_ENCODERS, bundled=True,
            ),
            FFmpegProfile(
                id="nvenc11", ffmpeg=str(binary_directory / "nvenc11" / "ffmpeg"),
                ffprobe=str(binary_directory / "nvenc11" / "ffprobe"),
                encoders=("hevc-nvenc",), bundled=True,
            ),
        ]
    return [FFmpegProfile(
        id="external", ffmpeg=selected, ffprobe=None,
        encoders=_ENCODERS, bundled=False,
    )]


class ExplicitFFmpegAction(argparse.Action):
    """Record tool pinning even when the supplied value equals the default."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace.ffmpeg_explicit = True
