"""Bundle discovery preserves tool pinning and exposes incomplete installs."""

import argparse
from dataclasses import FrozenInstanceError
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tarvideo.bundled import ExplicitFFmpegAction, default_ffmpeg, ffmpeg_profiles


class BundledProfilesTests(unittest.TestCase):
    def test_source_execution_keeps_path_lookup_and_all_explicit_codecs(self):
        with patch.object(sys, "frozen", False, create=True):
            self.assertEqual(default_ffmpeg(), "ffmpeg")
            for supplied in (None, "ffmpeg"):
                profiles = ffmpeg_profiles(supplied)
                self.assertEqual(len(profiles), 1)
                profile = profiles[0]
                self.assertEqual((profile.id, profile.ffmpeg, profile.ffprobe, profile.bundled),
                                 ("external", "ffmpeg", None, False))
                self.assertEqual(profile.encoders, ("av1-nvenc", "hevc-nvenc", "svt-av1", "h264"))

    def test_frozen_declares_both_tool_pairs_even_when_all_files_are_missing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "日本語 release with spaces"
            executable = root / "tilevideofortar"
            with patch.object(sys, "frozen", True, create=True), patch.object(sys, "executable", str(executable)):
                profiles = ffmpeg_profiles()
                repeated = ffmpeg_profiles(default_ffmpeg())
            self.assertEqual(profiles, repeated)
            self.assertEqual([profile.id for profile in profiles], ["modern", "nvenc11"])
            modern, old_api = profiles
            self.assertEqual((modern.ffmpeg, modern.ffprobe), (str(root / "bin/ffmpeg"), str(root / "bin/ffprobe")))
            self.assertEqual((old_api.ffmpeg, old_api.ffprobe),
                             (str(root / "bin/nvenc11/ffmpeg"), str(root / "bin/nvenc11/ffprobe")))
            self.assertEqual(old_api.encoders, ("hevc-nvenc",))
            self.assertEqual(modern.encoders, ("av1-nvenc", "hevc-nvenc", "svt-av1", "h264"))
            self.assertTrue(all(profile.bundled for profile in profiles))
            self.assertTrue(all(not Path(profile.ffmpeg).exists() and not Path(profile.ffprobe).exists()
                                for profile in profiles))
            self.assertFalse(root.exists(), "discovery must not create an installation directory")

    def test_incomplete_pair_is_declared_without_picking_path_ffprobe(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "bin").mkdir()
            (root / "bin/ffmpeg").write_bytes(b"placeholder")
            path_bin = root / "user-path"
            path_bin.mkdir()
            unrelated = path_bin / "ffprobe"
            unrelated.write_text("#!/bin/sh\nexit 0\n", encoding="ascii")
            unrelated.chmod(0o755)
            with patch.object(sys, "frozen", True, create=True), \
                    patch.object(sys, "executable", str(root / "tilevideofortar")), \
                    patch.dict(os.environ, {"PATH": str(path_bin)}):
                profiles = ffmpeg_profiles()
            self.assertEqual(profiles[0].ffprobe, str(root / "bin/ffprobe"))
            self.assertFalse(Path(profiles[0].ffprobe).exists())
            self.assertNotEqual(profiles[0].ffprobe, str(unrelated))

    def test_custom_relative_tool_and_symlink_are_kept_verbatim(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            custom = root / "custom media tools"
            custom.mkdir()
            real_tool = custom / "actual-ffmpeg"
            real_tool.write_bytes(b"placeholder")
            (custom / "ffmpeg-link").symlink_to(real_tool)
            original = Path.cwd()
            try:
                os.chdir(root)
                relative = "./custom media tools/ffmpeg-link"
                with patch.object(sys, "frozen", True, create=True), \
                        patch.object(sys, "executable", str(root / "bundle/tilevideofortar")):
                    profiles = ffmpeg_profiles(relative)
            finally:
                os.chdir(original)
            self.assertEqual(len(profiles), 1)
            self.assertEqual(profiles[0].id, "external")
            self.assertEqual(profiles[0].ffmpeg, relative)
            self.assertIsNone(profiles[0].ffprobe)
            self.assertFalse(profiles[0].bundled)

    def test_disabled_bundle_exploration_pins_even_the_exact_default_path(self):
        with patch.object(sys, "frozen", True, create=True), \
                patch.object(sys, "executable", "/opt/example release/tilevideofortar"):
            default = default_ffmpeg()
            for supplied in (None, default):
                profiles = ffmpeg_profiles(supplied, allow_bundled=False)
                self.assertEqual(len(profiles), 1)
                self.assertEqual((profiles[0].id, profiles[0].ffmpeg, profiles[0].ffprobe, profiles[0].bundled),
                                 ("external", default, None, False))

    def test_launcher_symlink_uses_the_actual_installation_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            installation = root / "actual release"
            installation.mkdir()
            executable = installation / "tilevideofortar"
            executable.write_bytes(b"placeholder")
            alias = root / "tool-link"
            alias.symlink_to(executable)
            with patch.object(sys, "frozen", True, create=True), patch.object(sys, "executable", str(alias)):
                profiles = ffmpeg_profiles()
            self.assertEqual(profiles[0].ffmpeg, str(installation / "bin/ffmpeg"))

    def test_profiles_are_immutable(self):
        with patch.object(sys, "frozen", False, create=True):
            profile = ffmpeg_profiles()[0]
        with self.assertRaises(FrozenInstanceError):
            profile.ffmpeg = "different-tool"


class ExplicitToolArgumentTests(unittest.TestCase):
    @staticmethod
    def parser():
        result = argparse.ArgumentParser()
        result.set_defaults(ffmpeg_explicit=False)
        result.add_argument("--ffmpeg", default="ffmpeg", action=ExplicitFFmpegAction)
        return result

    def test_omitted_argument_keeps_parser_default_unpinned(self):
        arguments = self.parser().parse_args([])
        self.assertEqual(arguments.ffmpeg, "ffmpeg")
        self.assertFalse(arguments.ffmpeg_explicit)

    def test_explicit_default_value_is_still_pinned(self):
        arguments = self.parser().parse_args(["--ffmpeg=ffmpeg"])
        self.assertEqual(arguments.ffmpeg, "ffmpeg")
        self.assertTrue(arguments.ffmpeg_explicit)

    def test_relative_custom_value_with_spaces_is_preserved(self):
        selected = "./my tools/ffmpeg-link"
        arguments = self.parser().parse_args(["--ffmpeg", selected])
        self.assertEqual(arguments.ffmpeg, selected)
        self.assertTrue(arguments.ffmpeg_explicit)


if __name__ == "__main__":
    unittest.main()
