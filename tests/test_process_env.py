"""Frozen launchers must not leak their libraries into system media tools."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tarvideo.encoder import (
    EncoderConfig, EncoderError, FrameEncoder, _run_cancellable,
    resolve_ffmpeg, resolve_ffprobe, select_encoders,
)
from tarvideo.process_env import external_command_env
from tarvideo.resources import inspect_resources


class ExternalEnvironmentTests(unittest.TestCase):
    def test_source_execution_preserves_environment_and_returns_private_copy(self):
        original = {"PATH": "/custom/bin", "LD_LIBRARY_PATH": "/user/lib", "LD_LIBRARY_PATH_ORIG": "/older/lib"}
        with patch.dict(os.environ, original, clear=True), patch.object(sys, "frozen", False, create=True):
            child = external_command_env()
            self.assertEqual(child, original)
            child["LD_LIBRARY_PATH"] = "/changed"
            self.assertEqual(dict(os.environ), original)

    def test_frozen_restores_original_library_path_and_preserves_user_settings(self):
        original = {"PATH": "/custom/bin", "CUDA_VISIBLE_DEVICES": "1", "LD_PRELOAD": "/user/override.so",
                    "LD_LIBRARY_PATH": "/application/_internal:/vendor/lib", "LD_LIBRARY_PATH_ORIG": "/vendor/lib"}
        with patch.dict(os.environ, original, clear=True), patch.object(sys, "frozen", True, create=True):
            child = external_command_env()
            self.assertEqual(child["LD_LIBRARY_PATH"], "/vendor/lib")
            for name in ("PATH", "CUDA_VISIBLE_DEVICES", "LD_PRELOAD"):
                self.assertEqual(child[name], original[name])
            self.assertEqual(dict(os.environ), original)

    def test_frozen_without_original_removes_only_child_library_path(self):
        original = {"PATH": "/custom/bin", "LD_LIBRARY_PATH": "/application/_internal", "CUDA_VISIBLE_DEVICES": "0,1"}
        with patch.dict(os.environ, original, clear=True), patch.object(sys, "frozen", True, create=True):
            child = external_command_env()
            self.assertNotIn("LD_LIBRARY_PATH", child)
            self.assertEqual(child["PATH"], original["PATH"])
            self.assertEqual(child["CUDA_VISIBLE_DEVICES"], "0,1")
            self.assertEqual(dict(os.environ), original)

    def test_explicit_empty_original_is_restored(self):
        with patch.dict(os.environ, {"LD_LIBRARY_PATH": "/application/_internal", "LD_LIBRARY_PATH_ORIG": ""}, clear=True), \
                patch.object(sys, "frozen", True, create=True):
            self.assertEqual(external_command_env()["LD_LIBRARY_PATH"], "")

    def test_actual_child_receives_restored_environment(self):
        original = dict(os.environ, LD_LIBRARY_PATH="/application/_internal", LD_LIBRARY_PATH_ORIG="/user/extra-libs",
                        CUDA_VISIBLE_DEVICES="1")
        with patch.dict(os.environ, original, clear=True), patch.object(sys, "frozen", True, create=True):
            child = subprocess.run(
                [sys.executable, "-c", "import json,os; print(json.dumps({k:os.environ.get(k) for k in ['LD_LIBRARY_PATH','CUDA_VISIBLE_DEVICES','PATH']}))"],
                capture_output=True, text=True, check=True, env=external_command_env(),
            )
            received = json.loads(child.stdout)
            self.assertEqual(received["LD_LIBRARY_PATH"], "/user/extra-libs")
            self.assertEqual(received["CUDA_VISIBLE_DEVICES"], "1")
            self.assertEqual(received["PATH"], original["PATH"])
            self.assertEqual(dict(os.environ), original)

    def test_encoder_writers_and_cancellable_tools_use_external_environment(self):
        original = dict(os.environ, LD_LIBRARY_PATH="/application/_internal", LD_LIBRARY_PATH_ORIG="/user/lib")
        process = Mock()
        process.poll.return_value = 0
        process.wait.return_value = 0
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(os.environ, original, clear=True), patch.object(sys, "frozen", True, create=True), \
                patch("tarvideo.encoder.subprocess.Popen", return_value=process) as popen:
            self.assertEqual(_run_cancellable(["external-tool"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), 0)
            writer = FrameEncoder(EncoderConfig(encoder="h264", quality=26, preset="veryfast"),
                                  Path(temp) / "chunk.mp4", Path(temp) / "encode.log")
            writer.abort()
            self.assertEqual(popen.call_count, 2)
            for call in popen.call_args_list:
                self.assertEqual(call.kwargs["env"]["LD_LIBRARY_PATH"], "/user/lib")
            self.assertEqual(dict(os.environ), original)

    def test_nvidia_smi_uses_external_environment(self):
        original = dict(os.environ, LD_LIBRARY_PATH="/application/_internal")
        original.pop("LD_LIBRARY_PATH_ORIG", None)
        with patch.dict(os.environ, original, clear=True), patch.object(sys, "frozen", True, create=True), \
                patch("tarvideo.resources.subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="0, NVIDIA RTX A6000\n")) as run:
            info = inspect_resources()
            self.assertEqual(info.gpu_indices, [0])
            self.assertNotIn("LD_LIBRARY_PATH", run.call_args.kwargs["env"])
            self.assertEqual(dict(os.environ), original)


class ExternalToolResolutionTests(unittest.TestCase):
    @staticmethod
    def executable(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\nexit 0\n", encoding="ascii")
        path.chmod(0o755)
        return path

    def test_custom_ffmpeg_companion_precedes_path_ffprobe_even_with_spaces(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ffmpeg = self.executable(root / "日本語 media tools" / "ffmpeg")
            companion = self.executable(ffmpeg.with_name("ffprobe"))
            fallback = self.executable(root / "path" / "ffprobe")
            with patch.dict(os.environ, {"PATH": str(fallback.parent)}):
                self.assertEqual(resolve_ffmpeg(str(ffmpeg)), str(ffmpeg))
                self.assertEqual(resolve_ffprobe(str(ffmpeg)), str(companion))

    def test_nonexecutable_companion_falls_back_to_user_path(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ffmpeg = self.executable(root / "custom" / "ffmpeg")
            ffmpeg.with_name("ffprobe").write_text("not executable", encoding="ascii")
            fallback = self.executable(root / "path" / "ffprobe")
            with patch.dict(os.environ, {"PATH": str(fallback.parent)}):
                self.assertEqual(resolve_ffprobe(str(ffmpeg)), str(fallback))

    def test_configured_ffmpeg_symlink_keeps_companion_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = self.executable(root / "real" / "ffmpeg")
            self.executable(target.with_name("ffprobe"))
            link = root / "custom" / "ffmpeg"
            link.parent.mkdir()
            link.symlink_to(target)
            companion = self.executable(link.with_name("ffprobe"))
            self.assertEqual(resolve_ffmpeg(str(link)), str(link))
            self.assertEqual(resolve_ffprobe(str(link)), str(companion))

    def test_missing_ffprobe_fails_before_encoder_probe_or_media_work(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ffmpeg = self.executable(root / "ffmpeg")
            with patch.dict(os.environ, {"PATH": str(root)}), patch("tarvideo.encoder._probe") as probe, \
                    patch("tarvideo.encoder.subprocess.run") as run:
                with self.assertRaisesRegex(EncoderError, "ffprobe"):
                    select_encoders(EncoderConfig(encoder="h264", ffmpeg=str(ffmpeg)), root)
                probe.assert_not_called()
                run.assert_not_called()
            self.assertFalse(list(root.glob("*.mp4")))

    def test_ffprobe_startup_failure_is_reported_before_encoder_probe(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ffmpeg = self.executable(root / "ffmpeg")
            self.executable(root / "ffprobe")
            with patch("tarvideo.encoder.subprocess.run", side_effect=[SimpleNamespace(returncode=0), SimpleNamespace(returncode=1)]) as run, \
                    patch("tarvideo.encoder._probe") as probe:
                with self.assertRaisesRegex(EncoderError, "ffprobe"):
                    select_encoders(EncoderConfig(encoder="h264", ffmpeg=str(ffmpeg)), root)
                probe.assert_not_called()
                self.assertEqual([Path(call.args[0][0]).name for call in run.call_args_list], ["ffmpeg", "ffprobe"])

    def test_successful_tool_preflight_records_versions_and_sanitizes_both_children(self):
        original = dict(os.environ, LD_LIBRARY_PATH="/application/_internal", LD_LIBRARY_PATH_ORIG="/user/lib")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ffmpeg = self.executable(root / "ffmpeg")
            self.executable(root / "ffprobe")
            with patch.dict(os.environ, original, clear=True), patch.object(sys, "frozen", True, create=True), \
                    patch("tarvideo.encoder.subprocess.run", return_value=SimpleNamespace(returncode=0)) as run, \
                    patch("tarvideo.encoder._probe"):
                configs = select_encoders(EncoderConfig(encoder="h264", ffmpeg=str(ffmpeg)), root)
                self.assertEqual(configs[0].ffmpeg, str(ffmpeg))
                self.assertEqual(run.call_count, 2)
                for call in run.call_args_list:
                    self.assertEqual(call.kwargs["env"]["LD_LIBRARY_PATH"], "/user/lib")
                self.assertEqual(dict(os.environ), original)
            self.assertTrue((root / "ffmpeg_version.log").is_file())
            self.assertTrue((root / "ffprobe_version.log").is_file())


if __name__ == "__main__":
    unittest.main()
