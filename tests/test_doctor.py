"""Input-free diagnostics exercise real image handling and codec failure paths."""

from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import json
import logging
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tarvideo import __version__, cli, doctor
from tarvideo.encoder import EncoderConfig, EncoderError, EncoderSelection
from tarvideo.resources import GIB, ResourceInfo


class DoctorTests(unittest.TestCase):
    def setUp(self):
        self.info = ResourceInfo(8, 8 * GIB, [], [], ["no GPU"])
        self.tile = np.zeros((328, 480, 3), dtype=np.uint8)
        self.renderer = Mock()

    def environment(self, selection=None, pipeline=None, probe_error=None, requested="auto"):
        directories = []

        def select(config, directory, gpu_indices=None, **kwargs):
            directories.append(directory)
            (directory / "diagnostic.log").write_text("temporary", encoding="utf-8")
            if selection is not None:
                return selection(config, directory, gpu_indices)
            return [EncoderConfig(encoder="svt-av1", ffmpeg="/tools/ffmpeg")]

        with ExitStack() as stack:
            stack.enter_context(patch("tarvideo.doctor._image_check", return_value=({"status": "ok"}, self.tile)))
            stack.enter_context(patch("tarvideo.doctor._font_check", return_value=({"status": "ok", "path": "日本語.ttf"}, self.renderer)))
            stack.enter_context(patch("tarvideo.doctor.inspect_resources", return_value=self.info))
            stack.enter_context(patch("tarvideo.doctor.encoder.resolve_ffmpeg", return_value="/tools/ffmpeg"))
            stack.enter_context(patch("tarvideo.doctor.encoder.resolve_ffprobe", return_value="/tools/ffprobe", side_effect=probe_error))
            stack.enter_context(patch("tarvideo.doctor._tool_check", side_effect=lambda path: {"status": "ok", "path": path, "version": "test"}))
            selected = Mock(side_effect=select)
            stack.enter_context(patch("tarvideo.doctor.encoder.select_encoder_groups",
                                     side_effect=lambda *args, **kwargs: EncoderSelection([selected(*args, **kwargs)], {})))
            stack.enter_context(patch("tarvideo.doctor.encoder.select_encoders", selected))
            stack.enter_context(patch("tarvideo.doctor._pipeline_probe", side_effect=pipeline or
                                     (lambda config, *args: {"status": "ok", "encoder": config.encoder, "frames": 4})))
            result = doctor.check_environment(requested_encoder=requested)
        return result, selected, directories

    def test_cpu_auto_success_and_temporary_files_are_removed(self):
        report, selected, directories = self.environment()
        self.assertTrue(report["success"])
        self.assertEqual(report["checks"]["video"]["encoder"], "svt-av1")
        self.assertEqual(report["checks"]["cpu_av1_fallback"]["status"], "ok")
        self.assertEqual(selected.call_args.args[0].encoder, "auto")
        self.assertFalse(any(path.exists() for path in directories))
        json.dumps(report, ensure_ascii=False)

    def test_gpu_success_does_not_hide_unavailable_cpu_av1_fallback(self):
        self.info = ResourceInfo(8, 8 * GIB, [0, 1], ["A6000", "A6000"], [])

        def selection(config, directory, gpu_indices):
            if config.encoder == "svt-av1":
                raise EncoderError("capped CRF unavailable")
            return [EncoderConfig(encoder="hevc-nvenc", gpu=gpu, ffmpeg="/tools/ffmpeg") for gpu in gpu_indices]

        report, selected, directories = self.environment(selection=selection)
        self.assertTrue(report["success"])
        self.assertEqual(len(report["checks"]["video"]["results"]), 2)
        self.assertEqual(report["checks"]["cpu_av1_fallback"]["status"], "warning")
        self.assertIn("capped CRF", report["warnings"][0])
        self.assertEqual(selected.call_count, 2)
        self.assertFalse(any(path.exists() for path in directories))

    def test_primary_codec_runtime_failure_fails_environment_check(self):
        def fail(*args):
            raise EncoderError("real raw-video encode failed")
        report, _, directories = self.environment(pipeline=fail)
        self.assertFalse(report["success"])
        self.assertEqual(report["checks"]["video"]["status"], "failed")
        self.assertIn("raw-video", report["checks"]["video"]["reason"])
        self.assertFalse(any(path.exists() for path in directories))

    def test_codec_selection_failure_is_reported_and_h264_is_respected(self):
        def selection(config, *args):
            self.assertEqual(config.encoder, "h264")
            raise EncoderError("libx264 missing")
        report, _, _ = self.environment(selection=selection, requested="h264")
        self.assertFalse(report["success"])
        self.assertIn("libx264", report["checks"]["video"]["reason"])

    def test_missing_ffprobe_skips_video_without_misreporting_success(self):
        report, selected, _ = self.environment(probe_error=EncoderError("ffprobe missing"))
        self.assertFalse(report["success"])
        self.assertEqual(report["checks"]["ffprobe"]["status"], "failed")
        self.assertEqual(report["checks"]["video"]["status"], "skipped")
        selected.assert_not_called()

    def test_real_eight_megapixel_jpeg_decodes_to_the_production_tile(self):
        result, tile = doctor._image_check()
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["source_pixels"], 8_000_000)
        self.assertEqual(tile.shape, (328, 480, 3))
        self.assertEqual(tile.dtype, np.uint8)
        self.assertTrue(np.any(tile))

    def test_latin_only_font_is_not_reported_as_japanese_capable(self):
        class Tofu:
            size = (10, 14)
            def __bytes__(self):
                return b"same missing glyph"
        renderer = Mock(font_path="Latin.ttf")
        renderer.font.getmask.return_value = Tofu()
        with patch("tarvideo.doctor.Renderer", return_value=renderer), self.assertRaisesRegex(RuntimeError, "日本語の字形"):
            doctor._font_check()
        renderer.base_frame.assert_not_called()

    def test_tool_version_receives_sanitized_external_environment(self):
        completed = SimpleNamespace(returncode=0, stdout="ffprobe version test\noptions\n", stderr="")
        with patch("tarvideo.doctor.external_command_env", return_value={"CLEAN": "yes"}), \
                patch("tarvideo.doctor.subprocess.run", return_value=completed) as run:
            result = doctor._tool_check("/custom/ffprobe")
        self.assertEqual(result["version"], "ffprobe version test")
        self.assertEqual(run.call_args.kwargs["env"], {"CLEAN": "yes"})
        self.assertEqual(run.call_args.args[0], ["/custom/ffprobe", "-version"])

    def test_probe_failure_keeps_reason_when_temporary_logs_are_removed(self):
        notes = doctor._SelectionNotes()
        record = logging.LogRecord("tarvideo.encoder", logging.WARNING, "encoder.py", 1,
                                   "GPU probe failed: /tmp/deleted.log\nCommand: ffmpeg\nCannot load libcuda.so.1", (), None)
        notes.emit(record)
        self.assertIn("Cannot load libcuda.so.1", notes.notes[0])

    def test_unavailable_temporary_directory_is_a_reported_failure(self):
        with patch("tarvideo.doctor.tempfile.TemporaryDirectory", side_effect=PermissionError("temp denied")):
            report, _, _ = self.environment()
        self.assertFalse(report["success"])
        self.assertIn("temp denied", report["checks"]["video"]["reason"])

    def test_pipeline_encodes_two_chunks_and_checks_joined_frame_count(self):
        writes = []
        renderer = Mock()
        renderer.base_frame.return_value = np.zeros((2160, 3840, 3), dtype=np.uint8)

        class Writer:
            def __init__(self, config, path, log_path):
                self.path = path
            def write(self, frame):
                writes.append(frame.shape)
            def finish(self):
                self.path.write_bytes(b"encoded fragment")
            def abort(self):
                pass

        def concat(config, fragments, target, log_path, **kwargs):
            self.assertEqual(len(fragments), 2)
            self.assertTrue(all(path.is_file() for path in fragments))
            target.write_bytes(b"joined video")

        with tempfile.TemporaryDirectory() as temporary, \
                patch("tarvideo.doctor.encoder.FrameEncoder", Writer), \
                patch("tarvideo.doctor.encoder.concat_fragments", side_effect=concat), \
                patch("tarvideo.doctor.encoder._fragment_info", return_value=({"width": 3840, "height": 2160, "codec_name": "h264"}, 4)):
            report = doctor._pipeline_probe(EncoderConfig(encoder="h264"), renderer, self.tile, Path(temporary))
        self.assertEqual(writes, [(2160, 3840, 3)] * 4)
        self.assertEqual(report["frames"], 4)
        self.assertTrue(report["copy_concat"])

    def test_video_timeout_aborts_a_blocked_frame_submission(self):
        stopped = threading.Event()
        renderer = Mock()
        renderer.base_frame.return_value = np.zeros((2160, 3840, 3), dtype=np.uint8)

        class Writer:
            def __init__(self, *args):
                pass
            def write(self, frame):
                stopped.wait(2)
            def finish(self):
                pass
            def abort(self):
                stopped.set()

        started = time.monotonic()
        with tempfile.TemporaryDirectory() as temporary, \
                patch("tarvideo.doctor.encoder.FrameEncoder", Writer), \
                self.assertRaisesRegex(TimeoutError, "時間制限"):
            doctor._pipeline_probe(EncoderConfig(encoder="h264"), renderer, self.tile, Path(temporary), timeout=0.05)
        self.assertTrue(stopped.is_set())
        self.assertLess(time.monotonic() - started, 1)

    def test_cli_version_and_doctor_dispatch_do_not_require_input_or_output(self):
        output = StringIO()
        with redirect_stdout(output), self.assertRaises(SystemExit) as stopped:
            cli.main(["--version"])
        self.assertEqual(stopped.exception.code, 0)
        self.assertIn(__version__, output.getvalue())
        with patch("tarvideo.doctor.main", return_value=0) as check, patch("tarvideo.cli.validate") as validate:
            self.assertEqual(cli.main(["--check-env", "--encoder", "h264", "--json"]), 0)
        check.assert_called_once_with(["--check-env", "--encoder", "h264", "--json"])
        validate.assert_not_called()

    def test_frozen_cli_and_doctor_share_bundled_default_and_respect_override(self):
        with tempfile.TemporaryDirectory(prefix="配布先 空白 ") as temporary:
            directory = Path(temporary)
            (directory / "bin").mkdir()
            bundled = directory / "bin" / "ffmpeg"
            bundled.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            bundled.chmod(0o755)
            with patch.object(sys, "frozen", True, create=True), \
                    patch.object(sys, "executable", str(directory / "tilevideofortar")):
                conversion = cli.parser()
                diagnosis = doctor.parser()
                required = ["--input", "input", "--image-dir", "camera", "--output", "output"]
                self.assertEqual(conversion.parse_args(required).ffmpeg, str(bundled))
                self.assertEqual(diagnosis.parse_args(["--check-env"]).ffmpeg, str(bundled))
                custom = str(directory / "別の FFmpeg")
                self.assertEqual(conversion.parse_args([*required, "--ffmpeg", custom]).ffmpeg, custom)
                self.assertEqual(diagnosis.parse_args(["--check-env", "--ffmpeg", custom]).ffmpeg, custom)

    def test_source_parsers_keep_path_default_even_if_executable_has_sibling_binary(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "bin").mkdir()
            binary = directory / "bin" / "ffmpeg"
            binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            binary.chmod(0o755)
            with patch.object(sys, "frozen", False, create=True), \
                    patch.object(sys, "executable", str(directory / "python")):
                self.assertEqual(cli.parser().get_default("ffmpeg"), "ffmpeg")
                self.assertEqual(doctor.parser().get_default("ffmpeg"), "ffmpeg")

    def test_json_main_is_machine_readable_and_returns_failure_code(self):
        report = {"success": False, "checks": {"video": {"status": "failed", "reason": "unavailable"}}}
        output = StringIO()
        with patch("tarvideo.doctor.check_environment", return_value=report), redirect_stdout(output):
            code = doctor.main(["--check-env", "--json"])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(output.getvalue()), report)


if __name__ == "__main__":
    unittest.main()
