"""Check profile selection wiring without claiming real old-driver NVENC support.

Selection and video work are simulated here; separate encoder tests and release
CPU smoke tests exercise actual tool processes and MP4 stream-copy behavior.
"""
from __future__ import annotations

from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tarvideo import cli, doctor
from tarvideo.encoder import EncoderConfig, EncoderError
from tarvideo.resources import GIB, ResourceInfo
from tarvideo.tuning import TuningResult


class GPUCompatibilityIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="tilevideo-profiles-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.input = self.root / "input"
        self.input.mkdir()
        self.tar = self.input / "source.tar"
        self.tar.touch()
        self.output = self.root / "output"
        self.modern = self.root / "日本語 install with spaces" / "bin" / "ffmpeg"
        self.compat = self.modern.parent / "nvenc11" / "ffmpeg"
        self.info = ResourceInfo(4, 8 * GIB, [0, 1], ["simulated GPU0", "simulated GPU1"], [])

    def configs(self, profile, gpus=(0, 1), encoder="hevc-nvenc"):
        return [EncoderConfig(encoder=encoder, gpu=gpu, threads=1,
                              ffmpeg=str(self.compat if profile == "nvenc11" else self.modern),
                              ffmpeg_profile=profile, quality=26 if encoder == "h264" else 30,
                              preset="veryfast" if encoder == "h264" else "p4") for gpu in gpus]

    @staticmethod
    def report():
        return {
            "profiles": ["modern", "nvenc11"], "selected_codec": "hevc-nvenc",
            "attempts": [{"ffmpeg_profile": "modern", "gpu": 0, "status": "failed",
                          "error": "simulated driver does not support NVENC API 12.1"},
                         {"ffmpeg_profile": "nvenc11", "gpu": 0, "status": "success"},
                         {"ffmpeg_profile": "nvenc11", "gpu": 1, "status": "success"}],
            "selection_reason": "capability-tested legacy API group", "elapsed_seconds": 0.1,
        }

    def conversion(self, selection=None, *, extra=(), tune=None, selection_error=None):
        seen = []

        def pipeline(paths, args, configs, strategy, manifest, logger, checkpoint=None):
            seen.extend(configs)
            target = args.output / "overview_0001.mp4"
            target.write_bytes(b"simulated finished MP4")
            manifest["parts"].append(dict(file=target.name, partial_file="overview_0001.partial.mp4",
                                          status="complete", frames=45, duration_seconds=1.5,
                                          size_bytes=target.stat().st_size))
            manifest["totals"].update(images=30, samples=3, valid_images=3,
                                      output_frames=45, frames_submitted=45)

        with ExitStack() as stack:
            stack.enter_context(patch("tarvideo.cli.default_ffmpeg", return_value=str(self.modern)))
            stack.enter_context(patch("tarvideo.cli.inspect_resources", return_value=self.info))
            select = stack.enter_context(patch("tarvideo.cli.select_encoder_groups",
                                               return_value=selection, side_effect=selection_error))
            runner = stack.enter_context(patch("tarvideo.cli.run_pipeline", side_effect=pipeline))
            stack.enter_context(patch("tarvideo.cli.Renderer", return_value=Mock(font_path="fixture-font", warnings=[])))
            if tune is not None:
                tuner = stack.enter_context(patch("tarvideo.cli.tune_startup", side_effect=tune))
            else:
                tuner = None
            arguments = cli.parser().parse_args([
                "--input", str(self.input), "--image-dir", "camera/front", "--output", str(self.output),
                "--workers", "1", "--encoder-threads", "1", "--autotune", "off",
                "--temp-dir", str(self.root / "cache"), "--memory-gib", "1",
                "--cache-gib", "0.0625", "--buffer-mib", "8", *extra,
            ])
            cli.validate(arguments)
            with redirect_stderr(StringIO()):
                result = cli.run(arguments, [self.tar])
        manifest = json.loads((self.output / "manifest.json").read_text(encoding="utf-8"))
        strategy_path = self.output / "strategy.json"
        strategy = json.loads(strategy_path.read_text(encoding="utf-8")) if strategy_path.exists() else None
        return result, manifest, strategy, seen, select, runner, tuner, arguments

    def test_cli_legacy_group_and_modern_failure_reasons_reach_strategy_and_pipeline(self):
        selection = SimpleNamespace(groups=[self.configs("nvenc11")], report=self.report())
        result, manifest, strategy, seen, select, _, _, arguments = self.conversion(selection)
        self.assertEqual(result, 0)
        self.assertFalse(arguments.ffmpeg_explicit)
        self.assertTrue(select.call_args.kwargs["allow_bundled"])
        self.assertIn("deadline", select.call_args.kwargs)
        self.assertEqual([(config.ffmpeg_profile, config.gpu) for config in seen], [("nvenc11", 0), ("nvenc11", 1)])
        self.assertTrue(all(config.ffmpeg == str(self.compat) for config in seen))
        self.assertEqual(manifest["encoder"]["ffmpeg_profile"], "nvenc11")
        self.assertEqual(strategy["capability_selection"], selection.report)
        self.assertEqual(manifest["strategy"]["capability_selection"], selection.report)
        self.assertEqual(strategy["startup_tuning"]["capability_selection"], selection.report)
        self.assertEqual(strategy["startup_tuning"]["selected"]["ffmpeg_profile"], "nvenc11")
        self.assertEqual(strategy["encoder_workers"], 2)

    def test_cli_performance_winner_replaces_whole_group_and_replans_gpu_count(self):
        modern, legacy = self.configs("modern", (0,)), self.configs("nvenc11")
        selection = SimpleNamespace(groups=[modern, legacy], report=self.report())

        def tune(paths, args, initial, strategy, info, logger, *, encoder_groups):
            self.assertEqual([len(group) for group in encoder_groups], [1, 2])
            self.assertEqual(initial[0].ffmpeg_profile, "modern")
            selected = encoder_groups[1]
            planned = cli._plan(args, info, selected)
            return TuningResult(planned, selected, 6, "seek", 1,
                                {"status": "complete", "selected": {"ffmpeg_profile": "nvenc11"},
                                 "trials": [{"success": True, "predicted_conversion_seconds": 1.0}]})

        result, manifest, strategy, seen, _, _, _, _ = self.conversion(selection, tune=tune)
        self.assertEqual(result, 0)
        self.assertEqual(len(seen), 2)
        self.assertEqual({config.ffmpeg_profile for config in seen}, {"nvenc11"})
        self.assertEqual(strategy["encoder_workers"], 2)
        self.assertEqual(strategy["startup_tuning"]["selected"]["ffmpeg_profile"], "nvenc11")
        self.assertEqual({config["ffmpeg"] for config in manifest["encoders"]}, {str(self.compat)})

    def test_explicit_default_path_is_pinned_even_when_equal_to_bundled_default(self):
        fixed = self.configs("external", (0,), encoder="h264")
        selection = SimpleNamespace(groups=[fixed], report={"profiles": ["external"], "selected_codec": "h264"})
        result, manifest, _, seen, select, _, _, arguments = self.conversion(
            selection, extra=("--ffmpeg", str(self.modern), "--encoder", "h264"))
        self.assertEqual(result, 0)
        self.assertTrue(arguments.ffmpeg_explicit)
        self.assertFalse(select.call_args.kwargs["allow_bundled"])
        self.assertEqual(select.call_args.args[0].ffmpeg, str(self.modern))
        self.assertEqual([config.ffmpeg for config in seen], [str(self.modern)])
        self.assertEqual(manifest["encoder"]["ffmpeg_profile"], "external")

    def test_explicit_tool_failure_retains_report_and_never_starts_tuning_or_pipeline(self):
        error = EncoderError("simulated explicit FFmpeg does not work")
        error.report = {"profiles": ["external"], "attempts": [{"status": "failed", "error": str(error)}]}
        result, manifest, strategy, seen, select, runner, tuner, _ = self.conversion(
            extra=("--ffmpeg", str(self.modern)), selection_error=error, tune=Mock())
        self.assertEqual(result, 1)
        self.assertFalse(select.call_args.kwargs["allow_bundled"])
        self.assertEqual(manifest["capability_selection"], error.report)
        self.assertEqual(manifest["status"], "failed")
        self.assertIsNone(strategy)
        self.assertEqual(seen, [])
        runner.assert_not_called()
        tuner.assert_not_called()

    def test_doctor_records_legacy_gpu_selection_and_independent_modern_cpu_fallback(self):
        report = self.report()
        legacy = self.configs("nvenc11")
        cpu = EncoderConfig(encoder="svt-av1", ffmpeg=str(self.modern), ffmpeg_profile="modern",
                            quality=34, preset="10", threads=1)
        observed = []

        def probe(config, *args):
            observed.append(config)
            return {"status": "ok", "encoder": config.encoder, "frames": 4}

        with patch("tarvideo.doctor._image_check", return_value=({"status": "ok"}, np.zeros((328, 480, 3), dtype=np.uint8))), \
                patch("tarvideo.doctor._font_check", return_value=({"status": "ok"}, Mock())), \
                patch("tarvideo.doctor.inspect_resources", return_value=self.info), \
                patch("tarvideo.doctor.encoder.resolve_ffmpeg", side_effect=lambda value: str(value)), \
                patch("tarvideo.doctor.encoder.resolve_ffprobe", side_effect=lambda value: str(Path(value).with_name("ffprobe"))), \
                patch("tarvideo.doctor._tool_check", side_effect=lambda path: {"status": "ok", "path": path, "version": "simulated"}), \
                patch("tarvideo.doctor.encoder.select_encoder_groups", return_value=SimpleNamespace(groups=[legacy], report=report)), \
                patch("tarvideo.doctor.encoder.select_encoders", return_value=[cpu]) as fallback, \
                patch("tarvideo.doctor._pipeline_probe", side_effect=probe):
            result = doctor.check_environment(str(self.modern))
        self.assertTrue(result["success"])
        self.assertEqual(result["checks"]["ffmpeg_profiles"]["selection"], report)
        self.assertEqual([config.ffmpeg_profile for config in observed], ["nvenc11", "nvenc11", "modern"])
        self.assertEqual(result["checks"]["cpu_av1_fallback"]["status"], "ok")
        self.assertEqual(fallback.call_args.args[0].ffmpeg, str(self.modern))
        self.assertEqual({config["ffmpeg_profile"] for config in result["checks"]["video"]["configurations"]}, {"nvenc11"})

    def test_public_check_env_explicit_compat_path_disables_automatic_profile_search(self):
        output = StringIO()
        with patch("tarvideo.doctor.check_environment", return_value={"success": True}) as check, \
                redirect_stdout(output):
            result = cli.main(["--check-env", "--encoder", "h264", "--ffmpeg", str(self.compat), "--json"])
        self.assertEqual(result, 0)
        self.assertTrue(json.loads(output.getvalue())["success"])
        self.assertEqual(check.call_args.args, (str(self.compat), "h264"))
        self.assertFalse(check.call_args.kwargs["allow_bundled"])


if __name__ == "__main__":
    unittest.main()
