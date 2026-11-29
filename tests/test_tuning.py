"""Measured candidate choice, safe fallback, and bounded online admission."""
from concurrent.futures import CancelledError
from dataclasses import replace
from io import BytesIO
import logging
import json
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from tarvideo import archive
from tarvideo.encoder import EncoderConfig
from tarvideo.resources import GIB, MIB, ResourceInfo, Strategy
from tarvideo.tuning import AdaptiveDecodePool, RuntimeController, _RepresentativeFrames, tune_startup


def jpeg(color):
    output = BytesIO()
    Image.new("RGB", (48, 32), color).save(output, "JPEG")
    return output.getvalue()


class TuningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="tarvideo-tune-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.args = SimpleNamespace(
            autotune="force", tune_seconds=10, workers=None, encoder_threads=None,
            read_mode="auto", gpu_sessions=None, chunk_seconds=None,
            output=self.root, image_dir="camera/front", max_pixels=100_000_000,
            font=None, font_size=14, repeat=15, output_fps=30,
            source_fps=10, sample_fps=1, max_frames=36000,
        )
        self.info = ResourceInfo(8, 8 * GIB, [], [], [])
        self.strategy = Strategy(4, 2, 1, 64 * MIB, GIB, GIB // 2,
                                 self.root, 2, [], {"cpu_encoder": True, "memory_budget_bytes": 8 * GIB})
        self.configs = [EncoderConfig(encoder="h264", quality=26, preset="veryfast", threads=2)]
        self.sample = SimpleNamespace(payloads=[jpeg("red"), jpeg("blue")], report={
            "status": "success", "target_images_seen": 300, "images": 2,
            "archives_examined": 1, "header_seconds": 0.001, "read_seconds": 0.001,
            "estimated_target_images_per_archive": 300,
        })
        self.logger = logging.getLogger("tuning-tests")

    def call(self, decode=None, encode=None, sample=None, path_count=1000, read_report=None, groups=None):
        if decode is None:
            def decode(payloads, workers, pixels, deadline, stop):
                rate = {1: 100, 2: 500, 4: 4000, 8: 8000}.get(workers, 800)
                return dict(success=True, images=16, elapsed_seconds=16 / rate,
                            images_per_second=rate, timed_out=False, error=None)
        if encode is None:
            def encode(configs, frames, sessions, deadline, output_dir, *, external_cancel=None):
                rate = 2000 if configs[0].threads >= 4 else 50
                return dict(success=True, frames=24, elapsed_seconds=24 / rate,
                            frames_per_second=rate, startup_seconds=0.001,
                            mux_success=False, mux_seconds=None)
        with patch("tarvideo.tuning.archive.sample_for_tuning", return_value=sample or self.sample) as sample_call, \
                patch("tarvideo.tuning.archive.benchmark_read_modes", return_value=read_report or {"selected_mode": "bounded", "trials": [{"mode": "seek"}]}), \
                patch("tarvideo.tuning._decode_benchmark", side_effect=decode), \
                patch("tarvideo.tuning.encoder.benchmark_encoders", side_effect=encode):
            result = tune_startup([self.root / f"{n}.tar" for n in range(path_count)], self.args,
                                  self.configs, self.strategy, self.info, self.logger,
                                  encoder_groups=groups)
        return result, sample_call

    def gpu_groups(self, legacy_gpus=(0, 1)):
        modern = [EncoderConfig(encoder="hevc-nvenc", quality=30, preset="p4", threads=2,
                                ffmpeg="/modern/ffmpeg", ffmpeg_profile="modern", gpu=gpu) for gpu in (0, 1)]
        legacy = [replace(modern[0], ffmpeg="/nvenc11/ffmpeg", ffmpeg_profile="nvenc11", gpu=gpu)
                  for gpu in legacy_gpus]
        self.configs = modern
        self.strategy = replace(self.strategy, encoder_workers=2, max_cached_pages=3,
                                cache_per_page_bytes=GIB // 3,
                                resources={"cpu_encoder": False, "memory_budget_bytes": 8 * GIB})
        return [modern, legacy]

    @staticmethod
    def fast_decode(payloads, workers, pixels, deadline, stop):
        return dict(success=True, images=16, elapsed_seconds=0.000016,
                    images_per_second=1_000_000, timed_out=False, error=None)

    @staticmethod
    def profile_rate(configs, frames, sessions, deadline, directory, *, external_cancel=None):
        rate = 1000 if configs[0].ffmpeg_profile == "nvenc11" else 100
        count = 24 * len(configs) * sessions
        return dict(success=True, frames=count, elapsed_seconds=count / rate,
                    frames_per_second=rate, startup_seconds=0.001)

    def test_profile_baselines_share_samples_and_precede_winner_only_refinements(self):
        groups = self.gpu_groups()
        calls = []
        def encode(configs, frames, sessions, deadline, directory, **kwargs):
            calls.append((configs[0].ffmpeg_profile, id(frames), sessions))
            return self.profile_rate(configs, frames, sessions, deadline, directory, **kwargs)
        result, sample = self.call(decode=self.fast_decode, encode=encode, groups=groups)
        sample.assert_called_once()
        self.assertEqual([call[0] for call in calls[:2]], ["modern", "nvenc11"])
        self.assertTrue(all(call[0] == "nvenc11" for call in calls[2:]))
        self.assertEqual(len({call[1] for call in calls}), 1)
        self.assertEqual(result.report["selected"]["ffmpeg_profile"], "nvenc11")
        self.assertTrue(all(config.ffmpeg == "/nvenc11/ffmpeg" for config in result.configs))
        self.assertEqual([trial["phase"] for trial in result.report["trials"][:2]], ["baseline", "baseline"])
        self.assertTrue(all(trial["encoder_group"] == 1 for trial in result.report["trials"][2:]))
        self.assertEqual([entry["status"] for entry in result.report["encoder_groups"]], ["measured", "measured"])
        json.dumps(result.report)

    def test_profile_with_different_gpu_count_replans_memory_and_preserves_verified_scratch(self):
        groups = self.gpu_groups(legacy_gpus=(1,))
        self.args.gpu_sessions = 1
        self.args.memory_gib = 4
        self.args.buffer_mib = 64
        self.args.cache_gib = 1
        result, _ = self.call(decode=self.fast_decode, encode=self.profile_rate, groups=groups)
        self.assertEqual(result.report["selected"]["ffmpeg_profile"], "nvenc11")
        self.assertEqual(result.strategy.encoder_workers, 1)
        self.assertEqual(result.strategy.resources["encoder_reserve_bytes"], 128 * MIB)
        self.assertEqual(result.strategy.resources["memory_budget_bytes"], 4 * GIB)
        self.assertEqual(result.strategy.cache_budget_bytes, GIB)
        self.assertEqual(result.strategy.max_cached_pages, 2)
        self.assertEqual(result.strategy.cache_per_page_bytes, GIB // 2)
        self.assertEqual(result.strategy.temp_dir, self.root)
        self.assertEqual(result.report["selected"]["gpu_indices"], [1])

    def test_fast_failed_profile_is_excluded_and_only_successful_profile_is_refined(self):
        groups = self.gpu_groups()
        def encode(configs, frames, sessions, deadline, directory, **kwargs):
            if configs[0].ffmpeg_profile == "nvenc11":
                return dict(success=False, frames=0, elapsed_seconds=0.00001,
                            frames_per_second=10_000_000, error="profile trial timed out")
            return self.profile_rate(configs, frames, sessions, deadline, directory, **kwargs)
        result, _ = self.call(decode=self.fast_decode, encode=encode, groups=groups)
        self.assertEqual(result.report["selected"]["ffmpeg_profile"], "modern")
        self.assertEqual(result.report["encoder_groups"][1]["status"], "benchmark_failed")
        self.assertTrue(all(trial["ffmpeg_profile"] == "modern" for trial in result.report["trials"][2:]))

    def test_profile_baselines_have_shared_budget_with_opportunity_for_second_profile(self):
        groups = self.gpu_groups()
        deadlines = []
        def encode(configs, frames, sessions, deadline, directory, **kwargs):
            deadlines.append(deadline)
            return self.profile_rate(configs, frames, sessions, deadline, directory, **kwargs)
        started = time.monotonic()
        result, _ = self.call(decode=self.fast_decode, encode=encode, groups=groups)
        self.assertLess(deadlines[0], deadlines[1])
        self.assertLessEqual(max(deadlines), started + self.args.tune_seconds + 0.05)
        self.assertEqual(result.report["budget_seconds"], self.args.tune_seconds)

    def test_exhausted_shared_budget_leaves_other_profile_unmeasured_and_uses_safe_fallback(self):
        groups = self.gpu_groups()
        clock = [1000.0]
        def encode(configs, frames, sessions, deadline, directory, **kwargs):
            clock[0] += self.args.tune_seconds
            return dict(success=False, frames=0, elapsed_seconds=self.args.tune_seconds,
                        frames_per_second=0, timed_out=True, error="shared deadline exhausted")
        with patch("tarvideo.tuning.time.monotonic", side_effect=lambda: clock[0]):
            result, _ = self.call(decode=self.fast_decode, encode=encode, groups=groups)
        self.assertEqual(result.report["status"], "fallback")
        self.assertEqual(len(result.report["trials"]), 1)
        self.assertEqual(result.report["encoder_groups"][0]["status"], "benchmark_failed")
        self.assertEqual(result.report["encoder_groups"][1]["status"], "not_measured")
        self.assertEqual(result.report["selected"]["ffmpeg_profile"], "modern")
        self.assertEqual(result.configs, groups[0])

    def test_other_profile_resource_plan_failure_keeps_valid_profile_available(self):
        groups = self.gpu_groups(legacy_gpus=(1,))
        with patch("tarvideo.tuning.make_strategy", side_effect=ValueError("candidate cache budget cannot fit")):
            result, _ = self.call(decode=self.fast_decode, encode=self.profile_rate, groups=groups)
        self.assertEqual(result.report["selected"]["ffmpeg_profile"], "modern")
        self.assertEqual(result.report["encoder_groups"][1]["status"], "resource_plan_failed")
        self.assertIn("cannot fit", result.report["encoder_groups"][1]["reason"])
        self.assertTrue(all(trial["ffmpeg_profile"] == "modern" for trial in result.report["trials"]))

    def test_manual_resource_values_apply_to_all_profiles_and_selected_session_denominator(self):
        groups = self.gpu_groups(legacy_gpus=(1,))
        self.args.workers, self.args.encoder_threads = 3, 2
        self.args.gpu_sessions = 2
        self.args.read_mode, self.args.chunk_seconds = "seek", 1.5
        self.strategy = replace(self.strategy, decode_workers=3)
        result, _ = self.call(decode=self.fast_decode, encode=self.profile_rate, groups=groups)
        self.assertEqual(result.report["selected"]["ffmpeg_profile"], "nvenc11")
        self.assertEqual(result.report["selected"]["sessions_per_gpu"], 2)
        self.assertEqual(result.max_decode_workers, 3)
        self.assertEqual((result.read_mode, result.chunk_frames), ("seek", 45))
        self.assertTrue(all((trial["workers"], trial["encoder_threads"], trial["sessions_per_gpu"]) == (3, 2, 2)
                            for trial in result.report["trials"]))
        self.assertEqual(len(result.configs), 2)
        self.assertEqual([config.gpu for config in result.configs], [1, 1])

    def test_off_preserves_priority_profile_without_comparing_alternatives(self):
        groups = self.gpu_groups()
        self.args.autotune = "off"
        result, sampled = self.call(groups=groups)
        sampled.assert_not_called()
        self.assertEqual(result.report["selected"]["ffmpeg_profile"], "modern")
        self.assertTrue(all(entry["status"] == "not_measured" for entry in result.report["encoder_groups"]))
        self.assertEqual(result.report["trials"], [])

    def test_short_auto_job_does_not_spend_unrecoverable_trial_on_second_profile(self):
        groups = self.gpu_groups()
        self.args.autotune = "auto"
        self.sample.report.update(header_seconds=1, read_seconds=1)
        def encode(configs, frames, sessions, deadline, directory, **kwargs):
            time.sleep(0.005)
            return dict(success=True, frames=24, elapsed_seconds=0.00001,
                        frames_per_second=2_400_000, startup_seconds=0.000001)
        result, _ = self.call(decode=self.fast_decode, encode=encode, groups=groups, path_count=1)
        self.assertEqual(len(result.report["trials"]), 1)
        self.assertEqual(result.report["encoder_groups"][1]["status"], "not_measured")
        self.assertIn("repay", result.report["early_stop_reason"])
        self.assertEqual(result.report["selected"]["ffmpeg_profile"], "modern")

    def test_quality_change_and_mixed_profile_group_are_rejected(self):
        groups = self.gpu_groups()
        for alternative in ([replace(groups[1][0], quality=31)],
                            [groups[1][0], replace(groups[1][1], ffmpeg="/different/ffmpeg")]):
            with self.subTest(alternative=alternative), self.assertRaisesRegex(ValueError, "quality contract"):
                self.call(groups=[groups[0], alternative])

    def test_joint_rates_choose_completion_time_winner_not_most_workers(self):
        result, sampled = self.call()
        self.assertEqual(result.strategy.decode_workers, 4)
        self.assertEqual(result.strategy.encoder_threads, 4)
        self.assertEqual(result.read_mode, "bounded")
        self.assertEqual(result.configs[0].quality, 26)
        self.assertEqual(result.configs[0].preset, "veryfast")
        successful = [t for t in result.report["trials"] if t["success"]]
        best = min(successful, key=lambda trial: trial["predicted_total_seconds"])
        self.assertEqual(best["workers"], 4)
        self.assertIn(result.chunk_frames, (60, 120, 300, 900))
        self.assertEqual(result.report["sample"]["unique_jpegs"], 2)
        self.assertTrue(result.report["sample"]["representative_frames_lazy"])
        json.dumps(result.report)
        # A camera may be stored after ten other 8MP image streams. Bound real
        # bytes separately, while allowing metadata seeks over a large tar span.
        self.assertEqual(sampled.call_args.kwargs["max_headers"], 8192)
        self.assertEqual(sampled.call_args.kwargs["max_scan_bytes"], 16 * GIB)
        self.assertLessEqual(sampled.call_args.kwargs["max_payload_bytes"], 32 * MIB)
        self.assertEqual(sampled.call_args.kwargs["image_dir_mode"], "exact")

    def test_suffix_image_dir_mode_reaches_bounded_startup_sampling(self):
        self.args.image_dir_mode = "suffix"
        result, sampled = self.call()
        self.assertEqual(sampled.call_args.kwargs["image_dir_mode"], "suffix")
        self.assertEqual(sampled.call_args.kwargs["max_headers"], 8192)
        self.assertTrue(result.report["trials"])

    def test_ambiguous_suffix_camera_is_fatal_instead_of_safe_resource_fallback(self):
        self.args.image_dir_mode = "suffix"
        ambiguous = archive.ImageDirAmbiguityError("multiple image folders: aaa/cam undis, bbb/cam undis")
        with patch("tarvideo.tuning.archive.sample_for_tuning", side_effect=ambiguous), \
                self.assertRaises(archive.ImageDirAmbiguityError) as raised:
            tune_startup([self.root / "input.tar"], self.args, self.configs,
                         self.strategy, self.info, self.logger)
        self.assertIs(raised.exception, ambiguous)

    def test_manual_workers_threads_read_mode_and_chunk_are_preserved(self):
        self.args.workers = 3
        self.args.encoder_threads = 2
        self.args.read_mode = "seek"
        self.args.chunk_seconds = 1.5
        self.strategy = replace(self.strategy, decode_workers=3)
        result, _ = self.call()
        self.assertEqual((result.strategy.decode_workers, result.strategy.encoder_threads), (3, 2))
        self.assertEqual(result.chunk_frames, 45)
        self.assertEqual(result.read_mode, "seek")
        self.assertEqual(result.max_decode_workers, 3)
        self.assertTrue(all(t["workers"] == 3 and t["encoder_threads"] == 2 for t in result.report["trials"]))

    def test_bounded_microbenchmark_gain_does_not_discount_full_archive_header_cost(self):
        self.sample.report.update(header_seconds=2.0, read_seconds=3.0)
        result, _ = self.call(read_report={"selected_mode": "bounded", "chosen_from_trials": True,
                                          "relative_improvement": 0.75, "trials": []})
        self.assertEqual(result.read_mode, "bounded")
        self.assertEqual(result.report["io_model"]["header_time_factor"], 1.0)
        # The bounded budget can run out long before an 8GB tar ends. Keep the
        # sampled seek cost: 1000 archives * (header2 + selected-payload read3).
        self.assertTrue(all(t["predicted_conversion_seconds"] >= 5000
                            for t in result.report["trials"] if t["success"]))
        self.assertTrue(result.report["read_benchmark"]["chosen_from_trials"])
        self.assertEqual(result.report["read_benchmark"]["relative_improvement"], 0.75)
        self.assertIn("not extrapolated", result.report["io_model"]["assumption"])

    def test_auto_rejects_unbounded_and_unknown_modes_but_keeps_raw_benchmark_records(self):
        for mode in ("sequential", "unexpected-mode", None):
            with self.subTest(mode=mode):
                raw = dict(selected_mode=mode, chosen_from_trials=True,
                           relative_improvement=0.99, reason="small warm-cache trial",
                           trials=[dict(mode=mode, status="success", bytes=4096)])
                result, _ = self.call(read_report=raw)
                self.assertEqual(result.read_mode, "seek")
                self.assertEqual(result.report["read_benchmark"], raw)
                self.assertEqual(result.report["read_trials"], raw["trials"])
                self.assertEqual(result.report["read_selection"]["status"], "fallback")
                self.assertEqual(result.report["read_selection"]["benchmark_selected_mode"], mode)
                self.assertEqual(result.report["read_selection"]["selected_mode"], "seek")
                self.assertIn("rejected", result.report["read_selection"]["reason"])
                self.assertEqual(result.report["io_model"]["header_time_factor"], 1.0)

    def test_explicit_sequential_is_preserved_without_automatic_read_mode_benchmark(self):
        self.args.read_mode = "sequential"
        result, _ = self.call()
        self.assertEqual(result.read_mode, "sequential")
        self.assertEqual(result.report["selected"]["read_mode"], "sequential")
        self.assertNotIn("read_benchmark", result.report)

    def test_failed_or_invalid_fast_trials_are_not_selected(self):
        def encode(configs, frames, sessions, deadline, directory, *, external_cancel=None):
            if configs[0].threads == 4:
                return dict(success=True, frames=24, elapsed_seconds=0.01,
                            frames_per_second=math.inf, startup_seconds=0.001)
            return dict(success=False, frames=0, elapsed_seconds=0, frames_per_second=0, error="probe failed")
        def decode(payloads, workers, pixels, deadline, stop):
            return dict(success=True, images=16, elapsed_seconds=0.000016,
                        images_per_second=1_000_000, timed_out=False, error=None)
        result, _ = self.call(decode=decode, encode=encode)
        self.assertEqual(result.report["status"], "fallback")
        self.assertEqual(result.strategy.decode_workers, self.strategy.decode_workers)
        self.assertFalse(any(trial["success"] for trial in result.report["trials"]))

    def test_keyboard_interrupt_cancels_joint_encoder_before_joining(self):
        observed = threading.Event()
        def decode(payloads, workers, pixels, deadline, stop):
            raise KeyboardInterrupt()
        def encode(configs, frames, sessions, deadline, directory, *, external_cancel=None):
            if external_cancel.wait(0.5):
                observed.set()
            return dict(success=False, frames=0, elapsed_seconds=0.1,
                        frames_per_second=0, error="cancelled")
        start = time.monotonic()
        with self.assertRaises(KeyboardInterrupt):
            self.call(decode=decode, encode=encode)
        self.assertTrue(observed.is_set())
        self.assertLess(time.monotonic() - start, 0.5)

    def test_absent_sample_returns_safe_plan(self):
        sample = SimpleNamespace(payloads=[], report={"reason": "target beyond bounded scan"})
        result, _ = self.call(sample=sample)
        self.assertEqual(result.report["status"], "fallback")
        self.assertEqual(result.strategy, self.strategy)
        self.assertEqual(result.report["trials"], [])

    def test_off_does_not_probe_or_write(self):
        self.args.autotune = "off"
        before = list(self.root.iterdir())
        result, sample = self.call()
        sample.assert_not_called()
        self.assertEqual(result.report["status"], "disabled")
        self.assertEqual(list(self.root.iterdir()), before)

    def test_sampling_budget_exhaustion_does_not_start_trials(self):
        self.args.tune_seconds = 0.01
        result, _ = self.call()
        self.assertEqual(result.report["status"], "partial")
        self.assertEqual(result.report["trials"], [])
        self.assertLess(result.report["elapsed_seconds"], 0.2)

    def test_auto_stops_unrecoverable_short_job_search_but_force_keeps_exploring(self):
        def encode(configs, frames, sessions, deadline, directory, *, external_cancel=None):
            time.sleep(0.005)
            return dict(success=True, frames=24, elapsed_seconds=0.00001,
                        frames_per_second=2_400_000, startup_seconds=0.000001)
        def decode(payloads, workers, pixels, deadline, stop):
            return dict(success=True, images=16, elapsed_seconds=0.000016,
                        images_per_second=1_000_000, timed_out=False, error=None)
        self.args.autotune = "auto"
        self.sample.report.update(header_seconds=1.0, read_seconds=1.0)
        automatic, _ = self.call(decode=decode, encode=encode, path_count=1)
        self.assertEqual(len(automatic.report["trials"]), 1)
        self.assertIn("repay", automatic.report["early_stop_reason"])
        self.assertGreater(automatic.report["estimated_trial_cost_seconds"], 0)
        # A new output directory simulates a separate invocation.
        self.args.output = self.root / "forced"
        self.args.output.mkdir()
        self.args.autotune = "force"
        forced, _ = self.call(decode=decode, encode=encode, path_count=1)
        self.assertGreater(len(forced.report["trials"]), 1)
        self.assertNotIn("early_stop_reason", forced.report)

    def test_gpu_sessions_are_measured_and_host_budget_recalculated(self):
        self.configs = [EncoderConfig(encoder="hevc-nvenc", gpu=0), EncoderConfig(encoder="hevc-nvenc", gpu=1)]
        self.strategy = replace(self.strategy, encoder_workers=2, max_cached_pages=3,
                                cache_per_page_bytes=GIB // 3,
                                resources={"cpu_encoder": False, "memory_budget_bytes": 8 * GIB})
        def encode(configs, frames, sessions, deadline, directory, *, external_cancel=None):
            rate = 3000 * sessions
            return dict(success=True, frames=48 * sessions, elapsed_seconds=48 * sessions / rate,
                        frames_per_second=rate, startup_seconds=0.001)
        def decode(payloads, workers, pixels, deadline, stop):
            return dict(success=True, images=16, elapsed_seconds=0.000016,
                        images_per_second=1_000_000, timed_out=False, error=None)
        result, _ = self.call(decode=decode, encode=encode)
        self.assertEqual(len(result.configs), 4)
        self.assertEqual(result.strategy.encoder_workers, 4)
        self.assertEqual(result.strategy.max_cached_pages, 5)
        self.assertEqual(result.strategy.cache_per_page_bytes, GIB // 5)
        self.assertEqual(result.strategy.resources["encoder_reserve_bytes"], 4 * 128 * MIB)
        self.assertEqual([c.gpu for c in result.configs], [0, 0, 1, 1])

    def test_manual_sessions_apply_even_when_tuning_is_off(self):
        self.args.autotune = "off"
        self.args.gpu_sessions = 2
        self.configs = [EncoderConfig(encoder="hevc-nvenc", gpu=0)]
        self.strategy = replace(self.strategy, resources={"cpu_encoder": False, "memory_budget_bytes": 8 * GIB})
        result, _ = self.call()
        self.assertEqual(len(result.configs), 2)
        self.assertEqual(result.report["selected"]["sessions_per_gpu"], 2)

    def test_representative_frames_are_lazy_independent_and_change_over_time(self):
        red = np.full((328, 480, 3), (200, 0, 0), dtype=np.uint8)
        blue = np.full((328, 480, 3), (0, 0, 200), dtype=np.uint8)
        frames = _RepresentativeFrames([red, blue], self.args)
        first, next_state = frames[0], frames[15]
        self.assertEqual(first.shape, (2160, 3840, 3))
        self.assertFalse(np.array_equal(first[:328, 480:960], next_state[:328, 480:960]))
        independent = frames[0]
        first[:] = 0
        self.assertTrue(np.any(independent))
        self.assertLessEqual(len(frames.local.states), 2)


class RuntimeControlTests(unittest.TestCase):
    def window(self, controller, **kwargs):
        event = None
        for _ in range(3):
            event = controller.observe(dict(samples=10, prepare_seconds=10, decode_wait_seconds=8,
                                            read_seconds=1, **kwargs))
        return event

    def completion_window(self, controller, seconds=1.0, **kwargs):
        event = None
        for _ in range(controller.window):
            metrics = dict(samples=1, objective_seconds=seconds,
                           decode_wait_seconds=1, read_seconds=0.01)
            metrics.update(kwargs)
            event = controller.observe(metrics)
        return event

    def test_more_workers_need_measured_gain_and_regressions_roll_back(self):
        controller = RuntimeController(2, 8)
        event = self.window(controller)
        self.assertEqual((event["old_workers"], event["new_workers"]), (2, 4))
        event = self.window(controller)
        self.assertEqual(event["action"], "rollback")
        self.assertEqual(controller.workers, 2)

    def test_faster_window_is_accepted_and_manual_pin_disables_changes(self):
        controller = RuntimeController(2, 8)
        self.window(controller)
        for _ in range(3):
            event = controller.observe(dict(samples=10, prepare_seconds=6, decode_wait_seconds=5, read_seconds=0.2))
        self.assertEqual(event["action"], "accept")
        self.assertEqual(controller.workers, 4)
        pinned = RuntimeController(2, 8, manual=True)
        for _ in range(20):
            self.assertIsNone(pinned.observe(dict(samples=1, prepare_seconds=1, decode_wait_seconds=1)))
        self.assertEqual(pinned.workers, 2)

    def test_parallel_completion_bursts_have_same_window_score_as_even_completions(self):
        burst = RuntimeController(2, 8)
        even = RuntimeController(2, 8)
        for seconds in (1.0, 0.0, 0.0):
            burst_event = burst.observe(dict(samples=450, objective_seconds=seconds,
                                            decode_wait_seconds=1, read_seconds=0.1))
        for seconds in (1 / 3, 1 / 3, 1 / 3):
            even_event = even.observe(dict(samples=450, objective_seconds=seconds,
                                          decode_wait_seconds=1, read_seconds=0.1))
        self.assertAlmostEqual(burst_event["score"], even_event["score"])
        self.assertEqual(burst_event["new_workers"], even_event["new_workers"])

    def test_long_unchanged_workload_backs_off_retries_without_permanent_freeze(self):
        controller = RuntimeController(2, 8)
        page_count = 9000
        elapsed = 0
        for index in range(page_count):
            seconds = 1 if controller.workers == 2 else 2
            elapsed += seconds
            controller.observe(dict(samples=1, objective_seconds=seconds,
                                    decode_wait_seconds=1, read_seconds=0.01,
                                    remaining_pages=page_count - index - 1,
                                    eligible_remaining_pages=page_count - index - 1))
        rollbacks = [e for e in controller.history if e["action"] == "rollback"
                     and e["transition"] == [2, 4]]
        self.assertEqual([e["backoff_windows"] for e in rollbacks[:6]], [4, 8, 16, 32, 64, 128])
        self.assertGreater(len(rollbacks), 6)  # Capped backoff still permits later trials.
        self.assertTrue(all(e["backoff_windows"] == 128 for e in rollbacks[5:]))
        experiments = [e for e in controller.history if e["action"] == "experiment"]
        self.assertLess(len(experiments), 100)
        self.assertLess(elapsed, page_count * 1.04)
        self.assertEqual(controller.workers, 2)
        self.assertFalse(any(e["action"] == "drift" for e in controller.history))
        # Waiting emits one notice, rather than a history entry for every window.
        self.assertLess(len(controller.history), 200)
        for rollback, following in zip(rollbacks, rollbacks[1:]):
            self.assertGreaterEqual(following["stable_window"], rollback["retry_after_stable_window"])

    def test_sustained_incumbent_change_unlocks_failed_transition(self):
        controller = RuntimeController(2, 8)
        self.completion_window(controller)
        failed = self.completion_window(controller, seconds=2)
        self.assertEqual(failed["action"], "rollback")
        # Trial and settling windows must not look like persistent workload drift.
        self.assertIsNone(self.completion_window(controller, seconds=2))
        self.completion_window(controller, seconds=1.3)
        drift = self.completion_window(controller, seconds=1.3)
        self.assertEqual(drift["action"], "drift")
        self.assertTrue(drift["backoff_cleared"])
        self.assertEqual(drift["baseline"], 1)
        self.assertLess(drift["stable_window"], failed["retry_after_stable_window"])
        trial = self.completion_window(controller, seconds=1.3)
        self.assertEqual((trial["action"], trial["new_workers"]), ("experiment", 4))
        accepted = self.completion_window(controller, seconds=1.0)
        self.assertEqual(accepted["action"], "accept")

    def test_drift_uses_fixed_baseline_and_requires_two_windows_in_same_direction(self):
        controller = RuntimeController(1, 1)
        for seconds in (1.0, 1.1, 1.2, 1.3):
            self.assertIsNone(self.completion_window(controller, seconds))
        self.assertEqual(self.completion_window(controller, 1.3)["action"], "drift")
        alternating = RuntimeController(1, 1)
        for seconds in (1.0, 1.3, 0.7, 1.3):
            self.assertIsNone(self.completion_window(alternating, seconds))
        event = self.completion_window(alternating, 1.3)
        self.assertEqual(event["action"], "drift")
        self.assertEqual(len(alternating.history), 1)

    def test_fewer_workers_also_need_ten_percent_completion_time_improvement(self):
        for seconds, action in ((1.09, "rollback"), (1.0, "rollback"),
                                (0.95, "rollback"), (0.8, "accept")):
            with self.subTest(candidate_seconds=seconds):
                controller = RuntimeController(4, 4)
                trial = self.completion_window(controller, decode_wait_seconds=0, read_seconds=10)
                self.assertEqual(trial["new_workers"], 2)
                result = self.completion_window(controller, seconds, decode_wait_seconds=0, read_seconds=10)
                self.assertEqual(result["action"], action)
                self.assertEqual(controller.workers, 2 if action == "accept" else 4)

    def test_exact_ten_percent_improvement_is_accepted_in_both_directions(self):
        for initial, maximum, timings, expected in (
                (2, 8, {}, 4),
                (4, 4, dict(decode_wait_seconds=0, read_seconds=10), 2)):
            with self.subTest(initial=initial):
                controller = RuntimeController(initial, maximum)
                self.completion_window(controller, **timings)
                result = self.completion_window(controller, 0.9, **timings)
                self.assertEqual(result["action"], "accept")
                self.assertEqual(controller.workers, expected)

    def test_new_experiments_need_global_and_eligible_remaining_work(self):
        for global_remaining, eligible in ((5, 100), (100, 5), (0, 0)):
            with self.subTest(global_remaining=global_remaining, eligible=eligible):
                controller = RuntimeController(2, 8)
                self.assertIsNone(self.completion_window(controller, remaining_pages=global_remaining,
                                                        eligible_remaining_pages=eligible))
                self.assertEqual(controller.workers, 2)
        # The exact boundary suffices, and an already active trial is evaluated
        # even when the rest of the input was completed in parallel.
        for seconds, action in ((0.8, "accept"), (1.2, "rollback")):
            with self.subTest(pending_action=action):
                controller = RuntimeController(2, 8)
                trial = self.completion_window(controller, remaining_pages=6, eligible_remaining_pages=6)
                self.assertEqual(trial["action"], "experiment")
                result = self.completion_window(controller, seconds, remaining_pages=0, eligible_remaining_pages=0)
                self.assertEqual(result["action"], action)

    def test_maximum_worker_setting_eventually_audits_lower_concurrency(self):
        controller = RuntimeController(8, 8)
        for _ in range(63):
            self.assertIsNone(self.completion_window(controller))
        audit = self.completion_window(controller)
        self.assertEqual((audit["action"], audit["new_workers"]), ("experiment", 4))
        self.assertIn("audit", audit["reason"])
        rollback = self.completion_window(controller)
        self.assertEqual((rollback["action"], rollback["new_workers"]), ("rollback", 8))
        self.completion_window(controller)  # Settling window.
        for _ in range(63):
            self.assertIsNone(self.completion_window(controller))
        self.assertEqual(self.completion_window(controller)["new_workers"], 4)

    def test_manual_worker_pin_disables_long_running_retries_and_drift(self):
        controller = RuntimeController(2, 8, manual=True)
        for index in range(1000):
            self.assertIsNone(self.completion_window(controller, 1 if index < 500 else 3))
        self.assertEqual(controller.workers, 2)
        self.assertEqual(controller.history, [])

    def test_pool_configuration_generation_changes_only_with_admission_limit(self):
        pool = AdaptiveDecodePool(3, 1)
        try:
            self.assertEqual(pool.configuration, (1, 0))
            pool.set_workers(1)
            self.assertEqual(pool.configuration, (1, 0))
            pool.set_workers(3)
            self.assertEqual(pool.configuration, (3, 1))
            pool.set_workers(1)
            self.assertEqual(pool.configuration, (1, 2))
            with self.assertRaises(ValueError):
                pool.set_workers(4)
            self.assertEqual(pool.configuration, (1, 2))
        finally:
            pool.shutdown()

    def test_pool_gate_resizes_and_never_exceeds_admitted_concurrency(self):
        cancel = threading.Event()
        pool = AdaptiveDecodePool(3, 1, cancel)
        lock = threading.Lock()
        release = threading.Event()
        first = threading.Event()
        all_started = threading.Event()
        running = 0
        def task():
            nonlocal running
            with lock:
                running += 1
                first.set()
                if running == 3:
                    all_started.set()
            release.wait(3)
            return 7
        futures = [pool.submit(task) for _ in range(3)]
        try:
            self.assertTrue(first.wait(1))
            self.assertFalse(all_started.wait(0.05))
            pool.set_workers(3)
            self.assertTrue(all_started.wait(1))
            with self.assertRaises(ValueError):
                pool.set_workers(4)
        finally:
            release.set()
            pool.shutdown()
        self.assertEqual([f.result() for f in futures], [7, 7, 7])

    def test_pool_cancel_releases_admission_waiters(self):
        cancel = threading.Event()
        pool = AdaptiveDecodePool(2, 1, cancel)
        started, release = threading.Event(), threading.Event()
        def task():
            started.set()
            release.wait(2)
            return 1
        first = pool.submit(task)
        self.assertTrue(started.wait(1))
        second = pool.submit(task)
        cancel.set()
        release.set()
        pool.shutdown(cancel_futures=True)
        self.assertEqual(first.result(), 1)
        with self.assertRaises(CancelledError):
            second.result()


if __name__ == "__main__":
    unittest.main()
