"""Use synchronization events to check bounded overlap and cancellation."""

from __future__ import annotations

from concurrent.futures import ALL_COMPLETED, CancelledError
import csv
from dataclasses import replace
import logging
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tarvideo import pipeline
from tarvideo.archive import FRAME_BYTES, PreparedClip, ResourceError
from tarvideo.encoder import EncoderConfig, EncoderError
from tarvideo.resources import Strategy


class PipelineTests(unittest.TestCase):
    def test_mixed_tools_or_profiles_are_rejected_before_creating_workers_or_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = SimpleNamespace(output=root)
            base = EncoderConfig(encoder='hevc-nvenc', ffmpeg='/bundle/bin/ffmpeg',
                                 ffmpeg_profile='modern')
            for other in (replace(base, ffmpeg_profile='nvenc11'),
                          replace(base, ffmpeg='/bundle/bin/nvenc11/ffmpeg'),
                          replace(base, encoder='av1-nvenc')):
                with self.subTest(other=other), self.assertRaisesRegex(EncoderError, '統一'):
                    pipeline.run_pipeline([], args, [base, other], None, {}, logging.getLogger('test'))
                self.assertEqual(list(root.iterdir()), [])

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="tarvideo-pipeline-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "output"
        self.output.mkdir()
        self.cache = self.root / "cache"
        self.cache.mkdir()
        self.args = SimpleNamespace(
            input=self.root, output=self.output, image_dir="camera/front", source_fps=10,
            sample_fps=1, output_fps=30, repeat=1, max_frames=36000, max_member_mib=256,
            max_pixels=100_000_000, font=None, font_size=14, workers=2, encoder_threads=1,
            temp_dir=self.cache, ffmpeg="ffmpeg",
            autotune="off",
        )
        self.strategy = Strategy(2, 1, 1, 64 * 1024 ** 2, 2 * 1024 ** 3,
                                 1024 ** 3, self.cache, 2, [], {})
        self.configs = [EncoderConfig(encoder="h264", quality=26, preset="veryfast", threads=1)]
        self.logger = logging.getLogger("tarvideo-pipeline-test")

    @staticmethod
    def prepare(paths, image_dir, cache_dir, **kwargs):
        cache_dir.mkdir(parents=True, exist_ok=True)
        result = []
        for index, path in enumerate(paths):
            cache_path = cache_dir / f"{index}.rgb"
            with cache_path.open("wb") as stream:
                stream.truncate(FRAME_BYTES)
            result.append(PreparedClip(path, cache_path, image_count=1, sample_count=1, valid_count=1))
        return result

    @staticmethod
    def prepare_samples(paths, image_dir, cache_dir, *, samples, **kwargs):
        cache_dir.mkdir(parents=True, exist_ok=True)
        clips = []
        for index, path in enumerate(paths):
            cache_path = cache_dir / f"{index}.rgb"
            with cache_path.open("wb") as stream:
                stream.truncate(samples * FRAME_BYTES)
            clips.append(PreparedClip(path, cache_path, image_count=samples * 10,
                                      sample_count=samples, valid_count=samples))
        return clips

    @staticmethod
    def concat(config, fragments, partial_path, log_path, **kwargs):
        partial_path.write_bytes(b"".join(Path(fragment).read_bytes() for fragment in fragments))

    @staticmethod
    def manifest(paths):
        return {"pages": [], "parts": [], "errors": [], "totals": {
            "archives": len(paths), "images": 0, "samples": 0, "valid_images": 0,
            "output_frames": 0, "error_clips": 0,
        }}

    def run_in_thread(self, paths, manifest, failures):
        def run():
            try:
                pipeline.run_pipeline(paths, self.args, self.configs, self.strategy,
                                      manifest, self.logger, lambda: None)
            except BaseException as exc:
                failures.append(exc)
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread

    def renderer(self):
        renderer = Mock(font_path="fixture-font", warnings=[])
        renderer.base_frame.side_effect = lambda clips: clips[0][0]
        return renderer

    def test_playback_duration_trims_partial_samples_and_avoids_float_boundary_errors(self):
        cases = (
            (0, 10, 1, 15, 0),
            (1, 10, 1, 15, 2),
            (10, 10, 1, 15, 15),
            (11, 10, 1, 15, 17),
            (30, 10, 1, 15, 45),
            (300, 10, 1, 15, 450),
            (700, 10, 1, 15, 1050),
            (701, 10, 1, 15, 1052),
            (710, 10, 1, 15, 1065),
            (7, 10, 0.1, 100, 7),
            (1, 3, 0.1, 30, 1),
            (3, 29.97, 1, 15, 2),
            (1001, 29.97, 1, 15, 502),
        )
        for images, source_fps, sample_fps, repeat, expected in cases:
            with self.subTest(images=images, source_fps=source_fps,
                              sample_fps=sample_fps, repeat=repeat):
                self.assertEqual(pipeline.playback_frames(images, source_fps, sample_fps, repeat),
                                 expected)

    def test_preparation_overlaps_encoding_but_third_page_waits_for_cache_slot(self):
        paths = [self.root / f"clip{index}.tar" for index in range(95)]
        manifest = self.manifest(paths)
        encoder_started = threading.Event()
        next_prepared = threading.Event()
        third_prepared = threading.Event()
        release_encoder = threading.Event()
        failures = []
        prepared = []
        pool_ids = []

        def prepare(page_paths, image_dir, cache_dir, **kwargs):
            index = len(prepared)
            prepared.append(list(page_paths))
            pool_ids.append(id(kwargs["decode_pool"]))
            clips = self.prepare(page_paths, image_dir, cache_dir, **kwargs)
            if index == 1:
                next_prepared.set()
            elif index == 2:
                third_prepared.set()
            return clips

        class Encoder:
            def __init__(self, config, partial_path, log_path):
                self.path = partial_path
                self.frames = 0
                self.path.write_bytes(b"chunk")

            def write(self, frame):
                if frame == 1:
                    encoder_started.set()
                    if not release_encoder.wait(5):
                        raise TimeoutError("test did not release the first encoder")
                self.frames += 1

            def finish(self):
                pass

            def abort(self):
                release_encoder.set()

        with patch("tarvideo.pipeline.prepare_page", side_effect=prepare), \
                patch("tarvideo.pipeline.Renderer", return_value=self.renderer()), \
                patch("tarvideo.pipeline.compose_frame", side_effect=lambda base, images: base), \
                patch("tarvideo.pipeline.FrameEncoder", Encoder), \
                patch("tarvideo.pipeline.concat_fragments", side_effect=self.concat):
            thread = self.run_in_thread(paths, manifest, failures)
            try:
                self.assertTrue(encoder_started.wait(3), "first page never reached encoding")
                self.assertTrue(next_prepared.wait(3), "next page did not prepare during encoding")
                self.assertFalse(third_prepared.wait(0.15), "more than two page caches were admitted")
            finally:
                release_encoder.set()
                thread.join(5)
        self.assertFalse(thread.is_alive(), "pipeline did not finish after releasing encoding")
        self.assertEqual(failures, [])
        self.assertTrue(third_prepared.is_set())
        self.assertEqual([len(page) for page in prepared], [47, 47, 1])
        self.assertEqual(len(set(pool_ids)), 1, "all pages must share one JPEG decoder pool")
        self.assertEqual(manifest["totals"]["output_frames"], 3)
        self.assertEqual(manifest["scheduler"]["peak_active_page_leases"], 2,
                         "completed page leases accumulated beyond the bounded cache window")
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_encoder_failure_cancels_preparation_and_joins_workers(self):
        paths = [self.root / f"clip{index}.tar" for index in range(48)]
        manifest = self.manifest(paths)
        preparation_waiting = threading.Event()
        preparation_cancelled = threading.Event()
        failures = []
        calls = []

        def prepare(page_paths, image_dir, cache_dir, **kwargs):
            calls.append(page_paths)
            if len(calls) == 2:
                preparation_waiting.set()
                if not kwargs["cancel"].wait(5):
                    raise TimeoutError("encoder failure never cancelled next-page preparation")
                preparation_cancelled.set()
                raise CancelledError("next-page preparation cancelled")
            return self.prepare(page_paths, image_dir, cache_dir, **kwargs)

        class Encoder:
            def __init__(self, config, partial_path, log_path):
                self.frames = 0

            def write(self, frame):
                if not preparation_waiting.wait(3):
                    raise TimeoutError("next-page preparation was not started")
                raise EncoderError("injected encoder failure")

            def finish(self):
                pass

            def abort(self):
                pass

        with patch("tarvideo.pipeline.prepare_page", side_effect=prepare), \
                patch("tarvideo.pipeline.Renderer", return_value=self.renderer()), \
                patch("tarvideo.pipeline.compose_frame", side_effect=lambda base, images: base), \
                patch("tarvideo.pipeline.FrameEncoder", Encoder), \
                patch("tarvideo.pipeline.concat_fragments", side_effect=self.concat):
            thread = self.run_in_thread(paths, manifest, failures)
            thread.join(7)
        self.assertFalse(thread.is_alive(), "pipeline left a worker blocked after cancellation")
        self.assertTrue(preparation_cancelled.is_set())
        self.assertEqual(len(failures), 1)
        self.assertIn("injected encoder failure", str(failures[0]))
        self.assertEqual(list(self.cache.iterdir()), [])
        self.assertFalse(list(self.output.glob("overview_*.mp4")))

    def test_worker_timeout_is_reported_instead_of_retried_forever(self):
        paths = [self.root / "clip.tar"]
        manifest = self.manifest(paths)
        failures = []
        with patch("tarvideo.pipeline.prepare_page", side_effect=TimeoutError("injected reader timeout")):
            thread = self.run_in_thread(paths, manifest, failures)
            thread.join(3)
        self.assertFalse(thread.is_alive(), "a completed worker's TimeoutError was retried forever")
        self.assertEqual(len(failures), 1)
        self.assertIsInstance(failures[0], TimeoutError)
        self.assertIn("injected reader timeout", str(failures[0]))
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_two_encoder_actors_concat_in_input_order_when_second_page_finishes_first(self):
        paths = [self.root / f"clip{index}.tar" for index in range(48)]
        manifest = self.manifest(paths)
        self.strategy = replace(self.strategy, encoder_workers=2, max_cached_pages=3)
        self.configs = [self.configs[0], replace(self.configs[0])]
        later_finished = threading.Event()
        completion_order = []
        concatenation_order = []
        failures = []

        class Encoder:
            def __init__(self, config, partial_path, log_path):
                self.path = partial_path
                self.frames = 0
                self.page_tile = None

            def write(self, frame):
                self.page_tile = frame
                if frame == 1 and not later_finished.wait(5):
                    raise TimeoutError("second encoder actor never finished its page")
                self.frames += 1

            def finish(self):
                self.path.write_text(str(self.page_tile), encoding="ascii")
                completion_order.append(self.page_tile)
                if self.page_tile == 48:
                    later_finished.set()

            def abort(self):
                pass

        def concat(config, fragments, partial_path, log_path, **kwargs):
            content = [Path(fragment).read_text(encoding="ascii") for fragment in fragments]
            concatenation_order.append(content)
            partial_path.write_text("|".join(content), encoding="ascii")

        with patch("tarvideo.pipeline.prepare_page", side_effect=self.prepare), \
                patch("tarvideo.pipeline.Renderer", return_value=self.renderer()), \
                patch("tarvideo.pipeline.compose_frame", side_effect=lambda base, images: base), \
                patch("tarvideo.pipeline.FrameEncoder", Encoder), \
                patch("tarvideo.pipeline.concat_fragments", side_effect=concat):
            thread = self.run_in_thread(paths, manifest, failures)
            thread.join(7)
        self.assertFalse(thread.is_alive(), "two encoder actors deadlocked")
        self.assertEqual(failures, [])
        self.assertEqual(completion_order, [48, 1])
        self.assertEqual(concatenation_order, [["1", "48"]])
        self.assertEqual((self.output / "overview_0001.mp4").read_text(encoding="ascii"), "1|48")
        self.assertEqual(manifest["totals"]["output_frames"], 2)
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_one_long_page_uses_two_actors_and_retains_cache_until_all_chunks_finish(self):
        paths = [self.root / "long.tar"]
        manifest = self.manifest(paths)
        self.strategy = replace(self.strategy, encoder_workers=2, max_cached_pages=3)
        self.strategy.chunk_frames = 2
        self.configs = [self.configs[0], replace(self.configs[0])]
        first_started = threading.Event()
        second_finished = threading.Event()
        release_first = threading.Event()
        mux_started = threading.Event()
        failures, cached_paths, finished, concatenated = [], [], [], []

        def prepare(page_paths, image_dir, cache_dir, **kwargs):
            clips = self.prepare_samples(page_paths, image_dir, cache_dir, samples=4, **kwargs)
            cached_paths.extend(clip.cache_path for clip in clips)
            return clips

        class Encoder:
            def __init__(self, config, partial_path, log_path):
                self.path = partial_path
                self.number = int(partial_path.stem.rsplit("_", 1)[-1])
                self.frames = 0

            def write(self, frame):
                if self.number == 1:
                    first_started.set()
                    if not release_first.wait(5):
                        raise TimeoutError("test never released the first chunk")
                elif not first_started.wait(3):
                    raise TimeoutError("first chunk never started")
                self.frames += 1

            def finish(self):
                self.path.write_text(str(self.number), encoding="ascii")
                finished.append(self.number)
                if self.number == 2:
                    second_finished.set()

            def abort(self):
                pass

        def concat(config, fragments, partial_path, log_path, **kwargs):
            mux_started.set()
            content = [Path(fragment).read_text(encoding="ascii") for fragment in fragments]
            concatenated.append(content)
            partial_path.write_text("|".join(content), encoding="ascii")

        with patch("tarvideo.pipeline.prepare_page", side_effect=prepare), \
                patch("tarvideo.pipeline.Renderer", return_value=self.renderer()), \
                patch("tarvideo.pipeline.compose_frame", side_effect=lambda base, images: base), \
                patch("tarvideo.pipeline.FrameEncoder", Encoder), \
                patch("tarvideo.pipeline.concat_fragments", side_effect=concat):
            thread = self.run_in_thread(paths, manifest, failures)
            try:
                self.assertTrue(first_started.wait(3))
                self.assertTrue(second_finished.wait(3), "one page was not shared by two encoder actors")
                self.assertTrue(cached_paths)
                self.assertTrue(all(path.exists() for path in cached_paths),
                                "RGB cache was removed while the first chunk still read it")
                self.assertFalse(mux_started.is_set(), "mux started with an unfinished chunk")
            finally:
                release_first.set()
                thread.join(7)
        self.assertFalse(thread.is_alive())
        self.assertEqual(failures, [])
        self.assertEqual(finished, [2, 1])
        self.assertEqual(concatenated, [["1", "2"]])
        self.assertGreaterEqual(manifest["scheduler"]["peak_temporary_video_bytes"], 5,
                                "completed chunk bytes and the actual mux copy must be recorded before cleanup")
        self.assertEqual(manifest["totals"]["output_frames"], 4)
        self.assertEqual(len(manifest["pages"][0]["clips"][0]["intervals"]), 1,
                         "internal chunk boundaries must not duplicate public seek intervals")
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_slow_mux_does_not_block_dispatch_of_the_next_encode_chunk(self):
        paths = [self.root / "long.tar"]
        manifest = self.manifest(paths)
        self.args.max_frames = 2
        self.strategy.chunk_frames = 2
        self.strategy.max_mux_pending = 4
        mux_started = threading.Event()
        next_chunk_finished = threading.Event()
        release_mux = threading.Event()
        failures = []

        class Encoder:
            def __init__(self, config, partial_path, log_path):
                self.path = partial_path
                self.number = int(partial_path.stem.rsplit("_", 1)[-1])
                self.frames = 0

            def write(self, frame):
                if self.number == 2 and not mux_started.wait(3):
                    raise TimeoutError("first part did not enter mux")
                self.frames += 1

            def finish(self):
                self.path.write_bytes(b"chunk")
                if self.number == 2:
                    next_chunk_finished.set()

            def abort(self):
                pass

        def concat(config, fragments, partial_path, log_path, **kwargs):
            if partial_path.name.startswith("overview_0001."):
                mux_started.set()
                if not release_mux.wait(5):
                    raise TimeoutError("test did not release the first mux")
            self.concat(config, fragments, partial_path, log_path, **kwargs)

        with patch("tarvideo.pipeline.prepare_page", side_effect=lambda *a, **k: self.prepare_samples(*a, samples=4, **k)), \
                patch("tarvideo.pipeline.Renderer", return_value=self.renderer()), \
                patch("tarvideo.pipeline.compose_frame", side_effect=lambda base, images: base), \
                patch("tarvideo.pipeline.FrameEncoder", Encoder), \
                patch("tarvideo.pipeline.concat_fragments", side_effect=concat):
            thread = self.run_in_thread(paths, manifest, failures)
            try:
                self.assertTrue(mux_started.wait(3))
                self.assertTrue(next_chunk_finished.wait(3), "slow mux blocked new encode dispatch")
            finally:
                release_mux.set()
                thread.join(7)
        self.assertFalse(thread.is_alive())
        self.assertEqual(failures, [])
        self.assertEqual([part["frames"] for part in manifest["parts"]], [2, 2])
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_encoder_failure_cancels_an_in_progress_mux_and_releases_cache(self):
        paths = [self.root / "long.tar"]
        manifest = self.manifest(paths)
        self.args.max_frames = 2
        self.strategy.chunk_frames = 2
        mux_started = threading.Event()
        mux_cancelled = threading.Event()
        failures = []

        class Encoder:
            def __init__(self, config, partial_path, log_path):
                self.path = partial_path
                self.number = int(partial_path.stem.rsplit("_", 1)[-1])
                self.frames = 0

            def write(self, frame):
                if self.number == 2:
                    if not mux_started.wait(3):
                        raise TimeoutError("mux did not start before encoder failure")
                    raise EncoderError("injected encode failure during mux")
                self.frames += 1

            def finish(self):
                self.path.write_bytes(b"chunk")

            def abort(self):
                pass

        def concat(config, fragments, partial_path, log_path, cancel=None, **kwargs):
            if cancel is None:
                raise AssertionError("mux must receive its cancellation event")
            mux_started.set()
            if not cancel.wait(5):
                raise TimeoutError("encoder failure never cancelled the active mux")
            mux_cancelled.set()
            raise CancelledError("mux cancelled")

        with patch("tarvideo.pipeline.prepare_page", side_effect=lambda *a, **k: self.prepare_samples(*a, samples=4, **k)), \
                patch("tarvideo.pipeline.Renderer", return_value=self.renderer()), \
                patch("tarvideo.pipeline.compose_frame", side_effect=lambda base, images: base), \
                patch("tarvideo.pipeline.FrameEncoder", Encoder), \
                patch("tarvideo.pipeline.concat_fragments", side_effect=concat):
            thread = self.run_in_thread(paths, manifest, failures)
            thread.join(7)
        self.assertFalse(thread.is_alive(), "pipeline waited forever for a cancelled mux")
        self.assertTrue(mux_cancelled.is_set())
        self.assertEqual(len(failures), 1)
        self.assertIn("injected encode failure during mux", str(failures[0]))
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_part_larger_than_mux_input_plus_output_budget_fails_without_waiting(self):
        paths = [self.root / "clip.tar"]
        manifest = self.manifest(paths)
        self.strategy.mux_budget_bytes = 3
        self.strategy.chunk_frames = 1
        failures = []

        class Encoder:
            def __init__(self, config, partial_path, log_path):
                self.path = partial_path
                self.frames = 0

            def write(self, frame):
                self.frames += 1

            def finish(self):
                # Two input bytes plus two final-output bytes cannot fit in 3.
                self.path.write_bytes(b"xx")

            def abort(self):
                pass

        with patch("tarvideo.pipeline.prepare_page", side_effect=self.prepare), \
                patch("tarvideo.pipeline.Renderer", return_value=self.renderer()), \
                patch("tarvideo.pipeline.compose_frame", side_effect=lambda base, images: base), \
                patch("tarvideo.pipeline.FrameEncoder", Encoder), \
                patch("tarvideo.pipeline.concat_fragments") as concat:
            thread = self.run_in_thread(paths, manifest, failures)
            thread.join(3)
        self.assertFalse(thread.is_alive(), "impossible mux budget left the pipeline waiting forever")
        self.assertEqual(len(failures), 1)
        self.assertIsInstance(failures[0], ResourceError)
        concat.assert_not_called()
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_one_page_larger_than_total_rgb_budget_is_rejected_instead_of_waited_for(self):
        paths = [self.root / "clip.tar"]
        manifest = self.manifest(paths)
        self.strategy.cache_budget_bytes = FRAME_BYTES // 2
        failures = []
        with patch("tarvideo.pipeline.prepare_page", side_effect=self.prepare), \
                patch("tarvideo.pipeline.Renderer", return_value=self.renderer()), \
                patch("tarvideo.pipeline.FrameEncoder") as encoder:
            thread = self.run_in_thread(paths, manifest, failures)
            thread.join(3)
        self.assertFalse(thread.is_alive(), "impossible RGB page budget left the pipeline waiting forever")
        self.assertEqual(len(failures), 1)
        self.assertIsInstance(failures[0], ResourceError)
        encoder.assert_not_called()
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_completed_unqueued_part_is_recovered_when_next_actor_fails_in_the_same_poll(self):
        paths = [self.root / "long.tar"]
        manifest = self.manifest(paths)
        self.args.max_frames = 2
        self.strategy = replace(self.strategy, encoder_workers=2, max_cached_pages=3)
        self.strategy.chunk_frames = 2
        self.configs = [self.configs[0], replace(self.configs[0])]
        original_error = EncoderError("injected second-part error before mux admission")
        worker_failed = threading.Event()
        failures, recovery_calls = [], []
        original_wait = pipeline.wait

        def wait_for_both(futures, **kwargs):
            # Both actors finish before the next pump: collect_encodes then sees
            # part one's complete chunk and part two's exception in one pass.
            if len(futures) == 2:
                return original_wait(futures, timeout=3, return_when=ALL_COMPLETED)
            return original_wait(futures, **kwargs)

        class Encoder:
            def __init__(self, config, partial_path, log_path):
                self.path = partial_path
                self.number = int(partial_path.stem.rsplit("_", 1)[-1])
                self.frames = 0

            def write(self, frame):
                if self.number == 2:
                    worker_failed.set()
                    raise original_error
                self.frames += 1

            def finish(self):
                self.path.write_bytes(b"completed first part")

            def abort(self):
                pass

        def concat(config, fragments, partial_path, log_path, cancel=None, **kwargs):
            self.assertTrue(worker_failed.is_set(), "part one unexpectedly muxed before the failure")
            self.assertIsNotNone(cancel)
            self.assertFalse(cancel.is_set(), "recovery reused the cancelled regular mux event")
            recovery_calls.append(partial_path.name)
            self.concat(config, fragments, partial_path, log_path, **kwargs)

        with patch("tarvideo.pipeline.prepare_page", side_effect=lambda *a, **k: self.prepare_samples(*a, samples=4, **k)), \
                patch("tarvideo.pipeline.Renderer", return_value=self.renderer()), \
                patch("tarvideo.pipeline.compose_frame", side_effect=lambda base, images: base), \
                patch("tarvideo.pipeline.FrameEncoder", Encoder), \
                patch("tarvideo.pipeline.concat_fragments", side_effect=concat), \
                patch("tarvideo.pipeline.wait", side_effect=wait_for_both):
            thread = self.run_in_thread(paths, manifest, failures)
            thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(failures, [original_error])
        self.assertEqual(recovery_calls, ["overview_0001.partial.mp4"])
        self.assertEqual((self.output / "overview_0001.mp4").read_bytes(), b"completed first part")
        self.assertFalse((self.output / "overview_0002.mp4").exists())
        self.assertEqual([part["status"] for part in manifest["parts"]], ["complete", "failed"])
        self.assertEqual(manifest["totals"]["output_frames"], 2)
        self.assertEqual([interval["file"] for interval in manifest["pages"][0]["clips"][0]["intervals"]],
                         ["overview_0001.mp4"])
        from tarvideo.cli import _save_csv
        _save_csv(self.output, manifest)
        with (self.output / "tiles.csv").open(encoding="utf-8-sig", newline="") as source:
            self.assertEqual([row["file"] for row in csv.DictReader(source)], ["overview_0001.mp4"])
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_runtime_feedback_uses_completed_output_work_after_all_page_chunks_finish(self):
        paths = [self.root / "long.tar"]
        manifest = self.manifest(paths)
        self.args.repeat = 3
        self.args.workers = None
        self.strategy.dynamic_workers = True
        self.strategy.max_decode_workers = 2
        self.strategy.chunk_frames = 6
        pool = Mock(_max_workers=2, configuration=(2, 0))
        controller = Mock(workers=2)
        encoder_started = threading.Event()
        release_encoder = threading.Event()
        feedback_received = threading.Event()
        failures, finished_chunks, observations = [], [], []

        def observe(metrics):
            self.assertEqual(finished_chunks, [1, 2], "feedback arrived before every page chunk finished")
            observations.append(metrics)
            feedback_received.set()
            return None
        controller.observe.side_effect = observe

        class Encoder:
            def __init__(self, config, partial_path, log_path):
                self.path = partial_path
                self.number = int(partial_path.stem.rsplit("_", 1)[-1])
                self.frames = 0

            def write(self, frame):
                encoder_started.set()
                if not release_encoder.wait(5):
                    raise TimeoutError("test never released output encoding")
                self.frames += 1

            def finish(self):
                self.path.write_bytes(b"chunk")
                finished_chunks.append(self.number)

            def abort(self):
                pass

        with patch("tarvideo.pipeline.prepare_page", side_effect=lambda *a, **k: self.prepare_samples(*a, samples=4, **k)), \
                patch("tarvideo.pipeline.Renderer", return_value=self.renderer()), \
                patch("tarvideo.pipeline.compose_frame", side_effect=lambda base, images: base), \
                patch("tarvideo.pipeline.FrameEncoder", Encoder), \
                patch("tarvideo.pipeline.concat_fragments", side_effect=self.concat), \
                patch("tarvideo.tuning.AdaptiveDecodePool", return_value=pool), \
                patch("tarvideo.tuning.RuntimeController", return_value=controller):
            thread = self.run_in_thread(paths, manifest, failures)
            try:
                self.assertTrue(encoder_started.wait(3))
                self.assertFalse(feedback_received.wait(0.15), "preparation alone triggered resource feedback")
            finally:
                release_encoder.set()
                thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(failures, [])
        self.assertEqual(len(observations), 1)
        metric = observations[0]
        self.assertEqual(metric["samples"], 12, "feedback normalized by JPEG count instead of output frames")
        self.assertEqual(metric["objective_units"], "output_frames")
        self.assertGreaterEqual(metric["objective_seconds"], metric["prepare_seconds"] + 0.1)
        self.assertEqual(manifest["pages"][0]["objective_seconds"], metric["objective_seconds"])
        self.assertEqual(manifest["totals"]["output_frames"], 12)
        pool.set_workers.assert_not_called()
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_runtime_feedback_skips_pages_with_mixed_or_outdated_worker_counts(self):
        for change in ("during_prepare", "before_completion"):
            with self.subTest(change=change):
                self.output = self.root / f"output_{change}"
                self.output.mkdir()
                self.args.output = self.output
                self.args.workers = None
                self.strategy.dynamic_workers = True
                self.strategy.max_decode_workers = 2
                pool = Mock(_max_workers=2, configuration=(2, 0))
                controller = Mock(workers=2)
                paths = [self.root / "clip.tar"]
                manifest = self.manifest(paths)
                failures = []

                def prepare(*args, **kwargs):
                    clips = self.prepare(*args, **kwargs)
                    if change == "during_prepare":
                        pool._max_workers = 1
                        pool.configuration = (1, 1)
                    return clips

                def encode(clips, records, segments, *args):
                    if change == "before_completion":
                        controller.workers = 1
                    for segment in segments:
                        segment.path.write_bytes(b"chunk")
                        segment.submitted = segment.frames
                        segment.status = "complete"
                    return 0.01

                with patch("tarvideo.pipeline.prepare_page", side_effect=prepare), \
                        patch("tarvideo.pipeline._encode_page", side_effect=encode), \
                        patch("tarvideo.pipeline.concat_fragments", side_effect=self.concat), \
                        patch("tarvideo.tuning.AdaptiveDecodePool", return_value=pool), \
                        patch("tarvideo.tuning.RuntimeController", return_value=controller):
                    thread = self.run_in_thread(paths, manifest, failures)
                    thread.join(3)
                self.assertFalse(thread.is_alive())
                self.assertEqual(failures, [])
                controller.observe.assert_not_called()
                self.assertEqual(manifest["totals"]["output_frames"], 1)
                self.assertEqual(list(self.cache.iterdir()), [])

    def test_runtime_feedback_rejects_generation_changes_even_when_worker_count_matches(self):
        for change in ("during_prepare", "before_completion", "round_trip"):
            with self.subTest(change=change):
                self.output = self.root / f"output_generation_{change}"
                self.output.mkdir()
                self.args.output = self.output
                self.args.workers = None
                self.strategy.dynamic_workers = True
                self.strategy.max_decode_workers = 2
                pool = Mock(_max_workers=2, configuration=(2, 0))
                controller = Mock(workers=2)
                paths = [self.root / "clip.tar"]
                manifest = self.manifest(paths)
                failures = []

                def prepare(*args, **kwargs):
                    clips = self.prepare(*args, **kwargs)
                    if change == "during_prepare":
                        pool.configuration = (2, 1)
                    elif change == "round_trip":
                        pool._max_workers = 1
                        pool.configuration = (1, 1)
                        pool._max_workers = 2
                        pool.configuration = (2, 2)
                    return clips

                def encode(clips, records, segments, *args):
                    if change == "before_completion":
                        pool.configuration = (2, 1)
                    for segment in segments:
                        segment.path.write_bytes(b"chunk")
                        segment.submitted = segment.frames
                        segment.status = "complete"
                    return 0.01

                with patch("tarvideo.pipeline.prepare_page", side_effect=prepare), \
                        patch("tarvideo.pipeline._encode_page", side_effect=encode), \
                        patch("tarvideo.pipeline.concat_fragments", side_effect=self.concat), \
                        patch("tarvideo.tuning.AdaptiveDecodePool", return_value=pool), \
                        patch("tarvideo.tuning.RuntimeController", return_value=controller):
                    thread = self.run_in_thread(paths, manifest, failures)
                    thread.join(3)
                self.assertFalse(thread.is_alive())
                self.assertEqual(failures, [])
                self.assertEqual(pool.configuration[0], 2)
                controller.observe.assert_not_called()
                self.assertEqual(manifest["totals"]["output_frames"], 1)
                self.assertEqual(list(self.cache.iterdir()), [])

    def test_runtime_feedback_distinguishes_remaining_pages_from_eligible_unstarted_pages(self):
        paths = [self.root / f"clip{index}.tar" for index in range(95)]
        manifest = self.manifest(paths)
        self.args.workers = None
        self.strategy.dynamic_workers = True
        self.strategy.max_decode_workers = 2
        pool = Mock(_max_workers=2, configuration=(2, 0))
        controller = Mock(workers=2)
        first_encoding = threading.Event()
        second_prepared = threading.Event()
        release_first = threading.Event()
        observations, failures = [], []
        prepare_calls = []

        def prepare(*args, **kwargs):
            clips = self.prepare(*args, **kwargs)
            prepare_calls.append(clips)
            if len(prepare_calls) == 2:
                second_prepared.set()
            return clips

        def observe(metrics):
            observations.append(dict(metrics))
            return None
        controller.observe.side_effect = observe

        class Encoder:
            def __init__(self, config, partial_path, log_path):
                self.path = partial_path
                self.frames = 0

            def write(self, frame):
                if frame == 1:
                    first_encoding.set()
                    if not release_first.wait(5):
                        raise TimeoutError("test never released the first page")
                self.frames += 1

            def finish(self):
                self.path.write_bytes(b"chunk")

            def abort(self):
                pass

        with patch("tarvideo.pipeline.prepare_page", side_effect=prepare), \
                patch("tarvideo.pipeline.Renderer", return_value=self.renderer()), \
                patch("tarvideo.pipeline.compose_frame", side_effect=lambda base, images: base), \
                patch("tarvideo.pipeline.FrameEncoder", Encoder), \
                patch("tarvideo.pipeline.concat_fragments", side_effect=self.concat), \
                patch("tarvideo.tuning.AdaptiveDecodePool", return_value=pool), \
                patch("tarvideo.tuning.RuntimeController", return_value=controller):
            thread = self.run_in_thread(paths, manifest, failures)
            try:
                self.assertTrue(first_encoding.wait(3))
                self.assertTrue(second_prepared.wait(3), "second page was not prefetched")
            finally:
                release_first.set()
                thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(failures, [])
        self.assertEqual(len(observations), 3)
        self.assertEqual([item["remaining_pages"] for item in observations], [2, 1, 0])
        self.assertEqual(observations[0]["eligible_remaining_pages"], 1,
                         "already-prefetched page was counted as a future tuning candidate")
        self.assertEqual(observations[-1]["eligible_remaining_pages"], 0)
        for metrics in observations:
            self.assertGreaterEqual(metrics["eligible_remaining_pages"], 0)
            self.assertLessEqual(metrics["eligible_remaining_pages"], metrics["remaining_pages"])
        self.assertEqual(manifest["totals"]["output_frames"], 3)
        self.assertEqual(list(self.cache.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
