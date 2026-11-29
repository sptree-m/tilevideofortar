import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from tarvideo.encoder import (
    EncoderConfig, EncoderError, FrameEncoder, _output_options, _rate, _resolved, select_encoder,
    select_encoders, concat_fragments, benchmark_encoders, EncoderCancelledError, _run_cancellable,
    select_encoder_groups, EncoderSelectionError, EncoderProbeTimeout, _verify_encoder_group, _probe_pixels,
)
from tarvideo.bundled import FFmpegProfile


class EncoderTests(unittest.TestCase):
    def test_profiles_keep_rate_and_color_constraints(self):
        for encoder in ("av1-nvenc", "hevc-nvenc", "svt-av1", "h264"):
            config = _resolved(EncoderConfig(gpu=2), encoder)
            options = _output_options(config)
            self.assertEqual(options[options.index("-maxrate") + 1], "6M")
            self.assertEqual(options[options.index("-bufsize") + 1], "12M")
            self.assertEqual(options[options.index("-g") + 1], "60")
            self.assertIn("+faststart", options)
            self.assertEqual(options[options.index("-video_track_timescale") + 1], "30000")
            self.assertTrue(any(item.startswith("scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p,") for item in options))
            if encoder.endswith("-nvenc"):
                self.assertEqual(options[options.index("-gpu") + 1], "2")
            if encoder == "hevc-nvenc":
                self.assertEqual(config.quality, 30)
                self.assertIn("hvc1", options)
        svt = _output_options(_resolved(EncoderConfig(threads=3), "svt-av1"))
        self.assertTrue(any(item.startswith("lp=3:") for item in svt))

    def test_rate_validation(self):
        self.assertEqual(_rate("6M"), 6000000)
        self.assertEqual(_rate("1.5k"), 1500)
        for value in ("0", "-1", "nan", "1M:evil", "1e6", "", "1 M"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _rate(value)

    def test_auto_requires_successful_probe_and_falls_back(self):
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp)
            with patch("tarvideo.encoder.shutil.which", return_value="/usr/bin/ffmpeg"), \
                    patch("tarvideo.encoder.subprocess.run", return_value=Mock(returncode=0)), \
                    patch("tarvideo.encoder._probe", side_effect=[EncoderError("no AV1 GPU"), EncoderError("no HEVC GPU"), None]) as probe:
                result = select_encoder(EncoderConfig(maxrate="3M"), destination)
            self.assertEqual(result.encoder, "svt-av1")
            self.assertEqual(result.quality, 34)
            self.assertEqual(result.preset, "10")
            self.assertEqual(result.bitrate, "3000000")
            self.assertEqual([call.args[0].encoder for call in probe.call_args_list], ["av1-nvenc", "hevc-nvenc", "svt-av1"])

    def test_two_ampere_gpus_choose_matching_hevc_encoders(self):
        def probe_config(config, directory):
            if config.encoder == "av1-nvenc":
                raise EncoderError("Ampere has no AV1 encoder")
        with tempfile.TemporaryDirectory() as temp:
            with patch("tarvideo.encoder.shutil.which", return_value="/usr/bin/ffmpeg"), \
                    patch("tarvideo.encoder.subprocess.run", return_value=Mock(returncode=0)), \
                    patch("tarvideo.encoder._probe", side_effect=probe_config) as probe:
                results = select_encoders(EncoderConfig(), Path(temp), [0, 1, 0])
        self.assertEqual([(item.encoder, item.gpu, item.quality) for item in results], [
            ("hevc-nvenc", 0, 30), ("hevc-nvenc", 1, 30),
        ])
        self.assertEqual([(call.args[0].encoder, call.args[0].gpu) for call in probe.call_args_list], [
            ("av1-nvenc", 0), ("av1-nvenc", 1), ("hevc-nvenc", 0), ("hevc-nvenc", 1),
        ])

    def test_one_failed_gpu_does_not_disable_working_second_gpu(self):
        def probe_config(config, directory):
            if config.gpu == 0:
                raise EncoderError("GPU0 unavailable")
        with tempfile.TemporaryDirectory() as temp:
            with patch("tarvideo.encoder.shutil.which", return_value="/usr/bin/ffmpeg"), \
                    patch("tarvideo.encoder.subprocess.run", return_value=Mock(returncode=0)), \
                    patch("tarvideo.encoder._probe", side_effect=probe_config):
                results = select_encoders(EncoderConfig(), Path(temp), [0, 1])
        self.assertEqual([(item.encoder, item.gpu) for item in results], [("av1-nvenc", 1)])

    def test_cpu_codec_uses_one_config_regardless_of_gpu_count(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch("tarvideo.encoder.shutil.which", return_value="/usr/bin/ffmpeg"), \
                    patch("tarvideo.encoder.subprocess.run", return_value=Mock(returncode=0)), \
                    patch("tarvideo.encoder._probe") as probe:
                results = select_encoders(EncoderConfig(encoder="svt-av1"), Path(temp), [0, 1])
        self.assertEqual(len(results), 1)
        self.assertEqual(probe.call_count, 1)

    def test_explicit_failure_does_not_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch("tarvideo.encoder.shutil.which", return_value="/usr/bin/ffmpeg"), \
                    patch("tarvideo.encoder.subprocess.run", return_value=Mock(returncode=0)), \
                    patch("tarvideo.encoder._probe", side_effect=EncoderError("no GPU")) as probe:
                with self.assertRaises(EncoderError):
                    select_encoder(EncoderConfig(encoder="av1-nvenc"), Path(temp))
            self.assertEqual(probe.call_count, 1)

    def test_raw_writer_handles_short_writes_and_no_full_frame_copy(self):
        frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as temp:
            process = Mock()
            process.stdin.write.side_effect = lambda data: min(10000000, len(data))
            process.wait.return_value = 0
            with patch("tarvideo.encoder.subprocess.Popen", return_value=process):
                encoder = FrameEncoder(_resolved(EncoderConfig(), "h264"), Path(temp) / "out.mp4", Path(temp) / "ffmpeg.log")
                encoder.write(frame)
                self.assertEqual(encoder.frames, 1)
                self.assertEqual(process.stdin.write.call_count, 3)
                self.assertTrue(all(isinstance(call.args[0], memoryview) for call in process.stdin.write.call_args_list))
                encoder.finish()
                process.stdin.close.assert_called_once()

    def test_broken_pipe_stops_process(self):
        with tempfile.TemporaryDirectory() as temp:
            process = Mock()
            process.poll.return_value = None
            process.stdin.write.side_effect = BrokenPipeError()
            with patch("tarvideo.encoder.subprocess.Popen", return_value=process):
                encoder = FrameEncoder(_resolved(EncoderConfig(), "h264"), Path(temp) / "out.mp4", Path(temp) / "ffmpeg.log")
                with self.assertRaises(EncoderError):
                    encoder.write(np.zeros((2160, 3840, 3), dtype=np.uint8))
            process.terminate.assert_called_once()

    def test_concat_rejects_signature_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            first, second = directory / "one.mp4", directory / "two.mp4"
            first.write_bytes(b"first")
            second.write_bytes(b"second")
            from tarvideo.encoder import _SIGNATURE_KEYS
            signature = dict.fromkeys(_SIGNATURE_KEYS, "same")
            different = dict(signature, extradata_hash="different")
            with patch("tarvideo.encoder._fragment_info", side_effect=[(signature, 2), (different, 3)]), \
                    patch("tarvideo.encoder._run_cancellable") as run:
                with self.assertRaisesRegex(EncoderError, "extradata_hash"):
                    concat_fragments(_resolved(EncoderConfig(), "h264"), [first, second], directory / "out.mp4", directory / "concat.log")
                run.assert_not_called()

    def test_concat_uses_maximum_reorder_delay_without_requiring_it_to_match(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            sources = [directory / "one.mp4", directory / "two.mp4"]
            for source in sources:
                source.write_bytes(b"nonempty")
            with patch("tarvideo.encoder._fragment_info", side_effect=[
                ({"has_b_frames": 0}, 1), ({"has_b_frames": 2}, 3),
            ]), patch("tarvideo.encoder._run_cancellable", return_value=0) as run:
                concat_fragments(_resolved(EncoderConfig(), "h264"), sources, directory / "out.mp4", directory / "concat.log")
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("-bsf:v") + 1], "setts=pts=PTS:dts=(N-2)*1000:duration=1000")

    def test_concat_escapes_paths_and_corrects_cumulative_rounding(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "日'本\\語\nname"
            directory.mkdir()
            sources = [directory / f"chunk'{index}\\.mp4" for index in range(3)]
            for source in sources:
                source.write_bytes(b"nonempty")
            captured = []
            def run_concat(command, **kwargs):
                listing = Path(command[command.index("-i") + 1])
                captured.append(listing.read_text(encoding="ascii"))
                for index, source in enumerate(sources):
                    self.assertEqual((listing.parent / f"fragment_{index:08d}.mp4").resolve(), source.resolve())
                return 0
            with patch("tarvideo.encoder._fragment_info", return_value=({}, 1)), \
                    patch("tarvideo.encoder._run_cancellable", side_effect=run_concat):
                concat_fragments(_resolved(EncoderConfig(), "h264"), sources, directory / "out.mp4", directory / "concat.log")
            self.assertEqual(captured[0].splitlines()[2::2], ["duration 0.033333", "duration 0.033334", "duration 0.033333"])
            self.assertFalse(list(directory.glob("tarvideo-concat-*")))

    def test_benchmark_two_gpus_two_sessions_uses_lazy_frames_and_measures_mux(self):
        barrier = threading.Barrier(4)
        writers = []
        frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
        class LazyFrames:
            calls = 0
            def __len__(self):
                return 30
            def __getitem__(self, index):
                self.calls += 1
                return frame
            def __iter__(self):
                raise AssertionError("benchmark must not materialize the frame sequence")
        class FakeEncoder:
            def __init__(self, config, path, log):
                self.frames = 0
                self.gpu = config.gpu
                Path(path).write_bytes(b"media")
                writers.append(self)
            def write(self, current):
                if self.frames == 0:
                    barrier.wait(timeout=2)
                self.frames += 1
            def finish(self):
                pass
            def abort(self):
                pass
        def mux(config, fragments, output, log, cancel=None):
            self.assertEqual(len(fragments), 2)
            Path(output).write_bytes(b"mux")
        with tempfile.TemporaryDirectory() as temp:
            sequence = LazyFrames()
            configs = [_resolved(EncoderConfig(gpu=index), "hevc-nvenc") for index in (0, 1)]
            with patch("tarvideo.encoder.FrameEncoder", FakeEncoder), patch("tarvideo.encoder.concat_fragments", side_effect=mux):
                report = benchmark_encoders(configs, sequence, 2, time.monotonic() + 3, Path(temp))
            self.assertTrue(report["success"])
            self.assertTrue(report["mux_success"])
            self.assertEqual(report["frames"], 96)
            self.assertEqual(sequence.calls, 96)
            self.assertEqual(sorted(writer.gpu for writer in writers), [0, 0, 1, 1])
            self.assertGreater(report["frames_per_second"], 0)
            self.assertFalse(list(Path(temp).rglob("*.mp4")))

    def test_benchmark_deadline_unblocks_all_sessions_and_excludes_incomplete_jobs(self):
        writers = []
        barrier = threading.Barrier(4)
        class BlockedEncoder:
            def __init__(self, config, path, log):
                self.frames = 0
                self.stopped = threading.Event()
                Path(path).write_bytes(b"partial")
                writers.append(self)
            def write(self, frame):
                barrier.wait(timeout=2)
                self.stopped.wait(timeout=2)
                raise BrokenPipeError("aborted")
            def finish(self):
                raise AssertionError("unfinished jobs must not be flushed")
            def abort(self):
                self.stopped.set()
        with tempfile.TemporaryDirectory() as temp:
            configs = [_resolved(EncoderConfig(gpu=index), "hevc-nvenc") for index in (0, 1)]
            with patch("tarvideo.encoder.FrameEncoder", BlockedEncoder):
                start = time.monotonic()
                report = benchmark_encoders(configs, [np.zeros((1, 1, 3), np.uint8)], 2, start + 0.2, Path(temp))
            self.assertLess(time.monotonic() - start, 1)
            self.assertEqual(len(writers), 4)
            self.assertTrue(all(writer.stopped.is_set() for writer in writers))
            self.assertFalse(report["success"])
            self.assertTrue(report["timed_out"])
            self.assertEqual(report["frames"], 0)
            self.assertEqual(report["frames_per_second"], 0)
            self.assertFalse(list(Path(temp).rglob("*.mp4")))

    def test_benchmark_deadline_stops_encoder_flush_and_does_not_count_submitted_frames(self):
        writers = []
        barrier = threading.Barrier(2)
        class FlushBlockedEncoder:
            def __init__(self, config, path, log):
                self.frames = 0
                self.stopped = threading.Event()
                Path(path).write_bytes(b"partial")
                writers.append(self)
            def write(self, frame):
                self.frames += 1
            def finish(self):
                barrier.wait(timeout=2)
                self.stopped.wait(timeout=2)
                raise EncoderError("encoder was stopped while flushing")
            def abort(self):
                self.stopped.set()
        with tempfile.TemporaryDirectory() as temp:
            configs = [_resolved(EncoderConfig(gpu=index), "hevc-nvenc") for index in (0, 1)]
            with patch("tarvideo.encoder.FrameEncoder", FlushBlockedEncoder):
                report = benchmark_encoders(configs, [np.zeros((1, 1, 3), np.uint8)], 1,
                                            time.monotonic() + 0.15, Path(temp))
            self.assertTrue(all(writer.stopped.is_set() for writer in writers))
            self.assertFalse(report["success"])
            self.assertTrue(report["timed_out"])
            self.assertEqual(report["frames"], 0)
            self.assertEqual(report["frames_per_second"], 0)
            self.assertEqual([job["submitted_frames"] for job in report["jobs"]], [24, 24])

    def test_external_cancel_stops_benchmark_without_waiting_for_distant_deadline(self):
        external = threading.Event()
        timer = threading.Timer(0.1, external.set)
        writers = []
        class BlockedEncoder:
            def __init__(self, config, path, log):
                self.frames = 0
                self.stopped = threading.Event()
                Path(path).write_bytes(b"partial")
                writers.append(self)
            def write(self, frame):
                self.stopped.wait(5)
                raise EncoderError("stopped")
            def finish(self):
                raise AssertionError("must not flush incomplete input")
            def abort(self):
                self.stopped.set()
        with tempfile.TemporaryDirectory() as temp:
            configs = [_resolved(EncoderConfig(gpu=index), "hevc-nvenc") for index in (0, 1)]
            timer.start()
            start = time.monotonic()
            try:
                with patch("tarvideo.encoder.FrameEncoder", BlockedEncoder):
                    report = benchmark_encoders(configs, [np.zeros((1, 1, 3), np.uint8)], 2,
                                                start + 30, Path(temp), external_cancel=external)
            finally:
                timer.join()
            self.assertLess(time.monotonic() - start, 1)
            self.assertEqual(len(writers), 4)
            self.assertTrue(all(writer.stopped.is_set() for writer in writers))
            self.assertTrue(report["cancelled"])
            self.assertFalse(report["timed_out"])
            self.assertFalse(report["success"])
            self.assertEqual(report["frames_per_second"], 0)
            self.assertFalse(list(Path(temp).rglob("*.mp4")))

    def test_cancellable_process_terminates_and_reaps_real_child(self):
        cancel = threading.Event()
        timer = threading.Timer(0.1, cancel.set)
        processes = []
        original = subprocess.Popen
        def spawn(*args, **kwargs):
            process = original(*args, **kwargs)
            processes.append(process)
            return process
        timer.start()
        try:
            with patch("tarvideo.encoder.subprocess.Popen", side_effect=spawn):
                with self.assertRaises(EncoderCancelledError):
                    _run_cancellable([sys.executable, "-c", "import time; time.sleep(60)"],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cancel=cancel)
        finally:
            timer.join()
        self.assertEqual(len(processes), 1)
        self.assertIsNotNone(processes[0].poll())

    def test_concat_cancel_during_signature_probe_reaps_child(self):
        cancel = threading.Event()
        timer = threading.Timer(0.1, cancel.set)
        processes = []
        original = subprocess.Popen
        def spawn(command, **kwargs):
            process = original([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)
            processes.append(process)
            return process
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.mp4"
            source.write_bytes(b"placeholder")
            timer.start()
            try:
                with patch("tarvideo.encoder.subprocess.Popen", side_effect=spawn):
                    with self.assertRaises(EncoderCancelledError):
                        concat_fragments(_resolved(EncoderConfig(), "h264"), [source], root / "out.mp4", root / "mux.log", cancel)
            finally:
                timer.join()
            self.assertTrue(processes)
            self.assertTrue(all(process.poll() is not None for process in processes))
            self.assertFalse((root / "out.mp4").exists())

    def test_concat_cancel_during_mux_reaps_child_and_removes_partial(self):
        cancel = threading.Event()
        timer = threading.Timer(0.15, cancel.set)
        processes = []
        original = subprocess.Popen
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, output = root / "source.mp4", root / "out.mp4"
            source.write_bytes(b"placeholder")
            def spawn(command, **kwargs):
                process = original([sys.executable, "-c", "import pathlib,sys,time; pathlib.Path(sys.argv[1]).write_bytes(b'partial'); time.sleep(60)", str(output)], **kwargs)
                processes.append(process)
                return process
            timer.start()
            try:
                with patch("tarvideo.encoder._fragment_info", return_value=({}, 1)), \
                        patch("tarvideo.encoder.subprocess.Popen", side_effect=spawn):
                    with self.assertRaises(EncoderCancelledError):
                        concat_fragments(_resolved(EncoderConfig(), "h264"), [source], output, root / "mux.log", cancel)
            finally:
                timer.join()
            self.assertTrue(processes)
            self.assertTrue(all(process.poll() is not None for process in processes))
            self.assertFalse(output.exists())
            self.assertFalse(list(root.glob("tarvideo-concat-*")))

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
    def test_real_benchmark_budget_stops_pipe_writer_and_reaps_ffmpeg(self):
        original = subprocess.Popen
        processes = []
        def spawn(*args, **kwargs):
            process = original(*args, **kwargs)
            processes.append(process)
            return process
        with tempfile.TemporaryDirectory() as temp:
            config = _resolved(EncoderConfig(threads=1), "h264")
            with patch("tarvideo.encoder.subprocess.Popen", side_effect=spawn):
                report = benchmark_encoders([config], [np.zeros((2160, 3840, 3), np.uint8)], 1,
                                            time.monotonic() + 0.03, Path(temp))
            self.assertFalse(report["success"])
            self.assertTrue(report["timed_out"])
            self.assertEqual(report["frames_per_second"], 0)
            self.assertTrue(all(process.poll() is not None for process in processes))
            self.assertFalse(list(Path(temp).rglob("*.mp4")))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/ffprobe required")
    def test_real_cpu_benchmark_encodes_4k_samples_and_cleans_artifacts(self):
        encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, check=True).stdout
        first = np.zeros((2160, 3840, 3), dtype=np.uint8)
        second = first.copy()
        second[:, :, 0] = 80
        for codec, library in (("h264", "libx264"), ("svt-av1", "libsvtav1")):
            if library not in encoders:
                continue
            with self.subTest(codec=codec), tempfile.TemporaryDirectory() as temp:
                report = benchmark_encoders([_resolved(EncoderConfig(threads=2), codec)], [first, second], 2,
                                            time.monotonic() + 12, Path(temp))
                self.assertTrue(report["success"], report)
                self.assertEqual(report["frames"], 24)
                self.assertEqual(report["sessions_per_gpu"], 1)
                self.assertGreater(report["frames_per_second"], 0)
                self.assertTrue(report["mux_success"], report)
                self.assertFalse(list(Path(temp).rglob("*.mp4")))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/ffprobe required")
    def test_real_h264_and_svt_concat_preserves_frames_content_and_timestamps(self):
        encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, check=True).stdout
        for codec, library in (("h264", "libx264"), ("svt-av1", "libsvtav1")):
            if library not in encoders:
                continue
            with self.subTest(codec=codec), tempfile.TemporaryDirectory() as temp:
                root = Path(temp) / "chunks'日本\n語"
                root.mkdir()
                config = _resolved(EncoderConfig(encoder=codec, threads=2), codec)
                fragments = [root / "one'2.mp4", root / "two\\3.mp4"]
                levels = [40, 80, 120, 160, 200]
                offset = 0
                for chunk_index, count in enumerate((2, 3)):
                    writer = FrameEncoder(config, fragments[chunk_index], root / f"encoder{chunk_index}.log")
                    frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
                    for level in levels[offset:offset + count]:
                        frame[:, :, 0] = level
                        writer.write(frame)
                    writer.finish()
                    offset += count
                output = root / "combined.mp4"
                concat_fragments(config, fragments, output, root / "concat.log")
                metadata = json.loads(subprocess.run([
                    "ffprobe", "-v", "error", "-show_streams", "-show_packets", "-of", "json", str(output),
                ], capture_output=True, text=True, check=True).stdout)
                stream = metadata["streams"][0]
                self.assertEqual(stream["nb_frames"], "5")
                self.assertEqual(stream["time_base"], "1/30000")
                self.assertEqual(stream["avg_frame_rate"], "30/1")
                self.assertEqual(stream["color_range"], "tv")
                for key in ("color_space", "color_transfer", "color_primaries"):
                    self.assertEqual(stream[key], "bt709")
                self.assertEqual(sorted(int(packet["pts"]) for packet in metadata["packets"]), [0, 1000, 2000, 3000, 4000])
                dts = [int(packet["dts"]) for packet in metadata["packets"]]
                self.assertEqual(dts, sorted(set(dts)))
                self.assertIn("K", metadata["packets"][0]["flags"])
                self.assertIn("K", metadata["packets"][2]["flags"])
                pixels = subprocess.run([
                    "ffmpeg", "-v", "error", "-threads", "2", "-i", str(output),
                    "-vf", "crop=2:2:0:0,format=rgb24", "-filter_threads", "2", "-f", "rawvideo", "-",
                ], capture_output=True, check=True).stdout
                rgb = np.frombuffer(pixels, np.uint8).reshape((5, 2, 2, 3))
                for index, level in enumerate(levels):
                    self.assertLess(abs(int(rgb[index, 0, 0, 0]) - level), 10)
                payload = output.read_bytes()
                self.assertLess(payload.index(b"moov"), payload.index(b"mdat"))


class EncoderGroupSelectionTests(unittest.TestCase):
    @staticmethod
    def profiles():
        return [FFmpegProfile("modern", "/bundle/bin/ffmpeg", "/bundle/bin/ffprobe",
                              ("av1-nvenc", "hevc-nvenc", "svt-av1", "h264"), True),
                FFmpegProfile("nvenc11", "/bundle/bin/nvenc11/ffmpeg", "/bundle/bin/nvenc11/ffprobe",
                              ("hevc-nvenc",), True)]

    def select_fake(self, behavior, *, encoder="auto", allow_bundled=True, deadline=None):
        calls = []
        def verify(config, directory, indices, **kwargs):
            calls.append((config.ffmpeg_profile, config.encoder, tuple(indices)))
            return behavior(config, indices)
        with tempfile.TemporaryDirectory() as temp, \
                patch("tarvideo.encoder.ffmpeg_profiles", return_value=self.profiles()) as discover, \
                patch("tarvideo.encoder.resolve_ffmpeg", side_effect=lambda path: path), \
                patch("tarvideo.encoder.resolve_ffprobe", side_effect=lambda path, **kwargs: str(Path(path).with_name("ffprobe"))), \
                patch("tarvideo.encoder._verify_encoder_group", side_effect=verify):
            selection = select_encoder_groups(EncoderConfig(encoder=encoder), Path(temp), [0, 1],
                                              allow_bundled=allow_bundled, deadline=deadline)
            self.assertTrue((Path(temp) / "capability-selection.json").is_file())
            self.assertEqual(discover.call_args.kwargs["allow_bundled"], allow_bundled)
        return selection, calls

    def test_modern_failure_tries_legacy_before_cpu_and_retains_both_devices(self):
        def behavior(config, indices):
            return [replace(_resolved(config, config.encoder), gpu=index) for index in indices] if config.ffmpeg_profile == "nvenc11" else []
        selection, calls = self.select_fake(behavior)
        self.assertEqual(calls, [("modern", "av1-nvenc", (0, 1)), ("modern", "hevc-nvenc", (0, 1)),
                                 ("nvenc11", "hevc-nvenc", (0, 1))])
        self.assertEqual([config.gpu for config in selection.groups[0]], [0, 1])
        self.assertEqual(selection.groups[0][0].ffmpeg_profile, "nvenc11")
        self.assertEqual(selection.report["profiles"][1]["nvenc_api"], "11.0")
        self.assertEqual(selection.report["profiles"][1]["minimum_linux_driver"], "455.28")
        self.assertTrue(selection.report["groups"][0]["cross_gpu_concat_verified"])

    def test_both_hevc_profiles_are_returned_for_same_codec_performance_comparison(self):
        def behavior(config, indices):
            return [replace(_resolved(config, config.encoder), gpu=index) for index in indices] if config.encoder == "hevc-nvenc" else []
        selection, _ = self.select_fake(behavior)
        self.assertEqual([group[0].ffmpeg_profile for group in selection.groups], ["modern", "nvenc11"])
        self.assertTrue(all(group[0].encoder == "hevc-nvenc" for group in selection.groups))

    def test_verified_av1_keeps_existing_codec_priority(self):
        selection, calls = self.select_fake(lambda config, indices: [replace(_resolved(config, config.encoder), gpu=0)])
        self.assertEqual(calls, [("modern", "av1-nvenc", (0, 1))])
        self.assertEqual(selection.report["selected_codec"], "av1-nvenc")
        self.assertFalse(selection.report["groups"][0]["cross_gpu_concat_verified"])

    def test_cpu_fallback_is_after_all_gpu_profile_groups_and_keeps_primary_tool(self):
        selection, calls = self.select_fake(lambda config, indices: [_resolved(config, config.encoder)] if config.encoder == "svt-av1" else [])
        self.assertEqual(calls[-1], ("modern", "svt-av1", (0, 1)))
        self.assertEqual(len(calls), 4)
        self.assertEqual(selection.groups[0][0].ffmpeg, "/bundle/bin/ffmpeg")
        self.assertEqual(selection.report["groups"][0]["gpu_indices"], [])
        self.assertTrue(selection.report["groups"][0]["concat_verified"])
        self.assertFalse(selection.report["groups"][0]["cross_gpu_concat_verified"])

    def test_explicit_tool_flag_is_forwarded_and_explicit_nvenc_never_uses_cpu(self):
        selection, calls = self.select_fake(lambda config, indices: [_resolved(config, config.encoder)],
                                             encoder="hevc-nvenc", allow_bundled=False)
        self.assertTrue(selection.groups)
        self.assertTrue(all(call[1] == "hevc-nvenc" for call in calls))

    def test_missing_bundled_ffprobe_does_not_fall_back_to_path(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            executable = root / "ffmpeg"
            executable.write_text("#!/bin/sh\nexit 0\n")
            executable.chmod(0o755)
            profile = FFmpegProfile("modern", str(executable), str(root / "ffprobe"), ("h264",), True)
            with patch("tarvideo.encoder.ffmpeg_profiles", return_value=[profile]), \
                    patch("tarvideo.encoder._verify_encoder_group") as verify:
                with self.assertRaises(EncoderSelectionError) as raised:
                    select_encoder_groups(EncoderConfig(encoder="h264"), root)
                verify.assert_not_called()
            self.assertEqual(raised.exception.report["profiles"][0]["status"], "unavailable")
            self.assertIn("ffprobe", raised.exception.report["profiles"][0]["reason"])

    def test_expired_budget_records_unattempted_instead_of_unsupported(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch("tarvideo.encoder.ffmpeg_profiles", return_value=self.profiles()), \
                patch("tarvideo.encoder.resolve_ffmpeg", side_effect=lambda path: path), \
                patch("tarvideo.encoder.resolve_ffprobe", return_value="/bundle/ffprobe"), \
                patch("tarvideo.encoder._verify_encoder_group") as verify:
            with self.assertRaises(EncoderSelectionError) as raised:
                select_encoder_groups(EncoderConfig(), Path(temp), deadline=time.monotonic() - 1)
            self.assertTrue(raised.exception.report["incomplete"])
            self.assertTrue(all(item["status"] == "not_attempted" for item in raised.exception.report["attempts"]))
            verify.assert_not_called()

    def test_attempt_timeout_is_preserved_before_global_deadline(self):
        with tempfile.TemporaryDirectory() as temp, patch("tarvideo.encoder._probe_fragments", side_effect=EncoderProbeTimeout("10 second attempt limit")):
            attempts = []
            group = _verify_encoder_group(_resolved(EncoderConfig(), "hevc-nvenc"), Path(temp), [0],
                                          deadline=time.monotonic() + 30, cancel=None, attempts=attempts)
            self.assertEqual(group, [])
            self.assertEqual(attempts[0]["status"], "timeout")

    def test_cross_device_join_incompatibility_keeps_verified_singleton(self):
        for different_headers in (True, False):
            with self.subTest(different_headers=different_headers), tempfile.TemporaryDirectory() as temp:
                attempts, joins = [], []
                def fragments(config, directory, media, deadline, external_cancel):
                    paths = [media / f"{config.gpu}-{index}.mp4" for index in (0, 1)]
                    for path in paths:
                        path.write_bytes(b"synthetic")
                    return config, paths, {"extradata_hash": str(config.gpu) if different_headers else "same"}
                def join(configs, paths, directory, deadline, external_cancel):
                    joins.append(([config.gpu for config in configs], len(paths)))
                    if len(configs) > 1:
                        raise EncoderError("cross-device sequence-header mismatch")
                with patch("tarvideo.encoder._probe_fragments", side_effect=fragments), \
                        patch("tarvideo.encoder._probe_join", side_effect=join):
                    groups = _verify_encoder_group(_resolved(EncoderConfig(), "hevc-nvenc"), Path(temp), [0, 1],
                                                   deadline=time.monotonic() + 5, cancel=None, attempts=attempts)
                self.assertEqual([config.gpu for config in groups], [0])
                self.assertEqual(joins, [([0, 1], 4), ([0], 2)])
                self.assertEqual([attempt["status"] for attempt in attempts], ["supported", "excluded"])
                self.assertFalse(attempts[0]["cross_gpu_concat_verified"])
                self.assertFalse(list(Path(temp).rglob("*.mp4")))

    def test_supported_group_join_contains_two_chunks_from_every_gpu(self):
        attempts, seen = [], []
        def fragments(config, directory, media, deadline, external_cancel):
            return config, [media / f"{config.gpu}-0.mp4", media / f"{config.gpu}-1.mp4"], {"extradata_hash": "same"}
        with tempfile.TemporaryDirectory() as temp, patch("tarvideo.encoder._probe_fragments", side_effect=fragments), \
                patch("tarvideo.encoder._probe_join", side_effect=lambda configs, paths, *args: seen.append((len(configs), len(paths)))):
            group = _verify_encoder_group(_resolved(EncoderConfig(), "hevc-nvenc"), Path(temp), [0, 1],
                                          deadline=time.monotonic() + 5, cancel=None, attempts=attempts)
        self.assertEqual(seen, [(2, 4)])
        self.assertEqual(len(group), 2)
        self.assertTrue(all(attempt["cross_gpu_concat_verified"] for attempt in attempts))

    def test_decoded_pixels_check_color_order_count_and_use_selected_profile(self):
        expected = np.array([(25, 50, 160), (75, 50, 160),
                             (25, 80, 160), (75, 80, 160), (125, 80, 160)] * 2, dtype=np.uint8)
        valid = np.broadcast_to(expected[:, None, None, :], (10, 8, 8, 3)).copy()
        config = _resolved(EncoderConfig(ffmpeg="/bundle/bin/nvenc11/ffmpeg", ffmpeg_profile="nvenc11"), "hevc-nvenc")
        cancel = threading.Event()
        deadline = time.monotonic() + 1
        for label, pixels in (("valid", valid), ("black", np.zeros_like(valid)),
                              ("reordered", valid[::-1]), ("missing", valid[:-1])):
            def run(command, **kwargs):
                self.assertEqual(command[0], config.ffmpeg)
                self.assertEqual(kwargs["deadline"], deadline)
                self.assertIs(kwargs["cancel"], cancel)
                kwargs["stdout"].write(pixels.tobytes())
                return 0
            with self.subTest(label=label), patch("tarvideo.encoder._run_cancellable", side_effect=run):
                if label == "valid":
                    _probe_pixels(config, Path("joined.mp4"), 2, cancel, deadline)
                else:
                    with self.assertRaises(EncoderError):
                        _probe_pixels(config, Path("joined.mp4"), 2, cancel, deadline)

    def test_cancel_reaps_blocked_probe_writer_and_removes_media(self):
        external = threading.Event()
        timer = threading.Timer(0.08, external.set)
        writers = []
        class Writer:
            def __init__(self, config, path, log):
                self.stopped = threading.Event()
                self.frames = 0
                path.write_bytes(b"partial")
                writers.append(self)
            def write(self, frame):
                self.stopped.wait(2)
                raise EncoderError("aborted")
            def finish(self):
                raise AssertionError("must abort incomplete writer")
            def abort(self):
                self.stopped.set()
        config = _resolved(EncoderConfig(), "hevc-nvenc")
        with tempfile.TemporaryDirectory() as temp, patch("tarvideo.encoder.select_encoders", return_value=[config]), \
                patch("tarvideo.encoder.FrameEncoder", Writer):
            timer.start()
            try:
                with self.assertRaises(EncoderCancelledError):
                    _verify_encoder_group(config, Path(temp), [0], deadline=time.monotonic() + 30,
                                          cancel=external, attempts=[])
            finally:
                timer.join()
            self.assertTrue(writers and all(writer.stopped.is_set() for writer in writers))
            self.assertFalse(list(Path(temp).rglob("*.mp4")))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_real_cpu_group_passes_full_feature_probe_without_claiming_gpu_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            selection = select_encoder_groups(EncoderConfig(encoder="h264", threads=2), Path(temp),
                                              allow_bundled=False, deadline=time.monotonic() + 10)
            self.assertTrue(selection.groups)
            self.assertEqual(selection.report["selected_codec"], "h264")
            self.assertTrue(selection.report["groups"][0]["concat_verified"])
            self.assertFalse(selection.report["groups"][0]["cross_gpu_concat_verified"])
            self.assertFalse(list(Path(temp).rglob("*.mp4")))


if __name__ == "__main__":
    unittest.main()
