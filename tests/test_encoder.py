import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from tarvideo.encoder import (
    EncoderConfig, EncoderError, FrameEncoder, _output_options, _rate, _resolved, select_encoder,
    select_encoders, concat_fragments,
)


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
                    patch("tarvideo.encoder.subprocess.run") as run:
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
            ]), patch("tarvideo.encoder.subprocess.run", return_value=Mock(returncode=0)) as run:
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
                return Mock(returncode=0)
            with patch("tarvideo.encoder._fragment_info", return_value=({}, 1)), \
                    patch("tarvideo.encoder.subprocess.run", side_effect=run_concat):
                concat_fragments(_resolved(EncoderConfig(), "h264"), sources, directory / "out.mp4", directory / "concat.log")
            self.assertEqual(captured[0].splitlines()[2::2], ["duration 0.033333", "duration 0.033334", "duration 0.033333"])
            self.assertFalse(list(directory.glob("tarvideo-concat-*")))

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


if __name__ == "__main__":
    unittest.main()
