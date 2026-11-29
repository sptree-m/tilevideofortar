"""Small, real 4K FFmpeg acceptance tests. No reference video or network needed."""

from __future__ import annotations

import json
import csv
import io
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

from tarvideo.render import Renderer

try:
    from .make_fixture import image_bytes, write_archive
except ImportError:
    from make_fixture import image_bytes, write_archive


PROJECT = Path(__file__).resolve().parents[1]
HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


@unittest.skipUnless(HAS_FFMPEG, "FFmpeg and ffprobe are required")
class VideoIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="tarvideo-e2e-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.inputs = self.root / "input"
        self.inputs.mkdir()
        self.outputs = self.root / "output"

    def run_cli(self, *options: str, expected: int = 0,
                automatic_resources: bool = False) -> subprocess.CompletedProcess[str]:
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(PROJECT) + os.pathsep + environment.get("PYTHONPATH", "")
        resource_options = [] if automatic_resources else ["--workers", "1", "--encoder-threads", "2"]
        result = subprocess.run(
            [sys.executable, "-m", "tarvideo", "--input", str(self.inputs),
             "--image-dir", "camera/front", "--output", str(self.outputs),
             "--autotune", "off", *resource_options, *options],
            cwd=PROJECT, env=environment, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, expected, result.stdout + "\n" + result.stderr)
        return result

    def probe(self, path: Path) -> dict:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format",
             "-of", "json", str(path)],
            capture_output=True, text=True, check=True, timeout=30,
        )
        return json.loads(result.stdout)

    def assert_video(self, path: Path, frames: int, codec: str) -> None:
        info = self.probe(path)
        self.assertEqual(len(info["streams"]), 1, "output must be silent")
        stream = info["streams"][0]
        self.assertEqual(stream["codec_type"], "video")
        self.assertEqual(stream["codec_name"], codec)
        self.assertEqual((stream["width"], stream["height"]), (3840, 2160))
        self.assertEqual(stream["r_frame_rate"], "30/1")
        self.assertEqual(stream["avg_frame_rate"], "30/1")
        self.assertEqual(stream["pix_fmt"], "yuv420p")
        self.assertEqual(int(stream["nb_read_frames"]), frames)
        self.assertAlmostEqual(float(info["format"]["duration"]), frames / 30, delta=0.002)
        # +faststart puts the MP4 index before media, allowing progressive download.
        data = path.read_bytes()
        self.assertLess(data.index(b"moov"), data.index(b"mdat"))

    def decoded_square_centers(self, path: Path) -> list[float]:
        decoded = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-vf",
             "crop=480:328:480:0,scale=160:110", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
            capture_output=True, check=True, timeout=30,
        ).stdout
        centers = []
        for frame in np.frombuffer(decoded, dtype=np.uint8).reshape(-1, 110, 160, 3):
            yellow = (frame[:, :, 0] > 150) & (frame[:, :, 1] > 130) & (frame[:, :, 2] < 110)
            positions = np.nonzero(yellow)[1]
            self.assertGreater(len(positions), 10)
            centers.append(float(positions.mean()))
        return centers

    def decoded_selected_cells(self, path: Path, frame_numbers: list[int]) -> dict[int, np.ndarray]:
        numbers = sorted(set(frame_numbers))
        selection = "+".join(f"eq(n\\,{number})" for number in numbers)
        decoded = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-vf",
             f"select={selection},crop=1920:360:480:0", "-fps_mode", "passthrough",
             "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
            capture_output=True, check=True, timeout=30,
        ).stdout
        frames = np.frombuffer(decoded, dtype=np.uint8).reshape(-1, 360, 1920, 3)
        self.assertEqual(len(frames), len(numbers))
        return dict(zip(numbers, frames))

    def mixed_duration_fixture(self) -> None:
        write_archive(self.inputs / "a_short_11.tar", 11, archive_index=2, image_size=(480, 328))
        write_archive(self.inputs / "b_long_30.tar", 30, archive_index=3, image_size=(480, 328))
        write_archive(self.inputs / "c_empty.tar", 0)

    def assert_marker(self, image: np.ndarray, state: str, renderer: Renderer) -> None:
        actual = image[:328].min(axis=2) > 128
        reference = renderer.state_frame(state).min(axis=2) > 128
        self.assertGreater(int(actual.sum()), 100, f"{state} marker was blank")
        intersection = np.count_nonzero(actual & reference)
        union = np.count_nonzero(actual | reference)
        self.assertGreater(intersection / max(union, 1), 0.75, f"wrong {state} marker")
        self.assertGreater(float((np.ptp(image[:328], axis=2) < 20).mean()), 0.98)
        for other in {"ended", "empty", "error"} - {state}:
            alternative = renderer.state_frame(other).min(axis=2) > 128
            self.assertLess(np.count_nonzero(actual != reference),
                            np.count_nonzero(actual != alternative) * 0.7)

    def assert_mixed_cells(self, frame: np.ndarray, *, short_ended: bool,
                           renderer: Renderer) -> None:
        short, long, no_images, unused = np.split(frame, 4, axis=1)
        if short_ended:
            self.assert_marker(short, "ended", renderer)
        else:
            np.testing.assert_allclose(np.median(short[100:240, 100:400], axis=(0, 1)),
                                       (124, 186, 50), atol=5)
        np.testing.assert_allclose(np.median(long[100:240, 100:400], axis=(0, 1)),
                                   (171, 69, 50), atol=5)
        self.assert_marker(no_images, "error", renderer)
        self.assert_marker(unused, "empty", renderer)
        labels = renderer.base_frame([(1, "a_short_11.tar", False),
                                      (2, "b_long_30.tar", False), (3, "c_empty.tar", True)])
        for index, tile in enumerate((short, long, no_images), start=1):
            expected = labels[328:360, index * 480:(index + 1) * 480].min(axis=2) > 128
            actual = tile[328:360].min(axis=2) > 128
            self.assertGreater(int(expected.sum()), 40)
            union = np.count_nonzero(actual | expected)
            self.assertGreater(np.count_nonzero(actual & expected) / max(union, 1), 0.65,
                               "tar filename label disappeared or changed")

    def test_variable_duration_marks_end_at_frame_seventeen_and_keeps_empty_states(self) -> None:
        self.mixed_duration_fixture()
        self.run_cli("--encoder", "h264", expected=2)
        video = self.outputs / "overview_0001.mp4"
        self.assert_video(video, 45, "h264")
        manifest = json.loads((self.outputs / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_version"], 4)
        records = manifest["pages"][0]["clips"]
        self.assertEqual([record["playback_frames"] for record in records], [17, 45, 0])
        self.assertAlmostEqual(records[0]["source_duration_seconds"], 1.1)
        self.assertAlmostEqual(records[0]["playback_duration_seconds"], 17 / 30)
        self.assertAlmostEqual(records[1]["source_duration_seconds"], 3)
        self.assertAlmostEqual(records[1]["playback_duration_seconds"], 1.5)
        short_interval = records[0]["intervals"][0]
        self.assertAlmostEqual(short_interval["playback_start_seconds"], 0)
        self.assertAlmostEqual(short_interval["playback_end_seconds"], 17 / 30)
        self.assertAlmostEqual(short_interval["ended_start_seconds"], 17 / 30)
        self.assertNotIn("hold_start_seconds", short_interval)
        renderer = Renderer(font_path=manifest["font"], font_size=14)
        frames = self.decoded_selected_cells(video, [16, 17, 44])
        self.assert_mixed_cells(frames[16], short_ended=False, renderer=renderer)
        self.assert_mixed_cells(frames[17], short_ended=True, renderer=renderer)
        self.assert_mixed_cells(frames[44], short_ended=True, renderer=renderer)
        with (self.outputs / "tiles.csv").open(encoding="utf-8-sig", newline="") as source:
            rows = list(csv.DictReader(source))
        short_row = next(row for row in rows if row["tar_path"] == "a_short_11.tar")
        self.assertAlmostEqual(float(short_row["ended_start_seconds"]), 17 / 30)
        self.assertEqual(int(short_row["playback_frames"]), 17)
        self.assertNotIn("hold_start_seconds", short_row)

    def test_variable_duration_ended_state_and_seek_times_survive_twenty_frame_splits(self) -> None:
        self.mixed_duration_fixture()
        self.run_cli("--encoder", "h264", "--max-minutes", "0.0112",
                     "--chunk-seconds", "0.2", expected=2)
        videos = sorted(self.outputs.glob("overview_*.mp4"))
        self.assertEqual(len(videos), 3)
        for video, count in zip(videos, (20, 20, 5)):
            self.assert_video(video, count, "h264")
        manifest = json.loads((self.outputs / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["totals"]["output_frames"], 45)
        records = manifest["pages"][0]["clips"]
        intervals = records[0]["intervals"]
        self.assertEqual([item["file"] for item in intervals], [path.name for path in videos])
        self.assertAlmostEqual(intervals[0]["playback_end_seconds"], 17 / 30)
        self.assertAlmostEqual(intervals[0]["ended_start_seconds"], 17 / 30)
        for interval in intervals[1:]:
            self.assertIsNone(interval["playback_start_seconds"])
            self.assertIsNone(interval["playback_end_seconds"])
            self.assertEqual(interval["ended_start_seconds"], 0)
        renderer = Renderer(font_path=manifest["font"], font_size=14)
        first = self.decoded_selected_cells(videos[0], [16, 17, 19])
        self.assert_mixed_cells(first[16], short_ended=False, renderer=renderer)
        for frame in (first[17], first[19],
                      self.decoded_selected_cells(videos[1], [0, 19])[0],
                      self.decoded_selected_cells(videos[2], [0, 4])[4]):
            self.assert_mixed_cells(frame, short_ended=True, renderer=renderer)
        with (self.outputs / "tiles.csv").open(encoding="utf-8-sig", newline="") as source:
            rows = [row for row in csv.DictReader(source) if row["tar_path"] == "a_short_11.tar"]
        self.assertEqual(len(rows), 3)
        self.assertAlmostEqual(float(rows[0]["ended_start_seconds"]), 17 / 30)
        for row in rows[1:]:
            self.assertEqual(row["playback_start_seconds"], "")
            self.assertEqual(row["playback_end_seconds"], "")
            self.assertEqual(float(row["ended_start_seconds"]), 0)

    def test_default_two_times_speed_holds_each_sample_for_fifteen_frames(self) -> None:
        # Three source seconds (30 images at 10fps) become 1.5 output seconds.
        # No --repeat argument: this specifically verifies the user-facing default.
        write_archive(self.inputs / "default_two_times.tar", 30, image_size=(480, 328))
        self.run_cli("--encoder", "h264")
        videos = sorted(self.outputs.glob("overview_*.mp4"))
        self.assertEqual(len(videos), 1)
        self.assert_video(videos[0], 45, "h264")
        centers = self.decoded_square_centers(videos[0])
        self.assertEqual(len(centers), 45)
        for index, actual in enumerate(centers):
            expected = (10, 40, 70)[index // 15] / 3
            self.assertAlmostEqual(actual, expected, delta=2)
        manifest = json.loads((self.outputs / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["settings"]["repeat"], 15)
        self.assertEqual(manifest["totals"]["output_frames"], 45)

    def test_counter_reserves_first_cell_and_all_forty_eight_tars_are_shown(self) -> None:
        for index in range(1, 49):
            write_archive(self.inputs / f"sample{index}.tar", 1, archive_index=index,
                          image_size=(480, 328))
        self.run_cli("--encoder", "h264", "--repeat", "1")
        videos = sorted(self.outputs.glob("overview_*.mp4"))
        self.assertEqual(len(videos), 1)
        self.assert_video(videos[0], 2, "h264")
        manifest = json.loads((self.outputs / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual([len(page["clips"]) for page in manifest["pages"]], [47, 1])
        records = [clip for page in manifest["pages"] for clip in page["clips"]]
        self.assertEqual([clip["tile"] for clip in records], list(range(1, 49)))
        self.assertEqual([clip["tar_path"] for clip in records],
                         [f"sample{index}.tar" for index in range(1, 49)])
        self.assertEqual((records[0]["row"], records[0]["column"]), (1, 2))
        self.assertEqual((records[46]["row"], records[46]["column"]), (6, 8))
        self.assertEqual((records[47]["row"], records[47]["column"]), (1, 2))
        self.assertEqual(manifest["totals"]["archives"], 48)
        # Decode actual pixels: the reserved cell contains white text on black;
        # a colored source image starts immediately to its right on both pages.
        decoded = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(videos[0]), "-vf", "crop=960:360:0:0",
             "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
            capture_output=True, check=True, timeout=30,
        ).stdout
        frames = np.frombuffer(decoded, dtype=np.uint8).reshape(-1, 360, 960, 3)
        self.assertEqual(len(frames), 2)
        for frame in frames:
            counter = frame[:, :480]
            self.assertGreater(float((counter.max(axis=2) < 35).mean()), 0.8)
            self.assertGreater(int((counter.min(axis=2) > 170).sum()), 100)
            self.assertGreater(float((np.ptp(counter, axis=2) < 15).mean()), 0.98)
            image = frame[:328, 480:]
            self.assertGreater(float((np.ptp(image, axis=2) > 25).mean()), 0.85)
        with (self.outputs / "tiles.csv").open(encoding="utf-8-sig", newline="") as source:
            csv_records = list(csv.DictReader(source))
        self.assertEqual(len(csv_records), 48)
        self.assertEqual((csv_records[0]["row"], csv_records[0]["column"]), ("1", "2"))

    def test_only_selected_camera_in_raw_tar_is_decoded_and_root_selection_is_rejected(self) -> None:
        target = "camera/cam7"
        with tarfile.open(self.inputs / "twelve_cameras.tar", "w") as archive:
            for camera in range(12):
                for frame in range(21 if camera == 7 else 2):
                    data = (image_bytes(frame, archive_index=4, width=480, height=328)
                            if camera == 7 else b"corrupt image in a different camera")
                    member = tarfile.TarInfo(f"camera/cam{camera}/frame{frame}.jpg")
                    member.size = len(data)
                    archive.addfile(member, io.BytesIO(data))
            # Prefixes are not folder matches; selecting cam7 must exclude these.
            for neighbor in ("camera/cam70", "camera/cam7_extra"):
                data = b"corrupt image outside the selected folder boundary"
                member = tarfile.TarInfo(f"{neighbor}/frame0.jpg")
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        # This is intentionally neither gzip nor tar: discovery must ignore it.
        (self.inputs / "ignored.tar.gz").write_bytes(b"not a supported input archive")
        for invalid_directory in (".", ""):
            with self.subTest(invalid_directory=invalid_directory):
                self.run_cli("--image-dir", invalid_directory, "--encoder", "h264", expected=1)
                self.assertFalse(self.outputs.exists())
        self.run_cli("--image-dir", target, "--encoder", "h264", "--repeat", "1")
        videos = sorted(self.outputs.glob("overview_*.mp4"))
        self.assertEqual(len(videos), 1)
        self.assert_video(videos[0], 3, "h264")
        manifest = json.loads((self.outputs / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["image_dir"], target)
        self.assertEqual(manifest["totals"]["archives"], 1)
        self.assertEqual(manifest["totals"]["images"], 21)
        self.assertEqual(manifest["totals"]["samples"], 3)
        self.assertEqual(manifest["totals"]["valid_images"], 3)
        self.assertEqual(manifest["totals"]["error_clips"], 0)
        self.assertEqual(manifest["errors"], [])
        clip = manifest["pages"][0]["clips"][0]
        self.assertEqual(clip["tar_path"], "twelve_cameras.tar")
        self.assertEqual((clip["image_count"], clip["sample_count"], clip["valid_count"]), (21, 3, 3))
        decoded = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(videos[0]), "-vf", "crop=480:328:480:0",
             "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
            capture_output=True, check=True, timeout=30,
        ).stdout
        frames = np.frombuffer(decoded, dtype=np.uint8).reshape(-1, 328, 480, 3)
        self.assertEqual(len(frames), 3)
        for frame in frames:
            # archive_index=4 gives this green background in the selected camera.
            background = np.median(frame[100:250, 100:400], axis=(0, 1))
            np.testing.assert_allclose(background, (28, 142, 50), atol=5)

    def test_suffix_camera_selection_across_different_roots_reaches_video_and_manifest(self) -> None:
        directories = ["recording one/cam undis", "recording two/cam undis"]
        for index, (directory, count) in enumerate(zip(directories, (11, 21))):
            write_archive(self.inputs / f"recording {index}.tar", count,
                          image_dir=directory, image_size=(480, 328))
        self.run_cli("--image-dir", "cam undis", "--image-dir-mode", "suffix",
                     "--encoder", "h264", "--read-mode", "bounded")
        self.assert_video(self.outputs / "overview_0001.mp4", 32, "h264")
        manifest = json.loads((self.outputs / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["image_dir_mode"], "suffix")
        records = manifest["pages"][0]["clips"]
        self.assertEqual([record["resolved_image_dir"] for record in records], directories)
        self.assertEqual([record["image_count"] for record in records], [11, 21])
        self.assertEqual([record["sample_count"] for record in records], [2, 3])
        self.assertEqual([record["playback_frames"] for record in records], [17, 32])
        self.assertEqual(manifest["totals"]["valid_images"], 5)

    def test_eight_megapixel_jpegs_survive_two_page_chunk_concatenation(self) -> None:
        image = Image.new("RGB", (4000, 2000), (20, 130, 210))
        ImageDraw.Draw(image).rectangle((500, 300, 3500, 1700), fill=(30, 160, 40))
        encoded = io.BytesIO()
        image.save(encoded, format="JPEG", quality=90)
        data = encoded.getvalue()
        image.close()
        for index in range(1, 49):
            with tarfile.open(self.inputs / f"eight_mp{index}.tar", "w") as archive:
                member = tarfile.TarInfo("camera/front/frame0.jpg")
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        self.run_cli("--encoder", "h264", "--repeat", "1", "--workers", "3",
                     "--encoder-threads", "1", "--buffer-mib", "8", "--cache-gib", "0.0625",
                     "--memory-gib", "1", automatic_resources=True)
        video = self.outputs / "overview_0001.mp4"
        self.assert_video(video, 2, "h264")
        manifest = json.loads((self.outputs / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual([len(page["clips"]) for page in manifest["pages"]], [47, 1])
        self.assertEqual(manifest["totals"]["archives"], 48)
        self.assertEqual(manifest["totals"]["images"], 48)
        self.assertEqual(manifest["totals"]["valid_images"], 48)
        records = [clip for page in manifest["pages"] for clip in page["clips"]]
        self.assertEqual([clip["tile"] for clip in records], list(range(1, 49)))
        decoded = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(video), "-vf", "crop=80:80:680:124",
             "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
            capture_output=True, check=True, timeout=30,
        ).stdout
        frames = np.frombuffer(decoded, dtype=np.uint8).reshape(-1, 80, 80, 3)
        self.assertEqual(len(frames), 2)
        for frame in frames:
            np.testing.assert_allclose(np.median(frame, axis=(0, 1)), (30, 160, 40), atol=5)
        strategy = json.loads((self.outputs / "strategy.json").read_text(encoding="utf-8"))
        self.assertEqual(strategy["status"], "verified")
        self.assertEqual(strategy["decode_workers"], 3)
        self.assertEqual(strategy["encoder_threads"], 1)

    def test_startup_strategy_records_manual_resource_budgets(self) -> None:
        write_archive(self.inputs / "strategy.tar", 11)
        cache = self.root / "cache"
        options = ("--encoder", "h264", "--repeat", "1", "--workers", "2",
                   "--encoder-threads", "1", "--buffer-mib", "8", "--cache-gib", "0.0625",
                   "--memory-gib", "1", "--temp-dir", str(cache))
        preview = self.run_cli(*options, "--dry-run", automatic_resources=True)
        proposal = json.loads(preview.stdout)
        self.assertEqual(proposal["encoder_validation"], "not_run")
        self.assertFalse(self.outputs.exists())
        self.assertFalse(cache.exists(), "planning must not create the temporary directory")
        self.run_cli(*options, automatic_resources=True)
        verified = json.loads((self.outputs / "strategy.json").read_text(encoding="utf-8"))
        self.assertEqual(verified["status"], "verified")
        self.assertEqual(len(verified["selected_encoders"]), 1)
        self.assertEqual(verified["selected_encoders"][0]["encoder"], "h264")
        for strategy in (proposal["strategy"], verified):
            self.assertEqual(strategy["decode_workers"], 2)
            self.assertEqual(strategy["encoder_threads"], 1)
            self.assertEqual(strategy["pending_bytes"], 8 * 1024 ** 2)
            self.assertEqual(strategy["cache_budget_bytes"], 64 * 1024 ** 2)
            self.assertEqual(strategy["resources"]["memory_budget_bytes"], 1024 ** 3)
            self.assertEqual(Path(strategy["temp_dir"]), cache)
        self.assertEqual(list(cache.iterdir()), [], "finished page caches must be released")
        self.assert_video(self.outputs / "overview_0001.mp4", 2, "h264")

    def test_forced_real_jpeg_tuning_records_trials_and_preserves_manual_choices(self) -> None:
        write_archive(self.inputs / "tuning.tar", 30, image_size=(480, 328))
        cache = self.root / "tuning-cache"
        self.run_cli("--encoder", "h264", "--repeat", "1", "--autotune", "force",
                     "--tune-seconds", "3", "--workers", "2", "--encoder-threads", "1",
                     "--read-mode", "seek", "--chunk-seconds", "0.2", "--gpu-sessions", "1",
                     "--buffer-mib", "8", "--cache-gib", "0.0625", "--memory-gib", "1",
                     "--temp-dir", str(cache), automatic_resources=True)
        strategy = json.loads((self.outputs / "strategy.json").read_text(encoding="utf-8"))
        manifest = json.loads((self.outputs / "manifest.json").read_text(encoding="utf-8"))
        report = strategy["startup_tuning"]
        self.assertEqual(report["mode"], "force")
        self.assertIn(report["status"], {"complete", "partial", "fallback"})
        self.assertEqual(report["budget_seconds"], 3)
        self.assertGreater(report["elapsed_seconds"], 0)
        self.assertGreaterEqual(manifest["elapsed_seconds"], report["elapsed_seconds"])
        self.assertEqual(report["input_cache_state"], "uncontrolled")
        self.assertGreater(report["sample"]["images"], 0, "no actual input JPEG was sampled")
        self.assertGreater(report["sample"]["payload_bytes"], 0)
        self.assertTrue(report["trials"] or report["reason"], "bounded trial or fallback reason was omitted")
        for trial in report["trials"]:
            self.assertEqual(trial["workers"], 2)
            self.assertEqual(trial["encoder_threads"], 1)
            if trial["success"]:
                self.assertGreater(trial["decode"]["images"], 0)
                self.assertGreater(trial["encode"]["frames"], 0)
                self.assertTrue(math.isfinite(trial["predicted_total_seconds"]))
                self.assertGreater(trial["predicted_total_seconds"], 0)
            else:
                self.assertTrue(trial["error"], "failed trial needs a recorded reason")
        selected = report["selected"]
        self.assertEqual(selected["decode_workers"], 2)
        self.assertEqual(selected["encoder_threads"], 1)
        self.assertEqual(selected["read_mode"], "seek")
        self.assertEqual(selected["chunk_frames"], 6)
        self.assertEqual(manifest["encoder"]["encoder"], "h264")
        self.assertEqual(manifest["encoder"]["quality"], 26)
        self.assertEqual(manifest["totals"]["images"], 30)
        self.assertEqual(manifest["totals"]["samples"], 3)
        self.assertEqual(manifest["totals"]["valid_images"], 3)
        self.assertIsInstance(manifest["runtime_tuning"], list)
        video = self.outputs / "overview_0001.mp4"
        self.assert_video(video, 3, "h264")
        for actual, expected in zip(self.decoded_square_centers(video), (10 / 3, 40 / 3, 70 / 3)):
            self.assertAlmostEqual(actual, expected, delta=2)
        self.assertEqual(list(cache.iterdir()), [])

    def test_h264_split_within_page_and_refuse_overwrite(self) -> None:
        # Indices 0,10,20 => 3 output frames, split at floor(.0012*60*30)=2.
        name = "日本語_'$`long_filename_" + "x" * 65 + ".tar"
        write_archive(self.inputs / name, 21, image_size=(480, 328))
        self.run_cli("--encoder", "h264", "--repeat", "1", "--max-minutes", "0.0012")
        videos = sorted(self.outputs.glob("overview_*.mp4"))
        self.assertEqual([path.name for path in videos], ["overview_0001.mp4", "overview_0002.mp4"])
        self.assert_video(videos[0], 2, "h264")
        self.assert_video(videos[1], 1, "h264")
        # Inspect content on both sides of the split, rather than only durations:
        # sampled source indices 0/10/20 move the yellow square from x~10 to 40 to 70
        # in the 480px tile; decoding at 160px divides those coordinates by three.
        centers = []
        for path in videos:
            centers.extend(self.decoded_square_centers(path))
        self.assertEqual(len(centers), 3)
        for actual, expected in zip(centers, (10 / 3, 40 / 3, 70 / 3)):
            self.assertAlmostEqual(actual, expected, delta=2)
        time_strips = []
        for path in videos:
            decoded = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(path), "-vf", "crop=480:48:0:276",
                 "-pix_fmt", "gray", "-f", "rawvideo", "-"],
                capture_output=True, check=True, timeout=30,
            ).stdout
            time_strips.extend(np.frombuffer(decoded, dtype=np.uint8).reshape(-1, 48, 480) > 128)
        first_time, advanced_time, reset_time = time_strips
        # Compare only the TIME row: .000 in part two should match the first
        # frame more closely than .033 in part one, despite lossy compression.
        changed_pixels = int(np.count_nonzero(first_time != advanced_time))
        reset_pixels = int(np.count_nonzero(first_time != reset_time))
        self.assertGreater(changed_pixels, 50)
        self.assertLess(reset_pixels, changed_pixels * 0.8)
        self.assertFalse(list(self.outputs.glob("*.partial.mp4")))
        manifest = json.loads((self.outputs / "manifest.json").read_text(encoding="utf-8"))
        self.assertIn(name, json.dumps(manifest, ensure_ascii=False))
        self.assertTrue((self.outputs / "tiles.csv").exists())
        original_bytes = [path.read_bytes() for path in videos]
        self.run_cli("--encoder", "h264", "--repeat", "1", expected=1)
        self.assertEqual([path.read_bytes() for path in videos], original_bytes)

    def test_same_basename_empty_tar_and_corrupt_sample_keep_running(self) -> None:
        write_archive(self.inputs / "a" / "same.tar", 11, corrupt={10})
        write_archive(self.inputs / "b" / "same.tar", 1)
        write_archive(self.inputs / "empty.tar", 0)
        self.run_cli("--encoder", "h264", "--repeat", "1", expected=2)
        videos = sorted(self.outputs.glob("overview_*.mp4"))
        self.assertEqual(len(videos), 1)
        self.assert_video(videos[0], 2, "h264")
        text = (self.outputs / "manifest.json").read_text(encoding="utf-8")
        json.loads(text)
        self.assertIn("a/same.tar", text)
        self.assertIn("b/same.tar", text)
        self.assertIn("empty.tar", text)

    def test_all_invalid_has_diagnostics_and_no_video(self) -> None:
        write_archive(self.inputs / "empty.tar", 0)
        write_archive(self.inputs / "corrupt.tar", 1, corrupt={0})
        self.run_cli("--encoder", "h264", "--repeat", "1", expected=2)
        self.assertFalse(list(self.outputs.glob("*.mp4")))
        json.loads((self.outputs / "manifest.json").read_text(encoding="utf-8"))
        self.assertTrue((self.outputs / "run.log").exists())
        with (self.outputs / "tiles.csv").open(encoding="utf-8-sig", newline="") as f:
            self.assertEqual(list(csv.DictReader(f)), [])

    def test_dry_run_does_not_create_output(self) -> None:
        write_archive(self.inputs / "sample.tar", 1)
        result = self.run_cli("--dry-run", "--repeat", "1", automatic_resources=True)
        self.assertFalse(self.outputs.exists())
        proposal = json.loads(result.stdout)
        self.assertEqual(proposal["encoder_validation"], "not_run")
        strategy = proposal["strategy"]
        self.assertGreaterEqual(strategy["decode_workers"], 1)
        self.assertLessEqual(strategy["decode_workers"], strategy["resources"]["cpus"])
        self.assertGreaterEqual(strategy["encoder_threads"], 1)
        self.assertLessEqual(strategy["encoder_threads"], strategy["resources"]["cpus"])

    def test_av1_svt_real_encode(self) -> None:
        encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                                  capture_output=True, text=True, check=True, timeout=10).stdout
        if "libsvtav1" not in encoders:
            self.skipTest("FFmpeg has no SVT-AV1 encoder")
        write_archive(self.inputs / "av1.tar", 11)
        self.run_cli("--encoder", "svt-av1", "--repeat", "1")
        videos = sorted(self.outputs.glob("overview_*.mp4"))
        self.assertEqual(len(videos), 1)
        self.assert_video(videos[0], 2, "av1")


if __name__ == "__main__":
    unittest.main()
