"""Exercise failed-run accounting and cleanup without launching FFmpeg."""

from __future__ import annotations

from contextlib import redirect_stderr
import csv
from io import StringIO
import json
import logging
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from tarvideo import cli
from tarvideo.archive import FRAME_BYTES, PreparedClip
from tarvideo.encoder import EncoderConfig, EncoderError, EncoderSelection


class FailureCleanupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="tarvideo-failure-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.inputs = self.root / "input"
        self.inputs.mkdir()
        self.archive = self.inputs / "clip.tar"
        self.archive.touch()
        self.output = self.root / "output"
        self.cache = self.root / "cache"

    def args(self):
        args = cli.parser().parse_args([
            "--input", str(self.inputs), "--image-dir", "images",
            "--output", str(self.output), "--encoder", "h264", "--workers", "1",
            "--encoder-threads", "1",
            "--temp-dir", str(self.cache), "--max-minutes", "0.0012",
            "--repeat", "1",
            "--autotune", "off",
        ])
        cli.validate(args)
        return args

    @staticmethod
    def prepare(paths, image_dir, cache_dir, **kwargs):
        # Four sample slots produce two two-frame parts. Only the thumbnail
        # cache is real; no image decoding or 4K frame allocation is needed.
        cache_dir.mkdir(parents=True, exist_ok=True)
        clips = []
        for index, path in enumerate(paths):
            cache_path = cache_dir / f"{index}.rgb"
            with cache_path.open("wb") as output:
                output.truncate(4 * FRAME_BYTES)
            clips.append(PreparedClip(path, cache_path, image_count=40, sample_count=4, valid_count=4))
        return clips

    @staticmethod
    def concatenate(config, fragments, partial_path, log_path, **kwargs):
        if not fragments or not all(Path(fragment).is_file() for fragment in fragments):
            raise AssertionError("only completed, existing fragments can be concatenated")
        partial_path.write_bytes(b"mock concatenated playable MP4")

    def run_with_failing_encoder(self, failure: BaseException, *, abort_failure=False):
        instances = []
        completed_part = self.output / "overview_0001.mp4"

        class TestEncoder:
            def __init__(self, config, partial_path, log_path):
                self.index = len(instances)
                self.frames = 0
                self.aborted = False
                self.partial_path = partial_path
                partial_path.write_bytes(b"mock partial MP4")
                instances.append(self)

            def write(self, frame):
                # Complete part one, then fail after one submitted frame in
                # part two. A playable part must survive the later failure.
                if self.index == 1 and self.frames == 1:
                    deadline = time.monotonic() + 3
                    while not completed_part.is_file():
                        if time.monotonic() >= deadline:
                            raise TimeoutError("first part never completed its asynchronous mux")
                        threading.Event().wait(0.01)
                    raise failure
                self.frames += 1

            def finish(self):
                pass

            def abort(self):
                self.aborted = True
                if abort_failure and self.index == 1:
                    raise OSError("injected abort failure")

        renderer = Mock(font_path="fixture-font", warnings=[])
        renderer.base_frame.return_value = object()
        config = EncoderConfig(encoder="h264", quality=26, preset="veryfast")
        with patch("tarvideo.cli.select_encoder_groups", return_value=EncoderSelection([[config]], {})), \
                patch("tarvideo.pipeline.prepare_page", side_effect=self.prepare), \
                patch("tarvideo.pipeline.Renderer", return_value=renderer), \
                patch("tarvideo.pipeline.compose_frame", return_value=object()), \
                patch("tarvideo.pipeline.FrameEncoder", TestEncoder), \
                patch("tarvideo.pipeline.concat_fragments", side_effect=self.concatenate), \
                redirect_stderr(StringIO()):
            result = cli.run(self.args(), [self.archive])
        self.counter_calls = renderer.draw_counter.call_args_list
        manifest = json.loads((self.output / "manifest.json").read_text(encoding="utf-8"))
        return result, manifest, instances

    def assert_cleanup_and_published_intervals(self, manifest):
        self.assertFalse((self.output / ".tarvideo.lock").exists())
        self.assertEqual(list(self.cache.iterdir()), [], "per-page cache must be removed")
        self.assertTrue((self.output / "overview_0001.mp4").exists())
        self.assertFalse((self.output / "overview_0002.mp4").exists())
        self.assertEqual(manifest["totals"]["output_frames"], 2)
        self.assertEqual(manifest["totals"]["frames_submitted"], 3)
        self.assertEqual(manifest["parts"][0]["status"], "complete")
        self.assertEqual(manifest["parts"][1]["frames"], 0)
        self.assertEqual(manifest["parts"][1]["submitted_frames"], 1)
        intervals = manifest["pages"][0]["clips"][0]["intervals"]
        self.assertEqual(len(intervals), 1)
        self.assertEqual(intervals[0]["file"], "overview_0001.mp4")
        self.assertEqual((intervals[0]["start_frame"], intervals[0]["end_frame"]), (0, 2))
        with (self.output / "tiles.csv").open(encoding="utf-8-sig", newline="") as source:
            records = list(csv.DictReader(source))
        self.assertEqual(len(records), 1)
        self.assertTrue((self.output / records[0]["file"]).exists())
        self.assertAlmostEqual(float(records[0]["end_seconds"]), 2 / 30)
        # The MP4 clock resets at a part boundary while tar/page numbering stays.
        self.assertEqual([call.kwargs["part_frame"] for call in self.counter_calls], [0, 1, 0, 1])
        self.assertEqual([call.kwargs["part_number"] for call in self.counter_calls], [1, 1, 2, 2])
        for call in self.counter_calls:
            self.assertEqual((call.kwargs["page"], call.kwargs["total_pages"]), (1, 1))
            self.assertEqual((call.kwargs["tar_start"], call.kwargs["tar_end"]), (1, 1))

    def test_write_failure_preserves_completed_part_and_removes_unpublished_seek_ranges(self):
        result, manifest, encoders = self.run_with_failing_encoder(EncoderError("injected write failure"))
        self.assertEqual(result, 1)
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["parts"][1]["status"], "failed")
        self.assertTrue(any("injected write failure" in error for error in manifest["errors"]))
        self.assertTrue(encoders[1].aborted)
        self.assert_cleanup_and_published_intervals(manifest)

    def test_abort_failure_does_not_prevent_interrupt_manifest_or_lock_cleanup(self):
        result, manifest, encoders = self.run_with_failing_encoder(KeyboardInterrupt(), abort_failure=True)
        self.assertEqual(result, 130)
        self.assertEqual(manifest["status"], "interrupted")
        self.assertEqual(manifest["parts"][1]["status"], "interrupted")
        self.assertIn("Interrupted by user", manifest["errors"])
        self.assertIn("injected abort failure", (self.output / "run.log").read_text(encoding="utf-8"))
        self.assertTrue(encoders[1].aborted)
        self.assert_cleanup_and_published_intervals(manifest)

    def test_log_initialization_failure_releases_lock_and_does_not_start_encoder(self):
        args = self.args()
        original_handlers = list(logging.getLogger("tarvideo").handlers)
        with patch("tarvideo.cli.logging.FileHandler", side_effect=OSError("injected log creation failure")), \
                patch("tarvideo.cli.select_encoder_groups") as select:
            with self.assertRaisesRegex(OSError, "injected log creation failure"):
                cli.run(args, [self.archive])
        select.assert_not_called()
        self.assertFalse((self.output / ".tarvideo.lock").exists())
        self.assertEqual(list(self.output.iterdir()), [])
        self.assertEqual(logging.getLogger("tarvideo").handlers, original_handlers)


if __name__ == "__main__":
    unittest.main()
