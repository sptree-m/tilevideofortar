"""Archive preparation tests using tiny deterministic in-memory images."""

from __future__ import annotations

import io
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from pathlib import Path
import tarfile
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from tarvideo import archive as archive_module
from tarvideo.archive import discover_archives, natural_key, normalize_image_dir, prepare_clip


def png(red: int, green: int = 0, blue: int = 0) -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (24, 16), (red, green, blue)).save(stream, format="PNG")
    return stream.getvalue()


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def archive(self, members, name="input.tar", mode="w"):
        path = self.root / name
        with tarfile.open(path, mode) as archive:
            for member_name, data in members:
                info = tarfile.TarInfo(member_name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        return path

    def prepare(self, path, **kwargs):
        cache_path = self.root / "cache.rgb"
        result = prepare_clip(path, "camera/front", cache_path, **kwargs)
        frames = None
        if result.sample_count:
            frames = np.fromfile(cache_path, dtype=np.uint8).reshape(
                result.sample_count, 328, 480, 3
            )
        return result, frames

    def test_normalize_image_dir(self):
        self.assertEqual(normalize_image_dir("."), "")
        self.assertEqual(normalize_image_dir("./camera/front/"), "camera/front")
        for invalid in ("/camera/front", "../front", "camera/../front"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    normalize_image_dir(invalid)

    def test_natural_order_has_deterministic_numeric_ties(self):
        values = ["clip10.tar", "clip2.tar", "clip02.tar", "clip1.tar"]
        self.assertEqual(sorted(values, key=natural_key),
                         ["clip1.tar", "clip02.tar", "clip2.tar", "clip10.tar"])

    def test_depth_and_supported_suffixes(self):
        expected = []
        for depth in range(6):
            directory = self.root.joinpath(*[f"level{i}" for i in range(depth)])
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"clip{depth}.tar"
            path.touch()
            if depth <= 4:
                expected.append(path)
        for extension in (".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz"):
            (self.root / ("excluded" + extension)).touch()
        (self.root / "ignore.zip").touch()
        self.assertEqual(set(discover_archives(self.root, 4)), set(expected))
        self.assertEqual(set(discover_archives(self.root, 0)),
                         {self.root / "clip0.tar"})

    def test_directory_symlink_is_not_followed(self):
        outer = self.root / "external"
        outer.mkdir()
        (outer / "hidden.tar").touch()
        scanned = self.root / "scanned"
        scanned.mkdir()
        (scanned / "shortcut").symlink_to(outer, target_is_directory=True)
        self.assertEqual(discover_archives(scanned, 4), [])

    def test_archive_paths_are_naturally_sorted(self):
        for name in ("clip10.tar", "clip2.tar", "clip1.tar"):
            (self.root / name).touch()
        self.assertEqual([p.name for p in discover_archives(self.root, 0)],
                         ["clip1.tar", "clip2.tar", "clip10.tar"])

    def test_exact_directory_boundary_nested_images_and_regular_files_only(self):
        path = self.archive([
            ("./camera/front/frame1.png", png(20)),
            ("camera/front/nested/frame2.png", png(40)),
            ("camera/front_left/frame3.png", png(60)),
            ("other/camera/front/frame4.png", png(80)),
            ("camera/front/notes.txt", b"not an image"),
        ])
        with tarfile.open(path, "a") as archive:
            for kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
                info = tarfile.TarInfo(f"camera/front/link{kind!r}.png")
                info.type = kind
                info.linkname = "camera/front/frame1.png"
                archive.addfile(info)
        result, frames = self.prepare(path, source_fps=1, sample_fps=1)
        self.assertEqual((result.image_count, result.sample_count, result.valid_count),
                         (2, 2, 2))
        self.assertEqual(frames[:, 164, 240, 0].tolist(), [20, 40])
        self.assertEqual(result.errors, [])

    def test_natural_sampling_does_not_decode_unselected_corruption(self):
        # The physically first entry is frame10; temporal order comes from the name.
        members = []
        for index in reversed(range(21)):
            data = png(index + 10) if index % 10 == 0 else b"broken PNG"
            members.append((f"camera/front/frame{index}.png", data))
        path = self.archive(members)
        result, frames = self.prepare(path)
        self.assertEqual((result.image_count, result.sample_count, result.valid_count),
                         (21, 3, 3))
        self.assertEqual(result.errors, [])
        self.assertEqual(frames[:, 164, 240, 0].tolist(), [10, 20, 30])

    def test_fractional_sampling_keeps_ceil_count_and_floor_positions(self):
        path = self.archive([
            (f"camera/front/{index}.png", png(index + 20)) for index in range(12)
        ])
        result, frames = self.prepare(path, source_fps=10, sample_fps=3)
        self.assertEqual((result.sample_count, result.valid_count), (4, 4))
        self.assertEqual(frames[:, 164, 240, 0].tolist(), [20, 23, 26, 30])

    def test_compressed_archives_are_unsupported_without_opening_them(self):
        for name, mode in (("input.tgz", "w:gz"),
                           ("input.tar.bz2", "w:bz2"),
                           ("input.tar.xz", "w:xz")):
            with self.subTest(name=name):
                packed = self.archive([("camera/front/0.png", png(40))], name=name, mode=mode)
                with mock.patch("tarvideo.archive.tarfile.open") as opened:
                    result, frames = self.prepare(packed)
                opened.assert_not_called()
                self.assertEqual((result.sample_count, result.valid_count), (0, 0))
                self.assertTrue(result.errors)
                self.assertIsNone(frames)
                self.assertFalse(result.cache_path.exists())

    def test_compressed_data_disguised_as_tar_is_not_decompressed(self):
        path = self.archive([("camera/front/0.png", png(40))], "disguised.tar", "w:gz")
        result, frames = self.prepare(path)
        self.assertEqual((result.sample_count, result.valid_count), (0, 0))
        self.assertTrue(result.errors)
        self.assertIsNone(frames)
        self.assertFalse(result.cache_path.exists())

    def test_tar_root_cannot_be_selected_as_a_camera(self):
        path = self.archive([("camera/front/0.png", png(40))])
        for directory in ("", ".", "./"):
            with self.subTest(directory=directory):
                with self.assertRaisesRegex(ValueError, "one camera folder"):
                    prepare_clip(path, directory, self.root / "root.rgb")

    def test_twelve_cameras_only_selected_folder_is_read_and_sampled(self):
        members = []
        expected_names = [f"camera/front/frame{index}.png" for index in (20, 10, 0)]
        expected_payloads = [png(index + 10) for index in (20, 10, 0)]
        for index in reversed(range(21)):
            payload = png(index + 10) if index % 10 == 0 else b"unselected target image"
            members.append((f"camera/front/frame{index}.png", payload))
            for camera_index in range(1, 12):
                members.append((f"camera/camera{camera_index}/frame{index}.png", b"other camera image"))
            members.append((f"camera/front_left/frame{index}.png", b"similar folder image"))
            members.append((f"other/camera/front/frame{index}.png", b"different hierarchy image"))
        path = self.archive(members)
        original_open = tarfile.open
        original_extract = tarfile.TarFile.extractfile
        with mock.patch("tarvideo.archive.tarfile.open", wraps=original_open) as opened, \
             mock.patch.object(tarfile.TarFile, "extractfile", autospec=True, side_effect=original_extract) as extracted, \
             mock.patch("tarvideo.archive._decode_image", wraps=archive_module._decode_image) as decoded:
            result, frames = self.prepare(path)
        opened.assert_called_once()
        self.assertEqual(opened.call_args.args, (path,))
        self.assertEqual(opened.call_args.kwargs["mode"], "r:")
        self.assertIsInstance(opened.call_args.kwargs["fileobj"], archive_module._ReadModeFile)
        self.assertEqual((result.image_count, result.sample_count, result.valid_count), (21, 3, 3))
        self.assertEqual(result.errors, [])
        self.assertEqual([call.args[1].name for call in extracted.call_args_list], expected_names)
        self.assertCountEqual([call.args[0] for call in decoded.call_args_list], expected_payloads)
        self.assertEqual(result.physical_reads, 3)
        self.assertEqual(frames[:, 164, 240, 0].tolist(), [10, 20, 30])

    def test_duplicate_names_keep_distinct_physical_members(self):
        # Reading extractfile(name) would incorrectly produce the last image twice.
        path = self.archive([
            ("camera/front/same.png", png(50)),
            ("camera/front/same.png", png(180)),
        ], name="duplicate.tar")
        result, frames = self.prepare(path, source_fps=1, sample_fps=1)
        self.assertEqual((result.sample_count, result.valid_count), (2, 2))
        self.assertEqual(frames[:, 164, 240, 0].tolist(), [50, 180])

    def test_corrupt_selected_image_preserves_following_sample_position(self):
        path = self.archive([
            (f"camera/front/{index}.png", b"broken" if index == 10 else png(index + 10))
            for index in range(21)
        ])
        result, frames = self.prepare(path)
        self.assertEqual((result.image_count, result.sample_count, result.valid_count),
                         (21, 3, 2))
        self.assertTrue(result.errors)
        self.assertEqual(int(frames[0, 164, 240, 0]), 10)
        self.assertEqual(int(frames[2, 164, 240, 0]), 30)

    def test_empty_directory_and_broken_archive_report_errors(self):
        empty = self.archive([("another/front/0.png", png(20))])
        broken = self.root / "broken.tar"
        broken.write_bytes(b"this is not a tar file")
        for path in (empty, broken):
            with self.subTest(path=path):
                result, _ = self.prepare(path)
                self.assertEqual(result.valid_count, 0)
                self.assertTrue(result.errors)

    def test_member_size_limit_reports_input_error(self):
        path = self.archive([("camera/front/0.png", png(40))])
        result, _ = self.prepare(path, max_member_bytes=8)
        self.assertEqual(result.valid_count, 0)
        self.assertTrue(result.errors)

    def test_pixel_limit_reports_input_error(self):
        path = self.archive([("camera/front/0.png", png(40))])
        result, _ = self.prepare(path, max_pixels=10)
        self.assertEqual(result.valid_count, 0)
        self.assertTrue(result.errors)

    def test_exif_rotation_is_applied(self):
        data = io.BytesIO()
        image = Image.new("RGB", (400, 100), (220, 0, 0))
        exif = Image.Exif()
        exif[274] = 6  # 90-degree clockwise display rotation.
        image.save(data, format="JPEG", quality=95, exif=exif)
        path = self.archive([("camera/front/0.jpg", data.getvalue())])
        result, frames = self.prepare(path)
        self.assertEqual(result.valid_count, 1)
        ys, xs = np.nonzero(frames[0, :, :, 0] > 150)
        self.assertGreater(ys.max() - ys.min(), xs.max() - xs.min())

    def test_output_io_error_is_not_swallowed_as_bad_input(self):
        path = self.archive([("camera/front/0.png", png(40))])
        # A directory is a deterministic unwritable-as-a-file target, even as root.
        with self.assertRaises(OSError):
            prepare_clip(path, "camera/front", self.root)

    def test_cancellation_before_preparation_propagates(self):
        path = self.archive([("camera/front/0.png", png(40))])
        cancelled = threading.Event()
        cancelled.set()
        cache = self.root / "cancelled.rgb"
        with self.assertRaises(CancelledError):
            prepare_clip(path, "camera/front", cache, cancel=cancelled)
        self.assertFalse(cache.exists())

    def test_cache_write_failure_is_not_swallowed(self):
        original_open = Path.open
        cache = self.root / "failed.rgb"

        class FailingWriter:
            def __init__(self, file):
                self.file = file

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.file.close()

            def close(self):
                self.file.close()

            def truncate(self, *args):
                return self.file.truncate(*args)

            def seek(self, *args):
                return self.file.seek(*args)

            def write(self, data):
                raise OSError("injected cache storage failure")

        def failing_open(path, *args, **kwargs):
            opened = original_open(path, *args, **kwargs)
            return FailingWriter(opened) if path == cache else opened

        path = self.archive([("camera/front/0.png", png(40))], "storage.tar")
        with mock.patch.object(Path, "open", new=failing_open):
            with self.assertRaisesRegex(OSError, "injected cache storage failure"):
                prepare_clip(path, "camera/front", cache)


class PagePreparationTests(unittest.TestCase):
    """HDD reads stay serial while decoding overlaps across archive boundaries."""

    # Reuse fixture helpers without running the whole ArchiveTests suite twice.
    setUp = ArchiveTests.setUp
    tearDown = ArchiveTests.tearDown
    archive = ArchiveTests.archive

    def page(self, paths, **kwargs):
        directory = self.root / "page"
        directory.mkdir(exist_ok=True)
        return archive_module.prepare_page(paths, "camera/front", directory, **kwargs)

    def frames(self, clip):
        return np.fromfile(clip.cache_path, dtype=np.uint8).reshape(
            clip.sample_count, 328, 480, 3
        )

    def test_page_reads_forward_and_restores_temporal_order(self):
        paths = [self.archive([
            (f"camera/front/{index}.png", png(index + offset))
            for index in reversed(range(21))
        ], name=f"clip{offset}.tar") for offset in (10, 40)]
        original_extract = tarfile.TarFile.extractfile
        reads = []

        def capture_extract(archive, member, *args, **kwargs):
            reads.append((Path(archive.name).name, member.offset_data))
            return original_extract(archive, member, *args, **kwargs)

        with mock.patch.object(tarfile.TarFile, "extractfile", new=capture_extract):
            clips = self.page(paths)
        self.assertEqual([clip.path for clip in clips], paths)
        self.assertEqual([name for name, _ in reads],
                         [paths[0].name] * 3 + [paths[1].name] * 3)
        for path, clip, offset in zip(paths, clips, (10, 40)):
            positions = [position for name, position in reads if name == path.name]
            self.assertEqual(positions, sorted(positions))
            self.assertEqual(clip.physical_reads, 3)
            self.assertEqual(self.frames(clip)[:, 164, 240, 0].tolist(),
                             [offset, offset + 10, offset + 20])

    def test_decoding_overlaps_across_tar_boundaries(self):
        payloads = [png(40), png(80)]
        paths = [self.archive([("camera/front/0.png", payload)], f"clip{i}.tar")
                 for i, payload in enumerate(payloads)]
        entered = [threading.Event(), threading.Event()]
        release = threading.Event()
        original_decode = archive_module._decode_image

        def blocked_decode(payload, max_pixels):
            entered[payloads.index(payload)].set()
            if not release.wait(5):
                raise RuntimeError("test decoder timed out")
            return original_decode(payload, max_pixels)

        with ThreadPoolExecutor(max_workers=2) as decoders, \
             ThreadPoolExecutor(max_workers=1) as reader, \
             mock.patch("tarvideo.archive._decode_image", side_effect=blocked_decode):
            prepared = reader.submit(self.page, paths, decode_pool=decoders,
                                     pending_bytes=sum(map(len, payloads)))
            try:
                self.assertTrue(entered[0].wait(3), "first tar did not start decoding")
                self.assertTrue(entered[1].wait(3), "reader waited for first tar decode before reading next tar")
            finally:
                release.set()
            clips = prepared.result(timeout=10)
        self.assertEqual([clip.valid_count for clip in clips], [1, 1])

    def test_pending_payload_bytes_are_bounded_with_parallel_decoders(self):
        payloads = [png(40), png(80), png(120), png(160)]
        path = self.archive([(f"camera/front/{i}.png", payload)
                             for i, payload in enumerate(payloads)])
        budget = max(map(len, payloads)) * 2
        release = threading.Event()
        two_active = threading.Event()
        lock = threading.Lock()
        active_bytes = 0
        peak_bytes = 0
        active_jobs = 0
        original_decode = archive_module._decode_image

        def blocked_decode(payload, max_pixels):
            nonlocal active_bytes, peak_bytes, active_jobs
            with lock:
                active_bytes += len(payload)
                active_jobs += 1
                peak_bytes = max(peak_bytes, active_bytes)
                if active_jobs >= 2:
                    two_active.set()
            try:
                if not release.wait(5):
                    raise RuntimeError("test decoder timed out")
                return original_decode(payload, max_pixels)
            finally:
                with lock:
                    active_bytes -= len(payload)
                    active_jobs -= 1

        with ThreadPoolExecutor(max_workers=4) as decoders, \
             ThreadPoolExecutor(max_workers=1) as reader, \
             mock.patch("tarvideo.archive._decode_image", side_effect=blocked_decode):
            prepared = reader.submit(self.page, [path], source_fps=1, sample_fps=1,
                                     decode_pool=decoders, pending_bytes=budget)
            try:
                self.assertTrue(two_active.wait(3), "JPEG decoding did not run in parallel")
            finally:
                release.set()
            clip = prepared.result(timeout=10)[0]
        self.assertEqual(clip.valid_count, len(payloads))
        self.assertGreater(clip.peak_pending_bytes, 0)
        self.assertLessEqual(clip.peak_pending_bytes, budget)
        self.assertLessEqual(peak_bytes, budget)

    def test_eight_megapixel_jpeg_is_decoded_to_small_cache(self):
        data = io.BytesIO()
        image = Image.new("RGB", (3840, 2160), (40, 90, 150))
        image.save(data, format="JPEG", quality=90)
        path = self.archive([("camera/front/0.jpg", data.getvalue())])
        clip = self.page([path])[0]
        self.assertEqual((clip.valid_count, clip.physical_reads), (1, 1))
        self.assertEqual(clip.cache_path.stat().st_size, 480 * 328 * 3)
        np.testing.assert_allclose(self.frames(clip)[0, 164, 240], [40, 90, 150], atol=3)

    def test_page_cache_cap_is_fatal_resource_error(self):
        paths = [self.archive([("camera/front/0.png", png(40))], f"clip{i}.tar")
                 for i in range(2)]
        with self.assertRaises(RuntimeError):
            self.page(paths, cache_limit_bytes=2 * 480 * 328 * 3 - 1)

    def test_one_payload_larger_than_pending_budget_is_fatal(self):
        payload = png(40)
        path = self.archive([("camera/front/0.png", payload)])
        with self.assertRaises(RuntimeError):
            self.page([path], pending_bytes=len(payload) - 1)

    def test_cancellation_while_byte_budget_is_full_propagates(self):
        payload = png(40)
        path = self.archive([("camera/front/0.png", payload), ("camera/front/1.png", payload)])
        started = threading.Event()
        release = threading.Event()
        cancelled = threading.Event()
        original_decode = archive_module._decode_image

        def blocked_decode(payload, max_pixels):
            started.set()
            if not release.wait(5):
                raise RuntimeError("test decoder timed out")
            return original_decode(payload, max_pixels)

        with ThreadPoolExecutor(max_workers=1) as decoders, \
             ThreadPoolExecutor(max_workers=1) as reader, \
             mock.patch("tarvideo.archive._decode_image", side_effect=blocked_decode):
            prepared = reader.submit(self.page, [path], source_fps=1, sample_fps=1,
                                     decode_pool=decoders, pending_bytes=len(payload),
                                     cancel=cancelled)
            try:
                self.assertTrue(started.wait(3))
                cancelled.set()
            finally:
                release.set()
            with self.assertRaises(CancelledError):
                prepared.result(timeout=10)


class ReadModeAndTuningTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def tar(self, members, name="input.tar"):
        path = self.root / name
        with tarfile.open(path, "w") as output:
            for name, payload in members:
                member = tarfile.TarInfo(name)
                member.size = len(payload)
                output.addfile(member, io.BytesIO(payload))
        return path

    @staticmethod
    def jpeg(value):
        output = io.BytesIO()
        Image.new("RGB", (64, 48), (value, 10, 20)).save(output, format="JPEG")
        return output.getvalue()

    def test_read_modes_preserve_output_and_forward_member_order(self):
        path = self.tar([
            item for index in reversed(range(21)) for item in (
                (f"camera/rear/{index}.jpg", b"ignored camera" * 1000),
                (f"camera/front/{index}.jpg", self.jpeg(index + 30)),
            )
        ])
        original_extract = tarfile.TarFile.extractfile
        results = []
        for mode in ("seek", "bounded", "sequential"):
            with mock.patch.object(tarfile.TarFile, "extractfile", autospec=True,
                                   side_effect=original_extract) as extracted:
                clip = archive_module.prepare_page([path], "camera/front", self.root / mode,
                                                   read_mode=mode)[0]
            positions = [call.args[1].offset_data for call in extracted.call_args_list]
            self.assertEqual(positions, sorted(positions))
            self.assertTrue(all(call.args[1].name.startswith("camera/front/") for call in extracted.call_args_list))
            self.assertEqual((clip.header_count, clip.sample_count, clip.valid_count), (42, 3, 3))
            self.assertEqual(clip.errors, [])
            for field in ("header_seconds", "read_seconds", "decode_wait_seconds", "cache_write_seconds"):
                self.assertGreaterEqual(getattr(clip, field), 0)
            self.assertGreater(clip.read_bytes, 3 * len(self.jpeg(40)))
            self.assertEqual(clip.read_bytes, clip.header_read_bytes + clip.payload_read_bytes)
            results.append(clip)
        self.assertEqual(results[0].cache_path.read_bytes(), results[1].cache_path.read_bytes())
        self.assertEqual(results[0].cache_path.read_bytes(), results[2].cache_path.read_bytes())
        self.assertGreater(results[1].read_bytes, results[0].read_bytes)
        self.assertGreaterEqual(results[2].read_bytes, results[1].read_bytes)

    def test_sequential_headers_do_not_reread_other_camera_payload_gaps(self):
        members = []
        selected_bytes = 0
        for index in reversed(range(21)):
            jpeg = self.jpeg(index + 30)
            if index % 10 == 0:
                selected_bytes += len(jpeg)
            members.append((f"camera/front/{index}.jpg", jpeg))
            for camera in range(11):
                members.append((f"camera/other{camera}/{index}.jpg", b"x" * 32768))
        path = self.tar(members)
        original_open = Path.open
        outputs = []
        for mode in ("seek", "sequential"):
            state = {"reads": [], "header_bytes_before_rewind": None, "bytes": 0}

            class TrackingSource:
                def __init__(self, source):
                    self.source = source

                def __getattr__(self, name):
                    return getattr(self.source, name)

                def read(self, size=-1):
                    offset = self.source.tell()
                    data = self.source.read(size)
                    state["reads"].append((offset, len(data)))
                    state["bytes"] += len(data)
                    return data

                def seek(self, offset, whence=0):
                    before = self.source.tell()
                    after = self.source.seek(offset, whence)
                    if after < before and state["header_bytes_before_rewind"] is None:
                        state["header_bytes_before_rewind"] = state["bytes"]
                    return after

            def tracked_open(opened_path, *args, **kwargs):
                source = original_open(opened_path, *args, **kwargs)
                return TrackingSource(source) if opened_path == path else source

            with mock.patch.object(Path, "open", new=tracked_open):
                clip = archive_module.prepare_page([path], "camera/front", self.root / mode,
                                                   read_mode=mode)[0]
            self.assertEqual(clip.valid_count, 3)
            self.assertEqual(clip.errors, [])
            self.assertEqual(clip.read_bytes, sum(size for _, size in state["reads"]))
            self.assertEqual(clip.header_read_bytes, state["header_bytes_before_rewind"])
            self.assertEqual(clip.payload_read_bytes, selected_bytes)
            self.assertEqual(state["bytes"] - state["header_bytes_before_rewind"], selected_bytes)
            if mode == "sequential":
                self.assertGreater(clip.header_read_bytes, path.stat().st_size * .95)
                self.assertLessEqual(clip.read_bytes, path.stat().st_size + selected_bytes)
                self.assertLess(clip.read_bytes, path.stat().st_size * 1.1)
            outputs.append(clip.cache_path.read_bytes())
        self.assertEqual(outputs[0], outputs[1])

    def test_header_byte_metrics_include_initial_and_later_parse_failures(self):
        invalid = self.root / "invalid.tar"
        invalid.write_bytes(b"broken tar header")
        truncated = self.root / "truncated.tar"
        member = tarfile.TarInfo("camera/front/0.jpg")
        member.size = 1024 * 1024
        truncated.write_bytes(member.tobuf() + self.jpeg(40))
        for path in (invalid, truncated):
            for mode in ("seek", "sequential"):
                with self.subTest(path=path.name, mode=mode):
                    clip = prepare_clip(path, "camera/front", self.root / "failure.rgb", read_mode=mode)
                    self.assertTrue(clip.errors)
                    self.assertEqual(clip.valid_count, 0)
                    self.assertGreater(clip.header_read_bytes, 0)
                    self.assertEqual(clip.read_bytes, clip.header_read_bytes)
                    self.assertEqual(clip.payload_read_bytes, 0)
                    expected = path.stat().st_size if path == invalid or mode == "sequential" else 512
                    self.assertEqual(clip.header_read_bytes, expected)

    def test_invalid_read_mode_is_rejected(self):
        path = self.tar([("camera/front/0.jpg", self.jpeg(40))])
        with self.assertRaisesRegex(ValueError, "read_mode"):
            prepare_clip(path, "camera/front", self.root / "bad.rgb", read_mode="unknown")

    def test_queue_bound_reads_current_dynamic_pool_size(self):
        path = self.tar([(f"camera/front/{index}.jpg", self.jpeg(index + 40)) for index in range(8)])
        with ThreadPoolExecutor(max_workers=2) as executor:
            class PoolProxy:
                reads = 0

                @property
                def _max_workers(self):
                    self.reads += 1
                    return 1 if self.reads < 2 else 2

                def submit(self, *args, **kwargs):
                    return executor.submit(*args, **kwargs)
            proxy = PoolProxy()
            clip = archive_module.prepare_page([path], "camera/front", self.root / "dynamic",
                                               source_fps=1, sample_fps=1, decode_pool=proxy)[0]
        self.assertEqual(clip.valid_count, 8)
        self.assertGreater(proxy.reads, 1)

    def test_sampling_keeps_bounded_target_jpeg_sequence(self):
        members = []
        expected = {}
        for index in reversed(range(21)):
            payload = self.jpeg(index + 30)
            expected[index] = payload
            members.extend([(f"camera/front/{index}.jpg", payload),
                            (f"camera/front_left/{index}.jpg", b"not JPEG"),
                            (f"camera/rear/{index}.jpg", b"other camera")])
        path = self.tar(members)
        sample = archive_module.sample_for_tuning([path], "camera/front", time.monotonic() + 3,
                                                  max_images=2, max_payload_bytes=4096)
        self.assertEqual(sample.payloads, [expected[10], expected[20]])
        self.assertEqual(sample.report["images"], 2)
        self.assertEqual(sample.report["target_jpegs_seen"], 11)
        self.assertLessEqual(sample.report["payload_read_bytes"], 4096)
        self.assertEqual(sample.report["cache_state"], "uncontrolled")
        self.assertFalse(sample.report["count_complete"])
        self.assertIsNone(sample.report["estimated_target_images_per_archive"])

    def test_sampling_header_and_scan_limits_stop_before_late_camera(self):
        path = self.tar([(f"camera/rear/{index}.jpg", b"x" * 8192) for index in range(8)] +
                        [("camera/front/0.jpg", self.jpeg(40))])
        for limits, expected_reason in (({"max_headers": 3}, "header_limit"),
                                        ({"max_scan_bytes": 4096}, "scan_byte_limit")):
            with self.subTest(limits=limits):
                sample = archive_module.sample_for_tuning([path], "camera/front", time.monotonic() + 3, **limits)
                self.assertEqual(sample.payloads, [])
                self.assertEqual(sample.report["status"], "fallback")
                self.assertEqual(sample.report["reason"], expected_reason)
                self.assertLessEqual(sample.report["header_reads"], limits.get("max_headers", 2048))
                self.assertLessEqual(sample.report["scan_bytes"], limits.get("max_scan_bytes", 256 * 1024 ** 2))

    def test_sampling_payload_limit_does_not_read_oversized_jpeg(self):
        path = self.tar([("camera/front/0.jpg", self.jpeg(40))])
        sample = archive_module.sample_for_tuning([path], "camera/front", time.monotonic() + 3,
                                                  max_payload_bytes=16)
        self.assertEqual(sample.payloads, [])
        self.assertEqual(sample.report["payload_read_bytes"], 0)
        self.assertTrue(sample.report["diagnostics"])

    def test_sampling_expired_deadline_does_not_open_input(self):
        with mock.patch.object(Path, "open", side_effect=AssertionError("unexpected input open")):
            sample = archive_module.sample_for_tuning([self.root / "input.tar"], "camera/front", time.monotonic() - 1)
        self.assertEqual(sample.payloads, [])
        self.assertEqual(sample.report["reason"], "deadline")
        self.assertEqual(sample.report["read_bytes"], 0)

    def test_sampling_oversized_pax_metadata_is_bounded(self):
        path = self.root / "metadata.tar"
        header = tarfile.TarInfo("pax")
        header.type = tarfile.XHDTYPE
        header.size = 2 * 1024 ** 2
        path.write_bytes(header.tobuf(format=tarfile.USTAR_FORMAT) + b"x" * 512)
        sample = archive_module.sample_for_tuning([path], "camera/front", time.monotonic() + 3)
        self.assertEqual(sample.payloads, [])
        self.assertEqual(sample.report["reason"], "metadata_record_limit")
        self.assertLessEqual(sample.report["read_bytes"], 1024)

    def test_read_mode_benchmark_alternates_order_and_keeps_default_for_small_difference(self):
        path = self.root / "ranges.tar"
        path.write_bytes(b"x" * 16384)
        sample = archive_module.ProbeSample([], {"region_header_offsets": [[0, 4096], [8192, 12288]]},
                                            [(path, 0, 4608), (path, 8192, 12800)])
        payload = path.read_bytes()
        for discard_delay, expected_mode in ((0.003, "bounded"), (0.009, "seek")):
            with self.subTest(discard_delay=discard_delay):
                clock = [0.0]

                class TimedReader(io.BytesIO):
                    def seek(self, offset, whence=0):
                        target = offset if whence == 0 else self.tell() + offset
                        if target != self.tell():
                            clock[0] += 0.01
                        return super().seek(offset, whence)

                    def read(self, size=-1):
                        clock[0] += discard_delay if size > 512 else 0.001
                        return super().read(size)

                with mock.patch.object(Path, "open", side_effect=lambda *args, **kwargs: TimedReader(payload)), \
                     mock.patch("tarvideo.archive.time.monotonic", side_effect=lambda: clock[0]):
                    report = archive_module.benchmark_read_modes(sample, 100)
                self.assertEqual(report["selected_mode"], expected_mode)
                self.assertEqual([trial["mode"] for trial in report["trials"]],
                                 ["seek", "bounded", "bounded", "seek"])
                self.assertEqual(report["cache_state"], "uncontrolled")
                self.assertLessEqual(report["read_bytes"], report["byte_limit"])

    def test_failed_read_mode_trials_are_not_selected_as_a_winner(self):
        sample = archive_module.ProbeSample([], {}, [(self.root / "missing.tar", 0, 4096)])
        report = archive_module.benchmark_read_modes(sample, time.monotonic() + 3)
        self.assertEqual(report["selected_mode"], "seek")
        self.assertFalse(report["chosen_from_trials"])
        self.assertTrue(all(trial["status"] == "failed" for trial in report["trials"]))

    def test_bounded_forward_gap_accepts_64k_and_seeks_for_one_more_byte(self):
        self.assertEqual(archive_module.BOUNDED_FORWARD_GAP, 64 * 1024)
        for gap in (64 * 1024, 64 * 1024 + 1):
            with self.subTest(gap=gap):
                source = io.BytesIO(b"x" * gap)
                measured = archive_module._ReadModeFile(source, "bounded")
                self.assertEqual(measured.seek(gap), gap)
                discarded = gap if gap == 64 * 1024 else 0
                self.assertEqual(measured.bytes_read, discarded)
                self.assertEqual(measured.discard_bytes, discarded)
                self.assertEqual(measured.discard_budget.used, discarded)
                self.assertEqual(measured.seek_count, int(discarded == 0))
                self.assertFalse(source.closed)

    def test_bounded_budget_switches_whole_gap_to_seek_without_partial_discard(self):
        self.assertEqual(archive_module._DiscardBudget().limit, 16 * 1024 ** 2)
        budget = archive_module._DiscardBudget(limit=12)
        measured = archive_module._ReadModeFile(io.BytesIO(b"x" * 100), "bounded",
                                                discard_budget=budget)
        measured.seek(8)
        self.assertEqual((budget.used, measured.discard_bytes, measured.seek_count), (8, 8, 0))
        measured.seek(16)  # Eight-byte gap exceeds the four-byte allowance.
        self.assertEqual((budget.used, measured.discard_bytes, measured.seek_count), (8, 8, 1))
        measured.seek(20)  # The remaining four-byte gap still fits.
        self.assertEqual((budget.used, measured.discard_bytes, measured.seek_count), (12, 12, 1))
        measured.seek(21)
        self.assertEqual((budget.used, measured.discard_bytes, measured.seek_count), (12, 12, 2))

    def test_direct_metadata_reads_do_not_consume_discard_allowance(self):
        budget = archive_module._DiscardBudget(limit=8)
        measured = archive_module._ReadModeFile(io.BytesIO(b"x" * 8192), "bounded",
                                                discard_budget=budget)
        self.assertEqual(len(measured.read(512)), 512)
        self.assertEqual(len(measured.read(4096)), 4096)
        self.assertEqual((budget.used, measured.discard_bytes), (0, 0))
        measured.seek(4616)
        self.assertEqual((measured.bytes_read, measured.discard_bytes, budget.used), (4616, 8, 8))

    def test_seek_and_explicit_sequential_modes_preserve_their_policies(self):
        for mode, expected_bytes, expected_seeks in (("seek", 0, 1), ("sequential", 32, 0)):
            with self.subTest(mode=mode):
                budget = archive_module._DiscardBudget(limit=4)
                measured = archive_module._ReadModeFile(io.BytesIO(b"x" * 100), mode,
                                                        discard_budget=budget)
                measured.seek(32)
                self.assertEqual(measured.bytes_read, expected_bytes)
                self.assertEqual(measured.discard_bytes, expected_bytes)
                self.assertEqual(measured.seek_count, expected_seeks)
                self.assertEqual(budget.used, 0)

    def test_failed_discard_read_counts_only_completed_bytes(self):
        class ReadFailure(io.BytesIO):
            calls = 0

            def read(self, size=-1):
                self.calls += 1
                if self.calls > 1:
                    raise OSError("injected read failure")
                return super().read(min(size, 4))

        source = ReadFailure(b"x" * 100)
        budget = archive_module._DiscardBudget(limit=20)
        measured = archive_module._ReadModeFile(source, "bounded", discard_budget=budget)
        with self.assertRaisesRegex(OSError, "injected read failure"):
            measured.seek(8)
        self.assertEqual((measured.bytes_read, measured.discard_bytes, budget.used), (4, 4, 4))
        self.assertEqual((measured.seek_count, source.tell()), (0, 4))
        self.assertFalse(source.closed)  # The reader owns the source handle.

    def test_failed_underlying_seek_counts_attempt_without_spending_budget(self):
        class SeekFailure(io.BytesIO):
            def seek(self, *args):
                raise OSError("injected seek failure")

        source = SeekFailure(b"x" * 100)
        budget = archive_module._DiscardBudget(limit=20)
        measured = archive_module._ReadModeFile(source, "bounded", discard_budget=budget)
        with self.assertRaisesRegex(OSError, "injected seek failure"):
            measured.seek(64 * 1024 + 1)
        self.assertEqual((measured.bytes_read, measured.discard_bytes, budget.used), (0, 0, 0))
        self.assertEqual((measured.seek_count, source.tell()), (1, 0))
        self.assertFalse(source.closed)

    def test_cancelled_partial_discard_preserves_stats_and_budget(self):
        cancelled = threading.Event()

        class CancelAfterRead(io.BytesIO):
            def read(self, size=-1):
                data = super().read(min(size, 4))
                cancelled.set()
                return data

        source = CancelAfterRead(b"x" * 100)
        budget = archive_module._DiscardBudget(limit=20)
        measured = archive_module._ReadModeFile(source, "bounded", cancelled, discard_budget=budget)
        with self.assertRaises(CancelledError):
            measured.seek(8)
        self.assertEqual((measured.bytes_read, measured.discard_bytes, budget.used), (4, 4, 4))
        self.assertEqual((measured.seek_count, source.tell()), (0, 4))
        with self.assertRaises(CancelledError):
            measured.seek(0)
        self.assertEqual(measured.seek_count, 0)
        self.assertFalse(source.closed)

    def test_header_stats_freeze_before_selected_payload_seeks(self):
        path = self.tar([(f"camera/front/{index}.jpg", self.jpeg(index + 30))
                         for index in reversed(range(21))])
        original_extract = tarfile.TarFile.extractfile
        for mode in ("seek", "bounded", "sequential"):
            with self.subTest(mode=mode):
                snapshots = []

                def capture_header_end(source, member, *args, **kwargs):
                    measured = source.fileobj
                    snapshots.append((measured, measured.bytes_read,
                                      measured.discard_bytes, measured.seek_count))
                    return original_extract(source, member, *args, **kwargs)

                with mock.patch.object(tarfile.TarFile, "extractfile", new=capture_header_end):
                    clip = prepare_clip(path, "camera/front", self.root / f"freeze-{mode}.rgb",
                                        read_mode=mode)
                measured, read_bytes, discard_bytes, seek_count = snapshots[0]
                self.assertEqual((clip.header_read_bytes, clip.header_discard_bytes, clip.header_seek_count),
                                 (read_bytes, discard_bytes, seek_count))
                self.assertGreater(measured.seek_count, clip.header_seek_count)
                self.assertEqual(measured.discard_bytes, clip.header_discard_bytes)
                self.assertEqual(clip.payload_read_bytes, sum(len(self.jpeg(index + 30))
                                                            for index in (0, 10, 20)))

    def test_failed_or_cancelled_header_scan_closes_input_and_preserves_metrics(self):
        path = self.tar([("camera/front/0.jpg", self.jpeg(40)),
                         ("camera/front/1.jpg", self.jpeg(80))])
        payload = path.read_bytes()
        original_open = Path.open
        original_reader = archive_module._ReadModeFile
        for failure in ("read", "seek", "cancel"):
            with self.subTest(failure=failure):
                cancelled = threading.Event()
                readers = []

                class FaultySource(io.BytesIO):
                    read_calls = 0

                    def read(self, size=-1):
                        self.read_calls += 1
                        if self.read_calls > 1 and failure == "read":
                            raise OSError("injected header read failure")
                        data = super().read(size)
                        if self.read_calls > 1 and failure == "cancel":
                            cancelled.set()
                        return data

                    def seek(self, offset, whence=0):
                        if failure == "seek":
                            raise OSError("injected header seek failure")
                        return super().seek(offset, whence)

                source = FaultySource(payload)

                def open_input(opened_path, *args, **kwargs):
                    return source if opened_path == path else original_open(opened_path, *args, **kwargs)

                def record_reader(*args, **kwargs):
                    reader = original_reader(*args, **kwargs)
                    readers.append(reader)
                    return reader

                with mock.patch.object(Path, "open", new=open_input), \
                     mock.patch("tarvideo.archive._ReadModeFile", side_effect=record_reader):
                    if failure == "cancel":
                        with self.assertRaises(CancelledError):
                            prepare_clip(path, "camera/front", self.root / "cancel.rgb",
                                         read_mode="bounded", cancel=cancelled)
                    else:
                        clip = prepare_clip(path, "camera/front", self.root / "failure.rgb",
                                            read_mode="seek" if failure == "seek" else "bounded")
                        self.assertTrue(clip.errors)
                        self.assertEqual(clip.header_read_bytes, readers[0].bytes_read)
                        self.assertEqual(clip.header_discard_bytes, readers[0].discard_bytes)
                        self.assertEqual(clip.header_seek_count, readers[0].seek_count)
                        self.assertEqual(clip.payload_read_bytes, 0)
                self.assertTrue(source.closed)
                self.assertLessEqual(readers[0].discard_budget.used, readers[0].discard_budget.limit)

    def test_calibration_shares_tar_discard_budget_across_two_regions(self):
        path = self.root / "shared.tar"
        path.write_bytes(b"x" * 16384)
        sample = archive_module.ProbeSample([], {"region_header_offsets": [[0, 4096], [8192, 12288]]},
                                            [(path, 0, 4608), (path, 8192, 12800)])
        original_budget = archive_module._DiscardBudget
        original_guard = archive_module._CalibrationReadFile
        global_budgets = []

        def record_guard(source, deadline, budget):
            global_budgets.append(budget)
            return original_guard(source, deadline, budget)

        with mock.patch("tarvideo.archive._DiscardBudget", side_effect=lambda: original_budget(limit=5000)), \
             mock.patch("tarvideo.archive._CalibrationReadFile", side_effect=record_guard):
            report = archive_module.benchmark_read_modes(sample, time.monotonic() + 3)
        bounded = [trial for trial in report["trials"] if trial["mode"] == "bounded"]
        self.assertEqual([(trial["discard_budget_before"], trial["discard_budget_after"])
                          for trial in bounded], [(0, 3584), (3584, 3584)])
        self.assertEqual([trial["discard_bytes"] for trial in bounded], [3584, 0])
        self.assertEqual(list(report["discard_bytes_per_tar"].values()), [3584])
        self.assertTrue(all(budget is global_budgets[0] for budget in global_budgets))
        self.assertEqual(global_budgets[0]["limit"], 32 * 1024 ** 2)
        self.assertEqual(report["read_bytes"], sum(trial["bytes"] for trial in report["trials"]))
        self.assertLessEqual(report["read_bytes"], report["byte_limit"])

    def test_expired_calibration_does_not_open_inputs_and_keeps_seek(self):
        sample = archive_module.ProbeSample([], {}, [(self.root / "unopened.tar", 0, 4096)])
        with mock.patch.object(Path, "open", side_effect=AssertionError("expired probe opened input")):
            report = archive_module.benchmark_read_modes(sample, time.monotonic() - 1)
        self.assertEqual(report["selected_mode"], "seek")
        self.assertFalse(report["chosen_from_trials"])
        self.assertEqual(report["reason"], "deadline")
        self.assertEqual((report["read_bytes"], report["trials"]), (0, []))

    def test_failed_later_calibration_region_falls_back_and_closes_all_handles(self):
        path = self.root / "short.tar"
        sample = archive_module.ProbeSample([], {"region_header_offsets": [[0, 4096], [8192, 12288]]},
                                            [(path, 0, 4608), (path, 8192, 12800)])
        handles = []

        def open_source(*args, **kwargs):
            source = io.BytesIO(b"x" * 8192)
            handles.append(source)
            return source

        with mock.patch.object(Path, "open", side_effect=open_source):
            report = archive_module.benchmark_read_modes(sample, time.monotonic() + 3)
        self.assertEqual([trial["status"] for trial in report["trials"]],
                         ["success", "success", "failed", "failed"])
        self.assertEqual(report["selected_mode"], "seek")
        self.assertFalse(report["chosen_from_trials"])
        self.assertEqual(report["reason"], "failed_or_incomplete_trials_fallback_seek")
        self.assertTrue(all(source.closed for source in handles))


class SuffixSelectionSafetyTests(unittest.TestCase):
    """Configuration errors and ambiguous camera selectors fail without mixing data."""

    setUp = ReadModeAndTuningTests.setUp
    tar = ReadModeAndTuningTests.tar
    jpeg = staticmethod(ReadModeAndTuningTests.jpeg)

    def test_invalid_image_dir_mode_is_rejected_before_any_file_or_cache_access(self):
        path = self.root / "unopened.tar"
        cache = self.root / "uncreated-cache"
        operations = (
            lambda mode: archive_module.prepare_clip(path, "cam undis", cache / "clip.rgb",
                                                      image_dir_mode=mode),
            lambda mode: archive_module.prepare_page([path], "cam undis", cache,
                                                      image_dir_mode=mode),
            lambda mode: archive_module.sample_for_tuning([path], "cam undis", time.monotonic() + 3,
                                                           image_dir_mode=mode),
        )
        for index, operation in enumerate(operations):
            for mode in ("suffixx", "", None):
                with self.subTest(api=index, mode=mode), \
                     mock.patch.object(Path, "open") as opened, \
                     mock.patch.object(Path, "mkdir") as mkdir, \
                     mock.patch("tarvideo.archive.tarfile.open") as tar_opened:
                    with self.assertRaisesRegex(ValueError, "image_dir_mode"):
                        operation(mode)
                    opened.assert_not_called()
                    mkdir.assert_not_called()
                    tar_opened.assert_not_called()
        self.assertFalse(cache.exists())

    def test_ambiguity_diagnostic_bounds_candidates_and_paths_and_gives_resolution(self):
        directories = [f"entry{index:03d}/{'long-segment-' * 30}/cam undis" for index in range(40)]
        path = self.tar([(f"{directory}/0.jpg", b"") for directory in directories], "many-cameras.tar")
        with mock.patch("tarvideo.archive._decode_image") as decoded, \
             mock.patch.object(tarfile.TarFile, "extractfile") as extracted:
            with self.assertRaises(archive_module.ImageDirAmbiguityError) as raised:
                prepare_clip(path, "cam undis", self.root / "ambiguous.rgb", image_dir_mode="suffix")
        message = str(raised.exception)
        self.assertIn(str(path), message)
        self.assertIn("'cam undis'", message)
        self.assertIn("--image-dir-mode exact", message)
        self.assertIn("full relative path", message)
        self.assertIn("longer suffix", message)
        self.assertIn("additional matching directories omitted", message)
        self.assertEqual(message.count("'entry"), 16)
        self.assertNotIn(directories[0], message)  # Each long candidate path is shortened.
        self.assertNotIn("entry039", message)
        self.assertLess(len(message), 6000)
        self.assertFalse((self.root / "ambiguous.rgb").exists())
        decoded.assert_not_called()
        extracted.assert_not_called()

    def test_later_suffix_ambiguity_deletes_completed_page_cache_and_preserves_other_files(self):
        first = self.tar([("a/cam undis/0.jpg", self.jpeg(40))], "first.tar")
        ambiguous = self.tar([("b/cam undis/0.jpg", self.jpeg(80)),
                              ("c/cam undis/0.jpg", self.jpeg(120))], "ambiguous.tar")
        cache = self.root / "cache"
        cache.mkdir()
        marker = cache / "unrelated.txt"
        marker.write_text("keep this unrelated file", encoding="utf-8")
        first_cache = cache / "clip_0000.rgb"
        original_open = Path.open
        writers = []
        saw_completed_cache = []

        class ImmediatePool:
            _max_workers = 1

            def submit(self, function, *args, **kwargs):
                result = Future()
                try:
                    result.set_result(function(*args, **kwargs))
                except BaseException as exc:
                    result.set_exception(exc)
                return result

        def observed_open(opened_path, *args, **kwargs):
            if opened_path == ambiguous:
                self.assertEqual(first_cache.stat().st_size, archive_module.FRAME_BYTES)
                self.assertTrue(writers[0].closed)
                saw_completed_cache.append(True)
            opened = original_open(opened_path, *args, **kwargs)
            if args and args[0] == "w+b":
                writers.append(opened)
            return opened

        with mock.patch.object(Path, "open", new=observed_open):
            with self.assertRaises(archive_module.ImageDirAmbiguityError):
                archive_module.prepare_page([first, ambiguous], "cam undis", cache,
                                            image_dir_mode="suffix", decode_pool=ImmediatePool())
        self.assertEqual(saw_completed_cache, [True])
        self.assertEqual(list(cache.iterdir()), [marker])
        self.assertEqual(marker.read_text(encoding="utf-8"), "keep this unrelated file")
        self.assertTrue(all(writer.closed for writer in writers))

    def test_later_suffix_ambiguity_drains_decoder_before_removing_active_cache(self):
        first = self.tar([("a/cam undis/0.jpg", self.jpeg(40))], "first.tar")
        ambiguous = self.tar([("b/cam undis/0.jpg", self.jpeg(80)),
                              ("c/cam undis/0.jpg", self.jpeg(120))], "ambiguous.tar")
        cache = self.root / "active-cache"
        first_cache = cache / "clip_0000.rgb"
        decode_started = threading.Event()
        ambiguity_seen = threading.Event()
        release_decode = threading.Event()
        original_decode = archive_module._decode_image
        original_reject = archive_module._ImageDirectorySelector.reject_ambiguity

        def blocked_decode(payload, max_pixels):
            decode_started.set()
            if not release_decode.wait(5):
                raise RuntimeError("test decoder timed out")
            return original_decode(payload, max_pixels)

        def observed_reject(selector, path):
            if selector.ambiguous:
                ambiguity_seen.set()
            return original_reject(selector, path)

        with ThreadPoolExecutor(max_workers=1) as decoders, \
             ThreadPoolExecutor(max_workers=1) as reader, \
             mock.patch("tarvideo.archive._decode_image", side_effect=blocked_decode), \
             mock.patch.object(archive_module._ImageDirectorySelector, "reject_ambiguity", new=observed_reject):
            prepared = reader.submit(archive_module.prepare_page, [first, ambiguous], "cam undis", cache,
                                     image_dir_mode="suffix", decode_pool=decoders)
            try:
                self.assertTrue(decode_started.wait(3))
                self.assertTrue(ambiguity_seen.wait(3))
                self.assertTrue(first_cache.exists())
                self.assertFalse(prepared.done())
            finally:
                release_decode.set()
            with self.assertRaises(archive_module.ImageDirAmbiguityError):
                prepared.result(timeout=10)
            self.assertFalse(first_cache.exists())
            # A page error must not close the caller-owned shared decoder pool.
            self.assertEqual(decoders.submit(lambda: 7).result(timeout=3), 7)
        self.assertEqual(list(cache.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
