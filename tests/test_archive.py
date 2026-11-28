"""Archive preparation tests using tiny deterministic in-memory images."""

from __future__ import annotations

import io
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
import tarfile
import tempfile
import threading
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
        opened.assert_called_once_with(path, mode="r:")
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


if __name__ == "__main__":
    unittest.main()
