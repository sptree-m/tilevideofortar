"""Resolve populated suffix folders independently for each ordinary tar."""
from __future__ import annotations

import io
from pathlib import Path
import tarfile
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from tarvideo import archive as archive_module


def jpeg(red: int) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (24, 16), (red, 40, 80)).save(
        output, format="JPEG", quality=95, subsampling=0)
    return output.getvalue()


def regular(name, payload):
    return name, tarfile.REGTYPE, payload, ""


def directory(name):
    return name, tarfile.DIRTYPE, b"", ""


def link(name, target, kind=tarfile.SYMTYPE):
    return name, kind, b"", target


class SuffixSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="tilevideo-suffix-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def archive(self, name, members):
        path = self.root / name
        with tarfile.open(path, "w", format=tarfile.USTAR_FORMAT) as output:
            for name, kind, payload, target in members:
                member = tarfile.TarInfo(name)
                member.type, member.size, member.linkname = kind, len(payload), target
                output.addfile(member, io.BytesIO(payload) if kind == tarfile.REGTYPE else None)
        return path

    def prepare(self, path, image_dir="cam undis", **kwargs):
        return archive_module.prepare_clip(
            path, image_dir, self.root / (path.stem + ".rgb"),
            image_dir_mode="suffix", **kwargs)

    def sample(self, paths, image_dir="cam undis", **kwargs):
        return archive_module.sample_for_tuning(
            paths, image_dir, time.monotonic() + 10,
            image_dir_mode="suffix", **kwargs)

    def test_page_resolves_different_roots_and_preserves_natural_samples_and_physical_reads(self):
        paths, resolved = [], ["aaa/cam undis", "bbb/root with spaces/cam undis"]
        for tar_index, folder in enumerate(resolved):
            members = [directory(folder), directory(folder + "/")]
            for index in reversed(range(21)):
                name = f"{folder}/nested/frame {index}.JPG"
                members.extend([
                    directory(name), regular(name, jpeg(30 + tar_index * 80 + index)),
                    directory(name),
                    regular(f"{folder}_left/frame {index}.jpg", b"other camera"),
                ])
            paths.append(self.archive(f"clip {tar_index}.tar", members))

        original_extract = tarfile.TarFile.extractfile
        extracted = []
        def capture(archive, member, *args, **kwargs):
            extracted.append((Path(archive.name), member.name, member.offset_data))
            return original_extract(archive, member, *args, **kwargs)

        with patch.object(tarfile.TarFile, "extractfile", new=capture):
            clips = archive_module.prepare_page(
                paths, "cam undis", self.root / "page", image_dir_mode="suffix")
        self.assertEqual([clip.resolved_image_dir for clip in clips], resolved)
        for tar_index, (path, clip) in enumerate(zip(paths, clips)):
            self.assertEqual((clip.image_count, clip.sample_count, clip.valid_count), (21, 3, 3))
            self.assertEqual(clip.errors, [])
            self.assertEqual(clip.physical_reads, 3)
            reads = [(name, offset) for source, name, offset in extracted if source == path]
            self.assertEqual([name for name, _ in reads],
                             [f"{resolved[tar_index]}/nested/frame {index}.JPG" for index in (20, 10, 0)])
            self.assertEqual([offset for _, offset in reads], sorted(offset for _, offset in reads))
            cached = np.fromfile(clip.cache_path, dtype=np.uint8).reshape(3, 328, 480, 3)
            np.testing.assert_allclose(cached[:, 164, 240, 0],
                                       [30 + tar_index * 80 + index for index in (0, 10, 20)],
                                       atol=2, rtol=0)

    def test_component_boundaries_recursive_images_and_multicomponent_suffix(self):
        members = [
            regular("root/front/cam undis/deeper/image 1.jpg", jpeg(60)),
            regular("root/xfront/cam undis/image 1.jpg", b"similar component"),
            regular("root/front/xcam undis/image 1.jpg", b"similar final component"),
            regular("root/front/cam undis_left/image 1.jpg", b"similar prefix"),
            regular("root/front/cam undis notes/image 1.jpg", b"partial string"),
        ]
        path = self.archive("components.tar", members)
        clip = self.prepare(path, "./front/cam undis/")
        self.assertEqual(clip.resolved_image_dir, "root/front/cam undis")
        self.assertEqual((clip.image_count, clip.sample_count, clip.valid_count), (1, 1, 1))
        self.assertEqual(clip.errors, [])
        top_level = self.archive("root folder.tar", [regular("cam undis/frame.jpg", jpeg(80))])
        self.assertEqual(self.prepare(top_level).resolved_image_dir, "cam undis")

    def test_empty_directories_nonimages_and_links_do_not_create_candidates(self):
        path = self.archive("empty decoys.tar", [
            directory("empty/cam undis"), directory("empty/cam undis/"),
            directory("empty/cam undis/image.jpg"),
            regular("documents/cam undis/readme.txt", b"not an image"),
            regular("notcam undis/frame.jpg", b"not a folder component match"),
            link("symlinks/cam undis/frame.jpg", "chosen/cam undis/frame.jpg"),
            link("hardlinks/cam undis/frame.jpg", "chosen/cam undis/frame.jpg", tarfile.LNKTYPE),
            regular("chosen/cam undis/frame.jpg", jpeg(90)),
            directory("chosen/cam undis/frame.jpg"),
        ])
        clip = self.prepare(path)
        self.assertEqual(clip.resolved_image_dir, "chosen/cam undis")
        self.assertEqual((clip.image_count, clip.sample_count, clip.valid_count), (1, 1, 1))
        self.assertEqual(clip.errors, [])

    def test_no_populated_candidate_keeps_an_error_clip_without_a_cache(self):
        path = self.archive("none.tar", [
            directory("root/cam undis"),
            regular("root/cam undis/readme.txt", b"not an image"),
            link("root/cam undis/fake.jpg", "somewhere/image.jpg"),
            regular("root/cam undis_left/image.jpg", jpeg(80)),
        ])
        clip = self.prepare(path)
        self.assertEqual((clip.image_count, clip.sample_count, clip.valid_count), (0, 0, 0))
        self.assertFalse(clip.resolved_image_dir)
        self.assertTrue(clip.errors)
        self.assertFalse(clip.cache_path.exists())

    def test_zero_byte_and_corrupt_images_populate_the_selected_folder(self):
        path = self.archive("broken images.tar", [
            regular("root/cam undis/image 0.jpg", b""),
            regular("root/cam undis/image 1.jpg", b"corrupt JPEG"),
            directory("empty/cam undis/"),
        ])
        clip = self.prepare(path, source_fps=1, sample_fps=1)
        self.assertEqual(clip.resolved_image_dir, "root/cam undis")
        self.assertEqual((clip.image_count, clip.sample_count, clip.valid_count), (2, 2, 0))
        self.assertTrue(clip.errors)

    def test_populated_multiple_and_nested_candidates_are_fatal_for_every_api(self):
        cases = {
            "two folders": [regular("aaa/cam undis/frame.jpg", jpeg(30)),
                            regular("bbb/cam undis/frame.jpg", jpeg(90))],
            "nested folders": [regular("aaa/cam undis/cam undis/frame.jpg", jpeg(30))],
            "zero byte competitor": [regular("aaa/cam undis/frame.jpg", b""),
                                     regular("bbb/cam undis/frame.jpg", jpeg(90))],
            "corrupt competitor": [regular("aaa/cam undis/frame.jpg", b"invalid JPEG"),
                                   regular("bbb/cam undis/frame.jpg", jpeg(90))],
            "non JPEG competitor": [regular("aaa/cam undis/frame.png", b"invalid PNG"),
                                    regular("bbb/cam undis/frame.jpg", jpeg(90))],
        }
        ambiguity = archive_module.ImageDirAmbiguityError
        self.assertTrue(issubclass(ambiguity, ValueError))
        for name, members in cases.items():
            path = self.archive(name + ".tar", members)
            operations = {
                "clip": lambda: self.prepare(path),
                "page": lambda: archive_module.prepare_page(
                    [path], "cam undis", self.root / "ambiguous page", image_dir_mode="suffix"),
                "tuning": lambda: self.sample([path], max_images=1),
            }
            for api, operation in operations.items():
                with self.subTest(case=name, api=api), \
                     patch.object(tarfile.TarFile, "extractfile", side_effect=AssertionError(
                         "ambiguous tar payload must not be selected")):
                    with self.assertRaises(ambiguity) as caught:
                        operation()
                    self.assertIn("cam undis", str(caught.exception))

    def test_exact_default_does_not_enable_suffix_selection(self):
        path = self.archive("exact.tar", [regular("root/cam undis/frame.jpg", jpeg(70))])
        missing = archive_module.prepare_clip(path, "cam undis", self.root / "exact missing.rgb")
        self.assertEqual(missing.image_count, 0)
        selected = archive_module.prepare_clip(path, "root/cam undis", self.root / "exact selected.rgb")
        self.assertEqual((selected.image_count, selected.valid_count), (1, 1))
        self.assertEqual(selected.resolved_image_dir, "root/cam undis")

    def test_tuning_resolves_each_completed_tar_before_reading_its_jpegs(self):
        payloads = [jpeg(40), jpeg(100)]
        paths = [self.archive(f"tuning {index}.tar", [
            regular(f"root {index}/cam undis/frame.jpg", payload),
            regular(f"noise {index}/notes.txt", b"later header"),
        ]) for index, payload in enumerate(payloads)]
        sample = self.sample(paths)
        self.assertEqual(sample.payloads, payloads)
        self.assertEqual(sample.report["images"], 2)
        self.assertEqual(sample.report["archives_completed"], 2)
        self.assertTrue(sample.report["count_complete"])

    def test_tuning_image_limit_does_not_skip_uniqueness_verification(self):
        path = self.archive("one candidate.tar", [
            regular("root/cam undis/frame.jpg", jpeg(50)),
            *[regular(f"noise/note {index}.txt", b"later header") for index in range(10)],
        ])
        sample = self.sample([path], max_images=1)
        self.assertEqual(sample.report["images"], 1)
        self.assertEqual(sample.report["archives_completed"], 1)
        self.assertTrue(sample.report["count_complete"])
        self.assertEqual(sample.report["header_count"], 11)

    def test_tuning_sorts_before_sampling_and_reads_forward_only_after_full_verification(self):
        payloads = {index: jpeg(40 + index) for index in range(21)}
        path = self.archive("reversed tuning.tar", [
            regular(f"root/cam undis/frame {index}.jpg", payloads[index])
            for index in reversed(range(21))
        ])
        complete = [False]
        offsets = []
        original_next, original_extract = tarfile.TarFile.next, tarfile.TarFile.extractfile
        def record_complete(archive):
            member = original_next(archive)
            if member is None:
                complete[0] = True
            return member
        def record_extract(archive, member, *args, **kwargs):
            self.assertTrue(complete[0], "suffix payload selection requires a complete header scan")
            offsets.append(member.offset_data)
            return original_extract(archive, member, *args, **kwargs)
        with patch.object(tarfile.TarFile, "next", new=record_complete), \
             patch.object(tarfile.TarFile, "extractfile", new=record_extract):
            sample = self.sample([path], max_images=3)
        self.assertEqual(sample.payloads, [payloads[index] for index in (0, 10, 20)])
        self.assertEqual(offsets, sorted(offsets))
        self.assertEqual(len(offsets), 3)
        self.assertTrue(sample.report["count_complete"])

    def incomplete_archive(self, name="incomplete.tar"):
        return self.archive(name, [
            regular("first/cam undis/frame.jpg", jpeg(40)),
            regular("noise/payload.bin", b"x" * 16384),
            regular("second/cam undis/frame.jpg", jpeg(90)),
        ])

    def test_tuning_header_and_scan_limits_never_return_an_unconfirmed_candidate(self):
        path = self.incomplete_archive()
        for limits, reason in (({"max_headers": 2}, "header_limit"),
                               ({"max_scan_bytes": 4096}, "scan_byte_limit")):
            with self.subTest(limits=limits):
                sample = self.sample([path], **limits)
                self.assertEqual(sample.payloads, [])
                self.assertEqual(sample.report["images"], 0)
                self.assertEqual(sample.report["payload_read_bytes"], 0)
                self.assertEqual(sample.report["status"], "fallback")
                self.assertEqual(sample.report["reason"], reason)
                self.assertFalse(sample.report["count_complete"])
                self.assertEqual(sample.report["archives_completed"], 0)
                self.assertLessEqual(sample.report["header_reads"], limits.get("max_headers", 2048))
                self.assertLessEqual(sample.report["scan_bytes"], limits.get("max_scan_bytes", 256 * 1024**2))

    def test_tuning_deadline_after_first_header_does_not_confirm_a_candidate(self):
        path = self.incomplete_archive("deadline.tar")
        expired = [False]
        original_next = tarfile.TarFile.next
        def expire_after_candidate(archive):
            member = original_next(archive)
            if member is not None and member.name == "first/cam undis/frame.jpg":
                expired[0] = True
            return member
        with patch.object(archive_module.time, "monotonic", side_effect=lambda: 20 if expired[0] else 0), \
             patch.object(tarfile.TarFile, "next", new=expire_after_candidate):
            sample = archive_module.sample_for_tuning(
                [path], "cam undis", 10, image_dir_mode="suffix")
        self.assertTrue(expired[0], "the deadline must expire after seeing a real candidate header")
        self.assertEqual(sample.payloads, [])
        self.assertEqual(sample.report["images"], 0)
        self.assertEqual(sample.report["reason"], "deadline")
        self.assertEqual(sample.report["status"], "fallback")
        self.assertFalse(sample.report["count_complete"])

    def test_tuning_preserves_prior_completed_tar_but_not_later_unconfirmed_samples(self):
        first_payload = jpeg(30)
        first = self.archive("completed.tar", [regular("safe/cam undis/frame.jpg", first_payload)])
        second = self.incomplete_archive("later incomplete.tar")
        sample = self.sample([first, second], max_headers=4)
        self.assertEqual(sample.payloads, [first_payload])
        self.assertEqual(sample.report["images"], 1)
        self.assertEqual(sample.report["archives_completed"], 1)
        self.assertEqual(sample.report["reason"], "header_limit")
        self.assertFalse(sample.report["count_complete"])


if __name__ == "__main__":
    unittest.main()
