"""Application-I/O regression on sparse-backed ordinary 8 GB tar files.

The fixture is not a GNU sparse tar member. Holes belong to the test's backing
file, so no multi-gigabyte payload is written, allocated or read. These tests
measure Python-level read/seek behavior, not USB HDD wall-clock performance.
"""
from __future__ import annotations

import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from tarvideo import archive as archive_module


CAMERA = "xxxx/cam undis"
IMAGE_COUNT = 701
GIANT_PAYLOAD_BYTES = 8_000_000_000
DISCARD_BUDGET_BYTES = 16 * 1024**2
MAX_SOURCE_READ_BYTES = 32 * 1024**2


def jpeg(sample_index: int) -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (24, 16), (30 + sample_index, 70, 120)).save(
        stream, format="JPEG", quality=95, subsampling=0)
    return stream.getvalue()


class _TrackedSource:
    """Fail early if a regression tries to scan the multi-gigabyte hole."""

    def __init__(self, source, state, giant_region):
        self.source, self.state, self.giant_region = source, state, giant_region

    def __getattr__(self, name):
        return getattr(self.source, name)

    def read(self, size=-1):
        position = self.source.tell()
        if size < 0 or self.state["bytes"] + size > MAX_SOURCE_READ_BYTES:
            raise AssertionError("large-tar regression exceeded its source read guard")
        giant_start, giant_end = self.giant_region
        # TarFile.next() may check the last payload byte before its next header.
        # No interior byte of the 8 GB unrelated payload needs to be read.
        if position < giant_end - 1 and position + size > giant_start:
            raise AssertionError("large-tar regression tried to read the giant unrelated payload")
        data = self.source.read(size)
        self.state["reads"].append((position, len(data)))
        self.state["bytes"] += len(data)
        return data

    def seek(self, offset, whence=0):
        before = self.source.tell()
        after = self.source.seek(offset, whence)
        self.state["seeks"].append((before, after))
        if after < before and self.state["header_bytes"] is None:
            self.state["header_bytes"] = self.state["bytes"]
        return after


class LargeTarTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="tilevideo-large-tar-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        # Refuse to create a logical 8 GB fixture on a filesystem without holes.
        probe = self.root / "sparse-probe"
        with probe.open("wb") as output:
            output.seek(1024**2)
            output.write(b"x")
        allocated = getattr(probe.stat(), "st_blocks", None)
        probe.unlink()
        if allocated is None or allocated * 512 > 128 * 1024:
            self.skipTest("filesystem does not expose sufficiently sparse allocation")

    def make_fixture(self):
        path = self.root / "USB HDD input 01.tar"
        payloads = {index: jpeg(index) for index in range(71)}
        expected_offsets = {}
        member_count = 0
        giant_region = None
        with path.open("wb") as output:
            def add(name, payload=None, *, size=0, directory=False):
                nonlocal member_count
                member = tarfile.TarInfo(name)
                member.type = tarfile.DIRTYPE if directory else tarfile.REGTYPE
                member.size = len(payload) if payload is not None else size
                output.write(member.tobuf(format=tarfile.USTAR_FORMAT))
                start = output.tell()
                if payload is None:
                    output.seek(member.size, 1)
                else:
                    output.write(payload)
                output.write(b"\0" * (-member.size % 512))
                member_count += 1
                return start, start + member.size

            add(CAMERA, directory=True)
            add(CAMERA + "/", directory=True)
            add(CAMERA + "/unused empty folder/", directory=True)
            for index in reversed(range(IMAGE_COUNT)):
                name = f"{CAMERA}/frame {index}.JPG"
                # Identical path strings with DIRTYPE before AND after the real
                # image must neither count as frames nor shadow the TarInfo.
                add(name, directory=True)
                expected_offsets[index] = add(name, payloads[index // 10])[0]
                add(name, directory=True)
                add(f"xxxx/cam undis_left/frame {index}.jpg", size=1024)
                add(f"elsewhere/{CAMERA}/frame {index}.jpg", size=1024)
                if index % 10 == 0:
                    for camera in range(11):
                        # Nearby gaps collectively exceed the bounded discard
                        # budget, while individual gaps remain below 64 KiB.
                        add(f"xxxx/other camera {camera}/frame {index}.jpg", size=32768)
                if index == 350:
                    giant_region = add("xxxx/unrelated giant payload.bin", size=GIANT_PAYLOAD_BYTES)
            output.write(b"\0" * 1024)
        self.assertIsNotNone(giant_region)
        self.assertGreater(path.stat().st_size, GIANT_PAYLOAD_BYTES)
        self.assertGreater(max(expected_offsets.values()), 2**32)
        self.assertLess(path.stat().st_blocks * 512, 64 * 1024**2)
        return path, payloads, expected_offsets, giant_region, member_count

    def test_seek_and_bounded_skip_8gb_and_restore_701_spaced_images_in_natural_order(self):
        path, payloads, offsets, giant_region, member_count = self.make_fixture()
        original_open = Path.open
        original_extract = tarfile.TarFile.extractfile
        expected_indices = list(range(0, IMAGE_COUNT, 10))
        expected_colors = []
        for index in expected_indices:
            with Image.open(io.BytesIO(payloads[index // 10])) as image:
                expected_colors.append(image.convert("RGB").getpixel((12, 8)))
        results = {}

        for mode in ("seek", "bounded"):
            with self.subTest(mode=mode):
                state = {"reads": [], "seeks": [], "bytes": 0, "header_bytes": None}
                extracted = []

                def tracked_open(opened_path, *args, **kwargs):
                    source = original_open(opened_path, *args, **kwargs)
                    return _TrackedSource(source, state, giant_region) if opened_path == path else source

                def tracked_extract(archive, member, *args, **kwargs):
                    extracted.append((member.name, member.offset_data, member.size))
                    return original_extract(archive, member, *args, **kwargs)

                with patch.object(Path, "open", new=tracked_open), \
                     patch.object(tarfile.TarFile, "extractfile", new=tracked_extract):
                    clip = archive_module.prepare_page(
                        [path], CAMERA, self.root / mode, read_mode=mode)[0]

                self.assertEqual((clip.image_count, clip.sample_count, clip.valid_count), (701, 71, 71))
                self.assertEqual(clip.errors, [])
                self.assertEqual(clip.header_count, member_count)
                self.assertEqual(clip.physical_reads, 71)
                self.assertEqual([name for name, _, _ in extracted],
                                 [f"{CAMERA}/frame {index}.JPG" for index in reversed(expected_indices)])
                self.assertEqual([offset for _, offset, _ in extracted],
                                 sorted(offsets[index] for index in expected_indices))
                self.assertTrue(any(offset < giant_region[0] for _, offset, _ in extracted))
                self.assertTrue(any(offset > giant_region[1] for _, offset, _ in extracted))
                selected_bytes = sum(len(payloads[index // 10]) for index in expected_indices)
                self.assertEqual(clip.payload_read_bytes, selected_bytes)
                self.assertEqual(sum(size for _, _, size in extracted), selected_bytes)
                self.assertEqual(clip.read_bytes, state["bytes"])
                self.assertEqual(clip.header_read_bytes, state["header_bytes"])
                self.assertEqual(state["bytes"] - state["header_bytes"], selected_bytes)
                self.assertLess(clip.read_bytes, MAX_SOURCE_READ_BYTES)
                self.assertTrue(any(after - before > 2**32 for before, after in state["seeks"]))

                cached = np.memmap(clip.cache_path, dtype=np.uint8, mode="r", shape=(71, 328, 480, 3))
                try:
                    colors = cached[:, 164, 240, :].copy()
                    np.testing.assert_allclose(colors, expected_colors, atol=2, rtol=0)
                finally:
                    cached._mmap.close()
                self.assertEqual(clip.cache_path.stat().st_size, 71 * 480 * 328 * 3)
                self.assertGreater(clip.header_seek_count, 0)
                if mode == "bounded":
                    self.assertGreater(clip.header_discard_bytes, DISCARD_BUDGET_BYTES - 65536)
                    self.assertLessEqual(clip.header_discard_bytes, DISCARD_BUDGET_BYTES)
                else:
                    self.assertEqual(clip.header_discard_bytes, 0)
                results[mode] = (clip, colors)

        np.testing.assert_array_equal(results["seek"][1], results["bounded"][1])
        self.assertGreater(results["bounded"][0].header_read_bytes,
                           results["seek"][0].header_read_bytes + 15 * 1024**2)


if __name__ == "__main__":
    unittest.main()
