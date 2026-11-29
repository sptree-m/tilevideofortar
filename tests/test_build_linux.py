"""Check release profile integrity without invoking a full PyInstaller build."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location(
    "tilevideo_build_linux", Path(__file__).resolve().parents[1] / "packaging" / "build_linux.py")
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


def digest(data):
    return hashlib.sha256(data).hexdigest()


class BuildLinuxTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="tilevideo-build-profiles-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.destination = self.root / "bundle with spaces"
        self.destination.mkdir()

    def vendor(self, profile_id, *, suffix="", historical=False):
        root = self.root / f"source-{profile_id}{suffix}"
        (root / "bin").mkdir(parents=True)
        binaries = {}
        for tool in ("ffmpeg", "ffprobe"):
            payload = f"fixture {profile_id} {tool}".encode()
            path = root / "bin" / tool
            path.write_bytes(payload)
            path.chmod(0o755)
            binaries[tool] = dict(path=f"bin/{tool}", sha256=digest(payload), size=len(payload))
        sources = []
        for name in ("ffmpeg", "x264", "nv-codec-headers"):
            payload = f"{profile_id} source {name}".encode()
            archive = name + ".tar.gz"
            (root / "sources").mkdir(exist_ok=True)
            (root / "sources" / archive).write_bytes(payload)
            license_root = root / "sources/licenses" / name
            license_root.mkdir(parents=True)
            (license_root / "LICENSE").write_text("license fixture")
            ref = "n12.1.14.0" if profile_id == "modern" else "n11.0.10.3"
            sources.append(dict(name=name, archive=archive, sha256=digest(payload),
                                ref=ref if name == "nv-codec-headers" else "pinned",
                                commit="a" * 40, url="https://example.invalid/source", license_paths=["LICENSE"]))
        info = dict(schema_version=1, version="7.1.5", sources=sources,
                    corresponding_sources="sources", binaries=binaries)
        if not historical:
            info.update(profile_id=profile_id, nvenc_api=builder.MEDIA_PROFILES[profile_id]["nvenc_api"],
                        minimum_linux_driver=builder.MEDIA_PROFILES[profile_id]["minimum_linux_driver"])
        manifest = root / "vendor-manifest.json"
        manifest.write_text(json.dumps(info))
        return root, manifest, info

    def load(self, profile_id, **kwargs):
        root, manifest, info = self.vendor(profile_id, **kwargs)
        return builder.load_vendor_profile(root, manifest, profile_id), root, manifest, info

    def test_version_11_requires_both_profiles_but_historical_10_is_supported(self):
        builder.validate_compat_arguments("1.0.0", None, None)
        builder.validate_compat_arguments("1.0.9", None, None)
        for version in ("1.1.0", "1.1.0rc1", "2.0.0"):
            with self.subTest(version=version):
                with self.assertRaisesRegex(ValueError, "require both"):
                    builder.validate_compat_arguments(version, None, None)
                builder.validate_compat_arguments(version, Path("root"), Path("manifest"))
        for root, manifest in ((Path("root"), None), (None, Path("manifest"))):
            with self.assertRaisesRegex(ValueError, "supplied together"):
                builder.validate_compat_arguments("1.0.0", root, manifest)

    def test_historical_modern_manifest_infers_api_from_pinned_header_ref(self):
        profile, _, _, _ = self.load("modern", historical=True)
        self.assertEqual(profile["nvenc_api"], "12.1")
        self.assertEqual(profile["minimum_linux_driver"], "530.41.03")

    def test_each_profile_checks_each_binary_checksum(self):
        for profile_id in ("modern", "nvenc11"):
            for tool in ("ffmpeg", "ffprobe"):
                with self.subTest(profile=profile_id, tool=tool):
                    root, manifest, _ = self.vendor(profile_id, suffix=tool)
                    (root / "bin" / tool).write_bytes(b"changed binary")
                    with self.assertRaisesRegex(ValueError, f"SHA256 mismatch.*{profile_id}/{tool}"):
                        builder.load_vendor_profile(root, manifest, profile_id)

    def test_wrong_profile_or_api_is_rejected(self):
        root, manifest, info = self.vendor("nvenc11")
        for changes in (dict(profile_id="modern"), dict(nvenc_api="12.1"),
                        dict(minimum_linux_driver="530.41.03")):
            with self.subTest(changes=changes):
                manifest.write_text(json.dumps(dict(info, **changes)))
                with self.assertRaises(ValueError):
                    builder.load_vendor_profile(root, manifest, "nvenc11")

    def test_both_binary_pairs_remain_inside_bundle_after_relocation(self):
        for profile_id in ("modern", "nvenc11"):
            profile, _, _, _ = self.load(profile_id)
            builder.copy_vendor_profile(profile, self.destination)
            wrapper = self.destination / profile["bin_dir"]
            for tool in ("ffmpeg", "ffprobe"):
                path = wrapper / tool
                self.assertTrue(path.is_symlink())
                self.assertFalse(Path(os.readlink(path)).is_absolute())
                self.assertTrue(path.resolve().is_relative_to(self.destination))
        relocated = self.root / "日本語 moved bundle"
        shutil.move(self.destination, relocated)
        for profile_id, spec in builder.MEDIA_PROFILES.items():
            for tool in ("ffmpeg", "ffprobe"):
                path = relocated / spec["bin_dir"] / tool
                self.assertTrue(path.resolve().is_relative_to(relocated))
                self.assertEqual(path.read_bytes(), f"fixture {profile_id} {tool}".encode())

    def test_source_and_license_inventory_is_separate_for_each_profile(self):
        entries = []
        for profile_id in ("modern", "nvenc11"):
            profile, _, _, _ = self.load(profile_id)
            builder.copy_vendor_profile(profile, self.destination)
            entries.extend(builder.vendor_license_inventory(profile, self.destination))
        self.assertEqual(len(entries), 6)
        self.assertEqual({entry["profile_id"] for entry in entries}, {"modern", "nvenc11"})
        for entry in entries:
            self.assertTrue((self.destination / entry["archive"]).is_file())
            self.assertTrue(all((self.destination / path).is_file() for path in entry["files"]))

    def test_tampered_source_archive_and_missing_license_are_rejected(self):
        profile, _, _, info = self.load("nvenc11")
        builder.copy_vendor_profile(profile, self.destination)
        base = self.destination / profile["vendor_root"] / "sources"
        source = info["sources"][0]
        archive = base / source["archive"]
        original = archive.read_bytes()
        archive.write_bytes(b"changed archive")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            builder.vendor_license_inventory(profile, self.destination)
        archive.write_bytes(original)
        (base / "licenses" / source["name"] / "LICENSE").unlink()
        with self.assertRaisesRegex(ValueError, "license"):
            builder.vendor_license_inventory(profile, self.destination)

    def test_release_profile_metadata_has_serializable_paths_and_api(self):
        profile, _, _, _ = self.load("nvenc11")
        builder.copy_vendor_profile(profile, self.destination)
        with patch.object(builder, "run", side_effect=["ffmpeg version 7.1.5 build", "ffprobe version 7.1.5 build"]):
            result = builder.profile_metadata(profile, self.destination)
        self.assertEqual((result["id"], result["nvenc_api"], result["minimum_linux_driver"]),
                         ("nvenc11", "11.0", "455.28"))
        self.assertEqual(result["ffmpeg"], "bin/nvenc11/ffmpeg")
        self.assertFalse(result["nvenc_runtime_tested"])
        json.dumps(result)

    def test_mismatched_ffmpeg_ffprobe_releases_are_rejected(self):
        profile, _, _, _ = self.load("nvenc11")
        builder.copy_vendor_profile(profile, self.destination)
        with patch.object(builder, "run", side_effect=["ffmpeg version 7.1.5", "ffprobe version 6.1"]):
            with self.assertRaisesRegex(ValueError, "different releases"):
                builder.profile_metadata(profile, self.destination)

    def test_compat_check_must_use_its_explicit_tool_pair_and_h264(self):
        for profile_id in ("modern", "nvenc11"):
            profile, _, _, _ = self.load(profile_id)
            builder.copy_vendor_profile(profile, self.destination)
        ffmpeg = str(self.destination / "bin/nvenc11/ffmpeg")
        report = dict(success=True, checks={
            "ffmpeg": dict(path=ffmpeg),
            "ffprobe": dict(path=str(self.destination / "bin/nvenc11/ffprobe")),
            "video": dict(configurations=[dict(encoder="h264", ffmpeg=ffmpeg)]),
        })
        builder.validate_compat_check(report, self.destination)
        wrong_tool = copy.deepcopy(report)
        wrong_tool["checks"]["ffmpeg"]["path"] = str(self.destination / "bin/ffmpeg")
        wrong_probe = copy.deepcopy(report)
        wrong_probe["checks"]["ffprobe"]["path"] = str(self.destination / "bin/ffprobe")
        wrong_codec = copy.deepcopy(report)
        wrong_codec["checks"]["video"]["configurations"][0]["encoder"] = "svt-av1"
        for invalid in (dict(report, success=False), wrong_tool, wrong_probe, wrong_codec):
            with self.assertRaises(ValueError):
                builder.validate_compat_check(invalid, self.destination)


if __name__ == "__main__":
    unittest.main()
