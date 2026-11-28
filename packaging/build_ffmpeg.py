#!/usr/bin/env python3
"""Build the narrow FFmpeg toolchain, retaining all corresponding sources.

The compiler targets the public glibc 2.28 ABI. It does not bundle glibc or
NVIDIA driver libraries. GNU readelf/ldd inspection and runtime smoke tests
remain release gates, rather than assumptions made by this builder.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time


ROOT = Path(__file__).resolve().parents[1]
TARGET = "x86_64-linux-gnu.2.28"
NAMES = {"ffmpeg", "svt-av1", "x264", "nv-codec-headers", "dav1d"}
PROFILES = {
    "modern": dict(names=NAMES, nvenc_api="12.1", minimum_linux_driver="530.41.03",
                   work_name="vendor-ffmpeg-clean", lock_name="source-lock.json"),
    "nvenc11": dict(names={"ffmpeg", "x264", "nv-codec-headers"}, nvenc_api="11.0",
                    minimum_linux_driver="455.28", work_name="vendor-ffmpeg-nvenc11",
                    lock_name="source-lock-nvenc11.json"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def zig_path(value: str | None) -> Path:
    if value:
        return Path(value).absolute()
    found = shutil.which("zig")
    if found:
        return Path(found).absolute()
    module = importlib.util.find_spec("ziglang")
    if module and module.submodule_search_locations:
        candidate = Path(next(iter(module.submodule_search_locations))) / "zig"
        if candidate.is_file():
            return candidate
    candidate = ROOT / "build/release-venv/lib/python3.12/site-packages/ziglang/zig"
    if candidate.is_file():
        return candidate
    raise RuntimeError("zig is missing; install the pinned ziglang build dependency")


class Builder:
    def __init__(self, args):
        self.args = args
        self.profile_id = getattr(args, "profile", "modern")
        if self.profile_id not in PROFILES:
            raise ValueError(f"unknown FFmpeg profile: {self.profile_id}")
        self.profile = PROFILES[self.profile_id]
        if args.work_dir is None:
            args.work_dir = ROOT / "build" / self.profile["work_name"]
        if args.lock is None:
            args.lock = Path(__file__).with_name(self.profile["lock_name"])
        self.work = args.work_dir.absolute()
        self.output = (args.output or self.work / "vendor").absolute()
        if not self.output.is_relative_to(self.work):
            raise ValueError("output must be inside the isolated work directory")
        self.logs = self.work / "logs"
        self.downloads = self.work / "downloads"
        self.sources = self.work / "sources"
        self.prefix = self.work / "prefix"
        for folder in (self.logs, self.downloads, self.sources, self.prefix):
            folder.mkdir(parents=True, exist_ok=True)
        self.lock = json.loads(args.lock.read_text(encoding="utf-8"))
        names = [source["name"] for source in self.lock["sources"]]
        if set(names) != self.profile["names"] or len(names) != len(self.profile["names"]):
            raise ValueError(f"{self.profile_id} source lock must identify exactly "
                             + ", ".join(sorted(self.profile["names"])))
        if self.lock.get("target") != TARGET:
            raise ValueError(f"source lock target must be {TARGET}")
        declared_profile = self.lock.get("profile_id")
        if declared_profile is not None and declared_profile != self.profile_id:
            raise ValueError("source lock identifies a different FFmpeg profile")
        marker = self.work / "build-profile.json"
        if marker.is_file():
            if json.loads(marker.read_text())["profile_id"] != self.profile_id:
                raise ValueError("work directory belongs to a different FFmpeg profile; use an isolated work directory")
        else:
            installed_header = self.prefix / "include/ffnvcodec/nvEncodeAPI.h"
            if installed_header.is_file() and self.header_api(installed_header) != self.profile["nvenc_api"]:
                raise ValueError("prefix already contains another NVENC API; use an isolated work directory")
            write_json(marker, dict(profile_id=self.profile_id, nvenc_api=self.profile["nvenc_api"]))
        self.commands = []
        self.environment = os.environ.copy()
        # Configure files must not silently pick host libraries, include paths
        # or -march=native from the caller's development environment.
        for key in ("CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "OBJC_INCLUDE_PATH",
                    "LIBRARY_PATH", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "ASFLAGS",
                    "PKG_CONFIG_SYSROOT_DIR", "CMAKE_PREFIX_PATH", "CMAKE_TOOLCHAIN_FILE"):
            self.environment.pop(key, None)
        self.environment["ZIG_GLOBAL_CACHE_DIR"] = str(self.work / "zig-cache")
        self.environment["ZIG_LOCAL_CACHE_DIR"] = str(self.work / "zig-local-cache")
        self.environment["GIT_CEILING_DIRECTORIES"] = str(self.sources)
        self.environment["PKG_CONFIG_PATH"] = str(self.prefix / "lib/pkgconfig")
        self.environment["PKG_CONFIG_LIBDIR"] = str(self.prefix / "lib/pkgconfig")
        self.environment["PATH"] = str(Path(sys.executable).parent) + os.pathsep + self.environment.get("PATH", "")
        self.source_paths = {}

    @staticmethod
    def header_api(path):
        text = path.read_text(encoding="utf-8")
        values = [re.search(r"^\s*#define\s+NVENCAPI_" + part + r"_VERSION\s+(\d+)\b", text, re.MULTILINE)
                  for part in ("MAJOR", "MINOR")]
        if not all(values):
            raise ValueError(f"cannot identify NVENC API in {path}")
        return ".".join(match.group(1) for match in values)

    def apply_source_patches(self):
        # Zig's old-glibc symbol stubs expose sysctl, but its Linux headers
        # correctly omit the obsolete BSD header. FFmpeg 7.1's function-only
        # probe otherwise enables an unusable branch in libavutil/cpu.c.
        path = self.source_paths["ffmpeg"] / "configure"
        current = path.read_text(encoding="utf-8")
        old = "check_func  sysctl\n"
        new = "check_func_headers sys/sysctl.h sysctl\n"
        if old in current:
            before, after = current, current.replace(old, new, 1)
            path.write_text(after, encoding="utf-8")
        elif new in current:
            before, after = current.replace(new, old, 1), current
        else:
            raise RuntimeError("FFmpeg sysctl probe changed; review the portable-build patch")
        patches = self.work / "patches"
        patches.mkdir(exist_ok=True)
        patch = patches / "ffmpeg-sysctl-header.patch"
        patch.write_text("".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                         fromfile="a/configure", tofile="b/configure")), encoding="utf-8")
        self.commands.append(dict(name="patch-ffmpeg-sysctl-header", patch=str(patch),
                                  sha256=sha256(patch), source="ffmpeg/configure"))

    def run(self, name, command, *, cwd=None, environment=None, timeout=None):
        command = [str(value) for value in command]
        cwd = Path(cwd or self.work)
        step = dict(name=name, command=command, cwd=str(cwd))
        self.commands.append(step)
        write_json(self.work / "build-commands.json", self.commands)
        print(f"[{name}] {' '.join(command[:4])}", flush=True)
        started = time.monotonic()
        with (self.logs / f"{name}.log").open("wb") as log:
            try:
                subprocess.run(command, cwd=cwd, env=environment or self.environment,
                               stdout=log, stderr=subprocess.STDOUT, check=True, timeout=timeout)
            except (subprocess.SubprocessError, OSError) as exc:
                step.update(success=False, elapsed_seconds=time.monotonic() - started)
                write_json(self.work / "build-commands.json", self.commands)
                raise RuntimeError(f"{name} failed; see {self.logs / (name + '.log')}") from exc
        step.update(success=True, elapsed_seconds=time.monotonic() - started)
        write_json(self.work / "build-commands.json", self.commands)

    def prepare(self):
        for source in self.lock["sources"]:
            name, filename = source["name"], source["archive"]
            if Path(filename).name != filename or len(source["commit"]) != 40 or len(source["sha256"]) != 64:
                raise ValueError(f"incomplete/invalid source lock for {name}")
            archive = self.downloads / filename
            retained_archive = self.args.lock.parent / filename
            if not archive.is_file() and retained_archive.is_file():
                shutil.copy2(retained_archive, archive)
            if not archive.is_file():
                if self.args.offline:
                    raise RuntimeError(f"missing cached source: {archive}")
                temporary = archive.with_suffix(archive.suffix + ".partial")
                command = ["gh", "api", f"repos/{source['repository']}/tarball/{source['commit']}"]
                print(f"[download] {name} {source['commit']}", flush=True)
                with temporary.open("wb") as destination, (self.logs / f"download-{name}.log").open("wb") as errors:
                    subprocess.run(command, stdout=destination, stderr=errors, check=True, timeout=60)
                temporary.replace(archive)
            if sha256(archive) != source["sha256"]:
                raise RuntimeError(f"source checksum mismatch: {archive}")
            destination = self.sources / name
            marker = destination / ".archive-sha256"
            if marker.is_file() and marker.read_text().strip() == source["sha256"]:
                self.source_paths[name] = destination
                continue
            if destination.exists():
                shutil.rmtree(destination)
            unpack = self.sources / (".unpack-" + name)
            if unpack.exists():
                shutil.rmtree(unpack)
            unpack.mkdir()
            with tarfile.open(archive) as bundle:
                bundle.extractall(unpack, filter="data")
            entries = list(unpack.iterdir())
            if len(entries) != 1 or not entries[0].is_dir():
                raise RuntimeError(f"expected one top-level source directory: {archive}")
            entries[0].rename(destination)
            unpack.rmdir()
            marker.write_text(source["sha256"] + "\n")
            self.source_paths[name] = destination
        self.apply_source_patches()
        actual_api = self.header_api(self.source_paths["nv-codec-headers"] / "include/ffnvcodec/nvEncodeAPI.h")
        if actual_api != self.profile["nvenc_api"]:
            raise ValueError(f"{self.profile_id} requires NVENC API {self.profile['nvenc_api']}, got {actual_api}")
        return self.source_paths

    def configure_toolchain(self):
        zig = zig_path(self.args.zig)
        names = ["nasm", "pkg-config", "make", "ar", "ranlib", "strip"]
        if self.profile_id == "modern":
            names.extend(("cmake", "ninja", "meson"))
        tools = {name: shutil.which(name, path=self.environment["PATH"]) for name in
                 names}
        if missing := [name for name, value in tools.items() if not value]:
            raise RuntimeError("missing build tools: " + ", ".join(missing))
        import shlex
        wrappers = self.work / "toolchain"
        wrappers.mkdir(exist_ok=True)
        for name, language in (("cc", "cc"), ("c++", "c++")):
            path = wrappers / name
            path.write_text("#!/bin/sh\n"
                            "for ffbuild_argument in \"$@\"; do\n"
                            "  case \"$ffbuild_argument\" in -mavx512*) set -- \"$@\" -mevex512; break;; esac\n"
                            "done\nexec " + shlex.quote(str(zig)) + " " + language +
                            f" -target {TARGET} -mcpu=baseline \"$@\"\n")
            path.chmod(0o755)
        self.environment.update(CC=str(wrappers / "cc"), CXX=str(wrappers / "c++"),
                                AR=tools["ar"], RANLIB=tools["ranlib"])
        versions = {}
        version_commands = [("zig", [str(zig), "version"]), ("nasm", [tools["nasm"], "-v"]),
                            ("pkg-config", [tools["pkg-config"], "--version"])]
        if self.profile_id == "modern":
            version_commands.extend((name, [tools[name], "--version"]) for name in ("cmake", "meson", "ninja"))
        for name, command in version_commands:
            result = subprocess.run(command, capture_output=True, text=True, check=True, env=self.environment)
            versions[name] = result.stdout.splitlines()[0]
        write_json(self.work / "toolchain.json", dict(target=TARGET, cpu_baseline="x86-64/SSE2",
                   profile_id=self.profile_id, nvenc_api=self.profile["nvenc_api"],
                   versions=versions, source_git_ceiling=str(self.sources),
                   environment={key:self.environment[key] for key in
                   ("CC", "CXX", "AR", "RANLIB", "PKG_CONFIG_PATH", "PKG_CONFIG_LIBDIR", "ZIG_GLOBAL_CACHE_DIR")}))

    def build(self):
        self.configure_toolchain()
        jobs = str(self.args.jobs)
        source = self.source_paths
        self.run("headers-install", ["make", "install", f"PREFIX={self.prefix}"], cwd=source["nv-codec-headers"])
        self.run("x264-configure", [source["x264"] / "configure", f"--prefix={self.prefix}",
                 "--host=x86_64-linux-gnu", "--enable-static", "--disable-cli",
                 "--enable-pic", "--disable-opencl", "--disable-lavf", "--disable-ffms", "--disable-gpac",
                 "--disable-swscale", "--disable-avs", "--disable-lsmash",
                 "--bit-depth=8", "--chroma-format=420"], cwd=source["x264"])
        self.run("x264-build", ["make", "-j", jobs], cwd=source["x264"])
        self.run("x264-install", ["make", "install"], cwd=source["x264"])
        if self.profile_id == "modern":
            svt_build = self.work / "build-svt"
            self.run("svt-configure", ["cmake", "-S", source["svt-av1"], "-B", svt_build, "-G", "Ninja",
                     "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_C_COMPILER={self.environment['CC']}",
                     f"-DCMAKE_CXX_COMPILER={self.environment['CXX']}",
                     f"-DCMAKE_INSTALL_PREFIX={self.prefix}", "-DCMAKE_INSTALL_LIBDIR=lib",
                     "-DBUILD_SHARED_LIBS=OFF", "-DBUILD_APPS=OFF", "-DBUILD_TESTING=OFF",
                     "-DNATIVE=OFF", "-DCOMPILE_C_ONLY=OFF", "-DSVT_AV1_LTO=OFF",
                     "-DUSE_EXTERNAL_CPUINFO=OFF", "-DREPRODUCIBLE_BUILDS=ON",
                     "-DCMAKE_POSITION_INDEPENDENT_CODE=ON"])
            self.run("svt-build", ["cmake", "--build", svt_build, "-j", jobs])
            self.run("svt-install", ["cmake", "--install", svt_build])
            dav_build = self.work / "build-dav1d"
            if not (dav_build / "build.ninja").exists():
                self.run("dav1d-configure", ["meson", "setup", dav_build, source["dav1d"],
                         f"--prefix={self.prefix}", "--libdir=lib", "--buildtype=release",
                         "--default-library=static", "--wrap-mode=nodownload", "-Denable_tools=false",
                         "-Denable_tests=false", "-Denable_examples=false", "-Db_lto=false"])
            self.run("dav1d-build", ["meson", "compile", "-C", dav_build, "-j", jobs])
            self.run("dav1d-install", ["meson", "install", "-C", dav_build])
        modern = self.profile_id == "modern"
        encoders = ["libx264", "hevc_nvenc", "h264_nvenc", "rawvideo", "wrapped_avframe"]
        decoders = ["h264", "hevc", "rawvideo", "wrapped_avframe"]
        parsers = ["h264", "hevc"]
        bitstream_filters = ["setts", "extract_extradata", "h264_mp4toannexb", "hevc_mp4toannexb", "null"]
        if modern:
            encoders = ["libx264", "libsvtav1", "hevc_nvenc", "av1_nvenc", "h264_nvenc", "rawvideo", "wrapped_avframe"]
            decoders.insert(2, "libdav1d")
            parsers.append("av1")
            bitstream_filters.insert(-1, "av1_metadata")
        flags = [f"--prefix={self.output}", f"--cc={self.environment['CC']}", f"--ld={self.environment['CC']}",
                 f"--ar={self.environment['AR']}", f"--ranlib={self.environment['RANLIB']}",
                 "--pkg-config-flags=--static", f"--extra-cflags=-I{self.prefix / 'include'}",
                 f"--extra-ldflags=-L{self.prefix / 'lib'} -Wl,--as-needed", "--cpu=generic",
                 "--disable-autodetect", "--disable-network", "--disable-everything", "--enable-gpl",
                 "--enable-libx264", *(["--enable-libsvtav1", "--enable-libdav1d"] if modern else []), "--enable-ffnvcodec",
                 "--enable-cuda", "--enable-nvenc",
                 "--enable-encoder=" + ",".join(encoders),
                 "--enable-decoder=" + ",".join(decoders),
                 "--enable-parser=" + ",".join(parsers), "--enable-demuxer=mov,concat,rawvideo",
                 "--enable-muxer=mp4,null,rawvideo", "--enable-protocol=file,pipe", "--enable-indev=lavfi",
                 "--enable-filter=scale,format,setparams,select,crop,null,color,testsrc2,buffer,buffersink",
                 "--enable-bsf=" + ",".join(bitstream_filters),
                 "--enable-ffmpeg", "--enable-ffprobe", "--disable-ffplay", "--disable-doc", "--disable-debug",
                 "--disable-shared", "--enable-static", "--disable-postproc"]
        self.run("ffmpeg-configure", [source["ffmpeg"] / "configure", *flags], cwd=source["ffmpeg"])
        self.run("ffmpeg-build", ["make", "-j", jobs], cwd=source["ffmpeg"])
        self.run("ffmpeg-install", ["make", "install"], cwd=source["ffmpeg"])
        self.retain_sources()

    def retain_sources(self):
        retained = self.output / "sources"
        retained.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.args.lock, retained / "source-lock.json")
        shutil.copy2(Path(__file__), retained / "build_ffmpeg.py")
        for name in ("build-commands.json", "toolchain.json", "build-profile.json"):
            shutil.copy2(self.work / name, retained / name)
        shutil.copytree(self.work / "patches", retained / "patches", dirs_exist_ok=True)
        compiler_licenses = retained / "licenses" / "compiler"
        compiler_licenses.mkdir(parents=True, exist_ok=True)
        zig_license = zig_path(self.args.zig).parent / "LICENSE"
        if zig_license.is_file():
            shutil.copy2(zig_license, compiler_licenses / "Zig-MIT-LICENSE.txt")
        for source in self.lock["sources"]:
            shutil.copy2(self.downloads / source["archive"], retained / source["archive"])
            licenses = retained / "licenses" / source["name"]
            licenses.mkdir(parents=True, exist_ok=True)
            source_root = self.source_paths[source["name"]]
            candidates = {item for pattern in ("COPYING*", "LICENSE*", "NOTICE*", "PATENTS*")
                          for item in source_root.glob(pattern)}
            for name in source.get("license_paths", []):
                relative = Path(name)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"invalid retained license path: {name}")
                if not (source_root / relative).is_file():
                    raise RuntimeError(f"required source license/notice is missing: {source['name']}/{name}")
                candidates.add(source_root / relative)
            for item in sorted(candidates):
                if item.is_file():
                    destination = licenses / item.relative_to(source_root)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, destination)
        (retained / "README.md").write_text(
            "# Corresponding sources and rebuild instructions\n\n"
            f"The {len(self.lock['sources'])} unmodified upstream source archives for profile {self.profile_id} "
            "are retained here, with full commits and SHA256 in source-lock.json. "
            "Local changes are retained in patches/ and applied explicitly by build_ffmpeg.py. "
            "licenses/ includes upstream license, patent and notice files.\n\n"
            "Build on Linux x86_64 with Python 3.12, Zig 0.14.1, NASM 2.16.03, make, pkg-config, ar, ranlib and strip. "
            + ("The modern profile additionally uses CMake 3.31.6, Meson 1.9.1 and Ninja 1.13.0. "
               if self.profile_id == "modern" else "")
            + "Install the pinned Python build tools in a virtual environment. "
            "Use a writable work directory without spaces (some upstream configure scripts split shell flags).\n\n"
            f"```sh\npython build_ffmpeg.py --profile {self.profile_id} --lock source-lock.json "
            "--work-dir /path/to/writable/rebuild --offline --jobs 4\n```\n\n"
            "The retained archives next to source-lock.json are copied into the work cache and checksum-verified; no source download is needed. "
            "toolchain.json and build-commands.json record the actual compiler, target, options and steps used for this build. "
            "The target is public glibc 2.28 and x86-64/SSE2, with codec runtime SIMD dispatch. "
            f"Only file and pipe protocols are enabled. NVIDIA driver libraries are external; profile {self.profile_id} "
            f"uses NVENC API {self.profile['nvenc_api']} (Linux driver API minimum {self.profile['minimum_linux_driver']}). "
            "GPU model support is a separate requirement. Target-GPU runtime capability must still be tested. "
            "The nvenc11 profile includes x264 for CPU validation; SVT-AV1, dav1d and AV1 are not built in that profile.\n",
            encoding="utf-8")
        ffmpeg = self.output / "bin/ffmpeg"
        version_result = subprocess.run([str(ffmpeg), "-version"], capture_output=True, text=True, check=True)
        version = version_result.stdout.splitlines()[0].split()[2]
        write_json(self.output / "vendor-manifest.json", dict(schema_version=1, version=version,
                   profile_id=self.profile_id, nvenc_api=self.profile["nvenc_api"],
                   minimum_linux_driver=self.profile["minimum_linux_driver"],
                   built_from_source=True, target=TARGET, cpu_baseline="x86-64/SSE2 with runtime codec dispatch",
                   sources=self.lock["sources"], corresponding_sources="sources/",
                   source_patches=[dict(file="sources/patches/" + path.name, sha256=sha256(path))
                                   for path in sorted((self.work / "patches").glob("*.patch"))],
                   build_script="sources/build_ffmpeg.py", build_commands="sources/build-commands.json",
                   toolchain="sources/toolchain.json", network_protocols=["file", "pipe"],
                   nvidia_driver_bundled=False, nvenc_runtime_tested=False,
                   binaries={name:dict(path=f"bin/{name}", size=(self.output / "bin" / name).stat().st_size,
                             sha256=sha256(self.output / "bin" / name)) for name in ("ffmpeg", "ffprobe")}))
        print(f"vendor root: {self.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="modern",
                        help="modern: API 12.1 + CPU AV1; nvenc11: API 11.0 + x264, without AV1")
    parser.add_argument("--work-dir", type=Path,
                        help="isolated build root (default: build/vendor-ffmpeg-clean or build/vendor-ffmpeg-nvenc11)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--lock", type=Path,
                        help="source lock (default: source-lock.json or source-lock-nvenc11.json for the selected profile)")
    parser.add_argument("--zig", help="path to the Zig 0.14.1 executable")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--offline", action="store_true", help="require all source archives to be cached")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    builder = Builder(args)
    builder.prepare()
    if not args.prepare_only:
        builder.build()


if __name__ == "__main__":
    main()
