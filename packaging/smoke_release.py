#!/usr/bin/env python3
"""Run a PyInstaller onedir release from a separate, read-only installation.

Only Python's standard library is required; FFmpeg/ffprobe come from the bundle.
All media is synthetic. An existing --work-dir is used only as a parent for a
new unique test directory; no source bundle or existing workspace is modified.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import time


JPEG_BASE64 = {'red': '/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAIBAQEBAQIBAQECAgICAgQDAgICAgUEBAMEBgUGBgYFBgYGBwkIBgcJBwYGCAsICQoKCgoKBggLDAsKDAkKCgr/2wBDAQICAgICAgUDAwUKBwYHCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgr/wAARCAAwAEADAREAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD4/r+dz/ZAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgD//2Q==', 'green': '/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAIBAQEBAQIBAQECAgICAgQDAgICAgUEBAMEBgUGBgYFBgYGBwkIBgcJBwYGCAsICQoKCgoKBggLDAsKDAkKCgr/2wBDAQICAgICAgUDAwUKBwYHCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgr/wAARCAAwAEADAREAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDpK/z3P8rwoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKAP/Z', 'blue': '/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAIBAQEBAQIBAQECAgICAgQDAgICAgUEBAMEBgUGBgYFBgYGBwkIBgcJBwYGCAsICQoKCgoKBggLDAsKDAkKCgr/2wBDAQICAgICAgUDAwUKBwYHCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgr/wAARCAAwAEADAREAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD8q6/2QPz8KACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgD//2Q=='}
FRAME_WIDTH, FRAME_HEIGHT = 960, 360
FRAME_BYTES = FRAME_WIDTH * FRAME_HEIGHT * 3


class SmokeFailure(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise SmokeFailure(message)


def executable(value):
    found = shutil.which(str(value))
    require(found is not None, f"executable not found on PATH: {value}")
    return str(Path(found).absolute())


def run_command(command, cwd, log, *, timeout=120, binary_output=False, environment_extra=None):
    environment = dict(os.environ)
    # The installed bundle must not borrow the checkout or a user Python site.
    environment.pop("PYTHONPATH", None)
    environment.pop("PYTHONHOME", None)
    environment["PYTHONNOUSERSITE"] = "1"
    if environment_extra is not None:
        environment.update(environment_extra)
    started = time.monotonic()
    process = subprocess.Popen(command, cwd=cwd, env=environment,
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, start_new_session=True)
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        # Give the application time to cancel and reap its FFmpeg children.
        process.send_signal(signal.SIGINT)
        try:
            stdout, stderr = process.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
    text = stderr.decode("utf-8", errors="replace")
    decoded = stdout.decode("utf-8", errors="replace") if not binary_output else None
    log.write_text(json.dumps({"command": list(map(str, command)), "returncode": process.returncode,
                               "elapsed_seconds": time.monotonic() - started,
                               "stdout": decoded if decoded is not None else f"{len(stdout)} raw bytes",
                               "stderr": text}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    require(not timed_out, f"command timed out: {command[0]} (log: {log})")
    require(process.returncode == 0,
            f"command failed (exit={process.returncode}): {command[0]} (log: {log})\n{text[-2000:]}")
    return stdout if binary_output else decoded


def readonly_tree(root, readonly):
    """Only touch the copied test installation; never follow symlinks."""
    for directory, directories, files in os.walk(root, followlinks=False):
        path = Path(directory)
        path.chmod(0o555 if readonly else 0o700)
        for name in files:
            child = path / name
            if not child.is_symlink():
                execute = stat.S_IMODE(child.stat().st_mode) & 0o111
                child.chmod((0o444 | execute) if readonly else (0o600 | execute))
        for name in directories:
            child = path / name
            if not child.is_symlink():
                child.chmod(0o555 if readonly else 0o700)


def installation_digest(root):
    """Detect writes or new files inside the copied read-only installation."""
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8", errors="surrogateescape"))
        digest.update(str(stat.S_IMODE(path.lstat().st_mode)).encode("ascii"))
        if path.is_symlink():
            digest.update(os.readlink(path).encode("utf-8", errors="surrogateescape"))
        elif path.is_file():
            with path.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
    return digest.hexdigest()


def make_fixture(root):
    root.mkdir()
    names = ["001_短い画像.tar", "002_長い画像.tar"]
    for archive_index, (archive_name, count) in enumerate(zip(names, (11, 30))):
        target = f"recording {archive_index}/cam undis"
        with tarfile.open(root / archive_name, "w") as archive:
            for directory in (target, "empty recording/cam undis"):
                member = tarfile.TarInfo(directory + "/")
                member.type = tarfile.DIRTYPE
                archive.addfile(member)
            for index in reversed(range(count)):
                color = "blue" if index >= 20 or (count == 11 and index >= 10) else "green" if index >= 10 else "red"
                payload = base64.b64decode(JPEG_BASE64[color], validate=True)
                members = [(f"{target}/frame {index:05d}.jpg", payload)]
                members.extend((f"camera/other{camera}/frame{index:05d}.jpg", b"unselected camera JPEG")
                               for camera in range(11))
                members.append((f"recording {archive_index}/cam undis_left/frame {index:05d}.jpg", b"similar camera name"))
                for name, data in members:
                    member = tarfile.TarInfo(name)
                    member.size = len(data)
                    archive.addfile(member, io.BytesIO(data))
    return names


def close_number(actual, expected, label, tolerance=1e-6):
    require(actual is not None and math.isclose(float(actual), expected, abs_tol=tolerance),
            f"{label}: got {actual!r}, expected {expected}")


def validate_metadata(output, archive_names):
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    require(manifest.get("schema_version") == 4, "manifest must use schema 4")
    require(manifest.get("status") == "complete", f"conversion did not complete: {manifest.get('status')}")
    totals = manifest["totals"]
    for field, expected in {"archives": 2, "images": 41, "samples": 5, "valid_images": 5,
                            "output_frames": 45, "error_clips": 0}.items():
        require(totals[field] == expected, f"manifest totals.{field}: {totals[field]} != {expected}")
    require(len(manifest["pages"]) == 1 and manifest["pages"][0]["frames"] == 45,
            "both tar clips must occupy one fixed page of 45 frames")
    clips = manifest["pages"][0]["clips"]
    require(manifest.get("image_dir_mode") == "suffix", "suffix selection was not recorded")
    require([clip.get("resolved_image_dir") for clip in clips]
            == [f"recording {index}/cam undis" for index in range(2)],
            "different recording roots did not resolve to the unique camera folders")
    require([clip["basename"] for clip in clips] == archive_names, "tar names/order changed")
    for clip, count, samples, frames in zip(clips, (11, 30), (2, 3), (17, 45)):
        require(clip["image_count"] == count and clip["sample_count"] == samples
                and clip["valid_count"] == samples and clip["playback_frames"] == frames,
                f"wrong clip duration/sampling: {clip['basename']}")
        require(clip["status"] == "ok" and not clip["errors"], "unexpected ERROR / NO IMAGES clip")
        close_number(clip["source_duration_seconds"], count / 10, "source duration")
        close_number(clip["playback_duration_seconds"], frames / 30, "playback duration")
        require("hold_start_seconds" not in json.dumps(clip), "obsolete hold_start_seconds was emitted")
    require([(clip["row"], clip["column"]) for clip in clips] == [(1, 2), (1, 3)],
            "counter reservation changed the occupied tile positions")
    require([part["frames"] for part in manifest["parts"]] == [36, 9], "wrong split frames")
    require(all(part["status"] == "complete" for part in manifest["parts"]), "incomplete MP4 part")
    short_intervals, long_intervals = clips[0]["intervals"], clips[1]["intervals"]
    require(len(short_intervals) == len(long_intervals) == 2, "missing split visibility intervals")
    close_number(short_intervals[0]["playback_end_seconds"], 17 / 30, "short playback end")
    close_number(short_intervals[0]["ended_start_seconds"], 17 / 30, "short ENDED start")
    require(short_intervals[1]["playback_start_seconds"] is None
            and short_intervals[1]["playback_end_seconds"] is None, "split ENDED-only interval reports playback")
    close_number(short_intervals[1]["ended_start_seconds"], 0, "split ENDED start")
    close_number(long_intervals[1]["playback_end_seconds"], 9 / 30, "long split playback end")
    require(all(interval["ended_start_seconds"] is None for interval in long_intervals),
            "long clip ended before the page completed")
    with (output / "tiles.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    require(len(rows) == 4, "CSV must contain two clips × two part intervals")
    require({row["tar_path"] for row in rows} == set(archive_names), "CSV tar names changed")
    require(all(row["status"] == "ok" and int(row["sample_count"]) > 0
                and int(row["valid_count"]) > 0 for row in rows), "CSV contains an invalid/no-images tile")
    require(not list(output.glob("*.partial.mp4")), "unfinished output MP4 was left behind")
    require(len(list(output.glob("overview_*.mp4"))) == 2, "expected exactly two final MP4 files")
    return manifest, rows


def probe_video(ffprobe, path, expected_frames, cwd, log):
    data = json.loads(run_command([ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                                  cwd, log, timeout=30))
    streams = data["streams"]
    require(len(streams) == 1 and streams[0]["codec_type"] == "video", "video must contain no audio")
    video = streams[0]
    require(video["codec_name"] == "h264" and video["width"] == 3840 and video["height"] == 2160,
            "wrong output codec/resolution")
    require(video["r_frame_rate"] == video["avg_frame_rate"] == "30/1", "video must be constant 30 fps")
    require(int(video["nb_frames"]) == expected_frames, "ffprobe frame count differs from the manifest")
    close_number(data["format"]["duration"], expected_frames / 30, "MP4 duration", tolerance=.002)
    return {"file": path.name, "frames": int(video["nb_frames"]), "width": video["width"],
            "height": video["height"], "fps": video["avg_frame_rate"], "codec": video["codec_name"]}


def extract_frames(ffmpeg, path, indices, cwd, log):
    selection = "+".join(f"eq(n\\,{index})" for index in indices)
    result = run_command([ffmpeg, "-v", "error", "-i", str(path), "-vf",
                          f"select={selection},crop=960:360:480:0",
                          "-vsync", "0", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
                         cwd, log, timeout=60, binary_output=True)
    require(len(result) == len(indices) * FRAME_BYTES, "decoded frame count or crop dimensions are wrong")
    return {index: memoryview(result)[offset * FRAME_BYTES:(offset + 1) * FRAME_BYTES]
            for offset, index in enumerate(indices)}


def pixel(frame, x, y):
    offset = (y * FRAME_WIDTH + x) * 3
    return tuple(frame[offset:offset + 3])


def verify_color(frame, tile, color):
    channels = [0, 0, 0]
    for y in range(154, 174):
        for x in range(tile * 480 + 230, tile * 480 + 250):
            for index, value in enumerate(pixel(frame, x, y)):
                channels[index] += value / 400
    wanted = {"red": 0, "green": 1, "blue": 2}[color]
    require(channels[wanted] > 160 and all(value < 80 for index, value in enumerate(channels) if index != wanted),
            f"wrong sampled image color: tile={tile}, expected={color}, RGB={channels}")


def verify_ended(frame):
    white = []
    dark = 0
    for y in range(328):
        for x in range(480):
            red, green, blue = pixel(frame, x, y)
            dark += max(red, green, blue) < 35
            if min(red, green, blue) > 150:
                white.append((x, y))
    require(dark > 480 * 328 * .95 and len(white) > 30, "short clip did not switch to a black/white ENDED marker")
    ink_width = max(x for x, _ in white) - min(x for x, _ in white) + 1
    require(45 <= ink_width <= 110, "ended tile has an unexpected marker width (possible NO IMAGES)")


def verify_label_preserved(before, after):
    differences = []
    white = 0
    for y in range(328, 360):
        for x in range(480):
            first, second = pixel(before, x, y), pixel(after, x, y)
            white += min(second) > 100
            differences.extend(abs(a - b) for a, b in zip(first, second))
    require(white > 20 and sum(differences) / len(differences) < 10,
            "tar filename label disappeared or changed at ENDED")


def smoke(args, workspace):
    source = args.binary.resolve(strict=True)
    require(source.is_file() and os.access(source, os.X_OK), "binary must be an executable file")
    require((source.parent / "_internal").is_dir(), "expected an onedir bundle with a sibling _internal directory")
    require(not workspace.is_relative_to(source.parent), "--work-dir must be outside the source bundle")
    for name in ("ffmpeg", "ffprobe"):
        tool = source.parent / "bin" / name
        require(tool.is_file() and os.access(tool, os.X_OK), f"bundled executable is missing: {tool}")
    install = workspace / "読み取り専用 展開先" / "配布 bundle"
    install.parent.mkdir()
    shutil.copytree(source.parent, install, symlinks=True)
    binary = install / source.name
    cwd = workspace / "別の 作業ディレクトリ"
    cwd.mkdir()
    logs = workspace / "logs"
    logs.mkdir()
    bundled = {name: install / "bin" / name for name in ("ffmpeg", "ffprobe")}
    # These optional overrides affect independent output verification only.
    # The installed application itself receives no --ffmpeg override.
    ffmpeg = executable(args.ffmpeg) if args.ffmpeg is not None else str(bundled["ffmpeg"])
    ffprobe = executable(args.ffprobe) if args.ffprobe is not None else str(bundled["ffprobe"])
    shadows = workspace / "使ってはいけない PATH tools"
    shadows.mkdir()
    unexpected = workspace / "unexpected PATH command.txt"
    for name in ("ffmpeg", "ffprobe", "python", "python3"):
        fake = shadows / name
        fake.write_text("#!/bin/sh\nprintf '%s\\n' " + shlex.quote(name) + " >> "
                        + shlex.quote(str(unexpected)) + "\nexit 97\n", encoding="utf-8")
        fake.chmod(0o755)
    binary_environment = {"PATH": str(shadows) + os.pathsep + "/bin"}
    readonly_tree(install, True)
    before = installation_digest(install)
    version = run_command([str(binary), "--version"], cwd, logs / "version.json", timeout=30,
                          environment_extra=binary_environment).strip()
    require(re.search(r"\d+\.\d+\.\d+", version), "--version did not report a semantic version")
    help_text = run_command([str(binary), "--help"], cwd, logs / "help.json", timeout=30,
                            environment_extra=binary_environment)
    require(all(option in help_text for option in ("--input", "--check-env", "--version")), "--help omitted release options")
    check = json.loads(run_command([str(binary), "--check-env", "--encoder", "h264", "--json"],
                                    cwd, logs / "check-env.json", timeout=180,
                                    environment_extra=binary_environment))
    require(isinstance(check, dict), "--check-env --json must return a JSON object")
    require(check.get("ok") is not False and check.get("status") not in {"failed", "error"}, "environment check reported failure")
    require(check.get("success") is not False, "environment check did not succeed")
    for name in ("ffmpeg", "ffprobe"):
        tool_check = check.get("checks", {}).get(name, {})
        require(tool_check.get("status") == "ok", f"doctor did not validate bundled {name}")
        require(Path(tool_check.get("path", "")).resolve() == bundled[name].resolve(),
                f"doctor used a different {name}: {tool_check.get('path')}")
    fixture = workspace / "入力 JPEG tar"
    names = make_fixture(fixture)
    output = workspace / "出力 動画"
    scratch = workspace / "一時 RGB"
    run_command([str(binary), "--input", str(fixture), "--image-dir", "cam undis",
                 "--image-dir-mode", "suffix", "--read-mode", "bounded",
                 "--output", str(output), "--encoder", "h264", "--autotune", "off",
                 "--workers", "2", "--encoder-threads", "2", "--chunk-seconds", ".2",
                 "--max-minutes", ".02", "--temp-dir", str(scratch)],
                cwd, logs / "convert.json", timeout=240, environment_extra=binary_environment)
    manifest, rows = validate_metadata(output, names)
    font = Path(manifest["font"]).resolve(strict=True)
    require(font.is_relative_to(install.resolve()), "conversion did not use the bundled Japanese font")
    require(Path(manifest["encoder"]["ffmpeg"]).resolve() == bundled["ffmpeg"].resolve(),
            "conversion did not select the bundled FFmpeg by default")
    video_info = [probe_video(ffprobe, output / part["file"], frames, cwd, logs / f"ffprobe-{index}.json")
                  for index, (part, frames) in enumerate(zip(manifest["parts"], (36, 9)), start=1)]
    first = extract_frames(ffmpeg, output / manifest["parts"][0]["file"], [0, 16, 17, 35], cwd, logs / "decode-part1.json")
    second = extract_frames(ffmpeg, output / manifest["parts"][1]["file"], [0, 8], cwd, logs / "decode-part2.json")
    verify_color(first[0], 0, "red")
    verify_color(first[0], 1, "red")
    verify_color(first[16], 0, "blue")
    verify_color(first[16], 1, "green")
    for frame in (first[17], first[35], second[0], second[8]):
        verify_ended(frame)
        verify_label_preserved(first[0], frame)
    verify_color(first[17], 1, "green")
    for frame in (first[35], second[0], second[8]):
        verify_color(frame, 1, "blue")
    require(installation_digest(install) == before, "installed bundle changed while running read-only")
    require(not unexpected.exists(), "application invoked a host/PATH command instead of its bundled runtime/toolchain")
    return dict(status="passed", version=version, environment_check=check, videos=video_info,
                readonly_installation=True, readonly_enforcement="mode_bits_only_root" if os.geteuid() == 0 else "normal_user",
                separate_cwd=True, unicode_and_spaces=True, bundled_font=str(font.relative_to(install)),
                bundled_tools={name: str(path.relative_to(install)) for name, path in bundled.items()},
                verification_tools={"ffmpeg": ffmpeg, "ffprobe": ffprobe}, path_shadows_unused=True,
                fixture_images=[11, 30], playback_frames=[17, 45], csv_rows=len(rows),
                unique_suffix_folders=True, variable_recording_roots=True, empty_directories_ignored=True,
                decoded_ended_boundary=True, ended_persists_after_split=True, filename_preserved=True,
                no_images_tiles=0, bundle_unchanged=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="executable inside a PyInstaller onedir bundle")
    parser.add_argument("--work-dir", type=Path, help="parent for a new unique smoke-test directory")
    parser.add_argument("--ffmpeg", help="override the verification decoder only (default: copied bundle/bin/ffmpeg)")
    parser.add_argument("--ffprobe", help="override the verification probe only (default: copied bundle/bin/ffprobe)")
    parser.add_argument("--report", type=Path, help="save the stdout JSON summary to a new file")
    parser.add_argument("--keep", action="store_true", help="keep this test's uniquely created workspace")
    args = parser.parse_args(argv)
    workspace = None
    started = time.monotonic()
    summary = {"status": "failed"}
    try:
        if args.report is not None:
            require(not args.report.exists(), f"report path already exists: {args.report}")
        if args.work_dir is not None:
            args.work_dir.mkdir(parents=True, exist_ok=True)
        workspace = Path(tempfile.mkdtemp(prefix="release-smoke-", dir=args.work_dir)).resolve()
        summary = smoke(args, workspace)
    except (Exception, KeyboardInterrupt) as exc:
        summary.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        summary["elapsed_seconds"] = time.monotonic() - started
        summary["work_dir"] = str(workspace) if workspace else None
        summary["work_dir_preserved"] = bool(args.keep and workspace)
        if workspace is not None and not args.keep:
            try:
                install = workspace / "読み取り専用 展開先" / "配布 bundle"
                if install.exists():
                    readonly_tree(install, False)
                shutil.rmtree(workspace)
            except OSError as exc:
                summary.update(status="failed", cleanup_error=str(exc), work_dir_preserved=True)
        encoded = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
        if args.report is not None and not args.report.exists():
            try:
                with args.report.open("x", encoding="utf-8") as report:
                    report.write(encoded)
            except OSError as exc:
                summary.update(status="failed", report_error=str(exc))
                encoded = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
        sys.stdout.write(encoded)
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
