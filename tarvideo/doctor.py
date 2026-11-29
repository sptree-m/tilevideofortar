"""Input-free checks of the image and external video toolchain."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from io import BytesIO
import json
import logging
import math
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
from PIL import Image, __version__ as pillow_version, features

from . import __version__, encoder
from .archive import _decode_image
from .bundled import ExplicitFFmpegAction, default_ffmpeg
from .process_env import external_command_env
from .render import IMAGE_HEIGHT, IMAGE_WIDTH, Renderer, compose_frame
from .resources import inspect_resources


ENCODERS = ("auto", "av1-nvenc", "hevc-nvenc", "svt-av1", "h264")
CHUNK_FRAMES = 2
VIDEO_TIMEOUT = 30.0


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="入力tarを使わず画像処理と4K動画の実行環境を検査します。")
    result.set_defaults(ffmpeg_explicit=False)
    result.add_argument("--check-env", action="store_true", help="実行環境を検査（入力・出力先は不要）")
    result.add_argument("--ffmpeg", default=default_ffmpeg(), action=ExplicitFFmpegAction,
                        help="検査するFFmpeg（明示時は工具固定。配布版の既定はAPI世代を自動選択）")
    result.add_argument("--probe-seconds", type=float, default=30, help="工具・GPU互換性検査の共有時間上限秒")
    result.add_argument("--encoder", choices=ENCODERS, default="auto", help="検査するコーデック（既定: auto）")
    result.add_argument("--json", action="store_true", help="検査結果をJSONで表示")
    return result


def _error(exc: Exception, limit=1800) -> str:
    message = f"{type(exc).__name__}: {exc}"
    return message if len(message) <= limit else message[:limit] + "…"


def _image_check():
    if not features.check("freetype2"):
        raise RuntimeError("PillowのFreeType対応がありません")
    if not features.check("jpg"):
        raise RuntimeError("PillowのJPEG対応がありません")
    with BytesIO() as output:
        with Image.new("RGB", (4000, 2000), (30, 110, 200)) as image:
            image.save(output, format="JPEG", quality=85)
        payload = output.getvalue()
    decoded = _decode_image(payload, 8_000_000)
    tile = np.frombuffer(decoded, dtype=np.uint8).reshape(IMAGE_HEIGHT, IMAGE_WIDTH, 3)
    if not np.any(tile):
        raise RuntimeError("JPEGの縮小結果が空です")
    return dict(status="ok", numpy_version=np.__version__, pillow_version=pillow_version,
                freetype=features.version("freetype2"), jpeg=features.version("jpg"),
                source_pixels=8_000_000, jpeg_bytes=len(payload), tile_shape=list(tile.shape)), tile


def _font_check():
    renderer = Renderer()
    # A renderer can start with a Latin-only fallback font. Compare the Japanese
    # glyph masks with an unassigned codepoint, rather than accepting tofu boxes.
    def glyph(value):
        mask = renderer.font.getmask(value)
        return mask.size, bytes(mask)
    missing = glyph("\u0378")
    unsupported = [character for character in "日本語" if glyph(character) == missing]
    if unsupported:
        raise RuntimeError(f"日本語の字形がありません: {''.join(unsupported)}（font={renderer.font_path}）")
    # Exercise the same label rendering path used for tar filenames.
    renderer.base_frame([(1, "環境検査_日本語.tar", False)])
    return dict(status="ok", path=str(renderer.font_path) if renderer.font_path else None,
                text="日本語", warnings=renderer.warnings), renderer


def _tool_check(path: str) -> dict:
    completed = subprocess.run([path, "-version"], stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, check=False, timeout=10,
                               env=external_command_env())
    if completed.returncode:
        raise RuntimeError(f"{path} -version: exit={completed.returncode}: {completed.stderr[-600:]}")
    lines = completed.stdout.splitlines()
    if not lines:
        raise RuntimeError(f"{path} -versionの応答が空です")
    return dict(status="ok", path=path, version=lines[0][:500])


def _pipeline_probe(config, renderer, tile, directory, timeout=VIDEO_TIMEOUT):
    """Exercise real raw RGB submission, two MP4 fragments, copy mux and probe."""
    started = time.monotonic()
    cancel = threading.Event()
    active_lock = threading.Lock()
    active = [None]
    timed_out = threading.Event()

    def stop():
        timed_out.set()
        cancel.set()
        with active_lock:
            job = active[0]
        if job is not None:
            job.abort()

    timer = threading.Timer(timeout, stop)
    timer.daemon = True
    timer.start()
    try:
        base = renderer.base_frame([(1, "環境検査_日本語.tar", False)])
        fragments = []
        for chunk in range(2):
            if cancel.is_set():
                raise TimeoutError("4K動画検査が時間制限を超えました")
            path = directory / f"chunk_{chunk}.mp4"
            job = encoder.FrameEncoder(config, path, directory / f"chunk_{chunk}.log")
            with active_lock:
                active[0] = job
            try:
                for index in range(CHUNK_FRAMES):
                    if cancel.is_set():
                        raise TimeoutError("4K動画検査が時間制限を超えました")
                    frame = compose_frame(base, [tile])
                    renderer.draw_counter(frame, tar_start=1, tar_end=1, total_archives=1,
                                          page=1, total_pages=1, part_number=1,
                                          part_frame=chunk * CHUNK_FRAMES + index, fps=config.fps)
                    job.write(frame)
                job.finish()
            except BaseException:
                job.abort()
                raise
            finally:
                with active_lock:
                    active[0] = None
            fragments.append(path)
        target = directory / "joined.mp4"
        encoder.concat_fragments(config, fragments, target, directory / "concat.log", cancel=cancel)
        metadata, frames = encoder._fragment_info(config, target, cancel=cancel)
        if frames != CHUNK_FRAMES * 2:
            raise RuntimeError(f"結合後のフレーム数が異なります: {frames} != {CHUNK_FRAMES * 2}")
        if timed_out.is_set():
            raise TimeoutError("4K動画検査が時間制限を超えました")
        return dict(status="ok", encoder=config.encoder, gpu=config.gpu if config.encoder.endswith("nvenc") else None,
                    chunks=2, frames=frames, width=metadata["width"], height=metadata["height"],
                    codec=metadata["codec_name"], fps=config.fps, bytes=target.stat().st_size,
                    copy_concat=True, elapsed_seconds=time.monotonic() - started)
    except Exception as exc:
        if timed_out.is_set():
            raise TimeoutError(f"4K動画検査が{timeout:g}秒の時間制限を超えました") from exc
        raise
    finally:
        timer.cancel()
        timer.join()


class _SelectionNotes(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.notes = []

    def emit(self, record):
        lines = record.getMessage().splitlines()
        detail = " | ".join(lines[-3:]) if len(lines) > 1 else ""
        self.notes.append(lines[0][:400] + (" | " + detail[-700:] if detail else ""))


def check_environment(ffmpeg="ffmpeg", requested_encoder="auto", *, allow_bundled=True, probe_seconds=30) -> dict:
    started = time.monotonic()
    checks = {"runtime": dict(status="ok", python=platform.python_version(),
                              platform=platform.platform(), machine=platform.machine(),
                              frozen=bool(getattr(sys, "frozen", False)))}
    warnings = []
    report = dict(schema_version=1, version=__version__, requested_encoder=requested_encoder,
                  checks=checks, warnings=warnings)
    renderer = tile = None
    try:
        checks["image"], tile = _image_check()
    except Exception as exc:
        checks["image"] = dict(status="failed", reason=_error(exc))
    try:
        checks["japanese_font"], renderer = _font_check()
    except Exception as exc:
        checks["japanese_font"] = dict(status="failed", reason=_error(exc))
    info = None
    try:
        info = inspect_resources()
        checks["resources"] = dict(status="ok", effective_cpus=info.cpus,
                                   available_memory_bytes=info.available_memory_bytes,
                                   gpus=[dict(index=index, name=name) for index, name in zip(info.gpu_indices, info.gpu_names)],
                                   notes=info.notes)
    except Exception as exc:
        checks["resources"] = dict(status="failed", reason=_error(exc))
    executable = None
    for name, resolver in (("ffmpeg", encoder.resolve_ffmpeg), ("ffprobe", encoder.resolve_ffprobe)):
        try:
            path = resolver(ffmpeg)
            checks[name] = _tool_check(path)
            if name == "ffmpeg":
                executable = path
        except Exception as exc:
            checks[name] = dict(status="failed", reason=_error(exc))
    dependencies = ("image", "japanese_font", "resources", "ffmpeg", "ffprobe")
    if any(checks[name]["status"] != "ok" for name in dependencies):
        checks["video"] = dict(status="skipped", reason="前提機能の検査に失敗したため、動画検査を省略しました")
        checks["cpu_av1_fallback"] = dict(status="skipped", reason="主コーデックの検査が未完了です")
    else:
        notes = _SelectionNotes()
        # Keep failed GPU probe diagnostics in the report without flooding stderr.
        logger = logging.getLogger(encoder.__name__)
        previous_propagate = logger.propagate
        logger.addHandler(notes)
        logger.propagate = False
        try:
            with tempfile.TemporaryDirectory(prefix="tilevideofortar-doctor-") as temporary:
                directory = Path(temporary)
                config = encoder.EncoderConfig(encoder=requested_encoder, ffmpeg=executable,
                                                threads=min(4, max(1, info.cpus)))
                try:
                    if not math.isfinite(probe_seconds) or probe_seconds <= 0:
                        raise ValueError("probe-secondsは有限の正数が必要です")
                    selection = encoder.select_encoder_groups(config, directory, info.gpu_indices,
                                                               allow_bundled=allow_bundled,
                                                               deadline=time.monotonic() + probe_seconds)
                    checks['ffmpeg_profiles'] = dict(status='ok', selection=selection.report)
                    selected = selection.groups[0]
                    results = []
                    for index, selected_config in enumerate(selected):
                        output = directory / f"primary_{index}"
                        output.mkdir()
                        results.append(_pipeline_probe(selected_config, renderer, tile, output))
                    checks["video"] = dict(status="ok", encoder=selected[0].encoder,
                                           configurations=[asdict(c) for c in selected], results=results)
                except Exception as exc:
                    selected = []
                    checks["video"] = dict(status="failed", reason=_error(exc))
                    checks['ffmpeg_profiles'] = dict(status='failed', reason=_error(exc),
                                                     selection=getattr(exc, 'report', None))
                if selected and selected[0].encoder.endswith("nvenc") and requested_encoder == "auto":
                    try:
                        output = directory / "cpu_fallback"
                        output.mkdir()
                        fallback = encoder.select_encoders(encoder.EncoderConfig(
                            encoder="svt-av1", ffmpeg=executable, threads=config.threads), output,
                            deadline=time.monotonic() + 15)
                        checks["cpu_av1_fallback"] = _pipeline_probe(fallback[0], renderer, tile, output)
                    except Exception as exc:
                        reason = _error(exc)
                        checks["cpu_av1_fallback"] = dict(status="warning", reason=reason)
                        warnings.append("GPU検査は成功しましたが、CPUのSVT-AV1 fallbackは使用できません: " + reason)
                elif selected and selected[0].encoder == "svt-av1":
                    checks["cpu_av1_fallback"] = dict(status="ok", reason="主コーデックとしてSVT-AV1の実検査が成功しました")
                else:
                    checks["cpu_av1_fallback"] = dict(status="skipped", reason="autoでGPUを採用した場合のみ別途検査します")
        except Exception as exc:
            checks["video"] = dict(status="failed", reason=_error(exc))
            checks["cpu_av1_fallback"] = dict(status="skipped", reason="動画検査用の一時領域を使用できませんでした")
        finally:
            logger.removeHandler(notes)
            logger.propagate = previous_propagate
        report["selection_notes"] = notes.notes
    report["success"] = all(checks[name]["status"] == "ok" for name in (*dependencies, "video"))
    report["elapsed_seconds"] = time.monotonic() - started
    return report


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    report = check_environment(args.ffmpeg, args.encoder, allow_bundled=not args.ffmpeg_explicit,
                               probe_seconds=args.probe_seconds)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"tilevideofortar {__version__} 環境検査: {'成功' if report['success'] else '失敗'}")
        for name, check in report["checks"].items():
            detail = check.get("reason") or check.get("version") or check.get("path") or check.get("encoder") or ""
            if not detail and name == "runtime":
                detail = f"Python {check['python']} / {check['machine']}"
            elif not detail and name == "image":
                detail = f"8MP JPEG → 480×328 / NumPy {check['numpy_version']} / Pillow {check['pillow_version']}"
            elif not detail and name == "resources":
                detail = f"実効CPU {check['effective_cpus']} / RAM {check['available_memory_bytes'] / 1024**3:.1f}GiB / GPU {len(check['gpus'])}枚"
            elif name == "video" and check["status"] == "ok":
                detail += " / 4K30fps・2チャンクのコピー結合・4フレーム検査成功"
            print(f"[{check['status']}] {name}: {detail}")
        for note in report.get("selection_notes", []):
            print("試験: " + note)
        for warning in report["warnings"]:
            print("注意: " + warning)
        print(f"検査時間: {report['elapsed_seconds']:.2f}秒（入力tarは使用しません）")
    return 0 if report["success"] else 1
