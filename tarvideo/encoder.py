"""Bounded-rate FFmpeg encoders and zero-copy RGB frame submission.

FFmpeg diagnostics go to regular files rather than a pipe, so a busy encoder
cannot deadlock while the caller is writing a frame to stdin.
"""

from __future__ import annotations

import logging
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

import numpy as np

from .process_env import external_command_env
from .bundled import ffmpeg_profiles


LOG = logging.getLogger(__name__)
WIDTH, HEIGHT = 3840, 2160


class EncoderError(RuntimeError):
    """An encoder could not be initialized or did not finish successfully."""


class EncoderProbeTimeout(EncoderError):
    timed_out = True


class EncoderCancelledError(CancelledError):
    """An FFmpeg/ffprobe operation was explicitly cancelled."""


def _stop_process(process: subprocess.Popen) -> None:
    """Terminate and reap a child, escalating promptly if it ignores TERM."""
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _run_cancellable(
    command: list[str], *, stdout, stderr, cancel: threading.Event | None = None,
    deadline: float | None = None,
) -> int:
    """Run with regular-file diagnostics and bounded cancellation latency."""
    if cancel is not None and cancel.is_set():
        raise EncoderCancelledError("動画処理を中断しました")
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("動画処理の期限を超過しました")
    process = subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
        start_new_session=True, env=external_command_env(),
    )
    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise EncoderCancelledError("動画処理を中断しました")
            status = process.poll()
            if status is not None:
                return status
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("動画処理の期限を超過しました")
            if cancel is None:
                time.sleep(0.05)
            else:
                cancel.wait(0.05)
    except BaseException:
        _stop_process(process)
        raise


@dataclass(frozen=True)
class EncoderConfig:
    encoder: str = "auto"
    fps: int = 30
    quality: int | None = None
    preset: str | None = None
    maxrate: str = "6M"
    bufsize: str = "12M"
    bitrate: str = "4M"
    threads: int = 4
    ffmpeg: str = "ffmpeg"
    gpu: int = 0
    ffmpeg_profile: str = "external"


@dataclass
class EncoderSelection:
    groups: list[list[EncoderConfig]]
    report: dict


class EncoderSelectionError(EncoderError):
    def __init__(self, message: str, report: dict):
        super().__init__(message)
        self.report = report


def _rate(value: str) -> float:
    """Accept simple positive FFmpeg rates and disallow expression injection."""
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([kKmMgG]?)", str(value))
    if not match:
        raise ValueError(f"レートは正の数値と任意のk/M/Gで指定してください: {value!r}")
    number = float(match[1]) * {"": 1, "k": 1e3, "m": 1e6, "g": 1e9}[match[2].lower()]
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"レートは正の有限値が必要です: {value!r}")
    return number


def _resolved(config: EncoderConfig, encoder: str) -> EncoderConfig:
    quality = config.quality if config.quality is not None else {
        "h264": 26, "hevc-nvenc": 30, "av1-nvenc": 34, "svt-av1": 34,
    }[encoder]
    preset = config.preset if config.preset is not None else {
        "av1-nvenc": "p4", "hevc-nvenc": "p4", "svt-av1": "10", "h264": "veryfast",
    }[encoder]
    if not isinstance(quality, int) or not 0 <= quality <= (51 if encoder in {"h264", "hevc-nvenc"} else 63):
        raise ValueError(f"{encoder}のquality範囲が不正です: {quality}")
    preset = str(preset)
    if encoder in {"av1-nvenc", "hevc-nvenc"} and preset not in {f"p{x}" for x in range(1, 8)}:
        raise ValueError(f"{encoder}のpresetはp1〜p7で指定してください")
    if encoder == "svt-av1" and (not preset.isdigit() or not 0 <= int(preset) <= 13):
        raise ValueError("svt-av1のpresetは0〜13で指定してください")
    if encoder == "h264" and preset not in {
        "ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow",
    }:
        raise ValueError("h264のpresetが不正です")
    return replace(config, encoder=encoder, quality=quality, preset=preset)


def _output_options(config: EncoderConfig) -> list[str]:
    common = [
        "-vf", "scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p,"
        "setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
        "-filter_threads", str(config.threads),
        "-threads", str(config.threads),
        "-an", "-sn", "-dn", "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709",
        "-colorspace", "bt709", "-color_range", "tv",
        "-g", str(config.fps * 2),
        "-maxrate", config.maxrate, "-bufsize", config.bufsize,
    ]
    if config.encoder in {"av1-nvenc", "hevc-nvenc"}:
        common += [
            "-c:v", "av1_nvenc" if config.encoder == "av1-nvenc" else "hevc_nvenc",
            "-gpu", str(config.gpu), "-preset", str(config.preset),
            "-tune", "hq", "-rc", "vbr", "-cq", str(config.quality),
            "-b:v", config.bitrate,
        ]
        if config.encoder == "hevc-nvenc":
            common += ["-profile:v", "main", "-tag:v", "hvc1"]
        else:
            common += ["-profile:v", "0"]
    elif config.encoder == "svt-av1":
        common += [
            "-c:v", "libsvtav1", "-preset", str(config.preset),
            "-crf", str(config.quality), "-b:v", "0",
            # Some FFmpeg/SVT combinations omit primaries/TRC from the AV1
            # sequence header unless the SVT parameters are set explicitly.
            "-svtav1-params", f"lp={config.threads}:color-primaries=1:transfer-characteristics=1:matrix-coefficients=1:color-range=0",
        ]
    elif config.encoder == "h264":
        common += [
            "-c:v", "libx264", "-preset", str(config.preset),
            "-crf", str(config.quality),
        ]
    else:
        raise ValueError("FrameEncoderにはselect_encoderの解決済み設定を渡してください")
    return common + [
        "-video_track_timescale", str(config.fps * 1000),
        "-movflags", "+faststart", "-f", "mp4",
    ]


def _base_command(config: EncoderConfig) -> list[str]:
    return [config.ffmpeg, "-hide_banner", "-nostdin", "-nostats", "-loglevel", "info", "-n"]


def resolve_ffmpeg(ffmpeg: str = "ffmpeg") -> str:
    """Resolve the configured executable while preserving its symlink location."""
    executable = shutil.which(ffmpeg)
    if executable is None:
        raise EncoderError(f"FFmpegが見つかりません: {ffmpeg}")
    # Do not resolve symlinks: the configured directory may intentionally
    # provide a companion ffprobe for a custom FFmpeg installation.
    return os.path.abspath(executable)


def resolve_ffprobe(ffmpeg: str, *, allow_path_fallback: bool = True) -> str:
    """Use an executable companion ffprobe, then the user's PATH."""
    companion = str(Path(resolve_ffmpeg(ffmpeg)).with_name("ffprobe"))
    executable = shutil.which(companion)
    if executable is None and allow_path_fallback:
        executable = shutil.which("ffprobe")
    if executable is None:
        raise EncoderError(
            "ffprobeが見つかりません。選択したFFmpegと同じフォルダかPATHへffprobeを用意してください"
        )
    return os.path.abspath(executable)


def _tail(path: Path, limit: int = 3000) -> str:
    try:
        with path.open("rb") as source:
            source.seek(0, 2)
            size = source.tell()
            source.seek(max(0, size - limit))
            return source.read().decode("utf-8", errors="replace")
    except OSError:
        return "(FFmpegログを読み出せませんでした)"


def _probe(
    config: EncoderConfig, output_dir: Path, *, deadline: float | None = None,
    cancel: threading.Event | None = None,
) -> None:
    label = config.encoder.replace("-", "_")
    if config.encoder.endswith("-nvenc"):
        label += f"_gpu{config.gpu}"
    log_path = output_dir / f"probe_{label}.log"
    target = output_dir / f".probe_{label}.mp4"
    command = _base_command(config) + [
        "-f", "lavfi", "-i", f"color=c=black:s={WIDTH}x{HEIGHT}:r={config.fps},format=rgb24",
        "-frames:v", "2",
    ] + _output_options(config) + [str(target)]
    try:
        with log_path.open("wb") as logfile:
            logfile.write(("Command: " + " ".join(command) + "\n").encode("utf-8"))
            logfile.flush()
            try:
                status = _run_cancellable(
                    command, stdout=subprocess.DEVNULL, stderr=logfile,
                    deadline=min(deadline, time.monotonic() + 10) if deadline is not None else time.monotonic() + 10,
                    cancel=cancel,
                )
            except TimeoutError as exc:
                raise EncoderProbeTimeout(f"{config.encoder}の4K事前テストがタイムアウトしました: {log_path}") from exc
        if status:
            raise EncoderError(f"{config.encoder}の4K事前テストに失敗しました: {log_path}\n{_tail(log_path)}")
        if config.encoder == "svt-av1":
            probe_log = log_path.read_text(encoding="utf-8", errors="replace")
            if not re.search(r"capped\s+CRF", probe_log, re.IGNORECASE):
                raise EncoderError(
                    "SVT-AV1のcapped CRF（最大レート制御）をログで確認できません。"
                    f"対応するFFmpeg/SVT-AV1へ更新するか --encoder h264 を指定してください: {log_path}"
                )
    finally:
        target.unlink(missing_ok=True)


def select_encoders(
    config: EncoderConfig, output_dir: Path, gpu_indices: list[int] | None = None,
    *, deadline: float | None = None, cancel: threading.Event | None = None,
) -> list[EncoderConfig]:
    """Return independently tested, matching encoders for parallel chunks.

    Codec preference is AV1 NVENC, HEVC NVENC, then CPU SVT-AV1. All successful
    GPU configurations use the same codec; streams from different codecs are
    never mixed. A failed first GPU does not prevent another GPU being used.
    CPU codecs yield exactly one configuration.
    """
    if config.encoder not in {"auto", "av1-nvenc", "hevc-nvenc", "svt-av1", "h264"}:
        raise ValueError(f"encoderが不正です: {config.encoder}")
    if cancel is not None and cancel.is_set():
        raise EncoderCancelledError("エンコーダーの確認を中断しました")
    if deadline is not None and time.monotonic() >= deadline:
        raise EncoderError("エンコーダーの確認開始前に時間予算を使い切りました")
    if not isinstance(config.fps, int) or config.fps < 1:
        raise ValueError("fpsは正の整数で指定してください")
    if not isinstance(config.threads, int) or config.threads < 1:
        raise ValueError("encoder threadsは正の整数で指定してください")
    indices = list(dict.fromkeys(gpu_indices or [config.gpu]))
    if any(not isinstance(index, int) or index < 0 for index in indices):
        raise ValueError("GPU番号は0以上の整数で指定してください")
    maxrate = _rate(config.maxrate)
    _rate(config.bufsize)
    bitrate = _rate(config.bitrate)
    if config.encoder in {"auto", "av1-nvenc", "hevc-nvenc"} and bitrate > maxrate:
        # Lowering --maxrate alone should remain a useful supported operation.
        config = replace(config, bitrate=str(int(maxrate)))
        LOG.info("平均目標ビットレートを最大レートに合わせました: %s", config.bitrate)
    executable = resolve_ffmpeg(config.ffmpeg)
    ffprobe = resolve_ffprobe(executable, allow_path_fallback=config.ffmpeg_profile == "external")
    config = replace(config, ffmpeg=executable)
    for name, tool_path in (("ffmpeg", executable), ("ffprobe", ffprobe)):
        version_path = output_dir / f"{name}_version.log"
        with version_path.open("wb") as logfile:
            try:
                if cancel is None and deadline is None:
                    status = subprocess.run(
                        [tool_path, "-version"], stdin=subprocess.DEVNULL,
                        stdout=logfile, stderr=subprocess.STDOUT, timeout=10, check=False,
                        env=external_command_env(),
                    ).returncode
                else:
                    status = _run_cancellable(
                        [tool_path, "-version"], stdout=logfile, stderr=subprocess.STDOUT,
                        cancel=cancel,
                        deadline=min(deadline, time.monotonic() + 10) if deadline is not None else time.monotonic() + 10,
                    )
            except (OSError, TimeoutError, subprocess.TimeoutExpired) as exc:
                raise EncoderError(f"{name}のバージョン取得に失敗しました: {version_path}: {exc}") from exc
        if status:
            raise EncoderError(f"{name}のバージョン取得に失敗しました: {version_path}")
    candidates = ["av1-nvenc", "hevc-nvenc", "svt-av1"] if config.encoder == "auto" else [config.encoder]
    failures: list[str] = []
    timed_out = False
    for candidate in candidates:
        try:
            resolved = _resolved(config, candidate)
        except ValueError as exc:
            if config.encoder != "auto":
                raise
            failures.append(str(exc))
            LOG.warning("%sでは指定されたquality/presetを使用できません: %s", candidate, exc)
            continue
        matching: list[EncoderConfig] = []
        probe_indices = indices if candidate.endswith("-nvenc") else [config.gpu]
        for index in probe_indices:
            gpu_config = replace(resolved, gpu=index)
            try:
                if cancel is None and deadline is None:
                    _probe(gpu_config, output_dir)
                else:
                    _probe(gpu_config, output_dir, deadline=deadline, cancel=cancel)
            except EncoderError as exc:
                timed_out = timed_out or bool(getattr(exc, "timed_out", False))
                failures.append(str(exc))
                LOG.warning("%s GPU%dは使用できません: %s", candidate, index, exc)
                continue
            LOG.info(
                "encoder=%s gpu=%d quality=%s preset=%s maxrate=%s bufsize=%s threads=%d",
                gpu_config.encoder, gpu_config.gpu, gpu_config.quality, gpu_config.preset,
                gpu_config.maxrate, gpu_config.bufsize, gpu_config.threads,
            )
            matching.append(gpu_config)
        if matching:
            return matching
    error_type = EncoderProbeTimeout if timed_out else EncoderError
    raise error_type(
        "利用可能なエンコーダーがありません。GPU/ドライバー/FFmpeg/SVT-AV1を確認するか、"
        "--encoder h264 を指定してください。\n" + "\n".join(failures)
    )


def select_encoder(
    config: EncoderConfig, output_dir: Path, *, deadline: float | None = None,
    cancel: threading.Event | None = None,
) -> EncoderConfig:
    """Compatibility wrapper returning the first tested configuration."""
    return select_encoders(config, output_dir, deadline=deadline, cancel=cancel)[0]


@contextmanager
def _probe_guard(deadline: float, external_cancel: threading.Event | None):
    """Interrupt blocking RGB writes/flush and propagate the cancellation kind."""
    stop = threading.Event()
    done = threading.Event()
    expired = threading.Event()
    lock = threading.Lock()
    active = [None]

    def abort():
        stop.set()
        with lock:
            writer = active[0]
        if writer is not None:
            writer.abort()

    def watch():
        while not done.wait(0.025):
            if external_cancel is not None and external_cancel.is_set():
                abort()
                return
            if time.monotonic() >= deadline:
                expired.set()
                abort()
                return

    def register(writer):
        with lock:
            active[0] = writer
        if stop.is_set():
            writer.abort()
            raise EncoderCancelledError("互換性検査を中断しました")

    def unregister():
        with lock:
            active[0] = None

    if external_cancel is not None and external_cancel.is_set():
        raise EncoderCancelledError("互換性検査を中断しました")
    if time.monotonic() >= deadline:
        raise TimeoutError("互換性検査の時間予算を使い切りました")
    watcher = threading.Thread(target=watch, name="encoder-capability-deadline", daemon=True)
    watcher.start()
    try:
        try:
            yield stop, register, unregister
        except Exception as exc:
            if external_cancel is not None and external_cancel.is_set():
                raise EncoderCancelledError("互換性検査を中断しました") from exc
            if expired.is_set() or time.monotonic() >= deadline:
                raise TimeoutError("互換性検査の時間予算を使い切りました") from exc
            raise
        if external_cancel is not None and external_cancel.is_set():
            raise EncoderCancelledError("互換性検査を中断しました")
        if expired.is_set() or time.monotonic() >= deadline:
            raise TimeoutError("互換性検査の時間予算を使い切りました")
    finally:
        done.set()
        abort()
        watcher.join()


def _probe_timeline(config, path, count, cancel, deadline):
    ffprobe = resolve_ffprobe(config.ffmpeg, allow_path_fallback=config.ffmpeg_profile == "external")
    command = [ffprobe, "-v", "error", "-show_packets", "-select_streams", "v:0",
               "-show_entries", "packet=pts,dts,duration,flags", "-of", "json", str(path)]
    with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
        status = _run_cancellable(command, stdout=output, stderr=errors, cancel=cancel, deadline=deadline)
        output.seek(0)
        if status:
            errors.seek(0)
            raise EncoderError("結合後のpacket検査に失敗しました: " + errors.read().decode("utf-8", "replace")[-1000:])
        try:
            packets = json.loads(output.read())["packets"]
            pts = sorted(int(packet["pts"]) for packet in packets)
            dts = [int(packet["dts"]) for packet in packets]
            if (len(packets) != count or pts != list(range(0, count * 1000, 1000))
                    or any(b - a != 1000 for a, b in zip(dts, dts[1:]))
                    or any(int(packet.get("duration", 0)) != 1000 for packet in packets)
                    or "K" not in packets[0].get("flags", "")):
                raise ValueError("PTS/DTS/duration/keyframeが一定30fpsの契約と一致しません")
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise EncoderError(f"結合後の時刻検査に失敗しました: {exc}") from exc
    # Inspect root MP4 atoms, rather than matching arbitrary bytes in payloads.
    atoms = []
    with path.open("rb") as source:
        while header := source.read(8):
            if len(header) != 8:
                break
            size, name = int.from_bytes(header[:4], "big"), header[4:]
            header_size = 8
            if size == 1:
                size, header_size = int.from_bytes(source.read(8), "big"), 16
            atoms.append(name)
            if size < header_size:
                break
            source.seek(size - header_size, 1)
    if b"moov" not in atoms or b"mdat" not in atoms or atoms.index(b"moov") > atoms.index(b"mdat"):
        raise EncoderError("MP4 faststartを確認できません")


def _probe_fragments(config, directory, media, deadline, external_cancel):
    """Keep successful media until the cross-device join is verified."""
    paths = []
    with _probe_guard(deadline, external_cancel) as (cancel, register, unregister):
        # Preserve the original selector's option validation and real encoder
        # initialization test, scoped to exactly one codec/device/profile.
        config = select_encoders(config, directory, [config.gpu], deadline=deadline, cancel=cancel)[0]
        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        for chunk, count in enumerate((2, 3)):
            target = media / f"gpu{config.gpu}-chunk{chunk}.mp4"
            writer = FrameEncoder(config, target, directory / f"chunk{chunk}.log")
            register(writer)
            try:
                for number in range(count):
                    if cancel.is_set():
                        raise EncoderCancelledError("互換性検査を中断しました")
                    frame[100:356, 100:356, :] = (25 + 50 * number, 50 + 30 * chunk, 160)
                    writer.write(frame)
                writer.finish()
            finally:
                writer.abort()
                unregister()
            metadata, frames = _fragment_info(config, target, cancel=cancel)
            if frames != count or metadata.get("color_range") != "tv" or any(
                    metadata.get(key) != "bt709" for key in ("color_space", "color_transfer", "color_primaries")):
                raise EncoderError("4K試験チャンクのフレーム数/BT.709色設定が一致しません")
            paths.append(target)
    return config, paths, metadata


def _probe_pixels(config, path, devices, cancel, deadline):
    """Decode only the flat patch, checking frame order and actual RGB values."""
    expected = np.array([
        (25 + 50 * number, 50 + 30 * chunk, 160)
        for _ in range(devices) for chunk, count in enumerate((2, 3))
        for number in range(count)
    ], dtype=np.int16)
    command = [
        config.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-threads", str(config.threads), "-i", str(path),
        "-an", "-sn", "-dn", "-filter_threads", "1",
        "-vf", "crop=8:8:200:200,scale=in_range=tv:out_range=pc:in_color_matrix=bt709,format=rgb24",
        "-fps_mode", "passthrough", "-c:v", "rawvideo", "-threads", "1", "-f", "rawvideo", "pipe:1",
    ]
    with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
        status = _run_cancellable(command, stdout=output, stderr=errors, cancel=cancel, deadline=deadline)
        if status:
            errors.seek(0)
            raise EncoderError("結合後の実画素decode検査に失敗しました: " + errors.read().decode("utf-8", "replace")[-1000:])
        output.seek(0)
        pixels = output.read()
    if len(pixels) != len(expected) * 8 * 8 * 3:
        raise EncoderError("結合後の実画素フレーム数/画素量が一致しません")
    actual = np.frombuffer(pixels, dtype=np.uint8).reshape((-1, 8, 8, 3)).astype(np.int16)
    if np.any(np.abs(actual - expected[:, None, None, :]) > 20):
        raise EncoderError("結合後の実画素の色/フレーム順が一致しません: "
                           f"expected={expected.tolist()}, actual={actual.mean(axis=(1, 2)).round(1).tolist()}")


def _probe_join(configs, paths, directory, deadline, external_cancel):
    with _probe_guard(deadline, external_cancel) as (cancel, _, __):
        target = directory / "joined.mp4"
        concat_fragments(configs[0], paths, target, directory / "concat.log", cancel=cancel)
        _, count = _fragment_info(configs[0], target, cancel=cancel)
        if count != len(configs) * 5:
            raise EncoderError("GPUを跨ぐ結合でフレーム数が変化しました")
        _probe_timeline(configs[0], target, count, cancel, deadline)
        _probe_pixels(configs[0], target, len(configs), cancel, deadline)


def _verify_encoder_group(config, directory, gpu_indices, *, deadline, cancel, attempts):
    directory.mkdir(parents=True, exist_ok=True)
    produced = []
    devices = gpu_indices if config.encoder.endswith("-nvenc") else [config.gpu]
    with tempfile.TemporaryDirectory(prefix="media-", dir=directory) as temporary:
        media = Path(temporary)
        for number, device in enumerate(devices):
            started = time.monotonic()
            record = dict(profile=config.ffmpeg_profile, encoder=config.encoder,
                          gpu=device if config.encoder.endswith("-nvenc") else None,
                          stage="encode", status="not_attempted", elapsed_seconds=0.0)
            attempts.append(record)
            left = deadline - started
            if left <= 0.15:
                record["reason"] = "shared compatibility budget exhausted"
                continue
            join_reserve = min(1.5, max(0.15, left * 0.25))
            device_deadline = started + (left - join_reserve) / (len(devices) - number)
            device_dir = directory / f"gpu{device}"
            device_dir.mkdir(exist_ok=True)
            try:
                item = _probe_fragments(replace(config, gpu=device), device_dir, media,
                                        device_deadline, cancel)
                produced.append((*item, record))
                record["status"] = "produced"
            except EncoderCancelledError:
                raise
            except (EncoderError, OSError, ValueError, TimeoutError) as exc:
                cause, timeout = exc, time.monotonic() >= device_deadline
                while cause is not None:
                    timeout = timeout or isinstance(cause, (TimeoutError, subprocess.TimeoutExpired)) or bool(getattr(cause, "timed_out", False))
                    cause = cause.__cause__
                record.update(status="timeout" if timeout else "failed", reason=str(exc))
            record["elapsed_seconds"] = time.monotonic() - started
        if not produced:
            return []

        def verify(items, name):
            join_dir = media / name
            join_dir.mkdir()
            try:
                _probe_join([item[0] for item in items], [path for item in items for path in item[1]],
                            join_dir, deadline, cancel)
            finally:
                if (join_dir / "concat.log").is_file():
                    shutil.copy2(join_dir / "concat.log", directory / f"{name}-concat.log")

        try:
            verify(produced, "all-gpus")
            accepted = produced
        except EncoderCancelledError:
            raise
        except (EncoderError, OSError, ValueError, TimeoutError) as exc:
            join_error = str(exc)
            # Different GPU generations can emit different SPS/sequence
            # headers. Retain at most one compatible class; verify it through
            # a real two-chunk/cross-device join before accepting any subset.
            classes = {}
            for item in produced:
                key = tuple(item[2].get(field) for field in _SIGNATURE_KEYS)
                classes.setdefault(key, []).append(item)
            proposed = sorted(classes.values(), key=lambda items: -len(items))
            # A mixed join can fail even when advertised headers match. Keep
            # a linear, bounded singleton fallback; never enumerate subsets.
            proposed += [[item] for item in produced]
            seen = {tuple(item[0].gpu for item in produced)}
            candidates = []
            for items in proposed:
                devices_key = tuple(item[0].gpu for item in items)
                if devices_key not in seen:
                    seen.add(devices_key)
                    candidates.append(items)
            accepted = []
            for index, items in enumerate(candidates):
                if time.monotonic() >= deadline:
                    break
                try:
                    verify(items, f"subset-{index}")
                    accepted = items
                    break
                except EncoderCancelledError:
                    raise
                except (EncoderError, OSError, ValueError, TimeoutError):
                    continue
            for item in produced:
                if item not in accepted:
                    item[3].update(status="timeout" if time.monotonic() >= deadline else "excluded",
                                   stage="cross_gpu_concat", reason=join_error)
        for item in accepted:
            item[3].update(status="supported", concat_verified=True,
                           cross_gpu_concat_verified=config.encoder.endswith("-nvenc") and len(accepted) >= 2)
        return [item[0] for item in accepted]


def select_encoder_groups(
    config: EncoderConfig, output_dir: Path, gpu_indices: list[int] | None = None, *,
    allow_bundled: bool = True, deadline: float | None = None,
    cancel: threading.Event | None = None,
) -> EncoderSelection:
    """Verify same-codec profile groups within one shared absolute budget."""
    if config.encoder not in {"auto", "av1-nvenc", "hevc-nvenc", "svt-av1", "h264"}:
        raise ValueError(f"encoderが不正です: {config.encoder}")
    if cancel is not None and cancel.is_set():
        raise EncoderCancelledError("互換性検査を中断しました")
    started = time.monotonic()
    deadline = started + 30 if deadline is None else deadline
    if not math.isfinite(deadline):
        raise ValueError("compatibility deadline must be finite")
    indices = list(dict.fromkeys(gpu_indices or [config.gpu]))
    if any(not isinstance(index, int) or index < 0 for index in indices):
        raise ValueError("GPU番号は0以上の整数で指定してください")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = dict(schema_version=1, budget_seconds=max(0.0, deadline - started),
                  profiles=[], attempts=[], groups=[], selected_codec=None,
                  selection_reason=None, elapsed_seconds=0.0, incomplete=False)

    def finish(groups, reason):
        report.update(elapsed_seconds=time.monotonic() - started, selection_reason=reason,
                      selected_codec=groups[0][0].encoder if groups else None,
                      groups=[dict(profile=group[0].ffmpeg_profile, encoder=group[0].encoder,
                                   ffmpeg=group[0].ffmpeg, gpu_indices=[c.gpu for c in group]
                                   if group[0].encoder.endswith("-nvenc") else [],
                                   concat_verified=True, cross_gpu_concat_verified=group[0].encoder.endswith("-nvenc") and len(group) >= 2)
                              for group in groups])
        report["incomplete"] = any(record["status"] in {"timeout", "not_attempted"} for record in report["attempts"])
        (output_dir / "capability-selection.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if not groups:
            raise EncoderSelectionError("互換性を確認できるエンコーダーがありません。capability-selection.jsonを確認してください", report)
        return EncoderSelection(groups, report)

    profiles = ffmpeg_profiles(config.ffmpeg, allow_bundled=allow_bundled)
    available = []
    for profile in profiles:
        metadata = dict(id=profile.id, ffmpeg=profile.ffmpeg, ffprobe=profile.ffprobe,
                        encoders=list(profile.encoders), bundled=profile.bundled, status="unavailable")
        metadata.update({"modern": dict(nvenc_api="12.1", minimum_linux_driver="530.41.03"),
                         "nvenc11": dict(nvenc_api="11.0", minimum_linux_driver="455.28")}.get(profile.id, {}))
        report["profiles"].append(metadata)
        try:
            executable = resolve_ffmpeg(profile.ffmpeg)
            ffprobe = resolve_ffprobe(executable, allow_path_fallback=not profile.bundled)
            metadata.update(ffmpeg=executable, ffprobe=ffprobe, status="resolved")
            available.append((profile, replace(config, ffmpeg=executable, ffmpeg_profile=profile.id)))
        except EncoderError as exc:
            metadata["reason"] = str(exc)

    codecs = ["av1-nvenc", "hevc-nvenc", "svt-av1"] if config.encoder == "auto" else [config.encoder]
    gpu_work = sum(codec.endswith("-nvenc") and codec in profile.encoders
                   for codec in codecs for profile, _ in available)
    reserve_cpu = min(10.0, max(0.0, (deadline - started) * 0.3)) if config.encoder == "auto" else 0.0
    gpu_deadline = deadline - reserve_cpu
    for codec in codecs:
        groups = []
        applicable = [(profile, base) for profile, base in available if codec in profile.encoders]
        for number, (profile, base) in enumerate(applicable):
            if cancel is not None and cancel.is_set():
                raise EncoderCancelledError("互換性検査を中断しました")
            now = time.monotonic()
            if codec.endswith("-nvenc"):
                limit = now + max(0.0, gpu_deadline - now) / max(1, gpu_work)
                gpu_work -= 1
            else:
                limit = now + max(0.0, deadline - now) / max(1, len(applicable) - number)
            if limit - now <= 0.15:
                report["attempts"].append(dict(profile=profile.id, encoder=codec, gpu=None,
                                               stage="group", status="not_attempted",
                                               reason="shared compatibility budget exhausted"))
                continue
            directory = output_dir / f"{profile.id}-{codec}"
            group = _verify_encoder_group(replace(base, encoder=codec), directory, indices,
                                          deadline=limit, cancel=cancel, attempts=report["attempts"])
            if group:
                groups.append(group)
        if groups:
            reason = "highest-priority verified codec; profile performance is measured separately"
            if config.encoder == "auto" and codec == "svt-av1":
                reason = "GPU profile groups failed or remained unverified; the CPU fallback passed the complete probe"
            return finish(groups, reason)
    return finish([], "all applicable profiles failed or remained unverified within the shared budget")


_SIGNATURE_KEYS = (
    "codec_name", "profile", "width", "height", "pix_fmt", "time_base", "r_frame_rate",
    "color_range", "color_space", "color_transfer", "color_primaries", "extradata_hash",
)


def _fragment_info(
    config: EncoderConfig, source: Path, cancel: threading.Event | None = None,
) -> tuple[dict, int]:
    ffprobe = resolve_ffprobe(config.ffmpeg, allow_path_fallback=config.ffmpeg_profile == "external")
    command = [
        ffprobe, "-v", "error", "-select_streams", "v:0", "-show_data_hash", "sha256",
        "-show_entries", "stream=" + ",".join(_SIGNATURE_KEYS + ("nb_frames", "duration_ts", "avg_frame_rate", "has_b_frames")),
        "-of", "json", str(source),
    ]
    try:
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            status = _run_cancellable(
                command, stdout=stdout, stderr=stderr, cancel=cancel,
                deadline=time.monotonic() + 30,
            )
            stdout.seek(0)
            stream_json = stdout.read().decode("utf-8", errors="replace")
            stderr.seek(0)
            errors = stderr.read().decode("utf-8", errors="replace")
    except (OSError, TimeoutError) as exc:
        raise EncoderError(f"結合元チャンクを検査できません: {source}: {exc}") from exc
    if status:
        raise EncoderError(f"結合元チャンクのffprobeが失敗しました: {source}\n{errors[-3000:]}")
    try:
        stream = json.loads(stream_json)["streams"][0]
        frames = int(stream["nb_frames"])
        if frames < 1:
            raise ValueError("no video frames")
        expected_codec = {
            "av1-nvenc": "av1", "hevc-nvenc": "hevc", "svt-av1": "av1", "h264": "h264",
        }[config.encoder]
        if stream["codec_name"] != expected_codec:
            raise ValueError(f"codec={stream['codec_name']}, expected={expected_codec}")
        if (stream["width"], stream["height"], stream["pix_fmt"]) != (WIDTH, HEIGHT, "yuv420p"):
            raise ValueError("解像度/画素形式が4K yuv420pではありません")
        if Fraction(stream["time_base"]) != Fraction(1, config.fps * 1000):
            raise ValueError("MP4 timebaseが統一設定と異なります")
        if Fraction(stream["r_frame_rate"]) != config.fps or Fraction(stream["avg_frame_rate"]) != config.fps:
            raise ValueError("フレームレートが統一設定と異なります")
        if Fraction(int(stream["duration_ts"])) * Fraction(stream["time_base"]) != Fraction(frames, config.fps):
            raise ValueError("フレーム数とストリーム長が一致しません")
        if not stream.get("extradata_hash"):
            raise ValueError("コーデック初期化データのハッシュを取得できません")
        if not isinstance(stream.get("has_b_frames"), int) or not 0 <= stream["has_b_frames"] <= 16:
            raise ValueError("フレームの並べ替え遅延を取得できません")
        metadata = {key: stream.get(key) for key in _SIGNATURE_KEYS}
        metadata["has_b_frames"] = stream["has_b_frames"]
        return metadata, frames
    except (KeyError, ValueError, TypeError, IndexError, ZeroDivisionError) as exc:
        raise EncoderError(f"結合元チャンクの形式が不正です: {source}: {exc}") from exc


def concat_fragments(
    config: EncoderConfig, fragments: list[Path], partial_path: Path, log_path: Path,
    cancel: threading.Event | None = None,
) -> None:
    """Join finished, identically configured MP4 chunks without re-encoding.

    Relative ASCII symlinks avoid ffconcat escaping limitations, including
    names containing single quotes, backslashes, or newlines. Only links and
    a short text list are created; the media payload is never copied first.
    """
    if not fragments:
        raise ValueError("結合する動画チャンクがありません")
    if cancel is not None and cancel.is_set():
        raise EncoderCancelledError("動画結合を中断しました")
    paths = [Path(path).resolve(strict=True) for path in fragments]
    if any(not path.is_file() or path.stat().st_size == 0 for path in paths):
        raise ValueError("結合元は空でない完成動画ファイルである必要があります")
    partial_path = Path(partial_path)
    log_path = Path(log_path)
    if partial_path.exists():
        raise FileExistsError(f"出力ファイルは上書きしません: {partial_path}")
    if partial_path.resolve() in paths:
        raise ValueError("結合先と結合元には別のパスが必要です")
    try:
        info = [_fragment_info(config, source, cancel=cancel) for source in paths]
    except EncoderError as exc:
        log_path.write_text(str(exc) + "\n", encoding="utf-8")
        raise
    signature = {key: info[0][0].get(key) for key in _SIGNATURE_KEYS}
    reorder_delay = max(item[0].get("has_b_frames", 0) for item in info)
    for source, (current, _) in zip(paths[1:], info[1:]):
        differences = [key for key in _SIGNATURE_KEYS if current.get(key) != signature[key]]
        if differences:
            message = f"チャンク間の形式が一致しないため結合できません: {source}: {', '.join(differences)}"
            log_path.write_text(message + "\n", encoding="utf-8")
            raise EncoderError(message)
    with tempfile.TemporaryDirectory(prefix="tarvideo-concat-", dir=partial_path.parent) as temp:
        directory = Path(temp)
        listing = directory / "fragments.ffconcat"
        with listing.open("w", encoding="ascii", newline="\n") as handle:
            handle.write("ffconcat version 1.0\n")
            total_frames = 0
            previous_boundary_us = 0
            for index, source in enumerate(paths):
                if cancel is not None and cancel.is_set():
                    raise EncoderCancelledError("動画結合を中断しました")
                name = f"fragment_{index:08d}.mp4"
                (directory / name).symlink_to(source)
                handle.write(f"file '{name}'\n")
                # MP4's container duration is rounded to milliseconds. Using
                # it inserts gaps for short chunks. Cumulative microsecond
                # boundaries keep rounding error below 0.5us over any number
                # of fragments, rather than accumulating error per fragment.
                total_frames += info[index][1]
                boundary_us = round(Fraction(total_frames * 1_000_000, config.fps))
                duration_us = boundary_us - previous_boundary_us
                handle.write(f"duration {duration_us // 1_000_000}.{duration_us % 1_000_000:06d}\n")
                previous_boundary_us = boundary_us
        command = _base_command(config) + [
            "-f", "concat", "-safe", "0", "-i", str(listing), "-map", "0:v:0",
            "-an", "-sn", "-dn", "-c:v", "copy",
            # Short independently encoded chunks may use different initial
            # DTS offsets despite identical SPS/sequence headers. Preserve
            # presentation order, but rebuild a uniform decode clock. setts
            # edits packet metadata only and does not re-encode pixels.
            "-bsf:v", f"setts=pts=PTS:dts=(N-{reorder_delay})*1000:duration=1000",
            "-video_track_timescale", str(config.fps * 1000),
            "-movflags", "+faststart", "-f", "mp4", str(partial_path),
        ]
        with log_path.open("wb") as logfile:
            logfile.write(("Stream signature: " + json.dumps(signature, ensure_ascii=False) + "\n").encode("utf-8"))
            logfile.write(f"Maximum decode delay: {reorder_delay} frames\n".encode("ascii"))
            logfile.write(("Command: " + " ".join(command) + "\n").encode("utf-8"))
            logfile.flush()
            try:
                status = _run_cancellable(
                    command, stdout=subprocess.DEVNULL, stderr=logfile, cancel=cancel,
                )
            except EncoderCancelledError:
                partial_path.unlink(missing_ok=True)
                raise
        if status:
            raise EncoderError(
                f"MP4チャンクの無再圧縮結合に失敗しました(exit={status}): {log_path}\n{_tail(log_path)}"
            )


def benchmark_encoders(
    configs: list[EncoderConfig], frames: Sequence[np.ndarray], sessions_per_gpu: int,
    deadline: float, output_dir: Path, *, external_cancel: threading.Event | None = None,
) -> dict:
    """Measure fixed-quality concurrent encodes within an absolute deadline.

    The frame sequence is indexed lazily: only one current frame per session
    is retained here. Failed/incomplete jobs never contribute throughput.
    Startup is approximated by time to submit the first complete RGB frame;
    encoder flushing and initialization also remain in the measured total.
    """
    if not configs or not len(frames):
        raise ValueError("試験にはエンコーダー設定と1枚以上の4Kフレームが必要です")
    if sessions_per_gpu not in (1, 2):
        raise ValueError("試験のGPU同時セッション数は1または2で指定してください")
    if not math.isfinite(deadline):
        raise ValueError("試験のdeadlineはmonotonic時刻の有限値が必要です")
    if any(config.encoder == "auto" for config in configs):
        raise ValueError("試験には実動確認済みのエンコーダー設定を渡してください")
    resolved = [_resolved(config, config.encoder) for config in configs]
    fields = ("encoder", "fps", "quality", "preset", "maxrate", "bufsize", "bitrate", "ffmpeg", "ffmpeg_profile")
    if any(any(getattr(config, key) != getattr(resolved[0], key) for key in fields) for config in resolved):
        raise ValueError("同じ試験の全エンコーダーはコーデックと画質条件を統一してください")
    gpu_mode = resolved[0].encoder.endswith("-nvenc")
    if gpu_mode:
        unique = {config.gpu: config for config in resolved}
        resolved = list(unique.values())
        jobs_to_run = [(config, session) for config in resolved for session in range(sessions_per_gpu)]
    else:
        sessions_per_gpu = 1
        resolved = resolved[:1]
        jobs_to_run = [(resolved[0], 0)]
    start = time.monotonic()
    result = {
        "success": False, "elapsed_seconds": 0.0, "encoding_elapsed_seconds": 0.0,
        "total_elapsed_seconds": 0.0, "frames": 0, "frames_per_second": 0.0,
        "startup_seconds": 0.0, "process_launch_seconds": 0.0,
        "timed_out": False, "cancelled": False,
        "sessions_per_gpu": sessions_per_gpu, "jobs": [], "error": None,
        "mux_success": False, "mux_timed_out": False, "mux_seconds": None,
        "mux_bytes": 0, "mux_bytes_per_second": None, "mux_skipped_reason": None,
    }
    if external_cancel is not None and external_cancel.is_set():
        result.update(cancelled=True, error="試験開始前に中断されました")
        return result
    if start >= deadline:
        result.update(timed_out=True, error="試験開始前に時間予算を使い切りました")
        return result
    output_dir = Path(output_dir)
    directory = Path(tempfile.mkdtemp(prefix="benchmark-", dir=output_dir))
    cancel = threading.Event()
    finished = threading.Event()
    launch = threading.Event()
    registry: dict[int, FrameEncoder] = {}
    registry_lock = threading.Lock()
    frame_count = 24

    def cancellation_requested() -> bool:
        return cancel.is_set() or (external_cancel is not None and external_cancel.is_set())

    def stop_running() -> None:
        cancel.set()
        with registry_lock:
            active = list(registry.values())
        # Signal every real child before waiting for any one of them. This
        # also unblocks writers stuck in a pipe write or encoder flush.
        for writer in active:
            process = getattr(writer, "_process", None)
            if process is not None:
                try:
                    if process.poll() is None:
                        process.terminate()
                except OSError:
                    pass
        for writer in active:
            try:
                writer.abort()
            except Exception:
                LOG.exception("試験エンコーダーの停止に失敗しました")

    def watchdog() -> None:
        while not finished.is_set():
            if (external_cancel is not None and external_cancel.is_set()) or time.monotonic() >= deadline:
                stop_running()
                return
            finished.wait(min(0.05, max(0.001, deadline - time.monotonic())))

    def run_job(index: int, config: EncoderConfig, session: int) -> dict:
        launch.wait()
        job_start = time.monotonic()
        job = {
            "gpu": config.gpu, "session": session, "encoder": config.encoder,
            "success": False, "frames": 0, "submitted_frames": 0,
            "elapsed_seconds": 0.0, "startup_seconds": 0.0,
            "process_launch_seconds": 0.0, "timed_out": False, "error": None,
            "_path": directory / f"job_{index:03d}.partial.mp4", "_index": index,
        }
        writer = None
        try:
            if cancellation_requested() or time.monotonic() >= deadline:
                raise EncoderCancelledError("試験の時間予算を超過したか他セッションが失敗しました")
            writer = FrameEncoder(config, job["_path"], directory / f"job_{index:03d}.log")
            job["process_launch_seconds"] = time.monotonic() - job_start
            with registry_lock:
                registry[index] = writer
            for number in range(frame_count):
                if cancellation_requested() or time.monotonic() >= deadline:
                    raise EncoderCancelledError("試験の時間予算を超過したか他セッションが失敗しました")
                frame = frames[number % len(frames)]
                writer.write(frame)
                del frame
                if number == 0:
                    job["startup_seconds"] = time.monotonic() - job_start
            if cancellation_requested():
                raise EncoderCancelledError("試験を中断しました")
            writer.finish()
            if cancellation_requested() or time.monotonic() >= deadline:
                raise EncoderCancelledError("試験の終了処理が時間予算を超過しました")
            job.update(success=True, frames=writer.frames)
        except Exception as exc:
            job["error"] = str(exc)
            job["timed_out"] = time.monotonic() >= deadline
        finally:
            if writer is not None:
                job["submitted_frames"] = writer.frames
                if not job["success"]:
                    writer.abort()
                with registry_lock:
                    registry.pop(index, None)
            job["elapsed_seconds"] = time.monotonic() - job_start
            job["_finished"] = time.monotonic()
        return job

    timer = threading.Thread(target=watchdog, name="encoder-benchmark-deadline", daemon=True)
    pool = ThreadPoolExecutor(max_workers=len(jobs_to_run), thread_name_prefix="encoder-benchmark")
    timer.start()
    jobs: list[dict] = []
    try:
        futures = [pool.submit(run_job, index, config, session) for index, (config, session) in enumerate(jobs_to_run)]
        launch.set()
        for future in as_completed(futures):
            job = future.result()
            jobs.append(job)
            if not job["success"]:
                stop_running()
        jobs.sort(key=lambda job: job["_index"])
        encoding_elapsed = max((job["_finished"] for job in jobs), default=time.monotonic()) - start
        success = len(jobs) == len(jobs_to_run) and all(job["success"] for job in jobs)
        result.update(
            success=success, elapsed_seconds=encoding_elapsed,
            encoding_elapsed_seconds=encoding_elapsed,
            frames=sum(job["frames"] for job in jobs),
            timed_out=any(job["timed_out"] for job in jobs),
        )
        if success:
            result["frames_per_second"] = result["frames"] / max(encoding_elapsed, 1e-9)
            result["startup_seconds"] = sum(job["startup_seconds"] for job in jobs) / len(jobs)
            result["process_launch_seconds"] = sum(job["process_launch_seconds"] for job in jobs) / len(jobs)
            selected = [job["_path"] for job in jobs if job["gpu"] == resolved[0].gpu]
            if deadline - time.monotonic() >= 0.4 + len(selected) * 0.05:
                mux_start = time.monotonic()
                mux_output = directory / "mux.partial.mp4"
                try:
                    concat_fragments(resolved[0], selected, mux_output, directory / "mux.log", cancel=cancel)
                    result.update(
                        mux_success=True, mux_seconds=time.monotonic() - mux_start,
                        mux_bytes=sum(source.stat().st_size for source in selected),
                    )
                    result["mux_bytes_per_second"] = result["mux_bytes"] / max(result["mux_seconds"], 1e-9)
                except (EncoderCancelledError, EncoderError, OSError) as exc:
                    result.update(
                        mux_timed_out=time.monotonic() >= deadline,
                        mux_seconds=time.monotonic() - mux_start,
                        mux_skipped_reason=str(exc),
                    )
            else:
                result["mux_skipped_reason"] = "コピー結合の試験に必要な時間予算が残っていません"
        else:
            result["error"] = "; ".join(job["error"] for job in jobs if job["error"])
            result["mux_skipped_reason"] = "エンコード試験が未完了のため結合を省略しました"
    finally:
        finished.set()
        launch.set()
        stop_running()
        pool.shutdown(wait=True, cancel_futures=True)
        timer.join()
        for source in directory.glob("*.mp4"):
            source.unlink(missing_ok=True)
        result["total_elapsed_seconds"] = time.monotonic() - start
        result["jobs"] = [{key: value for key, value in job.items() if not key.startswith("_")} for job in jobs]
        if external_cancel is not None and external_cancel.is_set():
            result.update(cancelled=True, success=False, frames_per_second=0.0, error="試験を中断しました")
    return result


class FrameEncoder:
    """Send 4K RGB uint8 frames to a single FFmpeg process."""

    def __init__(self, config: EncoderConfig, partial_path: Path, log_path: Path):
        self.config = config
        self.partial_path = Path(partial_path)
        self.log_path = Path(log_path)
        self.frames = 0
        self._closed = False
        self._log = None
        self._process: subprocess.Popen | None = None
        command = _base_command(config) + [
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}",
            "-framerate", str(config.fps), "-i", "pipe:0",
        ] + _output_options(config) + [str(self.partial_path)]
        try:
            self._log = self.log_path.open("wb")
            self._log.write(("Command: " + " ".join(command) + "\n").encode("utf-8"))
            self._log.flush()
            self._process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=self._log, bufsize=0, start_new_session=True,
                env=external_command_env(),
            )
        except BaseException:
            if self._log is not None:
                self._log.close()
            raise

    def write(self, frame: np.ndarray) -> None:
        if self._closed:
            raise EncoderError("すでに終了したエンコーダーには書き込めません")
        if frame.shape != (HEIGHT, WIDTH, 3) or frame.dtype != np.uint8:
            raise ValueError(f"frameは{HEIGHT}x{WIDTH}x3のuint8が必要です")
        if not frame.flags.c_contiguous:
            frame = np.ascontiguousarray(frame)
        assert self._process is not None and self._process.stdin is not None
        pending = memoryview(frame).cast("B")
        try:
            while pending:
                count = self._process.stdin.write(pending)
                if count is None or count <= 0:
                    raise BrokenPipeError("FFmpeg stdin closed")
                pending = pending[count:]
        except (BrokenPipeError, OSError, ValueError) as exc:
            self.abort()
            raise EncoderError(f"FFmpegへのフレーム転送に失敗しました: {self.log_path}\n{_tail(self.log_path)}") from exc
        self.frames += 1

    def finish(self) -> None:
        if self._closed:
            return
        assert self._process is not None
        try:
            if self._process.stdin is not None:
                self._process.stdin.close()
            status = self._process.wait()
        except BaseException:
            self.abort()
            raise
        self._closed = True
        if self._log is not None:
            self._log.close()
        if status:
            raise EncoderError(f"FFmpegが異常終了しました(exit={status}): {self.log_path}\n{_tail(self.log_path)}")

    def abort(self) -> None:
        """Stop FFmpeg and close every owned descriptor, keeping diagnostics."""
        if self._closed:
            return
        self._closed = True
        if self._process is not None:
            if self._process.poll() is None:
                self._process.terminate()
            try:
                self._process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            if self._process.stdin is not None:
                self._process.stdin.close()
        if self._log is not None:
            self._log.close()
