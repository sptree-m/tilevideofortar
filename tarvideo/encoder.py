"""Bounded-rate FFmpeg encoders and zero-copy RGB frame submission.

FFmpeg diagnostics go to regular files rather than a pipe, so a busy encoder
cannot deadlock while the caller is writing a frame to stdin.
"""

from __future__ import annotations

import logging
import json
import math
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

import numpy as np


LOG = logging.getLogger(__name__)
WIDTH, HEIGHT = 3840, 2160


class EncoderError(RuntimeError):
    """An encoder could not be initialized or did not finish successfully."""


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


def _tail(path: Path, limit: int = 3000) -> str:
    try:
        with path.open("rb") as source:
            source.seek(0, 2)
            size = source.tell()
            source.seek(max(0, size - limit))
            return source.read().decode("utf-8", errors="replace")
    except OSError:
        return "(FFmpegログを読み出せませんでした)"


def _probe(config: EncoderConfig, output_dir: Path) -> None:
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
                result = subprocess.run(
                    command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=logfile, timeout=120, check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise EncoderError(f"{config.encoder}の4K事前テストがタイムアウトしました: {log_path}") from exc
        if result.returncode:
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
) -> list[EncoderConfig]:
    """Return independently tested, matching encoders for parallel chunks.

    Codec preference is AV1 NVENC, HEVC NVENC, then CPU SVT-AV1. All successful
    GPU configurations use the same codec; streams from different codecs are
    never mixed. A failed first GPU does not prevent another GPU being used.
    CPU codecs yield exactly one configuration.
    """
    if config.encoder not in {"auto", "av1-nvenc", "hevc-nvenc", "svt-av1", "h264"}:
        raise ValueError(f"encoderが不正です: {config.encoder}")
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
    executable = shutil.which(config.ffmpeg)
    if executable is None:
        raise EncoderError(f"FFmpegが見つかりません: {config.ffmpeg}")
    config = replace(config, ffmpeg=executable)
    version_path = output_dir / "ffmpeg_version.log"
    with version_path.open("wb") as logfile:
        result = subprocess.run(
            [executable, "-version"], stdin=subprocess.DEVNULL,
            stdout=logfile, stderr=subprocess.STDOUT, timeout=20, check=False,
        )
    if result.returncode:
        raise EncoderError(f"FFmpegのバージョン取得に失敗しました: {version_path}")
    candidates = ["av1-nvenc", "hevc-nvenc", "svt-av1"] if config.encoder == "auto" else [config.encoder]
    failures: list[str] = []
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
                _probe(gpu_config, output_dir)
            except EncoderError as exc:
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
    raise EncoderError(
        "利用可能なエンコーダーがありません。GPU/ドライバー/FFmpeg/SVT-AV1を確認するか、"
        "--encoder h264 を指定してください。\n" + "\n".join(failures)
    )


def select_encoder(config: EncoderConfig, output_dir: Path) -> EncoderConfig:
    """Compatibility wrapper returning the first tested configuration."""
    return select_encoders(config, output_dir)[0]


_SIGNATURE_KEYS = (
    "codec_name", "profile", "width", "height", "pix_fmt", "time_base", "r_frame_rate",
    "color_range", "color_space", "color_transfer", "color_primaries", "extradata_hash",
)


def _fragment_info(config: EncoderConfig, source: Path) -> tuple[dict, int]:
    sibling = Path(config.ffmpeg).with_name("ffprobe")
    ffprobe = str(sibling) if sibling.is_file() else shutil.which("ffprobe")
    if not ffprobe:
        raise EncoderError("チャンク結合の検査に必要なffprobeが見つかりません")
    command = [
        ffprobe, "-v", "error", "-select_streams", "v:0", "-show_data_hash", "sha256",
        "-show_entries", "stream=" + ",".join(_SIGNATURE_KEYS + ("nb_frames", "duration_ts", "avg_frame_rate", "has_b_frames")),
        "-of", "json", str(source),
    ]
    try:
        result = subprocess.run(
            command, stdin=subprocess.DEVNULL, capture_output=True, text=True,
            timeout=30, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise EncoderError(f"結合元チャンクを検査できません: {source}: {exc}") from exc
    if result.returncode:
        raise EncoderError(f"結合元チャンクのffprobeが失敗しました: {source}\n{result.stderr[-3000:]}")
    try:
        stream = json.loads(result.stdout)["streams"][0]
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
) -> None:
    """Join finished, identically configured MP4 chunks without re-encoding.

    Relative ASCII symlinks avoid ffconcat escaping limitations, including
    names containing single quotes, backslashes, or newlines. Only links and
    a short text list are created; the media payload is never copied first.
    """
    if not fragments:
        raise ValueError("結合する動画チャンクがありません")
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
        info = [_fragment_info(config, source) for source in paths]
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
            result = subprocess.run(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=logfile, check=False,
            )
        if result.returncode:
            raise EncoderError(
                f"MP4チャンクの無再圧縮結合に失敗しました(exit={result.returncode}): {log_path}\n{_tail(log_path)}"
            )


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
        except (BrokenPipeError, OSError) as exc:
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
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            if self._process.stdin is not None:
                self._process.stdin.close()
        if self._log is not None:
            self._log.close()
