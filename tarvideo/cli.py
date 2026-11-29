"""Command line orchestration. All frame ranges use exclusive end positions."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time

from .archive import discover_archives, normalize_image_dir
from . import __version__
from .bundled import ExplicitFFmpegAction, default_ffmpeg
from .encoder import EncoderConfig, select_encoder_groups
from .pipeline import run_pipeline
from .render import CLIPS_PER_PAGE, Renderer
from .resources import inspect_resources, make_strategy
from .tuning import tune_startup


def _auto_int(value):
    return None if value == "auto" else int(value)


def _auto_float(value):
    return None if value == "auto" else float(value)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="tar内画像を間引き、4K・8×6タイルの早送り一覧MP4にします。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.set_defaults(ffmpeg_explicit=False)
    p.add_argument("--version", action="version", version=f"tilevideofortar {__version__}")
    p.add_argument("--check-env", action="store_true", help="入力・出力先を要求せず実行環境と短い4K変換を検査（--check-env --helpで詳細）")
    p.add_argument("--input", type=Path, required=True, help="非圧縮.tarの探索ルート")
    p.add_argument("--image-dir", required=True, help="対象カメラ画像フォルダ（空白を含むパスは引用符で囲む）")
    p.add_argument("--image-dir-mode", choices=["exact", "suffix"], default="exact",
                   help="exact: tar内の完全相対パス。suffix: tarごとに異なる先頭階層の下で画像入りフォルダを一意に選択")
    p.add_argument("--output", type=Path, required=True, help="新規または空の出力フォルダ")
    p.add_argument("--depth", type=int, default=4, help="探索ディレクトリ深度（ルート直下=0）")
    p.add_argument("--source-fps", type=float, default=10, help="入力画像の撮影fps（等間隔前提）")
    p.add_argument("--sample-fps", type=float, default=1, help="元時間1秒あたりの採用枚数")
    p.add_argument("--output-fps", type=int, default=30, help="出力fps")
    p.add_argument("--repeat", type=int, default=15, help="各サンプルを保持する出力フレーム数（既定は2倍速: 30fps・1サンプル/秒で15）")
    p.add_argument("--max-minutes", type=float, default=20, help="1動画の最大分数")
    p.add_argument("--encoder", choices=["auto", "av1-nvenc", "hevc-nvenc", "svt-av1", "h264"], default="auto")
    p.add_argument("--quality", type=int, help="AV1 CRF/CQ（既定34）、HEVC CQ（既定30）、H264 CRF（既定26）")
    p.add_argument("--preset", help="SVT 0..13（既定10）、NVENC p1..p7（既定p4）、x264 preset（既定veryfast）")
    p.add_argument("--maxrate", default="6M", help="最大レートの目安、ビット/秒（例3M）")
    p.add_argument("--bufsize", default="12M", help="レート制御バッファ（例6M）")
    p.add_argument("--bitrate", default="4M", help="NVENCの平均目標レート（上限以下）")
    p.add_argument("--workers", type=_auto_int, default=None, help="JPEGデコード並列数（省略/auto: CPUとRAMから計画）")
    p.add_argument("--encoder-threads", type=_auto_int, default=None, help="エンコーダーCPU並列度（省略/auto: デコードとコアを配分）")
    p.add_argument("--memory-gib", type=float, help="全体メモリ計画の予算GiB（省略: 利用可能メモリから計算）")
    p.add_argument("--buffer-mib", type=float, help="未完了JPEGペイロードの上限MiB（省略: 自動）")
    p.add_argument("--cache-gib", type=float, help="全ページの縮小RGBキャッシュ予算GiB（省略: 自動）")
    p.add_argument("--autotune", choices=["auto", "force", "off"], default="auto", help="実データによる起動時資源探索（autoは短い入力で試験を縮小）")
    p.add_argument("--tune-seconds", type=float, default=20, help="起動時探索の時間予算秒（実行可能性probeは別途、総時間には両方含む）")
    p.add_argument("--probe-seconds", type=float, default=30, help="全FFmpeg構成・GPUの互換性検査の共有時間上限秒")
    p.add_argument("--gpu-sessions", type=_auto_int, default=None, help="GPU1枚あたりの同時エンコード数（autoまたは1〜2）")
    p.add_argument("--chunk-seconds", type=_auto_float, default=None, help="動画チャンクの長さ秒（autoまたは正数）")
    p.add_argument("--read-mode", choices=["auto", "seek", "bounded", "sequential"], default="auto",
                   help="ヘッダー走査。autoはseekと上限付きboundedを比較。sequentialは全量通過読込")
    p.add_argument("--mux-buffer-gib", type=float, default=4, help="結合用チャンクと出力MP4作業コピーの合計一時容量上限GiB")
    p.add_argument("--temp-dir", type=Path, help="一時キャッシュの親フォルダ（高速なローカルSSD推奨）")
    p.add_argument("--font", type=Path, help="日本語対応フォントのパス（自動検出も可能）")
    p.add_argument("--font-size", type=int, default=14, help="4Kでの文字サイズ（8..24px）")
    p.add_argument("--max-member-mib", type=float, default=256, help="画像1ファイルの最大MiB")
    p.add_argument("--max-pixels", type=int, default=100_000_000, help="原画像の最大画素数")
    p.add_argument("--limit", type=int, help="試行用のtar数上限")
    p.add_argument("--ffmpeg", default=default_ffmpeg(), action=ExplicitFFmpegAction,
                   help="FFmpeg実行ファイル（明示時は指定した工具へ固定。配布版の既定はNVENC API世代を自動選択）")
    p.add_argument("--dry-run", action="store_true", help="探索と設定表示のみ。画像やエンコーダーは検査しない")
    return p


def _rate(value: str) -> float:
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)([kKmMgG]?)", value)
    if not match:
        raise ValueError(f"不正なレート指定: {value}（例: 3M）")
    number, suffix = match.groups()
    result = float(number) * {"": 1, "k": 1e3, "m": 1e6, "g": 1e9}[suffix.lower()]
    if not math.isfinite(result) or result <= 0:
        raise ValueError("レートは有限の正数が必要です")
    return result


def validate(args: argparse.Namespace) -> None:
    if not math.isfinite(args.probe_seconds) or args.probe_seconds <= 0:
        raise ValueError("probe-secondsは有限の正数が必要です")
    if not args.input.is_dir():
        raise ValueError(f"入力ディレクトリがありません: {args.input}")
    args.input = args.input.resolve()
    args.output = args.output.resolve()
    args.image_dir = normalize_image_dir(args.image_dir)
    if not args.image_dir:
        raise ValueError("image-dirには対象カメラのフォルダを1つ指定してください（空文字・.によるtar全体の指定は不可）")
    if args.depth < 0:
        raise ValueError("depthは0以上が必要です")
    if not (math.isfinite(args.source_fps) and math.isfinite(args.sample_fps)
            and 0 < args.sample_fps <= args.source_fps):
        raise ValueError("0 < sample-fps <= source-fps が必要です")
    if args.output_fps < 1 or args.repeat < 1:
        raise ValueError("output-fpsとrepeatは1以上が必要です")
    if not math.isfinite(args.max_minutes) or args.max_minutes <= 0:
        raise ValueError("max-minutesは有限の正数が必要です")
    frame_limit = args.max_minutes * 60 * args.output_fps
    if not math.isfinite(frame_limit):
        raise ValueError("分割フレーム数が大きすぎます")
    args.max_frames = math.floor(frame_limit)
    if args.max_frames < 1:
        raise ValueError("max-minutesは1出力フレーム以上の時間が必要です")
    if ((args.workers is not None and args.workers < 1)
            or (args.encoder_threads is not None and args.encoder_threads < 1)):
        raise ValueError("workersとencoder-threadsは1以上が必要です")
    for name in ("memory_gib", "buffer_mib", "cache_gib", "chunk_seconds", "mux_buffer_gib"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"{name.replace('_', '-')}は有限の正数が必要です")
    if not math.isfinite(args.tune_seconds) or args.tune_seconds < 0:
        raise ValueError("tune-secondsは有限の0以上が必要です")
    if args.autotune != 'off' and args.tune_seconds == 0:
        raise ValueError("auto/forceではtune-secondsを正数にしてください（試験を省く場合は --autotune off）")
    if args.gpu_sessions is not None and args.gpu_sessions not in (1, 2):
        raise ValueError("gpu-sessionsはautoまたは1〜2が必要です")
    if not 8 <= args.font_size <= 24:
        raise ValueError("font-sizeは8..24pxが必要です")
    if not math.isfinite(args.max_member_mib) or args.max_member_mib <= 0 or args.max_pixels < 1:
        raise ValueError("画像の安全上限は有限の正数が必要です")
    if args.limit is not None and args.limit < 1:
        raise ValueError("limitは1以上が必要です")
    if args.encoder == "auto" and args.preset is not None:
        raise ValueError("presetを指定する場合は --encoder svt-av1 / av1-nvenc / hevc-nvenc / h264 を指定してください")
    if args.font and not args.font.is_file():
        raise ValueError(f"フォントファイルがありません: {args.font}")
    maximum = _rate(args.maxrate)
    _rate(args.bufsize)
    if _rate(args.bitrate) > maximum and args.encoder in ("auto", "av1-nvenc", "hevc-nvenc"):
        # The bitrate only applies to NVENC. Lower it automatically with a tighter cap.
        args.bitrate = args.maxrate


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _save_manifest(output: Path, manifest: dict) -> None:
    temporary = output / "manifest.json.tmp"
    with temporary.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, default=_jsonable)
        f.write("\n")
    temporary.replace(output / "manifest.json")


def _save_csv(output: Path, manifest: dict) -> None:
    fields = ["file", "page", "tile", "row", "column", "tar_path", "start_seconds",
              "end_seconds", "sample_count", "valid_count", "status", "source_duration_seconds",
              "playback_frames", "playback_duration_seconds", "playback_start_seconds",
              "playback_end_seconds", "ended_start_seconds"]
    tmp = output / "tiles.csv.tmp"
    completed_files = {item["file"] for item in manifest["parts"] if item["status"] == "complete"}
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for page in manifest["pages"]:
            for clip in page["clips"]:
                for interval in clip["intervals"]:
                    if interval["file"] not in completed_files:
                        continue
                    writer.writerow(dict(
                        file=interval["file"], page=page["page"], tile=clip["tile"],
                        row=clip["row"], column=clip["column"], tar_path=clip["tar_path"],
                        start_seconds=interval["start_seconds"], end_seconds=interval["end_seconds"],
                        sample_count=clip["sample_count"], valid_count=clip["valid_count"],
                        status=clip["status"], source_duration_seconds=clip["source_duration_seconds"],
                        playback_frames=clip["playback_frames"],
                        playback_duration_seconds=clip["playback_duration_seconds"],
                        playback_start_seconds=interval["playback_start_seconds"],
                        playback_end_seconds=interval["playback_end_seconds"],
                        ended_start_seconds=interval["ended_start_seconds"],
                    ))
    tmp.replace(output / "tiles.csv")


def _plan(args, info, configs=None):
    if configs is None:
        gpu_count = (max(1, len(info.gpu_indices)) if args.encoder.endswith('nvenc') else
                     len(info.gpu_indices) if args.encoder == 'auto' else 0)
        cpu_encoder = gpu_count == 0
    else:
        cpu_encoder = not configs[0].encoder.endswith('nvenc')
        gpu_count = 0 if cpu_encoder else len(configs)
    return make_strategy(info, gpu_count=gpu_count, cpu_encoder=cpu_encoder,
                         workers=args.workers, encoder_threads=args.encoder_threads,
                         temp_dir=args.temp_dir, memory_gib=args.memory_gib,
                         buffer_mib=args.buffer_mib, cache_gib=args.cache_gib)


def run(args: argparse.Namespace, paths: list[Path], started_at=None) -> int:
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f'出力先に既存ファイルがあります。空の別フォルダを指定してください: {output}')
    lock = output / '.tarvideo.lock'
    with lock.open('x', encoding='utf-8') as f:
        f.write(str(os.getpid()))
    logger = logging.getLogger('tarvideo')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handlers = [logging.StreamHandler()]
    try:
        handlers.append(logging.FileHandler(output / 'run.log', encoding='utf-8'))
    except BaseException:
        handlers[0].close()
        lock.unlink(missing_ok=True)
        raise
    for handler in handlers:
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(handler)
    started = time.monotonic() if started_at is None else started_at
    manifest = {
        'schema_version': 4, 'status': 'running', 'created_at': datetime.now(timezone.utc).isoformat(),
        'input_root': str(args.input), 'image_dir': args.image_dir,
        'image_dir_mode': getattr(args, 'image_dir_mode', 'exact'),
        'settings': vars(args).copy(), 'frame_ranges': 'end-exclusive',
        'encoder': None, 'encoders': [], 'strategy': None, 'font': None,
        'pages': [], 'parts': [], 'errors': [],
        'layout': {'rows': 6, 'columns': 8, 'clips_per_page': CLIPS_PER_PAGE,
                   'counter': {'row': 1, 'column': 1, 'clock': 'part_elapsed'}},
        'totals': {'archives': len(paths), 'images': 0, 'samples': 0, 'valid_images': 0,
                   'output_frames': 0, 'frames_submitted': 0, 'error_clips': 0},
    }
    exit_code = 1
    try:
        logger.info('起動時にCPU/RAM/GPUを調査し、HDD reader 1担当の実行戦略を計画します')
        info = inspect_resources()
        preliminary = _plan(args, info)
        capability_started = time.monotonic()
        selection = select_encoder_groups(EncoderConfig(
            encoder=args.encoder, fps=args.output_fps, quality=args.quality, preset=args.preset,
            maxrate=args.maxrate, bufsize=args.bufsize, bitrate=args.bitrate,
            threads=preliminary.encoder_threads, ffmpeg=args.ffmpeg), output, info.gpu_indices,
            allow_bundled=not getattr(args, 'ffmpeg_explicit', False),
            deadline=capability_started + getattr(args, 'probe_seconds', 30))
        capability_seconds = time.monotonic() - capability_started
        groups = selection.groups
        configs = groups[0]
        strategy = _plan(args, info, configs)
        groups = [[replace(config, threads=_plan(args, info, group).encoder_threads)
                   for config in group] for group in groups]
        configs = groups[0]
        # Only conversion (never --dry-run) validates actual scratch creation.
        try:
            strategy.temp_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='tarvideo-check-', dir=strategy.temp_dir):
                pass
        except OSError:
            if args.temp_dir is not None:
                raise
            strategy.temp_dir = Path(tempfile.gettempdir())
            strategy.notes.append('計画したRAM一時領域へ実際には書き込めないため、通常の一時領域へ戻しました。HDD上ではキャッシュI/Oに注意してください。')
        tuned = tune_startup(paths, args, configs, strategy, info, logger, encoder_groups=groups)
        strategy, configs = tuned.strategy, tuned.configs
        strategy.chunk_frames = tuned.chunk_frames
        strategy.read_mode = tuned.read_mode
        strategy.max_decode_workers = tuned.max_decode_workers
        strategy.dynamic_workers = args.autotune != 'off' and args.workers is None
        strategy.mux_budget_bytes = int(args.mux_buffer_gib * 1024**3)
        strategy.max_mux_pending = 2
        tuned.report['capability_probe_seconds'] = capability_seconds
        tuned.report['capability_selection'] = selection.report
        startup_elapsed = time.monotonic() - started
        tuned.report['command_startup_seconds'] = startup_elapsed
        for trial in tuned.report.get('trials', []):
            if trial.get('success') and 'predicted_conversion_seconds' in trial:
                trial['predicted_command_total_seconds'] = startup_elapsed + trial['predicted_conversion_seconds']
        successful_predictions = [trial['predicted_command_total_seconds'] for trial in tuned.report.get('trials', [])
                                  if trial.get('success') and 'predicted_command_total_seconds' in trial]
        tuned.report['predicted_command_total_seconds'] = min(successful_predictions) if successful_predictions else None
        payload = strategy.to_dict()
        payload.update(status='verified', selected_encoders=[asdict(c) for c in configs],
                       capability_selection=selection.report,
                       input_readers=1, read_order='forward-physical-offset', read_mode=tuned.read_mode,
                       payload_read_mode='seek',
                       chunk_frames=tuned.chunk_frames, max_decode_workers=tuned.max_decode_workers,
                       dynamic_workers=strategy.dynamic_workers, mux_budget_bytes=strategy.mux_budget_bytes,
                       startup_tuning=tuned.report,
                       input_storage='hdd-assumed', jpeg_pixels_hint=8_000_000,
                       encoded_chunk_dir=str(output / '.chunks'))
        manifest['strategy'] = payload
        manifest['encoders'] = [asdict(c) for c in configs]
        manifest['encoder'] = asdict(configs[0])
        temporary = output / 'strategy.json.tmp'
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        temporary.replace(output / 'strategy.json')
        logger.info('実効CPU=%d JPEG decode=%d、encode担当=%d、encoder threads=%d、JPEG buffer=%.0fMiB、RGB cache総額=%.2fGiB、temp=%s',
                    info.cpus, strategy.decode_workers, len(configs), strategy.encoder_threads,
                    strategy.pending_bytes / 1024**2, strategy.cache_budget_bytes / 1024**3, strategy.temp_dir)
        logger.info('実測戦略: chunk=%dフレーム read=%s startup=%s', tuned.chunk_frames, tuned.read_mode, tuned.report.get('status'))
        logger.info('採用工具: profile=%s FFmpeg=%s', configs[0].ffmpeg_profile, configs[0].ffmpeg)
        for note in strategy.notes:
            logger.info('戦略: %s', note)
        logger.info('tar数=%d、4K 8×6（カウンタ1枠+画像47枠）、%dfps、速度倍率=%.3g倍、分割上限=%dフレーム',
                    len(paths), args.output_fps, args.output_fps / args.sample_fps / args.repeat, args.max_frames)
        renderer = Renderer(font_path=str(args.font) if args.font else None, font_size=args.font_size)
        manifest['font'] = str(renderer.font_path)
        for warning in renderer.warnings:
            logger.warning('%s', warning)
        _save_manifest(output, manifest)
        run_pipeline(paths, args, configs, strategy, manifest, logger,
                     checkpoint=lambda: _save_manifest(output, manifest))
        if manifest['totals']['valid_images'] == 0:
            manifest['status'] = 'no_valid_images'
            for item in manifest['parts']:
                for key in ('file', 'partial_file'):
                    (output / item[key]).unlink(missing_ok=True)
                item['status'] = 'discarded_no_valid_images'
            for page in manifest['pages']:
                for record in page['clips']:
                    record['intervals'] = []
            manifest['totals']['output_frames'] = 0
            logger.error('有効な画像がありません。動画を除去し診断を保持します')
            exit_code = 2
        else:
            exit_code = 2 if manifest['totals']['error_clips'] else 0
            manifest['status'] = 'completed_with_errors' if exit_code else 'complete'
    except KeyboardInterrupt:
        manifest['status'] = 'interrupted'
        manifest['errors'].append('Interrupted by user')
        logger.warning('中断しました。完成済みパートと診断情報を保持します')
        exit_code = 130
    except Exception as exc:
        manifest['status'] = 'failed'
        if getattr(exc, 'report', None) is not None:
            manifest['capability_selection'] = exc.report
        manifest['errors'].append(f'{type(exc).__name__}: {exc}')
        logger.exception('実行に失敗しました')
        exit_code = 1
    finally:
        manifest['elapsed_seconds'] = time.monotonic() - started
        frames = manifest['totals']['output_frames']
        manifest['end_to_end_fps'] = frames / max(manifest['elapsed_seconds'], 0.001)
        manifest['exit_code'] = exit_code
        try:
            if manifest.get('strategy') is not None:
                manifest['strategy']['runtime_tuning'] = manifest.get('runtime_tuning', [])
                strategy_tmp = output / 'strategy.json.tmp'
                strategy_tmp.write_text(json.dumps(manifest['strategy'], ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                strategy_tmp.replace(output / 'strategy.json')
            _save_manifest(output, manifest)
            _save_csv(output, manifest)
            logger.info('終了 status=%s、経過%.2f秒、平均%.2f出力fps', manifest['status'],
                        manifest['elapsed_seconds'], manifest['end_to_end_fps'])
        finally:
            lock.unlink(missing_ok=True)
            for handler in handlers:
                logger.removeHandler(handler)
                handler.close()
    return exit_code


def main(argv=None) -> int:
    command_started = time.monotonic()
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--check-env" in argv:
        from . import doctor
        return doctor.main(argv)
    p = parser()
    args = p.parse_args(argv)
    try:
        validate(args)
        paths = discover_archives(args.input, args.depth)
        if args.limit is not None:
            paths = paths[:args.limit]
        if args.dry_run:
            plan = _plan(args, inspect_resources())
            print(json.dumps({"archive_count": len(paths), "archives": [str(p.relative_to(args.input)) for p in paths],
                              "settings": vars(args),
                              "speed_multiplier": args.output_fps / args.sample_fps / args.repeat,
                              "strategy": dict(plan.to_dict(), status="estimated"),
                              "encoder_validation": "not_run", "startup_tuning": {"status": "not_run", "mode": args.autotune}},
                             ensure_ascii=False, indent=2, default=_jsonable))
            return 0
        if not paths:
            raise ValueError("指定深度に対応するtarファイルがありません")
        return run(args, paths, started_at=command_started)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 1
