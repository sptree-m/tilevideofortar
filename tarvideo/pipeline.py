"""Bounded HDD reader / JPEG decoder / per-device encoder pipeline."""
from __future__ import annotations

from concurrent.futures import CancelledError, FIRST_COMPLETED, ThreadPoolExecutor, TimeoutError, wait
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import shutil
import tempfile
import threading
import time

import numpy as np

from .archive import ResourceError, prepare_page
from .encoder import EncoderError, FrameEncoder, concat_fragments
from .render import CLIPS_PER_PAGE, Renderer, compose_frame


def playback_frames(image_count, source_fps, sample_fps, repeat):
    """Preserve the source duration, rounding up by less than one output frame.

    Sampling determines which image to show, not a fixed padded duration for
    the last sample. Fraction arithmetic avoids float errors at exact ends.
    """
    count = Fraction(image_count) * Fraction(str(sample_fps)) * repeat / Fraction(str(source_fps))
    return (count.numerator + count.denominator - 1) // count.denominator


@dataclass
class PageSegment:
    number: int
    part_number: int
    page_start_frame: int
    part_start_frame: int
    frames: int
    path: Path
    log_path: Path
    status: str = "planned"
    submitted: int = 0
    retained: bool = True
    error: str | None = None
    size_bytes: int = 0
    elapsed_seconds: float = 0.0
    encoder_gpu: int | None = None


class _ActiveEncoders:
    def __init__(self, cancel):
        self.cancel = cancel
        self.lock = threading.Lock()
        self.items = set()
        self.cleanup_errors = []

    def safe_abort(self, encoder):
        try:
            encoder.abort()
        except Exception as exc:
            with self.lock:
                self.cleanup_errors.append(f"Encoder cleanup: {exc}")

    def add(self, encoder):
        with self.lock:
            self.items.add(encoder)
            stopped = self.cancel.is_set()
        if stopped:
            self.safe_abort(encoder)
            raise CancelledError("encoding cancelled")

    def remove(self, encoder):
        with self.lock:
            self.items.discard(encoder)

    def abort_all(self, logger):
        with self.lock:
            items = list(self.items)
        for encoder in items:
            try:
                encoder.abort()
            except Exception as exc:
                logger.error("FFmpeg cleanup: %s", exc)
                with self.lock:
                    self.cleanup_errors.append(f"Encoder cleanup: {exc}")


def _encode_page(clips, records, segments, config, args, page_id, total_pages,
                 archive_count, cancel, active):
    """Encode assigned chunks while retaining the shared page cache."""
    arrays = []
    encoder = None
    started = time.monotonic()
    try:
        renderer = Renderer(font_path=str(args.font) if args.font else None, font_size=args.font_size)
        for clip in clips:
            arrays.append(np.memmap(clip.cache_path, dtype=np.uint8, mode="r",
                                    shape=(clip.sample_count, 328, 480, 3)) if clip.sample_count else None)
        base = renderer.base_frame([(r["tile"], r["basename"], r["status"] == "error") for r in records])
        render_key = None
        frame = None
        for segment in segments:
            if cancel.is_set():
                raise CancelledError("encoding cancelled")
            segment.status = "encoding"
            try:
                encoder = FrameEncoder(config, segment.path, segment.log_path)
                active.add(encoder)
                for local_frame in range(segment.frames):
                    if cancel.is_set():
                        raise CancelledError("encoding cancelled")
                    page_frame = segment.page_start_frame + local_frame
                    sample_index = page_frame // args.repeat
                    ended = tuple(page_frame >= record["playback_frames"] for record in records)
                    key = (sample_index, ended)
                    if key != render_key:
                        images = [renderer.state_frame("error") if array is None else
                                  renderer.state_frame("ended") if ended[index] else array[sample_index]
                                  for index, array in enumerate(arrays)]
                        frame = compose_frame(base, images)
                        render_key = key
                    renderer.draw_counter(
                        frame, tar_start=records[0]["tile"], tar_end=records[-1]["tile"],
                        total_archives=archive_count, page=page_id, total_pages=total_pages,
                        part_number=segment.part_number,
                        part_frame=segment.part_start_frame + local_frame, fps=args.output_fps,
                    )
                    encoder.write(frame)
                    segment.submitted += 1
                if cancel.is_set():
                    raise CancelledError("encoding cancelled")
                encoder.finish()
                if cancel.is_set():
                    raise CancelledError("encoding cancelled")
                segment.status = "complete"
            except BaseException as exc:
                segment.error = f"{type(exc).__name__}: {exc}"
                segment.status = "interrupted" if isinstance(exc, (KeyboardInterrupt, CancelledError)) else "failed"
                raise
            finally:
                if encoder is not None:
                    try:
                        active.safe_abort(encoder)
                    finally:
                        active.remove(encoder)
                        encoder = None
        return time.monotonic() - started
    finally:
        if encoder is not None:
            try:
                active.safe_abort(encoder)
            finally:
                active.remove(encoder)
        for array in arrays:
            if array is not None:
                array._mmap.close()


def run_pipeline(paths, args, configs, strategy, manifest, logger, checkpoint=lambda: None):
    """Bounded reader/decode, dynamically scheduled chunks and asynchronous mux.

    Assignment of timestamps is serial and deterministic. Encoding completion
    order is free, and a page cache is leased until its last chunk finishes.
    """
    if not configs:
        raise EncoderError('実行するエンコーダー設定がありません')
    contract = ('encoder', 'fps', 'quality', 'preset', 'maxrate', 'bufsize', 'bitrate',
                'ffmpeg', 'ffmpeg_profile')
    if any(any(getattr(config, key) != getattr(configs[0], key) for key in contract)
           for config in configs[1:]):
        raise EncoderError('同じ変換の全チャンクはcodec・画質・FFmpegプロファイルを統一してください')
    cancel = threading.Event()
    mux_cancel = threading.Event()
    active = _ActiveEncoders(cancel)
    output = args.output
    chunk_dir = output / '.chunks'
    chunk_dir.mkdir()
    strategy.temp_dir.mkdir(parents=True, exist_ok=True)
    dynamic = getattr(strategy, 'dynamic_workers', False)
    controller = None
    if dynamic:
        from .tuning import AdaptiveDecodePool, RuntimeController
        maximum = getattr(strategy, 'max_decode_workers', strategy.decode_workers)
        decoder = AdaptiveDecodePool(maximum, strategy.decode_workers, cancel=cancel)
        controller = RuntimeController(strategy.decode_workers, maximum,
                                       manual=getattr(args, 'workers', None) is not None)
    else:
        decoder = ThreadPoolExecutor(max_workers=strategy.decode_workers, thread_name_prefix='jpeg')
    reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix='hdd-reader')
    actors = [ThreadPoolExecutor(max_workers=1, thread_name_prefix=f'encode-{i}') for i in range(len(configs))]
    muxer = ThreadPoolExecutor(max_workers=1, thread_name_prefix='mp4-mux')
    chunk_frames = int(getattr(strategy, 'chunk_frames', 0) or 0)
    read_mode = getattr(strategy, 'read_mode', 'seek')
    mux_budget = int(getattr(strategy, 'mux_budget_bytes', 4 * 1024**3))
    mux_limit = max(1, int(getattr(strategy, 'max_mux_pending', 2)))
    page_limit = max(1, strategy.max_cached_pages)
    pending = {}  # encoding future -> (segment, page lease, actor index)
    mux_pending = {}  # mux future -> (part number, reserved output bytes)
    ready = []  # (segment, page lease), including jobs not yet assigned
    leases = {}  # cache path -> unfinished page; completed metadata is in manifest
    caches = set()
    all_segments = []
    live_chunks = set()
    segments_by_part = {}
    sealed = set()
    current_part = None
    prefetched = None
    next_offset = 0
    rates = [0.0] * len(configs)
    total_pages = (len(paths) + CLIPS_PER_PAGE - 1) // CLIPS_PER_PAGE
    last_checkpoint = time.monotonic()
    failure = None
    last_completion = time.monotonic()
    completed_pages = 0
    mux_seconds_per_frame = 0.0
    manifest.setdefault('runtime_tuning', [])
    manifest.setdefault('scheduler', {}).update(
        chunk_frames=chunk_frames, read_mode=read_mode, payload_read_mode='seek', encoder_slots=len(configs),
        mux_budget_bytes=mux_budget, max_mux_pending=mux_limit,
        peak_page_caches=0, peak_active_page_leases=0, peak_temporary_video_bytes=0,
    )

    def file_size(path):
        try:
            return path.stat().st_size
        except FileNotFoundError:
            return 0

    def scratch_bytes():
        # Reserve the full output copy while the source chunks still exist.
        return (sum(file_size(path) for path in live_chunks)
                + sum(reserved for _, reserved in mux_pending.values()))

    def snapshot():
        manifest['totals']['frames_submitted'] = sum(s.submitted for s in all_segments)
        manifest['totals']['output_frames'] = sum(p['frames'] for p in manifest['parts'] if p['status'] == 'complete')
        manifest['scheduler']['peak_page_caches'] = max(manifest['scheduler']['peak_page_caches'], len(caches))
        manifest['scheduler']['peak_temporary_video_bytes'] = max(
            manifest['scheduler']['peak_temporary_video_bytes'], scratch_bytes())
        for number, group in segments_by_part.items():
            part = manifest['parts'][number - 1]
            part['submitted_frames'] = sum(s.submitted for s in group)
            part['chunks'] = [dict(file=str(s.path.relative_to(output)), status=s.status,
                                  frames=s.frames, submitted_frames=s.submitted,
                                  page_start_frame=s.page_start_frame,
                                  part_start_frame=s.part_start_frame, retained=s.retained,
                                  size_bytes=s.size_bytes, encoder_gpu=s.encoder_gpu,
                                  elapsed_seconds=s.elapsed_seconds, error=s.error) for s in group]

    def start_prepare(offset):
        cache = Path(tempfile.mkdtemp(prefix='tarvideo-', dir=strategy.temp_dir))
        caches.add(cache)
        manifest['scheduler']['peak_page_caches'] = max(manifest['scheduler']['peak_page_caches'], len(caches))
        def prepare():
            start = time.monotonic()
            workers_start, generation_start = decoder.configuration if dynamic else (decoder._max_workers, 0)
            clips = prepare_page(
                paths[offset:offset + CLIPS_PER_PAGE], args.image_dir, cache,
                source_fps=args.source_fps, sample_fps=args.sample_fps,
                max_member_bytes=int(args.max_member_mib * 1024 * 1024),
                max_pixels=args.max_pixels, cancel=cancel, decode_pool=decoder,
                pending_bytes=strategy.pending_bytes, cache_limit_bytes=strategy.cache_per_page_bytes,
                read_mode=read_mode,
                image_dir_mode=getattr(args, 'image_dir_mode', 'exact'),
            )
            workers_end, generation_end = decoder.configuration if dynamic else (decoder._max_workers, 0)
            return (clips, cache, time.monotonic() - start, offset, workers_start, workers_end,
                    generation_start, generation_end)
        return reader.submit(prepare)

    def register_page(clips, cache, elapsed, offset, workers_start, workers_end, generation_start, generation_end):
        nonlocal current_part
        durations = [playback_frames(c.image_count, args.source_fps, args.sample_fps, args.repeat)
                     if c.sample_count else 0 for c in clips]
        page_id = offset // CLIPS_PER_PAGE + 1
        page = dict(page=page_id, frames=max(durations) if any(durations) else args.repeat,
                    tar_start=offset + 1, tar_end=offset + len(clips), clips=[],
                    preprocess_seconds=elapsed,
                    physical_image_reads=sum(getattr(c, 'physical_reads', 0) for c in clips),
                    peak_pending_jpeg_bytes=max(getattr(c, 'peak_pending_bytes', 0) for c in clips),
                    rgb_cache_bytes=sum(c.sample_count for c in clips) * 480 * 328 * 3,
                    chunk_count=0, encoder_gpus=[], compose_pipe_encode_seconds=0.0,
                    decode_workers_start=workers_start, decode_workers_end=workers_end,
                    decode_generation_start=generation_start, decode_generation_end=generation_end)
        occupied_cache = sum(lease['page']['rgb_cache_bytes'] for lease in leases.values())
        if occupied_cache + page['rgb_cache_bytes'] > strategy.cache_budget_bytes:
            raise ResourceError('actual RGB pages exceed the total cache budget; increase --cache-gib or reduce simultaneous sessions')
        metrics = {'samples': sum(c.sample_count for c in clips), 'prepare_seconds': elapsed,
                   'encoder_backlog': len(pending) + len(ready), 'encoder_slots': len(actors)}
        for name in ('header_seconds', 'read_seconds', 'decode_wait_seconds', 'cache_write_seconds',
                     'read_bytes', 'header_read_bytes', 'payload_read_bytes', 'header_count',
                     'header_discard_bytes', 'header_seek_count'):
            page[name] = sum(getattr(c, name, 0) for c in clips)
            metrics[name] = page[name]
        manifest['pages'].append(page)
        for index, clip in enumerate(clips):
            bad = bool(clip.errors) or not clip.valid_count
            record = dict(tile=offset + index + 1, row=(index + 1) // 8 + 1, column=(index + 1) % 8 + 1,
                          tar_path=str(clip.path.relative_to(args.input)), basename=clip.path.name,
                          resolved_image_dir=getattr(clip, 'resolved_image_dir', None),
                          image_count=clip.image_count, sample_count=clip.sample_count,
                          source_duration_seconds=clip.image_count / args.source_fps,
                          playback_frames=durations[index], playback_duration_seconds=durations[index] / args.output_fps,
                          valid_count=clip.valid_count, errors=clip.errors, error_count=clip.error_count,
                          header_read_bytes=getattr(clip, 'header_read_bytes', 0),
                          payload_read_bytes=getattr(clip, 'payload_read_bytes', 0),
                          header_discard_bytes=getattr(clip, 'header_discard_bytes', 0),
                          header_seek_count=getattr(clip, 'header_seek_count', 0),
                          status='error' if bad else 'ok', preprocess_seconds=clip.elapsed_seconds, intervals=[])
            page['clips'].append(record)
            totals = manifest['totals']
            totals['images'] += clip.image_count
            totals['samples'] += clip.sample_count
            totals['valid_images'] += clip.valid_count
            totals['error_clips'] += int(bad)
            logger.info('[%d/%d] %s: 画像%d→%d枚、有効%d枚', record['tile'], len(paths), record['tar_path'],
                        clip.image_count, clip.sample_count, clip.valid_count)
            if record['resolved_image_dir'] is not None:
                logger.info('%s: 対象フォルダ %s', record['tar_path'], record['resolved_image_dir'])
            for error in clip.errors[:3]:
                logger.warning('%s: %s', clip.path.name, error)
        lease = dict(page=page, clips=clips, cache=cache, remaining=0, gpus=set(), metrics=metrics)
        leases[cache] = lease
        manifest['scheduler']['peak_active_page_leases'] = max(
            manifest['scheduler']['peak_active_page_leases'], len(leases))
        page_at = 0
        # Metadata intervals are per final part, independent of chunk size.
        while page_at < page['frames']:
            if current_part is None:
                number = len(manifest['parts']) + 1
                current_part = dict(file=f'overview_{number:04d}.mp4', partial_file=f'overview_{number:04d}.partial.mp4',
                                    status='encoding', planned_frames=0, frames=0, duration_seconds=0)
                manifest['parts'].append(current_part)
                segments_by_part[number] = []
            number = len(manifest['parts'])
            file_at = current_part['planned_frames']
            span = min(page['frames'] - page_at, args.max_frames - file_at)
            for clip in page['clips']:
                end = clip['playback_frames']
                has_images = clip['sample_count'] > 0
                playing = has_images and page_at < end
                ended_at = max(page_at, end)
                clip['intervals'].append(dict(
                    file=current_part['file'], start_frame=file_at, end_frame=file_at + span,
                    start_seconds=file_at / args.output_fps, end_seconds=(file_at + span) / args.output_fps,
                    page_start_frame=page_at, page_end_frame=page_at + span,
                    playback_start_seconds=file_at / args.output_fps if playing else None,
                    playback_end_seconds=(file_at + min(end, page_at + span) - page_at) / args.output_fps if playing else None,
                    ended_start_seconds=(file_at + ended_at - page_at) / args.output_fps
                    if has_images and ended_at < page_at + span else None))
            at = 0
            while at < span:
                count = min(span - at, chunk_frames) if chunk_frames > 0 else span - at
                sequence = len(all_segments) + 1
                segment = PageSegment(sequence, number, page_at + at, file_at + at, count,
                                      chunk_dir / f'chunk_{sequence:08d}.mp4', output / f'chunk_{sequence:08d}.ffmpeg.log')
                all_segments.append(segment)
                live_chunks.add(segment.path)
                segments_by_part[number].append(segment)
                ready.append((segment, lease))
                lease['remaining'] += 1
                page['chunk_count'] += 1
                at += count
            current_part['planned_frames'] += span
            page_at += span
            if current_part['planned_frames'] == args.max_frames:
                sealed.add(number)
                current_part = None
        logger.info('ページ%d 準備%.2f秒 / %dフレーム / %dチャンク', page_id, elapsed, page['frames'], page['chunk_count'])

    def release_page(lease):
        nonlocal last_completion, completed_pages
        if lease['remaining'] == 0 and lease['cache'] in caches:
            shutil.rmtree(lease['cache'])
            caches.discard(lease['cache'])
            leases.pop(lease['cache'], None)
            completed_pages += 1
            page = lease['page']
            page['encoder_gpus'] = sorted(lease['gpus'])
            page['encoder_gpu'] = page['encoder_gpus'][0] if len(page['encoder_gpus']) == 1 else None
            now = time.monotonic()
            elapsed = now - last_completion
            last_completion = now
            # Throughput of finished output work includes real encode/dispatch
            # waiting, rather than optimizing JPEG preparation in isolation.
            objective = max(elapsed, mux_seconds_per_frame * page['frames'])
            page['objective_seconds'] = objective
            page['objective_units'] = 'output_frames'
            workers_now, generation_now = decoder.configuration if dynamic else (decoder._max_workers, 0)
            if (controller is not None and page['decode_workers_start'] == page['decode_workers_end']
                    and page['decode_workers_end'] == workers_now == controller.workers
                    and page['decode_generation_start'] == page['decode_generation_end'] == generation_now):
                metrics = dict(lease['metrics'], samples=page['frames'], objective_seconds=objective,
                               encoder_backlog=len(pending) + len(ready), objective_units='output_frames',
                               remaining_pages=total_pages - completed_pages,
                               eligible_remaining_pages=max(0, total_pages - next_offset // CLIPS_PER_PAGE))
                event = controller.observe(metrics)
                if event is not None:
                    decoder.set_workers(event['new_workers'])
                    manifest['runtime_tuning'].append(dict(event, page=page['page'],
                                                          decode_generation=decoder.configuration[1]))
                    logger.info('動的資源調整（完成出力の所要時間指標）: %s', event)
            logger.info('ページ%d 全チャンク完了', page['page'])

    def collect_encodes():
        for future in list(pending):
            if not future.done():
                continue
            segment, lease, slot = pending.pop(future)
            elapsed = future.result()
            segment.elapsed_seconds = elapsed
            segment.encoder_gpu = configs[slot].gpu if configs[slot].encoder.endswith('nvenc') else None
            segment.size_bytes = file_size(segment.path)
            manifest['scheduler']['peak_temporary_video_bytes'] = max(
                manifest['scheduler']['peak_temporary_video_bytes'], scratch_bytes())
            lease['remaining'] -= 1
            lease['page']['compose_pipe_encode_seconds'] += elapsed
            if segment.encoder_gpu is not None:
                lease['gpus'].add(segment.encoder_gpu)
            measured = segment.frames / max(elapsed, .001)
            rates[slot] = measured if not rates[slot] else .7 * rates[slot] + .3 * measured
            release_page(lease)
            if segment.size_bytes > mux_budget:
                raise ResourceError(f'encoded chunk uses {segment.size_bytes} bytes, exceeding temporary video budget {mux_budget}; increase --mux-buffer-gib')

    def mux_part(number, cancel_event=None):
        part = manifest['parts'][number - 1]
        started = time.monotonic()
        concat_fragments(configs[0], [s.path for s in segments_by_part[number]],
                         output / part['partial_file'], output / f'overview_{number:04d}.ffmpeg.log',
                         cancel=mux_cancel if cancel_event is None else cancel_event)
        partial = output / part['partial_file']
        partial.replace(output / part['file'])
        return file_size(output / part['file']), time.monotonic() - started

    def accept_mux(number, result):
        nonlocal mux_seconds_per_frame
        size, elapsed = result
        manifest['scheduler']['peak_temporary_video_bytes'] = max(
            manifest['scheduler']['peak_temporary_video_bytes'], scratch_bytes() + size)
        part = manifest['parts'][number - 1]
        part.update(status='complete', frames=part['planned_frames'],
                    duration_seconds=part['planned_frames'] / args.output_fps,
                    size_bytes=size, mux_seconds=elapsed)
        measured = elapsed / max(part['frames'], 1)
        mux_seconds_per_frame = measured if not mux_seconds_per_frame else .7 * mux_seconds_per_frame + .3 * measured
        for segment in segments_by_part[number]:
            segment.path.unlink(missing_ok=True)
            live_chunks.discard(segment.path)
            segment.retained = False
        logger.info('完成 %s: %dフレーム / %.3f秒、非同期copy結合%.2f秒',
                    part['file'], part['frames'], part['duration_seconds'], elapsed)

    def collect_muxes():
        for future in list(mux_pending):
            if not future.done():
                continue
            number, _ = mux_pending.pop(future)
            part = manifest['parts'][number - 1]
            try:
                result = future.result()
            except BaseException as exc:
                part['status'] = 'interrupted' if isinstance(exc, (KeyboardInterrupt, CancelledError)) else 'failed'
                part['error'] = str(exc)
                raise
            accept_mux(number, result)

    def schedule_muxes():
        for number in sorted(sealed):
            part = manifest['parts'][number - 1]
            if part['status'] != 'encoding':
                sealed.discard(number)
                continue
            group = segments_by_part[number]
            if not group or not all(s.status == 'complete' for s in group):
                continue
            size = sum(file_size(s.path) for s in group)
            if size * 2 > mux_budget:
                raise ResourceError(f'part source chunks plus MP4 copy require {size * 2} bytes, exceeding temporary video budget {mux_budget}; increase --mux-buffer-gib')
            if len(mux_pending) >= mux_limit:
                break
            if scratch_bytes() + size > mux_budget:
                if mux_pending:
                    break
                raise ResourceError('temporary video budget cannot finish the next part; increase --mux-buffer-gib or shorten --max-minutes')
            free = shutil.disk_usage(output).free
            if free < size + 1024**2:
                raise ResourceError('not enough output disk space for the final MP4 alongside its chunks')
            part['status'] = 'muxing'
            sealed.discard(number)
            future = muxer.submit(mux_part, number)
            mux_pending[future] = (number, size)
            manifest['scheduler']['peak_temporary_video_bytes'] = max(
                manifest['scheduler']['peak_temporary_video_bytes'], scratch_bytes())

    def pressure():
        used = scratch_bytes()
        manifest['scheduler']['peak_temporary_video_bytes'] = max(manifest['scheduler']['peak_temporary_video_bytes'], used)
        if used > mux_budget and not mux_pending:
            raise ResourceError('temporary video budget exceeded before a part can finish; increase --mux-buffer-gib')
        return len(mux_pending) >= mux_limit or (bool(mux_pending) and used >= mux_budget * .9)

    def dispatch():
        if not ready or pressure():
            return
        occupied = {entry[2] for entry in pending.values()}
        free_slots = sorted((i for i in range(len(actors)) if i not in occupied),
                            key=lambda i: (-rates[i], i))
        for slot in free_slots:
            if not ready or pressure():
                break
            # Finish earlier parts first; longest jobs within a part go first.
            index = min(range(len(ready)), key=lambda i: (ready[i][0].part_number, -ready[i][0].frames, ready[i][0].number))
            segment, lease = ready.pop(index)
            future = actors[slot].submit(_encode_page, lease['clips'], lease['page']['clips'], [segment],
                                         configs[slot], args, lease['page']['page'], total_pages,
                                         len(paths), cancel, active)
            pending[future] = (segment, lease, slot)

    def pump():
        nonlocal last_checkpoint
        collect_muxes()
        collect_encodes()
        schedule_muxes()
        dispatch()
        now = time.monotonic()
        if now - last_checkpoint >= 30:
            snapshot()
            checkpoint()
            last_checkpoint = now

    try:
        while True:
            pump()
            if prefetched is not None and prefetched.done():
                result = prefetched.result()  # task TimeoutError propagates, never retried
                prefetched = None
                register_page(*result)
                pump()
            if (prefetched is None and next_offset < len(paths)
                    and len(caches) < page_limit and not pressure()):
                prefetched = start_prepare(next_offset)
                next_offset += CLIPS_PER_PAGE
            if next_offset >= len(paths) and prefetched is None:
                if current_part is not None:
                    sealed.add(len(manifest['parts']))
                    current_part = None
                schedule_muxes()
                if not ready and not pending and not mux_pending:
                    break
            futures = list(pending) + list(mux_pending) + ([prefetched] if prefetched is not None else [])
            if futures:
                wait(futures, timeout=.1, return_when=FIRST_COMPLETED)
            elif ready:
                raise ResourceError('scheduler cannot make progress within resource budgets')
    except BaseException as exc:
        failure = exc
        cancel.set()
        mux_cancel.set()
        active.abort_all(logger)
    finally:
        cancel.set()
        active.abort_all(logger)
        for future in pending:
            future.cancel()
        if prefetched is not None:
            prefetched.cancel()
        if failure is not None:
            mux_cancel.set()
        reader.shutdown(wait=True, cancel_futures=True)
        decoder.shutdown(wait=True, cancel_futures=True)
        for actor in actors:
            actor.shutdown(wait=True, cancel_futures=True)
        muxer.shutdown(wait=True, cancel_futures=True)
        # Gather any mux that finished before cancellation; valid outputs survive.
        for future in list(mux_pending):
            if future.done():
                try:
                    collect_muxes()
                except BaseException as exc:
                    manifest['errors'].append(f'Finalizing completed chunks: {exc}')
        if failure is not None:
            # A later encoder can fail in the same poll that an earlier part
            # becomes complete, before that part was admitted to the mux pool.
            # Recover such completed parts after every cache user has stopped.
            recovery_cancel = threading.Event()
            timer = threading.Timer(2 if isinstance(failure, KeyboardInterrupt) else 30, recovery_cancel.set)
            timer.daemon = True
            timer.start()
            try:
                for number, group in segments_by_part.items():
                    part = manifest['parts'][number - 1]
                    if (part['status'] != 'encoding' or not group
                            or not all(s.status == 'complete' and s.path.is_file() for s in group)):
                        continue
                    size = sum(file_size(s.path) for s in group)
                    if size * 2 > mux_budget or scratch_bytes() + size > mux_budget:
                        continue
                    try:
                        accept_mux(number, mux_part(number, recovery_cancel))
                    except BaseException as exc:
                        manifest['errors'].append(f'Recovering completed part: {exc}')
                        if recovery_cancel.is_set() or isinstance(exc, KeyboardInterrupt):
                            break
            finally:
                timer.cancel()
            for part in manifest['parts']:
                if part['status'] != 'complete':
                    part['status'] = 'interrupted' if isinstance(failure, KeyboardInterrupt) else 'failed'
        manifest['errors'].extend(active.cleanup_errors)
        for error in active.cleanup_errors:
            logger.error('%s', error)
        snapshot()
        complete = {p['file'] for p in manifest['parts'] if p['status'] == 'complete'}
        for page in manifest['pages']:
            for clip in page['clips']:
                clip['intervals'] = [r for r in clip['intervals'] if r['file'] in complete]
        for cache in caches:
            shutil.rmtree(cache, ignore_errors=True)
        if not any(chunk_dir.iterdir()):
            chunk_dir.rmdir()
    if failure is not None:
        raise failure
