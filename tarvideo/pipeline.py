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

from .archive import prepare_page
from .encoder import FrameEncoder, concat_fragments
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
    """One page stays on one GPU, including any fragments at part boundaries."""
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
    """Run with one reader, one shared JPEG pool and one actor per encoder GPU.

    Page and part assignment is deterministic; completion order is unrestricted.
    The only large cache directories are active encoder pages plus one prefetch.
    Completed compressed chunks live on output disk, never in the RAM cache.
    """
    cancel = threading.Event()
    active = _ActiveEncoders(cancel)
    output = args.output
    chunk_dir = output / ".chunks"
    chunk_dir.mkdir()
    strategy.temp_dir.mkdir(parents=True, exist_ok=True)
    decoder = ThreadPoolExecutor(max_workers=strategy.decode_workers, thread_name_prefix="jpeg")
    reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hdd-reader")
    actors = [ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"encode-{i}") for i in range(len(configs))]
    pending = {}
    caches = set()
    segments_by_part = {}
    all_segments = []
    sealed = set()
    current_part = None
    prefetched = None
    total_pages = (len(paths) + CLIPS_PER_PAGE - 1) // CLIPS_PER_PAGE
    last_checkpoint = time.monotonic()
    failure = None

    def start_prepare(offset):
        cache = Path(tempfile.mkdtemp(prefix="tarvideo-", dir=strategy.temp_dir))
        caches.add(cache)
        def prepare():
            start = time.monotonic()
            clips = prepare_page(
                paths[offset:offset + CLIPS_PER_PAGE], args.image_dir, cache,
                source_fps=args.source_fps, sample_fps=args.sample_fps,
                max_member_bytes=int(args.max_member_mib * 1024 * 1024),
                max_pixels=args.max_pixels, cancel=cancel, decode_pool=decoder,
                pending_bytes=strategy.pending_bytes, cache_limit_bytes=strategy.cache_per_page_bytes,
            )
            return clips, cache, time.monotonic() - start
        return reader.submit(prepare)

    def snapshot():
        manifest["totals"]["frames_submitted"] = sum(s.submitted for s in all_segments)
        manifest["totals"]["output_frames"] = sum(p["frames"] for p in manifest["parts"] if p["status"] == "complete")
        for number, group in segments_by_part.items():
            part = manifest["parts"][number - 1]
            part["submitted_frames"] = sum(s.submitted for s in group)
            part["chunks"] = [dict(file=str(s.path.relative_to(output)), status=s.status,
                                   frames=s.frames, submitted_frames=s.submitted,
                                   page_start_frame=s.page_start_frame,
                                   part_start_frame=s.part_start_frame, retained=s.retained,
                                   error=s.error) for s in group]

    def finalize_ready():
        # A sealed part with every fragment complete can be remuxed immediately.
        for number in sorted(sealed):
            part = manifest["parts"][number - 1]
            if part["status"] in ("complete", "failed", "interrupted"):
                continue
            group = segments_by_part[number]
            if not group or not all(s.status == "complete" for s in group):
                continue
            partial = output / part["partial_file"]
            try:
                concat_fragments(configs[0], [s.path for s in group], partial,
                                 output / f"overview_{number:04d}.ffmpeg.log")
                partial.replace(output / part["file"])
            except BaseException as exc:
                part["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
                part["error"] = str(exc)
                raise
            part.update(status="complete", frames=part["planned_frames"],
                        duration_seconds=part["planned_frames"] / args.output_fps,
                        size_bytes=(output / part["file"]).stat().st_size)
            for segment in group:
                segment.path.unlink(missing_ok=True)
                segment.retained = False
            logger.info("完成 %s: %dフレーム / %.3f秒 / %.2fMB（チャンクを再圧縮せず結合）",
                        part["file"], part["frames"], part["duration_seconds"], part["size_bytes"] / 1e6)

    def collect_ready():
        nonlocal last_checkpoint
        for future in list(pending):
            if not future.done():
                continue
            page, cache, actor_index = pending.pop(future)
            elapsed = future.result()
            page["compose_pipe_encode_seconds"] = elapsed
            page["encoder_gpu"] = configs[actor_index].gpu if configs[actor_index].encoder.endswith("nvenc") else None
            shutil.rmtree(cache)
            caches.discard(cache)
            logger.info("ページ%d エンコード完了 %.2f秒", page["page"], elapsed)
        finalize_ready()
        now = time.monotonic()
        if now - last_checkpoint >= 30:
            snapshot()
            checkpoint()
            last_checkpoint = now

    def await_prepare(future):
        while True:
            collect_ready()
            try:
                return future.result(timeout=0.2)
            except TimeoutError:
                if future.done():
                    # A worker may itself raise TimeoutError; do not turn that
                    # failure into an endless wait for an already done future.
                    return future.result()
                continue

    def assign_segments(page):
        nonlocal current_part
        page_at = 0
        group = []
        while page_at < page["frames"]:
            if current_part is None:
                number = len(manifest["parts"]) + 1
                current_part = dict(file=f"overview_{number:04d}.mp4",
                                    partial_file=f"overview_{number:04d}.partial.mp4",
                                    status="encoding", planned_frames=0, frames=0, duration_seconds=0)
                manifest["parts"].append(current_part)
                segments_by_part[number] = []
            number = len(manifest["parts"])
            file_at = current_part["planned_frames"]
            count = min(page["frames"] - page_at, args.max_frames - file_at)
            sequence = len(all_segments) + 1
            segment = PageSegment(sequence, number, page_at, file_at, count,
                                  chunk_dir / f"chunk_{sequence:08d}.mp4",
                                  output / f"chunk_{sequence:08d}.ffmpeg.log")
            all_segments.append(segment)
            segments_by_part[number].append(segment)
            group.append(segment)
            for clip in page["clips"]:
                active_end = clip["playback_frames"]
                has_images = clip["sample_count"] > 0
                has_playback = has_images and page_at < active_end
                ended_at = max(page_at, active_end)
                clip["intervals"].append(dict(
                    file=current_part["file"], start_frame=file_at, end_frame=file_at + count,
                    start_seconds=file_at / args.output_fps, end_seconds=(file_at + count) / args.output_fps,
                    page_start_frame=page_at, page_end_frame=page_at + count,
                    playback_start_seconds=file_at / args.output_fps if has_playback else None,
                    playback_end_seconds=((file_at + min(active_end, page_at + count) - page_at) / args.output_fps
                                          if has_playback else None),
                    ended_start_seconds=((file_at + ended_at - page_at) / args.output_fps
                                         if has_images and ended_at < page_at + count else None),
                ))
            current_part["planned_frames"] += count
            page_at += count
            if current_part["planned_frames"] == args.max_frames:
                sealed.add(number)
                current_part = None
        return group

    try:
        prefetched = start_prepare(0)
        for offset in range(0, len(paths), CLIPS_PER_PAGE):
            clips, cache, prepare_seconds = await_prepare(prefetched)
            prefetched = None
            # Bound active encoding pages before assigning the new page.
            while len(pending) >= len(actors):
                collect_ready()
                if len(pending) >= len(actors):
                    wait(list(pending), timeout=0.2, return_when=FIRST_COMPLETED)
            page_id = offset // CLIPS_PER_PAGE + 1
            durations = [playback_frames(c.image_count, args.source_fps, args.sample_fps, args.repeat)
                         if c.sample_count else 0 for c in clips]
            page = dict(page=page_id, frames=max(durations) if any(durations) else args.repeat,
                        tar_start=offset + 1, tar_end=offset + len(clips),
                        preprocess_seconds=prepare_seconds, clips=[],
                        physical_image_reads=sum(getattr(c, "physical_reads", 0) for c in clips),
                        peak_pending_jpeg_bytes=max(getattr(c, "peak_pending_bytes", 0) for c in clips),
                        rgb_cache_bytes=sum(c.sample_count for c in clips) * 480 * 328 * 3)
            manifest["pages"].append(page)
            for index, clip in enumerate(clips):
                bad = bool(clip.errors) or not clip.valid_count
                record = dict(tile=offset + index + 1, row=(index + 1) // 8 + 1, column=(index + 1) % 8 + 1,
                              tar_path=str(clip.path.relative_to(args.input)), basename=clip.path.name,
                              image_count=clip.image_count, sample_count=clip.sample_count,
                              source_duration_seconds=clip.image_count / args.source_fps,
                              playback_frames=durations[index],
                              playback_duration_seconds=durations[index] / args.output_fps,
                              valid_count=clip.valid_count, errors=clip.errors, error_count=clip.error_count,
                              status="error" if bad else "ok", preprocess_seconds=clip.elapsed_seconds, intervals=[])
                page["clips"].append(record)
                totals = manifest["totals"]
                totals["images"] += clip.image_count
                totals["samples"] += clip.sample_count
                totals["valid_images"] += clip.valid_count
                totals["error_clips"] += int(bad)
                logger.info("[%d/%d] %s: 画像%d→%d枚、有効%d枚", record["tile"], len(paths),
                            record["tar_path"], clip.image_count, clip.sample_count, clip.valid_count)
                for error in clip.errors[:3]:
                    logger.warning("%s: %s", clip.path.name, error)
            logger.info("ページ%d 準備完了 %.2f秒、エンコードへ（%dフレーム）", page_id, prepare_seconds, page["frames"])
            group = assign_segments(page)
            load = [sum(1 for _, _, actor in pending.values() if actor == i) for i in range(len(actors))]
            actor_index = min(range(len(actors)), key=lambda i: load[i])
            future = actors[actor_index].submit(_encode_page, clips, page["clips"], group,
                                               configs[actor_index], args, page_id, total_pages,
                                               len(paths), cancel, active)
            pending[future] = (page, cache, actor_index)
            if offset + CLIPS_PER_PAGE < len(paths):
                prefetched = start_prepare(offset + CLIPS_PER_PAGE)
        sealed.update(segments_by_part)
        while pending:
            collect_ready()
            if pending:
                wait(list(pending), timeout=0.2, return_when=FIRST_COMPLETED)
        finalize_ready()
    except BaseException as exc:
        failure = exc
        cancel.set()
        active.abort_all(logger)
    finally:
        cancel.set()
        # Stop active encoders before waiting for any actor or producer.
        active.abort_all(logger)
        for future in pending:
            future.cancel()
        if prefetched is not None:
            prefetched.cancel()
        reader.shutdown(wait=True, cancel_futures=True)
        decoder.shutdown(wait=True, cancel_futures=True)
        for actor in actors:
            actor.shutdown(wait=True, cancel_futures=True)
        manifest["errors"].extend(active.cleanup_errors)
        for error in active.cleanup_errors:
            logger.error("%s", error)
        if failure is not None:
            # Retain all fully completed parts, even if a later page failed.
            sealed.update(segments_by_part)
            try:
                finalize_ready()
            except BaseException as exc:
                manifest["errors"].append(f"Finalizing completed chunks: {exc}")
            for part in manifest["parts"]:
                if part["status"] != "complete":
                    part["status"] = "interrupted" if isinstance(failure, KeyboardInterrupt) else "failed"
        snapshot()
        complete = {part["file"] for part in manifest["parts"] if part["status"] == "complete"}
        for page in manifest["pages"]:
            for clip in page["clips"]:
                clip["intervals"] = [r for r in clip["intervals"] if r["file"] in complete]
        for cache in caches:
            shutil.rmtree(cache, ignore_errors=True)
        if not any(chunk_dir.iterdir()):
            chunk_dir.rmdir()
    if failure is not None:
        raise failure
