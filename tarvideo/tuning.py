"""Bounded real-data calibration and conservative online concurrency control.

The objective is predicted command completion time, including calibration.
Candidates never alter the codec, quality, output rate, or image selection.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from contextlib import nullcontext
from concurrent.futures import CancelledError, FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
import hashlib
import heapq
import math
from pathlib import Path
import threading
import time

import numpy as np

from . import archive, encoder
from .render import CLIPS_PER_PAGE, Renderer, compose_frame
from .resources import DECODE_WORKER_BYTES, GIB, MIB, Strategy, make_strategy


@dataclass
class TuningResult:
    strategy: Strategy
    configs: list
    chunk_frames: int
    read_mode: str
    max_decode_workers: int
    report: dict


class AdaptiveDecodePool:
    """One executor with a resizable admission gate and cancellable waiters."""
    def __init__(self, max_workers, initial_workers, cancel=None):
        if (isinstance(max_workers, bool) or not isinstance(max_workers, int)
                or isinstance(initial_workers, bool) or not isinstance(initial_workers, int)
                or not 1 <= initial_workers <= max_workers):
            raise ValueError("initial_workers must be within max_workers")
        self.capacity = max_workers
        self._limit = initial_workers
        self._generation = 0
        self._running = 0
        self._condition = threading.Condition()
        self._cancel = cancel if cancel is not None else threading.Event()
        self._closed = False
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="adaptive-jpeg")

    @property
    def _max_workers(self):
        with self._condition:
            return self._limit

    @property
    def configuration(self):
        """Read the admitted concurrency and its revision atomically."""
        with self._condition:
            return self._limit, self._generation

    def set_workers(self, workers):
        if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= self.capacity:
            raise ValueError("workers outside the memory-safe pool capacity")
        with self._condition:
            if self._limit != workers:
                self._limit = workers
                self._generation += 1
            self._condition.notify_all()

    def submit(self, function, *args, **kwargs):
        with self._condition:
            if self._closed:
                raise RuntimeError("executor is closed")

        def work():
            with self._condition:
                while self._running >= self._limit:
                    if self._cancel.is_set():
                        raise CancelledError("JPEG admission cancelled")
                    self._condition.wait(0.1)
                if self._cancel.is_set():
                    raise CancelledError("JPEG admission cancelled")
                self._running += 1
            try:
                return function(*args, **kwargs)
            finally:
                with self._condition:
                    self._running -= 1
                    self._condition.notify_all()
        return self._pool.submit(work)

    def shutdown(self, wait=True, cancel_futures=False):
        with self._condition:
            self._closed = True
            if cancel_futures:
                self._cancel.set()
            self._condition.notify_all()
        self._pool.shutdown(wait=wait, cancel_futures=cancel_futures)


class RuntimeController:
    """Completion-time experiments with bounded retries and regime detection.

    Backoff uses stable incumbent windows, not candidate or settling windows.
    It is finite: unchanged conditions are revisited slowly, and persistent
    changes unlock candidates promptly without mistaking trial regressions for
    a changed workload. The caller excludes old/mixed decoder generations.
    """
    AUDIT_INTERVAL = 64
    MAX_BACKOFF = 128
    DRIFT_FRACTION = 0.25
    DRIFT_WINDOWS = 2

    def __init__(self, initial_workers, max_workers, manual=False, window=3, min_gain=0.10):
        self.workers = initial_workers
        self.max_workers = max_workers
        self.manual = manual
        self.window = max(2, window)
        self.min_gain = min_gain
        self.history = []
        self._observations = []
        self._experiment = None
        self._cooldown = 0
        self._stable_windows = 0
        self._baseline = None
        self._drift_direction = 0
        self._drift_count = 0
        self._backoff = {}
        self._backoff_notices = set()
        self._last_audit = 0

    def _event(self, **values):
        event = dict(old_workers=self.workers, new_workers=self.workers,
                     stable_window=self._stable_windows)
        event.update(values)
        self.history.append(event)
        return event

    def _detect_drift(self, score):
        if self._baseline is None:
            self._baseline = score
            return None
        relative = score / self._baseline - 1
        direction = 1 if relative >= self.DRIFT_FRACTION else -1 if relative <= -self.DRIFT_FRACTION else 0
        if not direction:
            self._drift_direction = self._drift_count = 0
            return None
        self._drift_count = self._drift_count + 1 if direction == self._drift_direction else 1
        self._drift_direction = direction
        if self._drift_count < self.DRIFT_WINDOWS:
            return None
        previous = self._baseline
        self._baseline = score
        self._drift_direction = self._drift_count = 0
        self._backoff.clear()
        self._backoff_notices.clear()
        # A fresh regime may benefit from fewer workers even at the old cap.
        self._last_audit = self._stable_windows - self.AUDIT_INTERVAL
        return self._event(action="drift", reason="persistent incumbent completion-time change",
                           score=score, baseline=previous, relative_change=relative,
                           backoff_cleared=True)

    def _retry_state(self, transition):
        state = self._backoff.get(transition)
        return state if state and self._stable_windows < state["until"] else None

    def _notice_backoff(self, transition, state, score):
        key = (transition, state["until"])
        if key in self._backoff_notices:
            return None
        self._backoff_notices.add(key)
        return self._event(action="backoff", reason="failed transition is waiting before another trial",
                           transition=list(transition), score=score,
                           backoff_windows=state["windows"], failures=state["failures"],
                           retry_after_stable_window=state["until"])

    def _enough_remaining(self, observations):
        remaining = [o[key] for o in observations for key in ("remaining_pages", "eligible_remaining_pages")
                     if isinstance(o.get(key), (int, float)) and math.isfinite(o[key])]
        return not remaining or min(remaining) >= 2 * self.window

    def observe(self, metrics):
        units = metrics.get("samples", metrics.get("images", 0))
        seconds = metrics.get("objective_seconds", metrics.get("prepare_seconds", metrics.get("preprocess_seconds", 0)))
        if self.manual or units <= 0 or seconds < 0 or not math.isfinite(seconds):
            return None
        self._observations.append(dict(metrics, observed_units=units, observed_seconds=seconds))
        if len(self._observations) < self.window:
            return None
        observations, self._observations = self._observations, []
        # Parallel encoder completions arrive in bursts. A median of individual
        # inter-completion times would make a burst appear infinitely fast.
        score = sum(o["observed_seconds"] for o in observations) / sum(o["observed_units"] for o in observations)
        if score <= 0:
            return None
        old = self.workers
        if self._experiment is not None:
            baseline, before = self._experiment
            self._experiment = None
            self._cooldown = 1
            self._drift_direction = self._drift_count = 0
            # Resource use is not the KPI: fewer workers also need an actual
            # completion-time improvement, rather than a tolerated slowdown.
            gain = 1 - score / baseline
            if score > baseline * (1 - self.min_gain):
                self.workers = before
                transition = (before, old)
                failures = self._backoff.get(transition, {}).get("failures", 0) + 1
                delay = min(self.MAX_BACKOFF, 4 * (2 ** min(failures - 1, 5)))
                state = dict(failures=failures, windows=delay, until=self._stable_windows + delay)
                self._backoff[transition] = state
                self._backoff_notices = {notice for notice in self._backoff_notices if notice[0] != transition}
                return self._event(action="rollback", old_workers=old, new_workers=before,
                                   reason="candidate did not improve completion time enough",
                                   score=score, baseline=baseline, measured_gain=gain,
                                   transition=list(transition), backoff_windows=delay,
                                   failures=failures, retry_after_stable_window=state["until"])
            else:
                self._baseline = score
                self._backoff.clear()
                self._backoff_notices.clear()
                return self._event(action="accept", reason="measured completion time improved",
                                   score=score, baseline=baseline, measured_gain=gain)
        if self._cooldown:
            self._cooldown -= 1
            self._drift_direction = self._drift_count = 0
            return None
        self._stable_windows += 1
        drift = self._detect_drift(score)
        if drift is not None:
            return drift
        if not self._enough_remaining(observations):
            return None
        io = sum(o.get("header_seconds", 0) + o.get("read_seconds", 0) +
                 o.get("cache_write_seconds", 0) for o in observations)
        decode_wait = sum(o.get("decode_wait_seconds", 0) for o in observations)
        busy_encoder = sum(o.get("encoder_backlog", 0) >= o.get("encoder_slots", 1)
                           for o in observations) >= len(observations) / 2
        if decode_wait > max(0.001, io * 0.25) and old < self.max_workers:
            new, reason = min(self.max_workers, max(old + 1, old * 2)), "decode wait dominates"
        elif (io > decode_wait * 3 or busy_encoder) and old > 1:
            new, reason = max(1, old // 2), "I/O or encoder backlog dominates"
        else:
            new, reason = None, None
        waiting = self._retry_state((old, new)) if new is not None else None
        if new is None or waiting is not None:
            if self._stable_windows - self._last_audit >= self.AUDIT_INTERVAL:
                audit = max(1, old // 2) if old > 1 else min(self.max_workers, 2)
                if audit != old and self._retry_state((old, audit)) is None:
                    new, reason, waiting = audit, "periodic concurrency audit", None
            if new is None:
                return None
            if waiting is not None:
                return self._notice_backoff((old, new), waiting, score)
        self.workers = new
        self._experiment = (score, old)
        self._last_audit = self._stable_windows
        self._drift_direction = self._drift_count = 0
        return self._event(action="experiment", old_workers=old, new_workers=new, reason=reason, score=score)


class _RepresentativeFrames(Sequence):
    """Real JPEG tiles and counter changes, without storing 30 full 4K frames."""
    def __init__(self, tiles, args):
        self.tiles = tiles
        self.args = args
        self.length = max(24, min(60, args.repeat * 2))
        self.local = threading.local()

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if not 0 <= index < self.length:
            raise IndexError(index)
        if not hasattr(self.local, "renderer"):
            self.local.renderer = Renderer(font_path=str(self.args.font) if self.args.font else None,
                                           font_size=self.args.font_size)
            self.local.base = self.local.renderer.base_frame([(i + 1, "calibration.tar", False)
                                                             for i in range(CLIPS_PER_PAGE)])
            self.local.states = OrderedDict()
        state = index // self.args.repeat
        if state not in self.local.states:
            pixels = [self.tiles[(slot + state) % len(self.tiles)] for slot in range(CLIPS_PER_PAGE)]
            self.local.states[state] = compose_frame(self.local.base, pixels)
            while len(self.local.states) > 2:
                self.local.states.popitem(last=False)
        frame = self.local.states[state].copy()
        self.local.renderer.draw_counter(frame, tar_start=1, tar_end=47, total_archives=47,
                                        page=1, total_pages=1, part_number=1,
                                        part_frame=index, fps=self.args.output_fps)
        return frame


def _decode_benchmark(payloads, workers, max_pixels, deadline, stop=None):
    start = time.monotonic()
    target = 4096 if stop is not None else min(256, max(16, workers * 2))
    complete = 0
    submitted = 0
    pending = set()
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="trial-jpeg")
    error = None
    try:
        while ((submitted < target and not (stop and stop.is_set())) or pending) and time.monotonic() < deadline:
            while (submitted < target and len(pending) < workers * 2
                   and not (stop and stop.is_set()) and time.monotonic() < deadline):
                pending.add(pool.submit(archive._decode_image, payloads[submitted % len(payloads)], max_pixels))
                submitted += 1
            done, pending = wait(pending, timeout=0.05, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
                complete += 1
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        for future in pending:
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
    elapsed = time.monotonic() - start
    timed_out = time.monotonic() >= deadline and not (stop and stop.is_set())
    success = error is None and complete > 0 and not timed_out and elapsed > 0
    return dict(success=success, images=complete, elapsed_seconds=elapsed,
                images_per_second=complete / elapsed if success else 0,
                timed_out=error is None and timed_out, error=error)


def _candidate_strategy(base, info, workers, threads, slots):
    cpu = base.resources.get("cpu_encoder", slots == 1)
    encoder_reserve = (256 if cpu else 128) * MIB * slots
    budget = base.resources.get("memory_budget_bytes", info.available_memory_bytes)
    process = base.resources.get("process_reserve_bytes", 64 * MIB)
    if base.pending_bytes + base.cache_budget_bytes + workers * DECODE_WORKER_BYTES + encoder_reserve + process > budget:
        raise ValueError("candidate exceeds the shared RAM budget")
    pages = slots + 1
    resources = dict(base.resources, encoder_reserve_bytes=encoder_reserve)
    return replace(base, decode_workers=workers, encoder_threads=threads, encoder_workers=slots,
                   max_cached_pages=pages, cache_per_page_bytes=base.cache_budget_bytes // pages,
                   resources=resources)


def _memory_worker_limit(base, info, slots):
    cpu = base.resources.get("cpu_encoder", slots == 1)
    reserve = (256 if cpu else 128) * MIB * slots + base.resources.get("process_reserve_bytes", 64 * MIB)
    budget = base.resources.get("memory_budget_bytes", info.available_memory_bytes)
    return max(1, min(info.cpus, (budget - reserve - base.pending_bytes - base.cache_budget_bytes) // DECODE_WORKER_BYTES))


def _schedule_estimate(total_frames, pages, chunk, slots, frame_rate, startup):
    """Greedy list scheduling includes process startup and final-tail imbalance."""
    heap = [0.0] * slots
    frame_count = max(1, math.ceil(total_frames / max(1, pages)))
    for _ in range(min(pages, 128)):
        remaining = frame_count
        while remaining:
            count = min(chunk, remaining)
            available = heapq.heappop(heap)
            heapq.heappush(heap, available + startup + count / max(frame_rate, 0.001))
            remaining -= count
    result = max(heap)
    return result * (pages / 128) if pages > 128 else result


def _chunk_choice(encode_result, total_frames, pages, fps, slots, manual_seconds):
    if manual_seconds is not None:
        return max(1, math.ceil(manual_seconds * fps)), []
    startup = max(0.001, encode_result.get("startup_seconds", 0))
    elapsed = encode_result["elapsed_seconds"]
    per_slot_rate = encode_result["frames"] / max(0.001, elapsed - startup) / slots
    options = sorted({fps * 2, fps * 4, fps * 10, fps * 30})
    scores = [dict(chunk_frames=chunk, predicted_encode_seconds=_schedule_estimate(
        total_frames, pages, chunk, slots, per_slot_rate, startup)) for chunk in options]
    return min(scores, key=lambda item: item["predicted_encode_seconds"])["chunk_frames"], scores


def tune_startup(paths, args, configs, strategy, resource_info, logger, *, encoder_groups=None):
    """Test bounded candidates and return the best measured safe configuration."""
    start = time.monotonic()
    mode = getattr(args, "autotune", "auto")
    requested_budget = float(getattr(args, "tune_seconds", 20))
    manual_read = getattr(args, "read_mode", "auto")
    read_mode = "seek" if manual_read == "auto" else manual_read
    manual_chunk = getattr(args, "chunk_seconds", None)
    manual_sessions = getattr(args, "gpu_sessions", None)
    groups = [list(group) for group in encoder_groups] if encoder_groups is not None else [list(configs)]
    if not groups or len(groups) > 2 or any(not group for group in groups):
        raise ValueError("one or two non-empty capability-tested encoder groups are required")
    contract = lambda c: (c.encoder, c.fps, c.quality, c.preset, c.maxrate, c.bufsize, c.bitrate)
    profile = lambda c: (getattr(c, "ffmpeg_profile", "external"), c.ffmpeg)
    expected = contract(configs[0])
    for group in groups:
        if any(contract(c) != expected or profile(c) != profile(group[0]) for c in group):
            raise ValueError("encoder groups must preserve one codec and quality contract per FFmpeg profile")
        if group[0].encoder.endswith("nvenc") and len({c.gpu for c in group}) != len(group):
            raise ValueError("encoder groups must contain each GPU only once before session expansion")
        if not group[0].encoder.endswith("nvenc") and len(group) != 1:
            raise ValueError("a CPU encoder group must have exactly one configuration")
    if profile(groups[0][0]) != profile(configs[0]) or [c.gpu for c in groups[0]] != [c.gpu for c in configs]:
        raise ValueError("the first encoder group must match the safe initial encoder configuration")
    gpu = configs[0].encoder.endswith("nvenc")
    if manual_sessions and gpu:
        strategy = _candidate_strategy(strategy, resource_info, strategy.decode_workers,
                                       strategy.encoder_threads, len(configs) * manual_sessions)
        fallback_configs = [c for c in configs for _ in range(manual_sessions)]
    else:
        fallback_configs = configs
    default_chunk = (max(1, math.ceil(manual_chunk * args.output_fps)) if manual_chunk is not None else
                     args.output_fps * 5 if gpu else 0)
    max_workers = _memory_worker_limit(strategy, resource_info, len(fallback_configs))
    manual_workers = getattr(args, "workers", None) is not None
    if manual_workers:
        max_workers = strategy.decode_workers
    report = dict(mode=mode, status="disabled" if mode == "off" else "pending",
                  budget_seconds=requested_budget, elapsed_seconds=0, trials=[], sample={},
                  input_cache_state="uncontrolled", read_trials=[], selected={}, reason="")
    report["encoder_groups"] = [dict(index=index, ffmpeg_profile=profile(group[0])[0],
                                      ffmpeg=group[0].ffmpeg, encoder=group[0].encoder,
                                      gpu_indices=[c.gpu for c in group] if gpu else [],
                                      status="not_measured") for index, group in enumerate(groups)]

    def result(selected_strategy=strategy, selected_configs=fallback_configs, chunk=default_chunk, reason="", selected_group=0):
        report["elapsed_seconds"] = time.monotonic() - start
        report["reason"] = reason
        report["selected"] = dict(decode_workers=selected_strategy.decode_workers,
                                  encoder_threads=selected_strategy.encoder_threads,
                                  sessions_per_gpu=max(1, len(selected_configs) // len(groups[selected_group])),
                                  chunk_frames=chunk, read_mode=read_mode, encoder_group=selected_group,
                                  ffmpeg_profile=profile(selected_configs[0])[0], ffmpeg=selected_configs[0].ffmpeg,
                                  gpu_indices=sorted({c.gpu for c in selected_configs}) if gpu else [])
        return TuningResult(selected_strategy, selected_configs, chunk, read_mode, max_workers, report)

    if mode == "off":
        return result(reason="autotune explicitly disabled")
    if requested_budget <= 0 or not math.isfinite(requested_budget):
        raise ValueError("tune-seconds must be finite and positive")
    # For small collections, cap speculative work before any I/O trial. Force
    # allows a user to run the complete experiment even on a tiny test input.
    budget = requested_budget if mode == "force" else min(requested_budget, max(0.25, len(paths) * 0.12))
    report["budget_seconds"] = budget
    deadline = start + budget
    probe_deadline = min(deadline, start + min(10.0, budget * 0.5))
    try:
        sample = archive.sample_for_tuning(paths, args.image_dir, deadline=probe_deadline,
                                          max_payload_bytes=min(strategy.pending_bytes, 32 * MIB),
                                          max_images=16, max_headers=8192, max_scan_bytes=16 * GIB,
                                          image_dir_mode=getattr(args, "image_dir_mode", "exact"),
                                          logger=logger)
        report["sample"] = dict(sample.report)
    except archive.ImageDirAmbiguityError:
        raise
    except Exception as exc:
        report["status"] = "fallback"
        return result(reason=f"real-data sample unavailable: {type(exc).__name__}: {exc}")
    if not sample.payloads:
        report["status"] = "fallback"
        return result(reason="no target-camera JPEG was found within the bounded scan")
    header_time_factor = 1.0
    if manual_read == "auto" and deadline - time.monotonic() > 0.15:
        try:
            read_report = archive.benchmark_read_modes(sample, deadline=min(deadline, time.monotonic() + budget * 0.15))
            measured_mode = read_report.get("selected_mode", "seek")
            # A stale or malformed benchmark must never enable an unbounded
            # read-and-discard scan of a multi-gigabyte tar automatically.
            read_mode = measured_mode if measured_mode in ("seek", "bounded") else "seek"
            report["read_benchmark"] = read_report
            report["read_trials"] = read_report.get("trials", [])
            report["read_selection"] = {key: read_report[key] for key in ("status", "reason", "chosen_from_trials")
                                        if key in read_report}
            report["read_selection"].update(benchmark_selected_mode=measured_mode, selected_mode=read_mode)
            if measured_mode not in ("seek", "bounded"):
                report["read_selection"].update(
                    status="fallback", benchmark_reason=read_report.get("reason"),
                    reason="auto permits only seek or bounded; unsafe or unknown benchmark mode rejected")
        except Exception as exc:
            report["read_trial_error"] = str(exc)
    payloads, tiles = [], []
    for payload in sample.payloads:
        if time.monotonic() >= deadline:
            break
        try:
            pixels = archive._decode_image(payload, args.max_pixels)
        except Exception:
            continue
        payloads.append(payload)
        tiles.append(np.frombuffer(pixels, dtype=np.uint8).reshape(328, 480, 3))
    report["sample"].update(valid_jpegs=len(payloads),
                            unique_jpegs=len({hashlib.sha256(p).digest() for p in payloads}),
                            tile_reuse=True, representative_states=1 + 23 // args.repeat, repeat=args.repeat,
                            representative_frames_lazy=True, representative_state_cache_limit=2)
    if not payloads or deadline - time.monotonic() < 0.15:
        report["status"] = "partial"
        return result(reason="sampling consumed the bounded tuning budget; using safe initial resources")

    frames = _RepresentativeFrames(tiles, args)
    pages = max(1, math.ceil(len(paths) / CLIPS_PER_PAGE))
    estimate = sample.report.get("estimated_target_images_per_archive") or max(30, sample.report.get("target_images_seen", 0))
    estimated_images = max(len(payloads), len(paths) * estimate * args.sample_fps / args.source_fps)
    total_frames = max(1, pages * estimate * args.sample_fps * args.repeat / args.source_fps)
    report["estimated_work"] = dict(selected_images=estimated_images, output_frames=total_frames,
                                     pages=pages, estimated_target_images_per_archive=estimate)
    cpu = not configs[0].encoder.endswith("nvenc")
    base_sessions = 1 if cpu else (manual_sessions or 1)
    plans, specs = {}, {}
    for index, group in enumerate(groups):
        group_report = report["encoder_groups"][index]
        try:
            if len(group) == len(configs):
                base = strategy
            else:
                base = make_strategy(
                    resource_info, gpu_count=0 if cpu else len(group), cpu_encoder=cpu,
                    workers=getattr(args, "workers", None),
                    encoder_threads=getattr(args, "encoder_threads", None),
                    temp_dir=strategy.temp_dir, memory_gib=getattr(args, "memory_gib", None),
                    buffer_mib=getattr(args, "buffer_mib", None), cache_gib=getattr(args, "cache_gib", None))
            group_max = (base.decode_workers if manual_workers else
                         _memory_worker_limit(base, resource_info, len(group) * base_sessions))
            workers_to_try = [base.decode_workers] if manual_workers else list(dict.fromkeys(
                [base.decode_workers, max(1, base.decode_workers // 2), 1, 2, 4,
                 max(1, group_max // 2), group_max]))
            options = []
            for workers in workers_to_try:
                if workers > group_max:
                    continue
                threads = base.encoder_threads if getattr(args, "encoder_threads", None) is not None else (
                    max(1, resource_info.cpus - workers) if cpu else base.encoder_threads)
                options.append((workers, threads, base_sessions))
            if not cpu and manual_sessions is None:
                options.insert(1, (base.decode_workers, base.encoder_threads, 2))
                options.append((max(1, base.decode_workers // 2), base.encoder_threads, 2))
            if not options:
                raise ValueError("no resource-safe baseline is available for this group")
            # Check the baseline before reserving a shared trial opportunity.
            baseline_plan = _candidate_strategy(base, resource_info, *options[0][:2],
                                                len(group) * base_sessions if not cpu else 1)
            plans[index], specs[index] = base, list(dict.fromkeys(options))
            group_report["memory_plan"] = dict(decode_workers=base.decode_workers,
                                               encoder_threads=base.encoder_threads,
                                               encoder_workers=len(group) * base_sessions,
                                               memory_budget_bytes=base.resources.get("memory_budget_bytes"),
                                               encoder_reserve_bytes=baseline_plan.resources["encoder_reserve_bytes"],
                                               pending_bytes=base.pending_bytes,
                                               cache_budget_bytes=base.cache_budget_bytes,
                                               temp_dir=str(base.temp_dir))
        except Exception as exc:
            group_report.update(status="resource_plan_failed", reason=f"{type(exc).__name__}: {exc}")
    candidate_specs = [(index, *options[0], "baseline") for index, options in specs.items()]
    planned_trials = len(candidate_specs)
    refinements_added = False
    best = None
    last_trial_cost = None
    archives_sampled = max(1, sample.report.get("archives_examined", 1))
    estimated_io_floor = (sample.report.get("header_seconds", 0) * header_time_factor +
                          sample.report.get("read_seconds", 0)) * len(paths) / archives_sampled
    report["io_model"] = dict(header_time_factor=header_time_factor,
                              selected_payload_read_time_factor=1.0,
                              assumption="sampled seek-scan header time retained; bounded microbenchmark gain is not extrapolated beyond its per-tar discard budget; cache uncontrolled")
    log_root = Path(args.output) / "tuning-logs"
    log_root.mkdir(exist_ok=True)
    report["log_directory"] = str(log_root.name)
    # The encoder helper removes trial media. Keep the small diagnostic logs,
    # rather than returning paths into an already-deleted temporary directory.
    with nullcontext(log_root) as temporary:
        while True:
            if not candidate_specs:
                if refinements_added or best is None:
                    break
                winning_group = best[4]
                candidate_specs = [(winning_group, *option, "refinement") for option in specs[winning_group][1:]]
                planned_trials += len(candidate_specs)
                refinements_added = True
                if not candidate_specs:
                    break
            if deadline - time.monotonic() < 0.15:
                break
            if mode == "auto" and best is not None and last_trial_cost is not None:
                possible_gain = max(0.0, best[0] - estimated_io_floor)
                if possible_gain <= last_trial_cost:
                    report.update(early_stop_reason="estimated remaining gain cannot repay another joint trial",
                                  estimated_trial_cost_seconds=last_trial_cost,
                                  estimated_remaining_gain_seconds=possible_gain,
                                  estimated_io_floor_seconds=estimated_io_floor)
                    break
            group_index, workers, threads, sessions, phase = candidate_specs.pop(0)
            group = groups[group_index]
            base = plans[group_index]
            number = len(report["trials"])
            slots = 1 if cpu else len(group) * sessions
            # Baselines share the remaining budget rather than allowing the
            # first profile to consume every later profile's opportunity.
            remaining_baselines = 1 + sum(item[-1] == "baseline" for item in candidate_specs)
            trial_deadline = (min(deadline, time.monotonic() + (deadline - time.monotonic()) / remaining_baselines)
                              if phase == "baseline" and len(groups) > 1 else deadline)
            trial = dict(workers=workers, encoder_threads=threads, sessions_per_gpu=sessions,
                         success=False, error=None, phase=phase, encoder_group=group_index,
                         ffmpeg_profile=profile(group[0])[0], ffmpeg=group[0].ffmpeg,
                         gpu_indices=[c.gpu for c in group] if not cpu else [],
                         budget_remaining_seconds=max(0, trial_deadline - time.monotonic()))
            report["trials"].append(trial)
            if phase == "baseline":
                report["encoder_groups"][group_index]["baseline_trial"] = number
            try:
                candidate = _candidate_strategy(base, resource_info, workers, threads, slots)
                candidate_configs = [replace(c, threads=threads) for c in group]
                trial_dir = Path(temporary) / str(number)
                trial_dir.mkdir()
                trial["log_directory"] = str(trial_dir.relative_to(args.output))
                # Simultaneous decode/encode exposes host-CPU and memory-bandwidth
                # competition that isolated peak rates would miss.
                stop = threading.Event()
                ready = threading.Barrier(2)
                joint_started = time.monotonic()
                def decode_trial():
                    ready.wait()
                    return _decode_benchmark(payloads, workers, args.max_pixels, trial_deadline, stop)
                def encode_trial():
                    ready.wait()
                    try:
                        return encoder.benchmark_encoders(candidate_configs, frames, sessions, trial_deadline, trial_dir,
                                                          external_cancel=stop)
                    finally:
                        stop.set()
                joint = ThreadPoolExecutor(max_workers=2, thread_name_prefix="tune-joint")
                submitted_both = False
                try:
                    decode_future = joint.submit(decode_trial)
                    encode_future = joint.submit(encode_trial)
                    submitted_both = True
                    decoded = decode_future.result()
                    if not decoded.get("success"):
                        stop.set()
                    encoded = encode_future.result()
                except BaseException:
                    stop.set()
                    if not submitted_both:
                        ready.abort()
                    raise
                finally:
                    joint.shutdown(wait=True, cancel_futures=True)
                last_trial_cost = time.monotonic() - joint_started
                trial.update(decode=decoded, encode=encoded)
                if not decoded["success"] or not encoded.get("success"):
                    trial["error"] = decoded.get("error") or encoded.get("error") or "trial did not complete before deadline"
                    continue
                measurements = [decoded.get("images_per_second", 0), encoded.get("frames_per_second", 0),
                                encoded.get("elapsed_seconds", 0), encoded.get("frames", 0)]
                if not all(isinstance(value, (float, int)) and math.isfinite(value) and value > 0
                           for value in measurements):
                    trial["error"] = "trial returned a non-finite or non-positive measurement"
                    continue
                chunk, chunk_scores = _chunk_choice(encoded, total_frames, pages, args.output_fps, slots, manual_chunk)
                trial["chunk_model_candidates"] = chunk_scores
                startup = max(0.001, encoded.get("startup_seconds", 0))
                per_slot_rate = encoded["frames"] / max(0.001, encoded["elapsed_seconds"] - startup) / slots
                encode_seconds = _schedule_estimate(total_frames, pages, chunk, slots, per_slot_rate, startup)
                decode_seconds = estimated_images / decoded["images_per_second"]
                io_seconds = estimated_io_floor
                measured_mux = encoded.get("mux_seconds") if encoded.get("mux_success") else 0
                mux_seconds = max(0, measured_mux or 0) * max(1, math.ceil(total_frames / args.max_frames))
                predicted = max(io_seconds, decode_seconds, encode_seconds) + mux_seconds
                trial.update(success=True, chunk_frames=chunk, predicted_conversion_seconds=predicted,
                             predicted_total_seconds=predicted + time.monotonic() - start)
                if best is None or predicted < best[0]:
                    expanded = [replace(c, threads=threads) for c in group for _ in range(sessions)] if not cpu else candidate_configs
                    best = (predicted, candidate, expanded, chunk, group_index)
                logger.info("事前試験 profile=%s workers=%d threads=%d sessions/GPU=%d decode=%.1f画像/s encode=%.1ffps 推定変換=%.2f秒",
                            profile(group[0])[0], workers, threads, sessions,
                            decoded["images_per_second"], encoded["frames_per_second"], predicted)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                trial["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                if phase == "baseline":
                    report["encoder_groups"][group_index].update(
                        status="measured" if trial["success"] else "benchmark_failed",
                        reason=trial.get("error"))
    if best is None:
        report["status"] = "fallback"
        return result(reason="no complete successful joint trial; using the capability-tested safe configuration")
    report["status"] = "complete" if len(report["trials"]) == planned_trials and refinements_added else "partial"
    max_workers = best[1].decode_workers if manual_workers else _memory_worker_limit(best[1], resource_info, len(best[2]))
    report["chunk_selection"] = "measured startup/frame rates with scheduling model; chunk lengths are not all independently encoded"
    elapsed = time.monotonic() - start
    for trial in report["trials"]:
        if trial.get("success"):
            trial["predicted_total_seconds"] = trial["predicted_conversion_seconds"] + elapsed
    return result(best[1], best[2], best[3], "lowest predicted total completion time among successful safe trials", best[4])
