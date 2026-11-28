"""Discover archives and decode only the sampled images into bounded disk caches.

Only uncompressed tar archives are supported. A header scan finds the one
requested camera folder; selected images are read directly by physical member
position. No member is extracted into the filesystem.
"""
from __future__ import annotations

from concurrent.futures import CancelledError, FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from fractions import Fraction
from io import BytesIO
import math
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
import time

from PIL import Image, ImageDraw, ImageOps


IMAGE_WIDTH = 480
IMAGE_HEIGHT = 328
FRAME_BYTES = IMAGE_WIDTH * IMAGE_HEIGHT * 3
ARCHIVE_SUFFIXES = (".tar",)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
MAX_RECORDED_ERRORS = 100
ARCHIVE_READ_ERRORS = (tarfile.TarError, OSError, EOFError)


class ResourceError(RuntimeError):
    """A page or selected payload exceeds the configured processing budget."""


@dataclass
class PreparedClip:
    path: Path
    cache_path: Path
    image_count: int = 0
    sample_count: int = 0
    valid_count: int = 0
    errors: list[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    error_count: int = 0
    physical_reads: int = 0
    peak_pending_bytes: int = 0

    def add_error(self, message: str) -> None:
        self.error_count += 1
        if len(self.errors) < MAX_RECORDED_ERRORS:
            self.errors.append(message)


def natural_key(value: object) -> tuple:
    """Case-insensitive numeric ordering, with an exact deterministic tie break."""
    text = str(value)
    chunks = tuple(
        (1, int(piece)) if index % 2 else (0, piece)
        for index, piece in enumerate(re.split(r"([0-9]+)", text.casefold()))
    )
    return chunks, text


def normalize_image_dir(value: str) -> str:
    """Return a safe POSIX archive-relative prefix, without a trailing slash."""
    if "\x00" in value:
        raise ValueError("image-dir cannot contain NUL")
    if value.startswith("/") or re.match(r"^[A-Za-z]:[/\\]", value):
        raise ValueError("image-dir must be relative to the tar root")
    if ".." in value.split("/"):
        raise ValueError("image-dir cannot contain '..'")
    normalized = str(PurePosixPath(value))
    return "" if normalized == "." else normalized.rstrip("/")


def discover_archives(root: Path, depth: int = 4) -> list[Path]:
    """Find archives through directory depth ``depth``, without following links."""
    root = Path(root)
    if depth < 0:
        raise ValueError("depth must be nonnegative")
    if not root.is_dir():
        raise ValueError(f"input is not a directory: {root}")
    archives: list[Path] = []
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        directory, level = stack.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.is_symlink():
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if level < depth:
                        stack.append((Path(entry.path), level + 1))
                elif entry.is_file(follow_symlinks=False) and entry.name.lower().endswith(ARCHIVE_SUFFIXES):
                    archives.append(Path(entry.path))
    return sorted(archives, key=lambda path: natural_key(path.relative_to(root).as_posix()))


def _check_cancel(cancel) -> None:
    if cancel is not None and cancel.is_set():
        raise CancelledError("archive preprocessing cancelled")


def _member_name(member: tarfile.TarInfo, prefix: str) -> str | None:
    if not member.isfile():
        return None
    try:
        name = normalize_image_dir(member.name)
    except ValueError:
        return None
    if prefix and not name.startswith(prefix + "/"):
        return None
    if PurePosixPath(name).suffix.lower() not in IMAGE_SUFFIXES:
        return None
    return name


def _sample_indices(count: int, source_fps: float, sample_fps: float) -> list[int]:
    ratio = Fraction(str(source_fps)) / Fraction(str(sample_fps))
    sample_count = (count * ratio.denominator + ratio.numerator - 1) // ratio.numerator
    return [index * ratio.numerator // ratio.denominator for index in range(sample_count)]


def _error_frame() -> bytes:
    image = Image.new("RGB", (IMAGE_WIDTH, IMAGE_HEIGHT), "black")
    draw = ImageDraw.Draw(image)
    draw.text((IMAGE_WIDTH // 2, IMAGE_HEIGHT // 2), "IMAGE ERROR", fill="white", anchor="mm", font_size=20)
    return image.tobytes()


def _decode_image(payload: bytes, max_pixels: int) -> bytes:
    # Pillow's own process-global limit remains enabled as an additional guard.
    # Do not change it here: preprocessing may run in several threads.
    with Image.open(BytesIO(payload)) as source:
        width, height = source.size
        if width <= 0 or height <= 0 or width * height > max_pixels:
            raise ValueError(f"image dimensions exceed limit: {width}x{height} > {max_pixels} pixels")
        # Choose the actual fitted dimensions before JPEG DCT downsampling.
        # Asking draft for a square 480x480 target needlessly decodes 4x as
        # many pixels for common 8-MP landscape images. EXIF-swapped axes
        # change the fitted dimensions, while draft still uses source axes.
        if source.format == "JPEG":
            swapped = source.getexif().get(274, 1) in (5, 6, 7, 8)
            display_width, display_height = (height, width) if swapped else (width, height)
            scale = min(1, IMAGE_WIDTH / display_width, IMAGE_HEIGHT / display_height)
            source.draft("RGB", (max(1, math.ceil(width * scale)), max(1, math.ceil(height * scale))))
        oriented = ImageOps.exif_transpose(source)
        try:
            oriented.thumbnail((IMAGE_WIDTH, IMAGE_HEIGHT), Image.Resampling.BILINEAR)
            has_alpha = "A" in oriented.getbands() or "transparency" in oriented.info
            converted = oriented.convert("RGBA" if has_alpha else "RGB")
            try:
                tile = Image.new("RGB", (IMAGE_WIDTH, IMAGE_HEIGHT), "black")
                tile.paste(
                    converted,
                    ((IMAGE_WIDTH - converted.width) // 2, (IMAGE_HEIGHT - converted.height) // 2),
                    converted if has_alpha else None,
                )
                return tile.tobytes()
            finally:
                converted.close()
        finally:
            if oriented is not source:
                oriented.close()



def _validate_preparation(image_dir, source_fps, sample_fps, max_member_bytes, max_pixels,
                          pending_bytes, cache_limit_bytes):
    prefix = normalize_image_dir(image_dir)
    if not prefix:
        raise ValueError("image-dir must select one camera folder; the tar root is not allowed")
    if not all(math.isfinite(value) and value > 0 for value in (source_fps, sample_fps)):
        raise ValueError("source-fps and sample-fps must be finite and positive")
    if sample_fps > source_fps:
        raise ValueError("sample-fps cannot exceed source-fps")
    if min(max_member_bytes, max_pixels, pending_bytes, cache_limit_bytes) <= 0:
        raise ValueError("resource limits must be positive")
    return prefix


def _prepare_page(
    path_pairs,
    image_dir,
    source_fps,
    sample_fps,
    max_member_bytes,
    max_pixels,
    cancel,
    decode_pool,
    pending_bytes,
    cache_limit_bytes,
):
    """One reader, parallel decoders, and one cache writer for a bounded page.

    Decode workers own only JPEG bytes and an RGB result; only this calling
    thread opens tar files and writes caches. Reading the next tar does not wait
    for the previous tar's decode jobs unless the shared queue budget is full.
    """
    prefix = _validate_preparation(image_dir, source_fps, sample_fps, max_member_bytes,
                                   max_pixels, pending_bytes, cache_limit_bytes)
    _check_cancel(cancel)
    owned_pool = decode_pool is None
    if owned_pool:
        decode_pool = ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1),
                                         thread_name_prefix="tarvideo-jpeg")
    # Besides the payload-byte budget, cap the number of completed RGB results.
    # Tiny JPEGs must not allow an unbounded number of 472-KB decoded frames.
    max_jobs = max(1, 2 * getattr(decode_pool, "_max_workers", 1))
    pending = {}
    pending_size = 0
    peak_pending = 0
    cache_bytes = 0
    clips = []
    started = []
    reader_done = []
    jobs_per_clip = []
    outputs = {}
    created_files = []
    error_frame = _error_frame()
    image_errors = ARCHIVE_READ_ERRORS + (ValueError, SyntaxError,
                    Image.DecompressionBombError, Image.DecompressionBombWarning)

    def finish_clip(index):
        if reader_done[index] and jobs_per_clip[index] == 0:
            output = outputs.pop(index, None)
            if output is not None:
                output.close()  # Flush failures are output failures, not bad input.
            if clips[index].elapsed_seconds == 0:
                clips[index].elapsed_seconds = time.monotonic() - started[index]

    def write_frame(index, sample_index, frame):
        if len(frame) != FRAME_BYTES:
            raise RuntimeError("decoder returned an invalid thumbnail frame size")
        output = outputs[index]
        output.seek(sample_index * FRAME_BYTES)
        written = output.write(frame)
        if written != FRAME_BYTES:
            raise OSError("short thumbnail cache write")

    def reap(block=False):
        nonlocal pending_size
        if not pending:
            return
        _check_cancel(cancel)
        done = {future for future in pending if future.done()}
        while block and not done:
            _check_cancel(cancel)
            done, _ = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
        # Stable error ordering within each completed group simplifies diagnostics.
        for future in sorted(done, key=lambda item: pending[item][:2]):
            index, sample_index, member_name, byte_count = pending.pop(future)
            pending_size -= byte_count
            try:
                frame = future.result()
            except image_errors as exc:
                clips[index].add_error(f"{member_name}: {exc}")
                frame = error_frame
            else:
                clips[index].valid_count += 1
            write_frame(index, sample_index, frame)
            jobs_per_clip[index] -= 1
            finish_clip(index)

    def decode(payload):
        _check_cancel(cancel)
        frame = _decode_image(payload, max_pixels)
        _check_cancel(cancel)
        return frame

    try:
        for path, cache_path in path_pairs:
            _check_cancel(cancel)
            # Consume ready RGB results before beginning another header scan.
            reap()
            path, cache_path = Path(path), Path(cache_path)
            index = len(clips)
            clip = PreparedClip(path, cache_path)
            clips.append(clip)
            started.append(time.monotonic())
            reader_done.append(False)
            jobs_per_clip.append(0)
            archive = None
            try:
                if not path.name.lower().endswith(ARCHIVE_SUFFIXES):
                    clip.add_error("unsupported archive: only uncompressed .tar files are supported")
                    continue
                members = []
                try:
                    archive = tarfile.open(path, mode="r:")
                    while True:
                        _check_cancel(cancel)
                        member = archive.next()
                        if member is None:
                            break
                        name = _member_name(member, prefix)
                        if name is not None:
                            members.append((name, member))
                        # Keep only target-camera metadata. next() uses the byte
                        # offset, so unrelated header history is unnecessary.
                        archive.members.clear()
                except ARCHIVE_READ_ERRORS + (ValueError,) as exc:
                    clip.add_error(f"archive read failed: {exc}")
                    continue

                members.sort(key=lambda item: (natural_key(item[0]), item[1].offset))
                clip.image_count = len(members)
                selected = [members[sample][1]
                            for sample in _sample_indices(len(members), source_fps, sample_fps)]
                clip.sample_count = len(selected)
                if not selected:
                    clip.add_error(f"no supported images in image-dir {image_dir!r}")
                    continue

                required = clip.sample_count * FRAME_BYTES
                if cache_bytes + required > cache_limit_bytes:
                    raise ResourceError(
                        f"page thumbnail cache requires {cache_bytes + required} bytes, exceeding "
                        f"cache budget {cache_limit_bytes}; increase the page cache budget or reduce "
                        "sample-fps / source clip length"
                    )
                cache_bytes += required
                output = cache_path.open("w+b")
                outputs[index] = output
                created_files.append(cache_path)
                output.truncate(required)

                # Sample slots remain in natural temporal order, but HDD reads
                # progress forward through physical tar offsets after one rewind.
                physical_order = sorted(enumerate(selected), key=lambda item: (item[1].offset_data, item[0]))
                for sample_index, member in physical_order:
                    _check_cancel(cancel)
                    if member.size < 0 or member.size > max_member_bytes or member.sparse is not None:
                        reason = ("sparse image members are unsupported" if member.sparse is not None
                                  else f"member size {member.size} exceeds limit {max_member_bytes}")
                        clip.add_error(f"{member.name}: {reason}")
                        write_frame(index, sample_index, error_frame)
                        continue
                    if member.size > pending_bytes:
                        raise ResourceError(
                            f"selected JPEG/image {member.name!r} requires {member.size} bytes, "
                            f"exceeding pending JPEG budget {pending_bytes}; increase the pending "
                            "byte budget (or reduce the input image size)"
                        )
                    while pending and (pending_size + member.size > pending_bytes or len(pending) >= max_jobs):
                        reap(block=True)
                    reap()
                    _check_cancel(cancel)
                    try:
                        extracted = archive.extractfile(member)
                        if extracted is None:
                            raise ValueError("member cannot be read")
                        with extracted:
                            payload = extracted.read(member.size)
                        clip.physical_reads += 1
                        if len(payload) != member.size:
                            raise ValueError(f"truncated member: expected {member.size}, got {len(payload)}")
                    except image_errors as exc:
                        clip.add_error(f"{member.name}: {exc}")
                        write_frame(index, sample_index, error_frame)
                        continue
                    future = decode_pool.submit(decode, payload)
                    pending[future] = (index, sample_index, member.name, len(payload))
                    pending_size += len(payload)
                    peak_pending = max(peak_pending, pending_size)
                    jobs_per_clip[index] += 1
                    # The queued WorkItem owns these bytes now. Do not retain a
                    # second reference while waiting on the next input payload.
                    del payload
                    reap()
            finally:
                if archive is not None:
                    archive.close()
                reader_done[index] = True
                finish_clip(index)
        while pending:
            reap(block=True)
        for clip in clips:
            clip.peak_pending_bytes = peak_pending
        return clips
    except BaseException:
        # Decode workers never touch tar handles or cache files. Cancel queued
        # jobs and drain running ones before closing/deleting their page caches.
        for future in pending:
            future.cancel()
        while pending:
            # Executor.shutdown(cancel_futures=True) can leave queued futures in
            # CANCELLED rather than CANCELLED_AND_NOTIFIED. done() recognises
            # both; relying only on wait() could otherwise stall cleanup.
            done = {future for future in pending if future.done()}
            if not done:
                done, _ = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
            for future in done:
                pending.pop(future)
        for output in outputs.values():
            try:
                output.close()
            except OSError:
                pass
        outputs.clear()
        for cache_path in created_files:
            try:
                cache_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    finally:
        if owned_pool:
            decode_pool.shutdown(wait=True, cancel_futures=True)


def prepare_page(
    paths: list[Path],
    image_dir: str,
    cache_dir: Path,
    source_fps: float = 10,
    sample_fps: float = 1,
    max_member_bytes: int = 268435456,
    max_pixels: int = 100000000,
    cancel=None,
    decode_pool: ThreadPoolExecutor | None = None,
    pending_bytes: int = 512 * 1024 ** 2,
    cache_limit_bytes: int = 2 * 1024 ** 3,
) -> list[PreparedClip]:
    """Read tar files one at a time and decode selected images concurrently."""
    _validate_preparation(image_dir, source_fps, sample_fps, max_member_bytes,
                          max_pixels, pending_bytes, cache_limit_bytes)
    _check_cancel(cancel)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    pairs = [(Path(path), cache_dir / f"clip_{index:04d}.rgb") for index, path in enumerate(paths)]
    return _prepare_page(pairs, image_dir, source_fps, sample_fps, max_member_bytes,
                         max_pixels, cancel, decode_pool, pending_bytes, cache_limit_bytes)


def prepare_clip(
    path: Path,
    image_dir: str,
    cache_path: Path,
    source_fps: float = 10,
    sample_fps: float = 1,
    max_member_bytes: int = 268435456,
    max_pixels: int = 100000000,
    cancel=None,
) -> PreparedClip:
    """Compatibility wrapper preserving the caller's exact cache pathname."""
    return _prepare_page([(Path(path), Path(cache_path))], image_dir, source_fps,
                         sample_fps, max_member_bytes, max_pixels, cancel,
                         None, 512 * 1024 ** 2, 2 * 1024 ** 3)[0]
