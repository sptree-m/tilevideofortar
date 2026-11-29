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
BOUNDED_FORWARD_GAP = 64 * 1024
BOUNDED_DISCARD_LIMIT = 16 * 1024 ** 2


class ResourceError(RuntimeError):
    """A page or selected payload exceeds the configured processing budget."""


class ImageDirAmbiguityError(ValueError):
    """More than one image-bearing directory matches a suffix selector."""


@dataclass
class ProbeSample:
    """Bounded real JPEG sequence and raw-I/O calibration regions."""
    payloads: list[bytes]
    report: dict
    io_regions: list[tuple[Path, int, int]] = field(default_factory=list)


class _ProbeLimit(RuntimeError):
    pass


class _ProbeFile:
    """Bound tar parser I/O, including oversized/nested PAX metadata records."""
    def __init__(self, source, deadline, scan_limit, header_limit, payload_limit):
        self.source = source
        self.deadline = deadline
        self.scan_limit = scan_limit
        self.header_limit = header_limit
        self.payload_limit = payload_limit
        self.header_reads = 0
        self.bytes_read = 0
        self.payload_read_bytes = 0
        self.highwater = 0
        self.phase = "header"

    def __getattr__(self, name):
        return getattr(self.source, name)

    def check(self):
        if time.monotonic() >= self.deadline:
            raise _ProbeLimit("deadline")

    def seek(self, offset, whence=0):
        self.check()
        if whence not in (0, 1):
            raise _ProbeLimit("unsupported_metadata_seek")
        target = offset if whence == 0 else self.source.tell() + offset
        if not 0 <= target <= self.scan_limit:
            raise _ProbeLimit("scan_byte_limit")
        self.highwater = max(self.highwater, target)
        return self.source.seek(target)

    def read(self, size=-1):
        self.check()
        position = self.source.tell()
        if size < 0 or position + size > self.scan_limit:
            raise _ProbeLimit("scan_byte_limit")
        if self.phase == "header":
            if size > 1024 * 1024:
                raise _ProbeLimit("metadata_record_limit")
            if size == tarfile.BLOCKSIZE and position % tarfile.BLOCKSIZE == 0:
                if self.header_reads >= self.header_limit:
                    raise _ProbeLimit("header_limit")
                self.header_reads += 1
        elif self.payload_read_bytes + size > self.payload_limit:
            raise _ProbeLimit("payload_byte_limit")
        data = self.source.read(size)
        self.bytes_read += len(data)
        if self.phase == "payload":
            self.payload_read_bytes += len(data)
        self.highwater = max(self.highwater, position + len(data))
        return data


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
    # Per-clip reader/writer wall times and application-level bytes. These can
    # be summed over a page. Decode waiting is the reader's blocked wall time,
    # not aggregate CPU time of overlapping decode workers.
    header_seconds: float = 0.0
    read_seconds: float = 0.0
    decode_wait_seconds: float = 0.0
    cache_write_seconds: float = 0.0
    read_bytes: int = 0
    header_read_bytes: int = 0
    payload_read_bytes: int = 0
    header_discard_bytes: int = 0
    header_seek_count: int = 0
    header_count: int = 0
    resolved_image_dir: str | None = None

    def add_error(self, message: str) -> None:
        self.error_count += 1
        if len(self.errors) < MAX_RECORDED_ERRORS:
            self.errors.append(message)


@dataclass
class _DiscardBudget:
    limit: int = BOUNDED_DISCARD_LIMIT
    used: int = 0


class _ReadModeFile:
    """Replace forward seeks with bounded discard reads when requested.

    Bytes count application reads, including discarded bytes; kernel read-ahead
    and the OS page cache are intentionally outside this measurement.
    """
    block_size = 1024 * 1024

    def __init__(self, source, mode="seek", cancel=None, *, discard_budget=None):
        if mode not in {"seek", "bounded", "sequential"}:
            raise ValueError("read_mode must be 'seek', 'bounded' or 'sequential'")
        self.source = source
        self.read_mode = mode
        self.cancel = cancel
        self.bytes_read = 0
        self.discard_bytes = 0
        self.seek_count = 0
        self.discard_budget = discard_budget if discard_budget is not None else _DiscardBudget()

    def __getattr__(self, name):
        return getattr(self.source, name)

    def read(self, size=-1):
        _check_cancel(self.cancel)
        data = self.source.read(size)
        self.bytes_read += len(data)
        return data

    def _seek_source(self, offset, whence=0):
        _check_cancel(self.cancel)
        # Count application-level underlying seek attempts, not physical HDD
        # movements: kernel buffering and device positioning are not observed.
        self.seek_count += 1
        return self.source.seek(offset, whence)

    def seek(self, offset, whence=0):
        _check_cancel(self.cancel)
        if self.read_mode == "seek" or whence not in (0, 1):
            return self._seek_source(offset, whence)
        current = self.source.tell()
        target = offset if whence == 0 else current + offset
        if target <= current:
            return self._seek_source(target)
        gap = target - current
        if self.read_mode == "bounded" and (gap > BOUNDED_FORWARD_GAP
                or gap > self.discard_budget.limit - self.discard_budget.used):
            return self._seek_source(target)
        while current < target:
            data = self.read(min(self.block_size, target - current))
            if not data:
                return self._seek_source(target)
            self.discard_bytes += len(data)
            if self.read_mode == "bounded":
                self.discard_budget.used += len(data)
            current += len(data)
        return current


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


def _validate_image_dir_mode(mode):
    if mode not in {"exact", "suffix"}:
        raise ValueError("image_dir_mode must be 'exact' or 'suffix'")


class _ImageDirectorySelector:
    """Resolve image-bearing ancestor directories using metadata only.

    A single image can witness two nested suffix matches. Keep diagnostic
    candidates bounded; after ambiguity is certain no image list is needed.
    Directory entries, links, and unsupported filenames never become witnesses.
    """
    candidate_limit = 16

    def __init__(self, image_dir, mode):
        _validate_image_dir_mode(mode)
        self.image_dir = image_dir
        self.mode = mode
        self.suffix = PurePosixPath(image_dir).parts
        self.candidates = set()
        self.candidate_overflow = False
        self.members = []

    @property
    def ambiguous(self):
        return self.candidate_overflow or len(self.candidates) > 1

    def add(self, member):
        if self.mode == "exact":
            name = _member_name(member, self.image_dir)
            if name is not None:
                self.members.append((name, member))
            return
        name = _member_name(member, "")
        if name is None:
            return
        parents = PurePosixPath(name).parts[:-1]
        matched = False
        width = len(self.suffix)
        for end in range(width, len(parents) + 1):
            if parents[end - width:end] != self.suffix:
                continue
            matched = True
            directory = "/".join(parents[:end])
            if directory not in self.candidates:
                if len(self.candidates) < self.candidate_limit:
                    self.candidates.add(directory)
                else:
                    self.candidate_overflow = True
        if self.ambiguous:
            self.members.clear()
        elif matched:
            self.members.append((name, member))

    def reject_ambiguity(self, path):
        if not self.ambiguous:
            return
        names = sorted(self.candidates, key=natural_key)
        shown = ", ".join(repr(name if len(name) <= 256 else name[:253] + "...") for name in names)
        if self.candidate_overflow:
            shown += ", ... (additional matching directories omitted)"
        raise ImageDirAmbiguityError(
            f"Ambiguous image-dir suffix {self.image_dir!r} in tar {str(path)!r}: {shown}. "
            "Use --image-dir-mode exact with a full relative path, or specify a longer suffix path."
        )

    def resolve(self, path):
        self.reject_ambiguity(path)
        if not self.members:
            return None, self.members
        directory = self.image_dir if self.mode == "exact" else next(iter(self.candidates))
        return directory, self.members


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
    read_mode="seek",
    image_dir_mode="exact",
):
    """One reader, parallel decoders, and one cache writer for a bounded page.

    Decode workers own only JPEG bytes and an RGB result; only this calling
    thread opens tar files and writes caches. Reading the next tar does not wait
    for the previous tar's decode jobs unless the shared queue budget is full.
    """
    prefix = _validate_preparation(image_dir, source_fps, sample_fps, max_member_bytes,
                                   max_pixels, pending_bytes, cache_limit_bytes)
    _validate_image_dir_mode(image_dir_mode)
    if read_mode not in {"seek", "bounded", "sequential"}:
        raise ValueError("read_mode must be 'seek', 'bounded' or 'sequential'")
    _check_cancel(cancel)
    owned_pool = decode_pool is None
    if owned_pool:
        decode_pool = ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1),
                                         thread_name_prefix="tarvideo-jpeg")
    # Besides the payload-byte budget, cap the number of completed RGB results.
    # Tiny JPEGs must not allow an unbounded number of 472-KB decoded frames.
    def max_jobs():
        # The adaptive pool proxy may change its current worker count while a
        # page is being read. Re-evaluate the queue bound on every submission.
        return max(1, 2 * getattr(decode_pool, "_max_workers", 1))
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
                write_start = time.monotonic()
                try:
                    output.close()  # Flush failures are output failures, not bad input.
                finally:
                    clips[index].cache_write_seconds += time.monotonic() - write_start
            if clips[index].elapsed_seconds == 0:
                clips[index].elapsed_seconds = time.monotonic() - started[index]

    def write_frame(index, sample_index, frame):
        if len(frame) != FRAME_BYTES:
            raise RuntimeError("decoder returned an invalid thumbnail frame size")
        output = outputs[index]
        write_start = time.monotonic()
        try:
            output.seek(sample_index * FRAME_BYTES)
            written = output.write(frame)
        finally:
            clips[index].cache_write_seconds += time.monotonic() - write_start
        if written != FRAME_BYTES:
            raise OSError("short thumbnail cache write")

    def reap(block=False, wait_owner=None):
        nonlocal pending_size
        if not pending:
            return
        _check_cancel(cancel)
        done = {future for future in pending if future.done()}
        wait_started = time.monotonic()
        waited = False
        while block and not done:
            waited = True
            _check_cancel(cancel)
            done, _ = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
        if waited:
            owner = wait_owner if wait_owner is not None else min(pending[future][0] for future in done)
            clips[owner].decode_wait_seconds += time.monotonic() - wait_started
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
            source_file = None
            measured_file = None
            try:
                if not path.name.lower().endswith(ARCHIVE_SUFFIXES):
                    clip.add_error("unsupported archive: only uncompressed .tar files are supported")
                    continue
                selector = _ImageDirectorySelector(prefix, image_dir_mode)
                header_started = time.monotonic()
                try:
                    # Wrap before TarFile parses its first header so even an
                    # initial parse failure has an exact application-byte count.
                    source_file = path.open("rb")
                    measured_file = _ReadModeFile(source_file, read_mode, cancel)
                    archive = tarfile.open(path, mode="r:", fileobj=measured_file)
                    while True:
                        _check_cancel(cancel)
                        member = archive.next()
                        if member is None:
                            break
                        clip.header_count += 1
                        selector.add(member)
                        # Keep only target-camera metadata. next() uses the byte
                        # offset, so unrelated header history is unnecessary.
                        archive.members.clear()
                except ImageDirAmbiguityError:
                    raise
                except ARCHIVE_READ_ERRORS + (ValueError,) as exc:
                    selector.reject_ambiguity(path)
                    clip.add_error(f"archive read failed: {exc}")
                    continue
                finally:
                    clip.header_seconds += time.monotonic() - header_started
                    if measured_file is not None:
                        clip.header_read_bytes = measured_file.bytes_read
                        clip.header_discard_bytes = measured_file.discard_bytes
                        clip.header_seek_count = measured_file.seek_count
                        # Sequential discard is a header-scan choice only.
                        # Selected images are sparse among all camera payloads;
                        # read them directly in increasing physical offset order.
                        measured_file.read_mode = "seek"

                clip.resolved_image_dir, members = selector.resolve(path)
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
                write_start = time.monotonic()
                try:
                    output = cache_path.open("w+b")
                    outputs[index] = output
                    created_files.append(cache_path)
                    output.truncate(required)
                finally:
                    clip.cache_write_seconds += time.monotonic() - write_start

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
                    while pending and (pending_size + member.size > pending_bytes or len(pending) >= max_jobs()):
                        reap(block=True, wait_owner=index)
                    reap()
                    _check_cancel(cancel)
                    read_start = time.monotonic()
                    read_error = None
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
                        read_error = exc
                    finally:
                        clip.read_seconds += time.monotonic() - read_start
                    if read_error is not None:
                        clip.add_error(f"{member.name}: {read_error}")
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
                if measured_file is not None:
                    clip.read_bytes = measured_file.bytes_read
                    clip.payload_read_bytes = clip.read_bytes - clip.header_read_bytes
                try:
                    if archive is not None:
                        archive.close()
                finally:
                    if source_file is not None:
                        source_file.close()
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
    read_mode: str = "seek",
    image_dir_mode: str = "exact",
) -> list[PreparedClip]:
    """Read tar files one at a time and decode selected images concurrently.

    read_mode controls header traversal; bounded reads at most 64-KiB gaps
    with a cumulative 16-MiB discard budget per tar. Selected payloads use
    direct forward-ordered seeks, regardless of the header traversal mode.
    """
    _validate_preparation(image_dir, source_fps, sample_fps, max_member_bytes,
                          max_pixels, pending_bytes, cache_limit_bytes)
    _validate_image_dir_mode(image_dir_mode)
    _check_cancel(cancel)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    pairs = [(Path(path), cache_dir / f"clip_{index:04d}.rgb") for index, path in enumerate(paths)]
    return _prepare_page(pairs, image_dir, source_fps, sample_fps, max_member_bytes,
                         max_pixels, cancel, decode_pool, pending_bytes, cache_limit_bytes, read_mode, image_dir_mode)


def prepare_clip(
    path: Path,
    image_dir: str,
    cache_path: Path,
    source_fps: float = 10,
    sample_fps: float = 1,
    max_member_bytes: int = 268435456,
    max_pixels: int = 100000000,
    cancel=None,
    read_mode: str = "seek",
    image_dir_mode: str = "exact",
) -> PreparedClip:
    """Compatibility wrapper preserving the caller's exact cache pathname."""
    return _prepare_page([(Path(path), Path(cache_path))], image_dir, source_fps,
                         sample_fps, max_member_bytes, max_pixels, cancel,
                         None, 512 * 1024 ** 2, 2 * 1024 ** 3, read_mode, image_dir_mode)[0]


def _probe_regions(offset_groups, span_limit=8 * 1024 ** 2, max_regions=2):
    regions, headers = [], []
    for path, offsets in offset_groups:
        group = []
        for offset in sorted(set(offsets)):
            if group and offset + 512 - group[0] > span_limit:
                if len(group) >= 2:
                    regions.append((path, group[0], group[-1] + 512))
                    headers.append(group)
                    if len(regions) >= max_regions:
                        return regions, headers
                group = []
            group.append(offset)
        if len(group) >= 2:
            regions.append((path, group[0], group[-1] + 512))
            headers.append(group)
            if len(regions) >= max_regions:
                break
    return regions, headers


def sample_for_tuning(
    paths,
    image_dir,
    deadline,
    max_payload_bytes=32 * 1024 ** 2,
    max_images=16,
    max_headers=2048,
    max_scan_bytes=256 * 1024 ** 2,
    logger=None,
    image_dir_mode="exact",
) -> ProbeSample:
    """Collect real target-camera JPEGs without unbounded archive indexing.

    Exact mode retains its early, every-tenth-JPEG sampling. Suffix mode must
    first finish the bounded metadata scan, then selects every tenth JPEG in
    natural order and reads those payloads in physical order. An incomplete
    suffix scan never supplies an unconfirmed camera to the startup trial.
    """
    prefix = normalize_image_dir(image_dir)
    if not prefix:
        raise ValueError("image-dir must select one camera folder")
    _validate_image_dir_mode(image_dir_mode)
    if min(max_payload_bytes, max_images, max_headers, max_scan_bytes) <= 0:
        raise ValueError("tuning sample limits must be positive")
    if not math.isfinite(deadline):
        raise ValueError("tuning deadline must be finite")
    started = time.monotonic()
    report = dict(status="fallback", reason="no_target_jpegs", cache_state="uncontrolled",
                  elapsed_seconds=0.0, header_seconds=0.0, read_seconds=0.0,
                  header_count=0, header_reads=0, read_bytes=0, payload_bytes=0,
                  payload_read_bytes=0, scan_bytes=0, images=0, archives_examined=0,
                  archives_completed=0, target_images_seen=0, target_jpegs_seen=0,
                  estimated_target_images_per_archive=None, count_complete=False,
                  image_dir_mode=image_dir_mode, resolved_directories=[],
                  limits=dict(payload_bytes=max_payload_bytes, images=max_images,
                              headers=max_headers, scan_bytes=max_scan_bytes), diagnostics=[])
    collected = []
    offset_groups = []
    completed_counts = []
    stop = False

    def sample_member(archive, measured, member, name, path_index):
        """Read a previously selected member within the shared payload budget."""
        nonlocal stop
        remaining_payload = max_payload_bytes - report["payload_read_bytes"] - measured.payload_read_bytes
        if member.size <= 0 or member.size > remaining_payload or member.sparse is not None:
            if len(report["diagnostics"]) < 16:
                report["diagnostics"].append(f"JPEG not sampled (size/budget): {member.name}")
            return
        measured.phase = "payload"
        read_start = time.monotonic()
        try:
            image = archive.extractfile(member)
            if image is None:
                return
            blocks, remaining = [], member.size
            with image:
                while remaining:
                    measured.check()
                    block = image.read(min(1024 * 1024, remaining))
                    if not block:
                        raise tarfile.ReadError("truncated sampled JPEG")
                    blocks.append(block)
                    remaining -= len(block)
            payload = b"".join(blocks)
            if payload.startswith(b"\xff\xd8"):
                collected.append((path_index, name, member.offset, payload))
            elif len(report["diagnostics"]) < 16:
                report["diagnostics"].append(f"invalid JPEG signature: {member.name}")
        finally:
            report["read_seconds"] += time.monotonic() - read_start
            measured.phase = "header"
        if len(collected) >= max_images:
            report["reason"] = "image_limit"
            stop = True
        elif report["payload_read_bytes"] + measured.payload_read_bytes >= max_payload_bytes:
            report["reason"] = "payload_byte_limit"
            stop = True

    for path_index, path in enumerate(paths):
        if time.monotonic() >= deadline:
            report["reason"] = "deadline"
            break
        if report["header_reads"] >= max_headers or report["scan_bytes"] >= max_scan_bytes:
            report["reason"] = "scan_budget"
            break
        path = Path(path)
        if not path.name.lower().endswith(ARCHIVE_SUFFIXES):
            continue
        report["archives_examined"] += 1
        measured = None
        offsets = []
        target_count, jpeg_count = 0, 0
        archive_complete = False
        resolved_dir = None
        selector = _ImageDirectorySelector(prefix, image_dir_mode)
        try:
            with path.open("rb") as source:
                measured = _ProbeFile(source, deadline,
                                      max_scan_bytes - report["scan_bytes"],
                                      max_headers - report["header_reads"],
                                      max_payload_bytes - report["payload_read_bytes"])
                header_start = time.monotonic()
                try:
                    archive = tarfile.open(fileobj=measured, mode="r:")
                finally:
                    report["header_seconds"] += time.monotonic() - header_start
                with archive:
                    while True:
                        header_start = time.monotonic()
                        measured.phase = "header"
                        try:
                            member = archive.next()
                        finally:
                            report["header_seconds"] += time.monotonic() - header_start
                        if member is None:
                            archive_complete = True
                            break
                        report["header_count"] += 1
                        offsets.append(member.offset)
                        if image_dir_mode == "suffix":
                            selector.add(member)
                            archive.members.clear()
                            continue
                        name = _member_name(member, prefix)
                        archive.members.clear()
                        if name is None:
                            continue
                        target_count += 1
                        resolved_dir = prefix
                        if PurePosixPath(name).suffix.lower() not in {".jpg", ".jpeg"}:
                            continue
                        jpeg_count += 1
                        if (jpeg_count - 1) % 10:
                            continue
                        sample_member(archive, measured, member, name, path_index)
                        if stop:
                            break
                    if image_dir_mode == "suffix" and archive_complete:
                        # No payload can be read before the whole directory
                        # namespace has been checked, even when max_images=1.
                        resolved_dir, members = selector.resolve(path)
                        target_count = len(members)
                        jpegs = sorted(
                            ((name, member) for name, member in members
                             if PurePosixPath(name).suffix.lower() in {".jpg", ".jpeg"}),
                            key=lambda item: (natural_key(item[0]), item[1].offset))
                        jpeg_count = len(jpegs)
                        selected = jpegs[::10][:max_images - len(collected)]
                        for name, member in sorted(selected, key=lambda item: item[1].offset_data):
                            sample_member(archive, measured, member, name, path_index)
                            if stop:
                                break
        except _ProbeLimit as exc:
            selector.reject_ambiguity(path)
            report["reason"] = str(exc)
            stop = True
        except ImageDirAmbiguityError:
            raise
        except ARCHIVE_READ_ERRORS + (ValueError, RecursionError) as exc:
            selector.reject_ambiguity(path)
            if len(report["diagnostics"]) < 16:
                report["diagnostics"].append(f"{path.name}: {type(exc).__name__}: {exc}")
            report["reason"] = "input_error"
        finally:
            report["target_images_seen"] += target_count
            report["target_jpegs_seen"] += jpeg_count
            if measured is not None:
                report["header_reads"] += measured.header_reads
                report["read_bytes"] += measured.bytes_read
                report["payload_read_bytes"] += measured.payload_read_bytes
                report["scan_bytes"] += measured.highwater
            offset_groups.append((path, offsets))
            if archive_complete:
                report["archives_completed"] += 1
                completed_counts.append(target_count)
            report["resolved_directories"].append(
                dict(tar_path=str(path), image_dir=resolved_dir,
                     resolution_complete=archive_complete if image_dir_mode == "suffix" else True))
        if stop:
            break
    collected.sort(key=lambda item: (item[0], natural_key(item[1]), item[2]))
    payloads = [item[3] for item in collected]
    regions, region_headers = _probe_regions(offset_groups)
    report["region_header_offsets"] = region_headers
    report["images"] = len(payloads)
    report["payload_bytes"] = sum(map(len, payloads))
    report["count_complete"] = bool(completed_counts) and report["archives_completed"] == report["archives_examined"]
    if completed_counts:
        report["estimated_target_images_per_archive"] = sum(completed_counts) / len(completed_counts)
    if payloads:
        report["status"] = "sampled"
        if report["reason"] == "no_target_jpegs":
            report["reason"] = "bounded_sequence_collected"
    report["elapsed_seconds"] = time.monotonic() - started
    if logger is not None:
        logger.info("JPEG tuning sample: %s, images=%d headers=%d scan_bytes=%d cache=uncontrolled",
                    report["reason"], len(payloads), report["header_count"], report["scan_bytes"])
    return ProbeSample(payloads, report, regions)



class _CalibrationReadFile:
    """Apply the shared trial deadline/read budget below the production policy."""
    def __init__(self, source, deadline, budget):
        self.source = source
        self.deadline = deadline
        self.budget = budget

    def __getattr__(self, name):
        return getattr(self.source, name)

    def check(self):
        if time.monotonic() >= self.deadline:
            raise _ProbeLimit("deadline")

    def seek(self, offset, whence=0):
        self.check()
        return self.source.seek(offset, whence)

    def read(self, size=-1):
        self.check()
        if size < 0 or self.budget["used"] + size > self.budget["limit"]:
            raise _ProbeLimit("read_byte_limit")
        data = self.source.read(size)
        self.budget["used"] += len(data)
        return data


def benchmark_read_modes(sample: ProbeSample, deadline) -> dict:
    """Compare seek and the exact bounded policy used for production headers.

    Candidate order alternates between disjoint regions. The bounded candidate
    shares its discard allowance across every region of the same tar. Cache
    state is uncontrolled; no global cache flush or input modification occurs.
    """
    if not math.isfinite(deadline):
        raise ValueError("read calibration deadline must be finite")
    started = time.monotonic()
    result = dict(selected_mode="seek", chosen_mode="seek", reason="no_comparable_regions",
                  cache_state="uncontrolled", trials=[], elapsed_seconds=0.0,
                  byte_limit=32 * 1024 ** 2, chosen_from_trials=False,
                  trial_order="alternated_by_disjoint_region",
                  bounded_policy=dict(max_forward_gap_bytes=BOUNDED_FORWARD_GAP,
                                      per_tar_discard_limit_bytes=BOUNDED_DISCARD_LIMIT,
                                      budget_scope="shared_across_regions_per_tar", phase="headers_only"))
    read_budget = {"limit": result["byte_limit"], "used": 0}
    discard_budgets = {}
    paired = {"seek": 0.0, "bounded": 0.0}
    pairs = 0
    any_failed = False
    header_sets = sample.report.get("region_header_offsets", [])
    for index, (path, start, end) in enumerate(sample.io_regions[:2]):
        if time.monotonic() >= deadline:
            result["reason"] = "deadline"
            break
        if start < 0 or end <= start or end - start > 8 * 1024 ** 2:
            continue
        offsets = header_sets[index] if index < len(header_sets) else [start, max(start, end - 512)]
        offsets = sorted(set(offset for offset in offsets if start <= offset <= end - 512))
        if len(offsets) < 2:
            continue
        key = str(Path(path).resolve())
        if key not in discard_budgets:
            discard_budgets[key] = _DiscardBudget()
        shared_discard = discard_budgets[key]
        region_results = {}
        modes = ("seek", "bounded") if index % 2 == 0 else ("bounded", "seek")
        for mode in modes:
            trial = dict(mode=mode, region=index, status="failed", elapsed_seconds=0.0,
                         bytes=0, header_reads=0, discard_bytes=0, seek_count=0,
                         discard_budget_before=shared_discard.used if mode == "bounded" else 0,
                         cache_state="uncontrolled", error=None)
            measured = None
            trial_started = time.monotonic()
            try:
                if time.monotonic() >= deadline:
                    raise _ProbeLimit("deadline")
                with Path(path).open("rb") as source:
                    guarded = _CalibrationReadFile(source, deadline, read_budget)
                    # Region relocation is not a header gap in either policy.
                    guarded.seek(start)
                    measured = _ReadModeFile(guarded, mode=mode,
                                             discard_budget=shared_discard if mode == "bounded" else None)
                    for offset in offsets:
                        measured.seek(offset)
                        data = measured.read(512)
                        if len(data) != 512:
                            raise OSError("short calibration header read")
                        trial["header_reads"] += 1
                trial["status"] = "success"
            except (OSError, ValueError, _ProbeLimit) as exc:
                trial["error"] = f"{type(exc).__name__}: {exc}"
                any_failed = True
            finally:
                if measured is not None:
                    trial.update(bytes=measured.bytes_read, discard_bytes=measured.discard_bytes,
                                 seek_count=measured.seek_count)
                trial["discard_budget_after"] = shared_discard.used if mode == "bounded" else 0
            trial["elapsed_seconds"] = time.monotonic() - trial_started
            result["trials"].append(trial)
            region_results[mode] = trial
        if all(region_results[mode]["status"] == "success" for mode in ("seek", "bounded")):
            pairs += 1
            for mode in paired:
                paired[mode] += region_results[mode]["elapsed_seconds"]
    if pairs and not any_failed and paired["seek"] > 0:
        improvement = 1 - paired["bounded"] / paired["seek"]
        result["relative_improvement"] = improvement
        result["paired_regions"] = pairs
        result["chosen_from_trials"] = True
        if improvement >= 0.15:
            result.update(selected_mode="bounded", chosen_mode="bounded", reason="measured_at_least_15_percent_faster")
        else:
            result["reason"] = "seek_default_below_15_percent_improvement"
    elif any_failed:
        result["reason"] = "failed_or_incomplete_trials_fallback_seek"
    result["discard_bytes_per_tar"] = {key: budget.used for key, budget in discard_budgets.items()}
    result["read_bytes"] = read_budget["used"]
    result["elapsed_seconds"] = time.monotonic() - started
    return result
