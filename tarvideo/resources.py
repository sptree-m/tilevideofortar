"""Read resource limits and make a bounded execution plan without writing files."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from io import StringIO
import math
import os
from pathlib import Path
import shutil
import subprocess

from .process_env import external_command_env
import tempfile


MIB = 1024 ** 2
GIB = 1024 ** 3
DECODE_WORKER_BYTES = 64 * MIB
TYPICAL_PAGE_BYTES = 480 * 328 * 3 * 30 * 47


@dataclass
class ResourceInfo:
    cpus: int
    available_memory_bytes: int
    gpu_indices: list[int]
    gpu_names: list[str]
    notes: list[str]


@dataclass
class Strategy:
    decode_workers: int
    encoder_threads: int
    encoder_workers: int
    pending_bytes: int
    cache_budget_bytes: int
    cache_per_page_bytes: int
    temp_dir: Path
    max_cached_pages: int
    notes: list[str]
    resources: dict

    def to_dict(self) -> dict:
        result = asdict(self)
        result["temp_dir"] = str(self.temp_dir)
        return result


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None


def _cgroup_directories(controller: str | None) -> list[Path]:
    """Include ancestor limits and namespace-root mount layouts for v1/v2."""
    records = (_read_text(Path("/proc/self/cgroup")) or "").splitlines()
    if controller is None:
        roots = [Path("/sys/fs/cgroup")]
    elif controller == "cpu":
        roots = [Path("/sys/fs/cgroup/cpu"), Path("/sys/fs/cgroup/cpu,cpuacct")]
    else:
        roots = [Path("/sys/fs/cgroup") / controller]
    relative_paths: list[Path] = []
    for record in records:
        pieces = record.split(":", 2)
        if len(pieces) != 3:
            continue
        _, controllers, group = pieces
        if (controller is None and controllers) or (controller is not None and controller not in controllers.split(",")):
            continue
        relative = Path(group.lstrip("/"))
        if ".." not in relative.parts:
            relative_paths.append(relative)
    found: list[Path] = []
    for root in roots:
        for relative in relative_paths:
            current = root / relative
            while True:
                if current not in found:
                    found.append(current)
                if current == root:
                    break
                current = current.parent
        if root not in found:
            found.append(root)
    return found


def _cpu_quota_limits() -> list[float]:
    limits = []
    for directory in _cgroup_directories(None):
        value = _read_text(directory / "cpu.max")
        if value:
            try:
                quota, period = value.split()
                if quota != "max" and int(quota) > 0 and int(period) > 0:
                    limits.append(int(quota) / int(period))
            except (ValueError, OverflowError):
                continue
    for directory in _cgroup_directories("cpu"):
        try:
            quota = int(_read_text(directory / "cpu.cfs_quota_us") or "-1")
            period = int(_read_text(directory / "cpu.cfs_period_us") or "0")
            if quota > 0 and period > 0:
                limits.append(quota / period)
        except (ValueError, OverflowError):
            continue
    return limits


def _cgroup_memory_remaining() -> list[int]:
    remaining = []
    pairs = [(directory, "memory.max", "memory.current")
             for directory in _cgroup_directories(None)]
    pairs.extend((directory, "memory.limit_in_bytes", "memory.usage_in_bytes")
                 for directory in _cgroup_directories("memory"))
    for directory, maximum_name, current_name in pairs:
        maximum = _read_text(directory / maximum_name)
        current = _read_text(directory / current_name)
        if maximum is None or current is None or maximum == "max":
            continue
        try:
            limit, used = int(maximum), int(current)
            # v1 reports an enormous sentinel when memory is unlimited.
            if 0 < limit < 2 ** 60 and used >= 0:
                remaining.append(max(0, limit - used))
        except ValueError:
            continue
    return remaining


def _available_host_memory(notes: list[str]) -> int:
    values = {}
    for line in (_read_text(Path("/proc/meminfo")) or "").splitlines():
        try:
            name, value = line.split(":", 1)
            values[name] = int(value.split()[0]) * 1024
        except (ValueError, IndexError):
            continue
    if "MemAvailable" in values:
        return max(0, values["MemAvailable"])
    if "MemFree" in values:
        notes.append("MemAvailableがなく、MemFree/Buffer/Cacheから空きRAMを概算しました。")
        return sum(values.get(key, 0) for key in ("MemFree", "Buffers", "Cached"))
    try:
        result = int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
        if result > 0:
            notes.append("/proc/meminfoがなく、sysconfから空きRAMを概算しました。")
            return result
    except (OSError, ValueError, TypeError):
        pass
    notes.append("空きRAMを取得できないため、保守的な1GiBを初期値にしました。")
    return GIB


def inspect_resources() -> ResourceInfo:
    notes: list[str] = []
    cpus = max(1, os.cpu_count() or 1)
    try:
        affinity_count = len(os.sched_getaffinity(0))
        if affinity_count > 0:
            cpus = min(cpus, affinity_count)
    except (AttributeError, OSError):
        notes.append("CPU affinityを取得できないためOSのCPU数を使用しました。")
    limits = _cpu_quota_limits()
    if limits:
        quota = min(limits)
        cpus = max(1, min(cpus, math.floor(quota)))
        notes.append(f"cgroup CPU quota={quota:.3g} CPUを適用しました（実効CPU数={cpus}）。")
    memory = _available_host_memory(notes)
    remaining = _cgroup_memory_remaining()
    if remaining:
        memory = min(memory, min(remaining))
        notes.append("空きRAMをcgroupメモリ残量でも制限しました。")
    indices: list[int] = []
    names: list[str] = []
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
            capture_output=True, text=True, check=False, timeout=5,
            env=external_command_env(),
        )
        if result.returncode:
            raise RuntimeError(f"exit={result.returncode}")
        for row in csv.reader(StringIO(result.stdout)):
            if len(row) < 2:
                continue
            try:
                index = int(row[0].strip())
            except ValueError:
                continue
            if index >= 0 and index not in indices:
                indices.append(index)
                names.append(",".join(row[1:]).strip())
        if not indices:
            notes.append("nvidia-smiでGPUが見つかりません。CPUエンコード候補を使用します。")
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        notes.append(f"GPU情報を取得できません。CPUエンコード候補を使用します: {exc}")
    return ResourceInfo(cpus, max(0, memory), indices, names, notes)


def _sized(value: float | None, multiplier: int, name: str) -> int | None:
    if value is None:
        return None
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name}は有限の正数が必要です")
    result = value * multiplier
    if not math.isfinite(result) or result < 1:
        raise ValueError(f"{name}のバイト数が不正です")
    return int(result)


def _positive_int(value: int | None, name: str) -> int | None:
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
        raise ValueError(f"{name}は正の整数が必要です")
    return value


def _ordinary_temp_dir() -> Path:
    # A cold tempfile.gettempdir() writes a probe file. Inspect the same normal
    # candidates with access checks instead, keeping --dry-run strictly read-only.
    if tempfile.tempdir is not None:
        return Path(tempfile.gettempdir())
    candidates = [os.environ.get(name) for name in ("TMPDIR", "TEMP", "TMP")]
    candidates.extend(["/tmp", "/var/tmp", "/usr/tmp", str(Path.cwd())])
    for candidate in candidates:
        if candidate:
            path = Path(candidate).absolute()
            if path.is_dir() and os.access(path, os.W_OK | os.X_OK):
                return path
    raise ValueError("利用可能な一時ディレクトリがありません。--temp-dirを指定してください")


def make_strategy(
    info: ResourceInfo,
    *,
    gpu_count: int = 0,
    cpu_encoder: bool = True,
    workers: int | None = None,
    encoder_threads: int | None = None,
    temp_dir: Path | None = None,
    memory_gib: float | None = None,
    buffer_mib: float | None = None,
    cache_gib: float | None = None,
) -> Strategy:
    """Make an initial plan; byte estimates are not hard RSS guarantees.

    Cache, pending JPEGs, decoder working memory and encoder overhead share one
    memory budget. tmpfs capacity is a further condition, never extra free RAM.
    Actual long-page caches must also obey ``cache_per_page_bytes`` at runtime.
    """
    if isinstance(gpu_count, bool) or not isinstance(gpu_count, int) or gpu_count < 0:
        raise ValueError("gpu_countは0以上の整数が必要です")
    if info.cpus < 1 or info.available_memory_bytes <= 0:
        raise ValueError("利用可能CPUまたはメモリがありません")
    workers = _positive_int(workers, "workers")
    encoder_threads = _positive_int(encoder_threads, "encoder-threads")
    requested_memory = _sized(memory_gib, GIB, "memory-gib")
    explicit_pending = _sized(buffer_mib, MIB, "buffer-mib")
    explicit_cache = _sized(cache_gib, GIB, "cache-gib")
    notes = list(info.notes)
    budget = info.available_memory_bytes if requested_memory is None else requested_memory
    if budget > info.available_memory_bytes:
        raise ValueError("memory-gibが利用可能RAM/cgroupメモリ残量を超えています")
    if not cpu_encoder and gpu_count == 0:
        cpu_encoder = True
        notes.append("実試験に通ったGPUがないためCPUエンコードの資源配分に戻しました。")
    encoder_workers = 1 if cpu_encoder else gpu_count
    max_cached_pages = encoder_workers + 1
    threads = encoder_threads if encoder_threads is not None else (
        max(1, info.cpus // 3) if cpu_encoder else min(4, info.cpus)
    )
    wanted_workers = workers if workers is not None else (
        max(1, info.cpus * 2 // 3) if cpu_encoder else info.cpus
    )
    if threads > info.cpus or wanted_workers > info.cpus:
        notes.append("明示された並列数が実効CPU数より多く、CPU競合が起こり得ます。")

    encoder_reserve = (256 * MIB if cpu_encoder else 128 * MIB) * encoder_workers
    process_reserve = 64 * MIB
    reserve = encoder_reserve + process_reserve
    minimum_pending = 8 * MIB
    minimum_cache = 8 * MIB * max_cached_pages
    capacity = budget - reserve - DECODE_WORKER_BYTES
    if capacity < minimum_pending + minimum_cache:
        raise ValueError("メモリ予算が小さすぎます。encoder/decoderと最低バッファを確保できません")
    if explicit_pending is not None and explicit_pending < minimum_pending:
        raise ValueError("buffer-mibは8MiB以上が必要です（8MP JPEGの待機領域）")
    if explicit_cache is not None and explicit_cache < minimum_cache:
        raise ValueError(f"cache-gibは合計{minimum_cache / MIB:g}MiB以上が必要です")
    pending = explicit_pending if explicit_pending is not None else min(512 * MIB, max(minimum_pending, budget // 16))
    cache = explicit_cache if explicit_cache is not None else min(8 * GIB, max(minimum_cache, budget * 2 // 5))
    if pending + cache > capacity and explicit_cache is None:
        cache = max(minimum_cache, capacity - pending)
        notes.append("メモリ予算に合わせ既定のRGBキャッシュ総額を縮小しました。")
    if pending + cache > capacity and explicit_pending is None:
        pending = max(minimum_pending, capacity - cache)
        notes.append("メモリ予算に合わせ既定の未完了JPEGバッファを縮小しました。")
    if pending + cache > capacity:
        raise ValueError("明示されたbuffer/cache予算を同時に確保できません。値を減らしてください")
    maximum_workers = (budget - reserve - pending - cache) // DECODE_WORKER_BYTES
    decode_workers = min(wanted_workers, maximum_workers)
    if decode_workers < wanted_workers:
        notes.append(f"64MiB/decoderの概算に基づきworkersを{wanted_workers}から{decode_workers}へ制限しました。")
    per_page = cache // max_cached_pages
    if per_page < TYPICAL_PAGE_BYTES:
        notes.append(
            f"1ページのRGB予算は{per_page / MIB:.0f}MiBで、標準30サンプル×47tarの"
            f"約{TYPICAL_PAGE_BYTES / MIB:.0f}MiBを下回ります。実行時のキャッシュ上限に注意してください。"
        )
    notes.append("メモリ配分は概算です。64MiB/decoder、encoder領域、RGBキャッシュ、待機JPEGを同じRAM予算内で計上しています。")
    notes.append("完成チャンクは出力先/.chunksへ保存します。結合前の動画と最終MP4のため出力ディスクの空きが必要です。")
    if temp_dir is not None:
        directory = Path(temp_dir).expanduser()
        notes.append("明示されたtemp-dirを優先しました。計画段階ではディレクトリを作成しません。")
        if directory == Path("/dev/shm") or Path("/dev/shm") in directory.parents:
            try:
                free = shutil.disk_usage("/dev/shm").free
            except OSError as exc:
                raise ValueError(f"/dev/shmの空き容量を確認できません: {exc}") from exc
            if free < cache + 128 * MIB:
                raise ValueError("指定された/dev/shmの空きがcache予算+128MiBの余裕を下回ります")
            notes.append("指定tmpfsはRGBキャッシュ専用です。RAMへ二重加算せず、128MiBは作業用の空き余裕として確認しました。")
        else:
            notes.append("指定一時領域の媒体は未判別です。HDD上なら入力とRGBキャッシュI/Oが競合し得ます。")
    else:
        shm = Path("/dev/shm")
        try:
            usable_shm = shm.is_dir() and os.access(shm, os.W_OK | os.X_OK)
            free = shutil.disk_usage(shm).free if usable_shm else 0
        except OSError:
            free = 0
        if free >= cache + 128 * MIB:
            directory = shm
            notes.append("RGBキャッシュに/dev/shmを選びました。空きはcache総額+128MiBの作業余裕を確認し、RAMへ二重加算していません。")
        else:
            directory = _ordinary_temp_dir()
            notes.append("/dev/shmの容量/権限が足りないため通常の一時領域を選びました。HDD上なら入力とキャッシュI/Oが競合し得ます。")
    resources = asdict(info)
    resources.update(memory_budget_bytes=budget, encoder_reserve_bytes=encoder_reserve,
                     process_reserve_bytes=process_reserve, decode_worker_bytes=DECODE_WORKER_BYTES,
                     cpu_encoder=cpu_encoder)
    return Strategy(int(decode_workers), threads, encoder_workers, int(pending), int(cache),
                    int(per_page), directory, max_cached_pages, notes, resources)
