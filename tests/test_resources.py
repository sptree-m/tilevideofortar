"""Resource planning remains read-only and respects effective process limits."""

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tarvideo.resources import (
    DECODE_WORKER_BYTES, GIB, MIB, ResourceInfo, inspect_resources, make_strategy,
)


class ResourceInspectionTests(unittest.TestCase):
    def inspect(self, files, *, gpu_result=None, gpu_error=None, affinity=32):
        if gpu_result is None:
            gpu_result = SimpleNamespace(returncode=0, stdout="0, NVIDIA RTX A6000\n1, NVIDIA RTX A6000\n")
        with patch("tarvideo.resources._read_text", side_effect=lambda path: files.get(str(path))), \
                patch("tarvideo.resources.os.cpu_count", return_value=64), \
                patch("tarvideo.resources.os.sched_getaffinity", return_value=set(range(affinity))), \
                patch("tarvideo.resources.subprocess.run", return_value=gpu_result, side_effect=gpu_error) as run:
            info = inspect_resources()
        self.assertEqual(run.call_args.kwargs["timeout"], 5)
        self.assertIn("--query-gpu=index,name", run.call_args.args[0])
        return info

    def test_affinity_cgroup_v2_parent_quotas_and_remaining_memory(self):
        info = self.inspect({
            "/proc/meminfo": "MemAvailable: 16777216 kB",
            "/proc/self/cgroup": "0::/group/job",
            "/sys/fs/cgroup/group/job/cpu.max": "700000 100000",
            "/sys/fs/cgroup/group/cpu.max": "350000 100000",
            "/sys/fs/cgroup/cpu.max": "max 100000",
            "/sys/fs/cgroup/group/job/memory.max": str(10 * GIB),
            "/sys/fs/cgroup/group/job/memory.current": str(GIB),
            "/sys/fs/cgroup/group/memory.max": str(8 * GIB),
            "/sys/fs/cgroup/group/memory.current": str(2 * GIB),
        })
        self.assertEqual(info.cpus, 3, "ancestor CPU quota must also apply, rounded down")
        self.assertEqual(info.available_memory_bytes, 6 * GIB)
        self.assertEqual(info.gpu_indices, [0, 1])
        self.assertEqual(info.gpu_names, ["NVIDIA RTX A6000", "NVIDIA RTX A6000"])

    def test_cgroup_v1_fractional_quota_never_removes_last_cpu(self):
        info = self.inspect({
            "/proc/meminfo": "MemAvailable: 4194304 kB",
            "/proc/self/cgroup": "2:cpu,cpuacct:/batch\n3:memory:/batch",
            "/sys/fs/cgroup/cpu/batch/cpu.cfs_quota_us": "50000",
            "/sys/fs/cgroup/cpu/batch/cpu.cfs_period_us": "100000",
            "/sys/fs/cgroup/memory/batch/memory.limit_in_bytes": str(2 * GIB),
            "/sys/fs/cgroup/memory/batch/memory.usage_in_bytes": str(GIB),
        }, gpu_error=FileNotFoundError("nvidia-smi"))
        self.assertEqual(info.cpus, 1)
        self.assertEqual(info.available_memory_bytes, GIB)
        self.assertEqual(info.gpu_indices, [])
        self.assertTrue(any("GPU情報" in note for note in info.notes))

    def test_affinity_limits_cpu_and_host_memory_can_be_tighter(self):
        info = self.inspect({
            "/proc/meminfo": "MemAvailable: 2097152 kB",
            "/sys/fs/cgroup/cpu.max": "6400000 100000",
            "/sys/fs/cgroup/memory.max": str(8 * GIB),
            "/sys/fs/cgroup/memory.current": str(GIB),
        }, affinity=4)
        self.assertEqual(info.cpus, 4)
        self.assertEqual(info.available_memory_bytes, 2 * GIB)

    def test_gpu_timeout_is_a_cpu_only_note(self):
        info = self.inspect({"/proc/meminfo": "MemAvailable: 4194304 kB"},
                            gpu_error=subprocess.TimeoutExpired("nvidia-smi", 5))
        self.assertEqual(info.gpu_indices, [])
        self.assertTrue(any("GPU情報" in note for note in info.notes))

    def test_gpu_nonzero_and_malformed_rows_do_not_invent_devices(self):
        files = {"/proc/meminfo": "MemAvailable: 4194304 kB"}
        info = self.inspect(files, gpu_result=SimpleNamespace(returncode=1, stdout=""))
        self.assertEqual(info.gpu_indices, [])
        info = self.inspect(files, gpu_result=SimpleNamespace(
            returncode=0, stdout="broken\nx, Unknown\n-1, Invalid\n2, NVIDIA Name\n2, duplicate\n",
        ))
        self.assertEqual(info.gpu_indices, [2])
        self.assertEqual(info.gpu_names, ["NVIDIA Name"])


class StrategyTests(unittest.TestCase):
    @staticmethod
    def info(cpus=24, memory=64 * GIB):
        return ResourceInfo(cpus, memory, [0, 1], ["RTX A6000", "RTX A6000"], ["resource note"])

    def assert_budget(self, plan):
        used = (plan.cache_budget_bytes + plan.pending_bytes + plan.decode_workers * DECODE_WORKER_BYTES
                + plan.resources["encoder_reserve_bytes"] + plan.resources["process_reserve_bytes"])
        self.assertLessEqual(used, plan.resources["memory_budget_bytes"])
        self.assertEqual(plan.max_cached_pages, plan.encoder_workers + 1)
        self.assertEqual(plan.cache_per_page_bytes, plan.cache_budget_bytes // plan.max_cached_pages)
        json.dumps(plan.to_dict())

    def test_cpu_and_dual_gpu_split_cores_differently(self):
        cpu = make_strategy(self.info(), temp_dir=Path("/tmp/strategy-cpu"))
        gpu = make_strategy(self.info(), gpu_count=2, cpu_encoder=False,
                            temp_dir=Path("/tmp/strategy-gpu"))
        self.assertEqual((cpu.decode_workers, cpu.encoder_threads, cpu.encoder_workers), (16, 8, 1))
        self.assertEqual((gpu.decode_workers, gpu.encoder_threads, gpu.encoder_workers), (24, 4, 2))
        self.assertEqual(gpu.cache_budget_bytes, 8 * GIB)
        self.assertEqual(gpu.pending_bytes, 512 * MIB)
        self.assert_budget(cpu)
        self.assert_budget(gpu)

    def test_explicit_threads_and_workers_take_priority_with_memory_cap(self):
        plan = make_strategy(self.info(cpus=16, memory=4 * GIB), gpu_count=2, cpu_encoder=False,
                             workers=200, encoder_threads=7, temp_dir=Path("/tmp/strategy"))
        self.assertEqual(plan.encoder_threads, 7)
        self.assertGreater(plan.decode_workers, 16, "explicit workers may oversubscribe the CPU")
        self.assertLess(plan.decode_workers, 200, "memory still caps explicit workers")
        self.assertTrue(any("workers" in note and "制限" in note for note in plan.notes))
        self.assert_budget(plan)

    def test_low_memory_shrinks_defaults_and_warns_about_page_size(self):
        plan = make_strategy(self.info(memory=512 * MIB), temp_dir=Path("/tmp/strategy"))
        self.assertEqual(plan.decode_workers, 1)
        self.assertLess(plan.cache_budget_bytes, 512 * MIB * 0.4)
        self.assertTrue(any("縮小" in note for note in plan.notes))
        self.assertTrue(any("下回ります" in note for note in plan.notes))
        self.assertGreaterEqual(plan.pending_bytes, 8 * MIB)
        self.assert_budget(plan)

    def test_invalid_explicit_budgets_and_parallelism_fail_early(self):
        cases = [
            {"memory_gib": 2}, {"memory_gib": 0}, {"memory_gib": float("nan")},
            {"buffer_mib": 7}, {"buffer_mib": 700}, {"cache_gib": 0.9},
            {"buffer_mib": 256, "cache_gib": 0.5}, {"workers": 0},
            {"encoder_threads": -1}, {"gpu_count": -1},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                make_strategy(self.info(memory=GIB), temp_dir=Path("/tmp/strategy"), **kwargs)
        with self.assertRaises(ValueError):
            make_strategy(self.info(memory=128 * MIB), temp_dir=Path("/tmp/strategy"))

    def test_memory_override_limits_all_budgets_and_gpu_absence_falls_back(self):
        plan = make_strategy(self.info(), memory_gib=2, gpu_count=0, cpu_encoder=False,
                             temp_dir=Path("/tmp/strategy"))
        self.assertEqual(plan.resources["memory_budget_bytes"], 2 * GIB)
        self.assertEqual(plan.encoder_workers, 1)
        self.assertTrue(plan.resources["cpu_encoder"])
        self.assert_budget(plan)

    def test_temp_selection_uses_shm_only_with_enough_free_space(self):
        with patch("tarvideo.resources.Path.is_dir", return_value=True), \
                patch("tarvideo.resources.os.access", return_value=True), \
                patch("tarvideo.resources.shutil.disk_usage", return_value=SimpleNamespace(free=16 * GIB)):
            plan = make_strategy(self.info())
        self.assertEqual(plan.temp_dir, Path("/dev/shm"))
        self.assertEqual(plan.resources["memory_budget_bytes"], 64 * GIB)
        self.assertTrue(any("二重加算" in note for note in plan.notes))
        with patch("tarvideo.resources.Path.is_dir", return_value=True), \
                patch("tarvideo.resources.os.access", return_value=True), \
                patch("tarvideo.resources.shutil.disk_usage", return_value=SimpleNamespace(free=8 * GIB)), \
                patch("tarvideo.resources._ordinary_temp_dir", return_value=Path("/tmp/fallback")):
            plan = make_strategy(self.info())
        self.assertEqual(plan.temp_dir, Path("/tmp/fallback"))
        self.assertTrue(any("HDD" in note for note in plan.notes))

    def test_explicit_temp_does_not_probe_or_create_the_directory(self):
        desired = Path("/tmp/this-directory-need-not-exist/strategy")
        with patch("tarvideo.resources.Path.mkdir", side_effect=AssertionError("must not create")), \
                patch("tarvideo.resources.Path.open", side_effect=AssertionError("must not write")), \
                patch("tarvideo.resources.shutil.disk_usage", side_effect=AssertionError("explicit disk path wins")):
            plan = make_strategy(self.info(), temp_dir=desired)
        self.assertEqual(plan.temp_dir, desired)

    def test_cold_default_temp_resolution_does_not_call_writing_probe(self):
        with patch("tarvideo.resources.tempfile.tempdir", None), \
                patch("tarvideo.resources.tempfile.gettempdir", side_effect=AssertionError("cold API probes by writing")), \
                patch("tarvideo.resources.Path.is_dir", return_value=True), \
                patch("tarvideo.resources.os.access", return_value=True), \
                patch("tarvideo.resources.shutil.disk_usage", return_value=SimpleNamespace(free=0)), \
                patch.dict("tarvideo.resources.os.environ", {"TMPDIR": "/tmp/custom"}), \
                patch("tarvideo.resources.Path.mkdir", side_effect=AssertionError("must not create")), \
                patch("tarvideo.resources.Path.open", side_effect=AssertionError("must not write")):
            plan = make_strategy(self.info())
        self.assertEqual(plan.temp_dir, Path("/tmp/custom"))


if __name__ == "__main__":
    unittest.main()
