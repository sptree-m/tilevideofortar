"""GPU evidence gates use synthetic reports; these tests do not claim GPU access."""
from __future__ import annotations

from contextlib import redirect_stdout
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest


SPEC = importlib.util.spec_from_file_location(
    "tilevideo_validate_gpu_report",
    Path(__file__).resolve().parents[1] / "packaging" / "validate_gpu_report.py")
validator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validator)


def doctor_report():
    """Shape of the released doctor's short real NVENC/copy-concat result."""
    return {
        "schema_version": 1, "version": "1.1.0", "success": True,
        "requested_encoder": "hevc-nvenc",
        "checks": {"video": {
            "status": "ok", "encoder": "hevc-nvenc",
            "configurations": [{"encoder": "hevc-nvenc", "gpu": 0,
                                "ffmpeg_profile": "nvenc11"}],
            "results": [{"status": "ok", "encoder": "hevc-nvenc", "gpu": 0,
                         "codec": "hevc", "width": 3840, "height": 2160,
                         "fps": 30, "chunks": 2, "frames": 4,
                         "copy_concat": True}],
        }},
    }


GPU_INFO = [{"index": 0, "name": "NVIDIA RTX A6000", "driver_version": "535.183.01"}]


class ReportValidationTests(unittest.TestCase):
    def validate(self, report, **kwargs):
        return validator.validate_report(report, gpu_info=deepcopy(GPU_INFO),
                                         doctor_exit_code=0, expected_version="1.1.0", **kwargs)

    def assertRejected(self, report):
        summary = self.validate(report)
        self.assertFalse(summary["gpu_validation_passed"], summary)
        self.assertEqual(summary["status"], "failed")
        self.assertIsNone(summary["verified_video"])
        self.assertTrue(summary["errors"])
        return summary

    def test_gpu_success_preserves_device_profile_and_verified_video(self):
        summary = self.validate(doctor_report())
        self.assertTrue(summary["gpu_validation_passed"], summary["errors"])
        self.assertEqual(summary["status"], "passed")
        self.assertEqual(summary["gpu_devices"], GPU_INFO)
        self.assertEqual(summary["selected_gpu_indices"], [0])
        self.assertEqual(summary["profiles"], ["nvenc11"])
        self.assertEqual(summary["verified_video"], dict(
            codec="hevc", width=3840, height=2160, fps=30,
            chunks=2, frames=4, copy_concat=True))

    def test_cpu_fallback_cannot_be_reported_as_gpu_success(self):
        report = doctor_report()
        report["requested_encoder"] = "auto"
        video = report["checks"]["video"]
        video["encoder"] = "svt-av1"
        video["configurations"][0].update(encoder="svt-av1", gpu=None)
        video["results"][0].update(encoder="svt-av1", gpu=None, codec="av1")
        self.assertRejected(report)

    def test_gpu_title_and_hevc_codec_do_not_hide_a_cpu_configuration(self):
        report = doctor_report()
        report["checks"]["video"]["configurations"][0]["encoder"] = "libx265"
        summary = self.assertRejected(report)
        self.assertTrue(any("CPU or another encoder" in error for error in summary["errors"]))

    def test_every_configuration_and_result_requires_integer_gpu_index(self):
        for section in ("configurations", "results"):
            for invalid in (None, -1, True, "0", 0.0):
                with self.subTest(section=section, gpu=invalid):
                    report = doctor_report()
                    report["checks"]["video"][section][0]["gpu"] = invalid
                    self.assertRejected(report)

    def test_every_result_must_verify_the_full_four_frame_copy_pipeline(self):
        for field, value in (("status", "error"), ("encoder", "h264"),
                             ("codec", "h264"), ("width", 1920), ("height", 1080),
                             ("fps", 24), ("frames", 2), ("chunks", 1),
                             ("copy_concat", False), ("frames", 4.0)):
            with self.subTest(field=field, value=value):
                report = doctor_report()
                report["checks"]["video"]["results"][0][field] = value
                self.assertRejected(report)

    def test_all_selected_gpus_need_matching_results(self):
        report = doctor_report()
        video = report["checks"]["video"]
        second_config = dict(video["configurations"][0], gpu=1, ffmpeg_profile="modern")
        video["configurations"].append(second_config)
        self.assertRejected(report)
        video["results"].append(dict(video["results"][0], gpu=1))
        summary = self.validate(report)
        self.assertTrue(summary["gpu_validation_passed"], summary["errors"])
        self.assertEqual(summary["selected_gpu_indices"], [0, 1])
        self.assertEqual(summary["profiles"], ["modern", "nvenc11"])
        video["results"][1]["gpu"] = 2
        self.assertRejected(report)

    def test_empty_results_or_duplicate_gpu_configurations_are_rejected(self):
        for section in ("configurations", "results"):
            report = doctor_report()
            report["checks"]["video"][section] = []
            with self.subTest(section=section):
                self.assertRejected(report)
        report = doctor_report()
        video = report["checks"]["video"]
        video["configurations"] *= 2
        video["results"] *= 2
        self.assertRejected(report)

    def test_failed_missing_and_malformed_reports_fail_closed(self):
        for report in (None, [], {}, {"success": True},
                       dict(doctor_report(), success=False),
                       dict(doctor_report(), checks={"video": {}}),
                       dict(doctor_report(), checks={"video": "ok"})):
            with self.subTest(report=report):
                self.assertRejected(report)

    def test_command_exit_version_and_device_evidence_are_required(self):
        for code in (None, 1, True, "0"):
            with self.subTest(exit_code=code):
                summary = validator.validate_report(doctor_report(), gpu_info=GPU_INFO,
                                                     doctor_exit_code=code)
                self.assertFalse(summary["gpu_validation_passed"])
        self.assertFalse(validator.validate_report(doctor_report(), doctor_exit_code=0)
                         ["gpu_validation_passed"])
        report = doctor_report()
        report["version"] = "1.0.0"
        self.assertRejected(report)


class GPUInfoTests(unittest.TestCase):
    def test_only_requested_csv_fields_are_parsed(self):
        info = validator.parse_gpu_info('0, NVIDIA RTX A6000, 535.183.01\n'
                                        '1,"GPU, model",550.54.14\n')
        self.assertEqual(info[0], GPU_INFO[0])
        self.assertEqual(info[1], dict(index=1, name="GPU, model", driver_version="550.54.14"))

    def test_empty_extra_missing_invalid_or_duplicate_fields_fail(self):
        for value in ("", "\n", "No devices were found\n", "0, GPU\n",
                      "0, GPU, 535.1, process\n", "-1, GPU, 535.1\n",
                      "0, , 535.1\n", "0, GPU, unknown\n",
                      "0, GPU, 535.1\n0, GPU2, 535.1\n"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validator.parse_gpu_info(value)


class CommandLineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="tilevideo-gpu-report-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "doctor.json").write_text(json.dumps(doctor_report()), encoding="utf-8")
        (self.root / "gpu.csv").write_text("0, NVIDIA RTX A6000, 535.183.01\n", encoding="utf-8")
        (self.root / "exit.txt").write_text("0\n", encoding="utf-8")

    def run_cli(self):
        with redirect_stdout(io.StringIO()):
            code = validator.main([
                str(self.root / "doctor.json"), "--gpu-info", str(self.root / "gpu.csv"),
                "--doctor-exit-code", str(self.root / "exit.txt"),
                "--expected-version", "1.1.0", "--output", str(self.root / "summary.json")])
        return code, json.loads((self.root / "summary.json").read_text(encoding="utf-8"))

    def test_cli_writes_success_summary(self):
        code, summary = self.run_cli()
        self.assertEqual(code, 0)
        self.assertTrue(summary["gpu_validation_passed"])

    def test_missing_evidence_writes_failure_summary_and_nonzero_exit(self):
        for name in ("doctor.json", "gpu.csv", "exit.txt"):
            with self.subTest(missing=name):
                source = self.root / name
                original = source.read_bytes()
                source.unlink()
                try:
                    code, summary = self.run_cli()
                finally:
                    source.write_bytes(original)
                self.assertEqual(code, 1)
                self.assertFalse(summary["gpu_validation_passed"])
                self.assertIsNone(summary["verified_video"])
                self.assertTrue(any("cannot read" in error for error in summary["errors"]))

    def test_invalid_json_or_gpu_csv_never_looks_verified(self):
        for name, text in (("doctor.json", "{not-json"), ("gpu.csv", "No devices were found")):
            with self.subTest(name=name):
                path = self.root / name
                original = path.read_text()
                path.write_text(text)
                try:
                    code, summary = self.run_cli()
                finally:
                    path.write_text(original)
                self.assertEqual(code, 1)
                self.assertFalse(summary["gpu_validation_passed"])
                self.assertIsNone(summary["verified_video"])


if __name__ == "__main__":
    unittest.main()
