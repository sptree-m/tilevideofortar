#!/usr/bin/env python3
"""Validate a real HEVC NVENC doctor report without accepting CPU fallback.

The JSON is evidence from the trusted released application, not cryptographic
hardware attestation. No GPU, environment, process or host inventory is queried.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import re
import sys


def parse_gpu_info(value: str) -> list[dict]:
    """Parse only nvidia-smi index,name,driver_version in no-header CSV form."""
    result, indices = [], set()
    for row in csv.reader(io.StringIO(value)):
        if not row or not any(field.strip() for field in row):
            continue
        if len(row) != 3:
            raise ValueError("GPU CSV must contain exactly index,name,driver_version")
        number, name, driver = (field.strip() for field in row)
        if not re.fullmatch(r"\d+", number) or not name or not re.fullmatch(r"\d+(?:\.\d+){1,3}", driver):
            raise ValueError("GPU CSV has an invalid index, name or driver version")
        index = int(number)
        if index in indices:
            raise ValueError("GPU CSV repeats a device index")
        indices.add(index)
        result.append(dict(index=index, name=name, driver_version=driver))
    if not result:
        raise ValueError("GPU CSV contains no NVIDIA GPU")
    return result


def validate_report(report, *, gpu_info=None, doctor_exit_code=None, expected_version=None) -> dict:
    errors = []
    summary = dict(schema_version=1, status="failed", gpu_validation_passed=False,
                   errors=errors, application_version=None, requested_encoder=None,
                   gpu_devices=gpu_info or [], selected_gpu_indices=[], profiles=[],
                   verified_video=None,
                   notes=["One short HEVC NVENC hardware check; this does not verify old-driver compatibility, two-GPU performance or long-running throughput.",
                          "NVENC API labels describe the build profile, not the driver's queried maximum API."])

    def mapping(value, where):
        if not isinstance(value, dict):
            errors.append(f"{where} must be an object")
            return {}
        return value

    def items(value, where):
        if not isinstance(value, list) or not value:
            errors.append(f"{where} must be a nonempty list")
            return []
        return value

    def valid_gpu(value):
        return type(value) is int and value >= 0

    data = mapping(report, "report")
    if data.get("success") is not True:
        errors.append("doctor success is not true")
    if type(doctor_exit_code) is not int or doctor_exit_code != 0:
        errors.append("doctor command did not exit successfully")
    if not isinstance(gpu_info, list) or not gpu_info:
        errors.append("NVIDIA model and driver evidence is missing")
    summary["application_version"] = data.get("version")
    summary["requested_encoder"] = data.get("requested_encoder")
    if not isinstance(data.get("version"), str) or not data.get("version"):
        errors.append("application version is missing")
    if expected_version is not None and data.get("version") != expected_version:
        errors.append("application version differs from the requested release")
    if data.get("requested_encoder") != "hevc-nvenc":
        errors.append("doctor must explicitly request hevc-nvenc")
    checks = mapping(data.get("checks"), "checks")
    video = mapping(checks.get("video"), "checks.video")
    if video.get("status") != "ok" or video.get("encoder") != "hevc-nvenc":
        errors.append("video check did not succeed with hevc-nvenc")
    configurations = items(video.get("configurations"), "checks.video.configurations")
    results = items(video.get("results"), "checks.video.results")
    indices, result_indices, profiles = [], [], set()
    for index, value in enumerate(configurations):
        config = mapping(value, f"configurations[{index}]")
        if config.get("encoder") != "hevc-nvenc":
            errors.append(f"configurations[{index}] used a CPU or another encoder")
        if not valid_gpu(config.get("gpu")):
            errors.append(f"configurations[{index}] has no nonnegative integer GPU index")
        else:
            indices.append(config["gpu"])
        if isinstance(config.get("ffmpeg_profile"), str):
            profiles.add(config["ffmpeg_profile"])
    if len(indices) != len(set(indices)):
        errors.append("doctor configurations repeat a GPU index")
    if len(configurations) != len(results):
        errors.append("video results do not cover every selected configuration")
    expected = dict(codec="hevc", width=3840, height=2160, fps=30, chunks=2, frames=4)
    for index, value in enumerate(results):
        result = mapping(value, f"results[{index}]")
        if result.get("status") != "ok" or result.get("encoder") != "hevc-nvenc":
            errors.append(f"results[{index}] did not succeed with hevc-nvenc")
        if not valid_gpu(result.get("gpu")):
            errors.append(f"results[{index}] has no nonnegative integer GPU index")
        else:
            result_indices.append(result["gpu"])
        for field, expected_value in expected.items():
            actual = result.get(field)
            if actual != expected_value or (type(expected_value) is int and type(actual) is not int):
                errors.append(f"results[{index}].{field} must be {expected_value!r}")
        if result.get("copy_concat") is not True:
            errors.append(f"results[{index}] did not verify copy concatenation")
    if sorted(indices) != sorted(result_indices):
        errors.append("GPU result indices differ from selected configuration indices")
    summary["selected_gpu_indices"] = sorted(set(indices))
    summary["profiles"] = sorted(profiles)
    if not errors:
        summary.update(status="passed", gpu_validation_passed=True,
                       verified_video=dict(expected, copy_concat=True))
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--gpu-info", type=Path, required=True)
    parser.add_argument("--doctor-exit-code", type=Path, required=True)
    parser.add_argument("--expected-version")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    extra_errors = []
    report, gpu_info, command_code = {}, [], None
    for label, path, parse in (
        ("doctor JSON", args.report, json.loads),
        ("GPU CSV", args.gpu_info, parse_gpu_info),
        ("doctor exit code", args.doctor_exit_code, lambda value: int(value.strip())),
    ):
        try:
            value = parse(path.read_text(encoding="utf-8"))
            if label == "doctor JSON":
                report = value
            elif label == "GPU CSV":
                gpu_info = value
            else:
                command_code = value
        except (OSError, UnicodeError, ValueError, TypeError) as exc:
            extra_errors.append(f"cannot read {label}: {type(exc).__name__}: {exc}")
    summary = validate_report(report, gpu_info=gpu_info, doctor_exit_code=command_code,
                              expected_version=args.expected_version)
    if extra_errors:
        summary["errors"].extend(extra_errors)
        summary.update(status="failed", gpu_validation_passed=False, verified_video=None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    args.output.write_text(encoded, encoding="utf-8")
    sys.stdout.write(encoded)
    return 0 if summary["gpu_validation_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
