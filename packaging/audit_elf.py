#!/usr/bin/env python3
"""Audit a trusted Linux x86_64 release bundle against the Ubuntu 22.04 ABI.

Requires GNU readelf and ldd. This inspects version requirements and GNU ISA
notes; it does not execute the application or establish Ubuntu runtime support.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys


FAMILIES = ("GLIBC", "GLIBCXX", "CXXABI")
CPP_LIMITS = {"GLIBCXX": "3.4.30", "CXXABI": "1.3.13"}
SPECIAL_CPP_VERSIONS = {"CXXABI_TM_1", "CXXABI_FLOAT128"}
VERSION_NAME = re.compile(r"\b(?:GLIBCXX|GLIBC|CXXABI)_[A-Za-z0-9_.]+\b")
NUMERIC_VERSION = re.compile(r"^(GLIBCXX|GLIBC|CXXABI)_(\d+(?:\.\d+)*)$")
GLIBC_FILES = re.compile(
    r"^(?:lib(?:c|m|mvec|pthread|dl|rt|util|anl|resolv|nss_[^.]+)"
    r"(?:\.so(?:\.\d+)*|-\d[\d.]*\.so)|ld(?:-linux[^/]*|-[\d.]+\.so|\.so(?:\.\d+)*)|ld-musl[^/]*)$"
)
NVIDIA_FILES = re.compile(r"^lib(?:cuda(?:rt)?|nvidia[^/]*|nvcuvid|nvrtc[^/]*|cublas[^/]*|cudnn[^/]*|cufft[^/]*|cusolver[^/]*|cusparse[^/]*)(?:\.so.*)?$")
SYSTEM_EXTERNAL = re.compile(
    r"^(?:lib(?:c|m|mvec|pthread|dl|rt|util|anl|resolv|nss_[^.]+)\.so(?:\.\d+)*|"
    r"ld-linux[^/]*|libgcc_s\.so\.1|libstdc\+\+\.so\.6)$"
)
NOTE = ("Static ELF ABI inspection and host dependency resolution only; this is not "
        "a successful execution test on Ubuntu 22.04 or 24.04. Missing ISA notes "
        "do not prove baseline instructions, and dispatched AVX code is not rejected by disassembly.")


def version_tuple(value: str) -> tuple[int, ...]:
    if not re.fullmatch(r"\d+(?:\.\d+)*", value):
        raise ValueError(f"invalid numeric ABI version: {value}")
    parts = tuple(int(piece) for piece in value.split("."))
    while len(parts) > 1 and parts[-1] == 0:
        parts = parts[:-1]
    return parts


def maximum_version(names, family: str) -> str | None:
    versions = [match.group(2) for name in names
                if (match := NUMERIC_VERSION.fullmatch(name)) and match.group(1) == family]
    return max(versions, key=version_tuple) if versions else None


def parse_version_info(output: str) -> dict:
    """Definitions supply versions; only .gnu.version_r entries require them."""
    section = None
    provider = None
    required = defaultdict(set)
    provided = set()
    for line in output.splitlines():
        if line.startswith("Version needs section "):
            section, provider = "needs", None
        elif line.startswith("Version definition section "):
            section, provider = "definitions", None
        elif line.startswith("Version symbols section "):
            section, provider = None, None
        if section == "needs":
            if match := re.search(r"\bFile:\s+(\S+)", line):
                provider = match.group(1)
            if provider and (match := re.search(r"\bName:\s+(\S+)", line)):
                required[provider].add(match.group(1))
        elif section == "definitions" and (match := re.search(r"\bName:\s+(\S+)", line)):
            if VERSION_NAME.fullmatch(match.group(1)):
                provided.add(match.group(1))
    return {"required_by_library": {name: sorted(values) for name, values in sorted(required.items())},
            "provided_versions": sorted(provided)}


def parse_dynamic(output: str) -> dict:
    needed = re.findall(r"\(NEEDED\).*?\[([^\]]+)\]", output)
    soname = re.search(r"\(SONAME\).*?\[([^\]]+)\]", output)
    return {"needed": sorted(set(needed)), "soname": soname.group(1) if soname else None}


def parse_isa_needed(output: str) -> list[str]:
    needed = []
    for line in output.splitlines():
        if match := re.search(r"x86 ISA needed:\s*(.+)", line):
            text = match.group(1).strip()
            names = re.findall(r"x86-64-[A-Za-z0-9_-]+", text)
            needed.extend(names or [text])
            if "unknown" in text.lower():
                needed.append(text)
    return sorted(set(needed))


def parse_ldd(output: str) -> dict:
    resolved, missing = {}, []
    for line in output.splitlines():
        if match := re.match(r"\s*(\S+)\s+=>\s+not found(?:\s|$)", line):
            missing.append(match.group(1))
        elif match := re.match(r"\s*(\S+)\s+=>\s+(/.+?)\s+\(0x[0-9a-fA-F]+\)", line):
            resolved[match.group(1)] = match.group(2)
        elif match := re.match(r"\s*(/.+?)\s+\(0x[0-9a-fA-F]+\)", line):
            resolved[Path(match.group(1)).name] = match.group(1)
    return {"resolved": resolved, "unresolved": sorted(set(missing))}


def read_elf_header(path: Path) -> dict | None:
    with path.open("rb") as source:
        header = source.read(20)
    if header[:4] != b"\x7fELF":
        return None
    if len(header) < 20:
        raise ValueError("truncated ELF header")
    endian = {1: "<", 2: ">"}.get(header[5])
    if endian is None:
        raise ValueError(f"unknown ELF byte order: {header[5]}")
    elf_type, machine = struct.unpack(endian + "HH", header[16:20])
    return {"elf_class": {1: "ELF32", 2: "ELF64"}.get(header[4], str(header[4])),
            "byte_order": "little" if endian == "<" else "big",
            "machine": machine, "machine_name": "EM_X86_64" if machine == 62 else f"EM_{machine}",
            "elf_type": elf_type}


def run_command(command: list[str], *, library_path: str | None = None):
    environment = os.environ.copy()
    environment.update(LC_ALL="C", LANG="C")
    environment.pop("LD_PRELOAD", None)
    environment.pop("LD_LIBRARY_PATH", None)
    if library_path is not None:
        environment["LD_LIBRARY_PATH"] = library_path
    return subprocess.run(command, capture_output=True, text=True, errors="replace",
                          env=environment, timeout=20, check=False)


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root)
        return True
    except (ValueError, OSError):
        return False


def audit_bundle(bundle_dir: Path, max_glibc: str = "2.35") -> dict:
    version_tuple(max_glibc)
    root = Path(bundle_dir).resolve()
    report = {"bundle_dir": str(root), "elf_count": 0, "max_glibc": None,
              "max_glibcxx": None, "max_cxxabi": None, "abi_compatible": False,
              "limits": dict(GLIBC=max_glibc, **CPP_LIMITS, machine="EM_X86_64",
                             elf_class="ELF64", isa="x86-64-baseline"),
              "records": [], "errors": [], "notes": [NOTE]}
    if not root.is_dir():
        report["errors"].append("bundle directory does not exist")
        return report
    candidates = []
    try:
        paths = sorted(root.rglob("*"))
        for path in paths:
            if not path.is_file():
                continue
            try:
                header = read_elf_header(path)
                if header is not None:
                    candidates.append((path, header, None))
            except (OSError, ValueError) as exc:
                candidates.append((path, None, str(exc)))
    except OSError as exc:
        report["errors"].append(f"bundle traversal failed: {exc}")
        return report
    directories = sorted({str(root), *(str(path.parent) for path, _, _ in candidates)})
    library_path = os.pathsep.join(directories)
    report["ldd_library_path"] = directories
    for path, header, initial_error in candidates:
        record = dict(path=str(path.relative_to(root)), errors=[], warnings=[], needed=[], soname=None,
                      required_by_library={}, provided_versions=[], isa_needed=[],
                      host_library_map={}, unresolved=[], required_versions={family: [] for family in FAMILIES},
                      required_max={family: None for family in FAMILIES})
        report["records"].append(record)
        if initial_error:
            record["errors"].append(initial_error)
            continue
        record.update(header)
        if header["elf_class"] != "ELF64" or header["machine"] != 62 or header["byte_order"] != "little":
            record["errors"].append("requires little-endian ELF64 EM_X86_64")
        if not _inside(path, root):
            record["errors"].append("ELF symlink resolves outside the release bundle")
        if GLIBC_FILES.fullmatch(path.name):
            record["errors"].append("bundled glibc or dynamic loader is forbidden")
        if NVIDIA_FILES.fullmatch(path.name):
            record["errors"].append("bundled NVIDIA/CUDA runtime library is forbidden")
        try:
            result = run_command(["readelf", "-W", "-h", "-V", "-d", "-n", str(path)])
            if result.returncode:
                raise RuntimeError(f"readelf failed ({result.returncode}): {result.stderr.strip()}")
            record.update(parse_version_info(result.stdout))
            record.update(parse_dynamic(result.stdout))
            record["isa_needed"] = parse_isa_needed(result.stdout)
            if any(name != "x86-64-baseline" for name in record["isa_needed"]):
                record["errors"].append("GNU_PROPERTY_X86_ISA_1_NEEDED exceeds x86-64-baseline: "
                                        + ", ".join(record["isa_needed"]))
            if not record["isa_needed"]:
                record["warnings"].append("no GNU x86 minimum ISA note; opcode requirements are not established")
        except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
            record["errors"].append(str(exc))
        required = {name for names in record["required_by_library"].values() for name in names}
        for family in FAMILIES:
            record["required_versions"][family] = sorted(name for name in required if name.startswith(family + "_"))
            record["required_max"][family] = maximum_version(required, family)
        if record["required_max"]["GLIBC"] and version_tuple(record["required_max"]["GLIBC"]) > version_tuple(max_glibc):
            record["errors"].append(f"requires GLIBC_{record['required_max']['GLIBC']} above GLIBC_{max_glibc}")
        for name in record["required_versions"]["GLIBC"]:
            if NUMERIC_VERSION.fullmatch(name) is None:
                record["errors"].append(f"unsupported/non-public glibc requirement: {name}")
        try:
            result = run_command(["ldd", str(path)], library_path=library_path)
            record.update(host_library_map=parse_ldd(result.stdout + "\n" + result.stderr)["resolved"],
                          unresolved=parse_ldd(result.stdout + "\n" + result.stderr)["unresolved"])
            if record["unresolved"]:
                record["errors"].append("unresolved dependencies: " + ", ".join(record["unresolved"]))
            unverified = set(record["needed"]) - set(record["host_library_map"]) - set(record["unresolved"])
            if unverified:
                record["errors"].append("DT_NEEDED resolution was not verified: " + ", ".join(sorted(unverified)))
            if result.returncode and record["needed"]:
                record["errors"].append(f"ldd failed ({result.returncode}): " + (result.stderr or result.stdout).strip())
            for name, resolved in record["host_library_map"].items():
                if _inside(Path(resolved), root):
                    continue
                if not SYSTEM_EXTERNAL.fullmatch(name):
                    record["errors"].append(f"external dependency is not in the system ABI allowlist: {name} => {resolved}")
                elif name in ("libstdc++.so.6", "libgcc_s.so.1"):
                    record["warnings"].append(f"preferring a bundled compatible runtime is recommended: {name}")
        except (OSError, subprocess.SubprocessError) as exc:
            record["errors"].append(f"ldd unavailable/failed: {exc}")
    # A higher C++ ABI is allowed only if its actual bundled provider supplies it.
    records_by_realpath = {str((root / record["path"]).resolve()): record for record in report["records"]}
    for record in report["records"]:
        for library, names in record["required_by_library"].items():
            for name in names:
                match = NUMERIC_VERSION.fullmatch(name)
                if match and match.group(1) in CPP_LIMITS:
                    family, value = match.groups()
                    if version_tuple(value) <= version_tuple(CPP_LIMITS[family]):
                        continue
                elif name.startswith(("GLIBCXX_", "CXXABI_")) and name not in SPECIAL_CPP_VERSIONS:
                    family = name.split("_", 1)[0]
                else:
                    continue
                resolved = record["host_library_map"].get(library)
                provider = records_by_realpath.get(str(Path(resolved).resolve())) if resolved else None
                if provider and not provider["errors"] and name in provider["provided_versions"]:
                    record["warnings"].append(f"{name} is supplied by bundled {provider['path']}")
                else:
                    record["errors"].append(f"{name} exceeds the Ubuntu 22.04 {family} baseline and has no compatible bundled provider")
    report["elf_count"] = len(report["records"])
    for family, key in (("GLIBC", "max_glibc"), ("GLIBCXX", "max_glibcxx"), ("CXXABI", "max_cxxabi")):
        report[key] = maximum_version((name for record in report["records"]
                                       for name in record["required_versions"][family]), family)
    if not report["records"]:
        report["errors"].append("no ELF files found in the bundle")
    report["errors"].extend(f"{record['path']}: {error}" for record in report["records"] for error in record["errors"])
    report["abi_compatible"] = not report["errors"]
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle_dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-glibc", default="2.35")
    args = parser.parse_args(argv)
    try:
        report = audit_bundle(args.bundle_dir, args.max_glibc)
    except (OSError, ValueError) as exc:
        report = {"elf_count": 0, "max_glibc": None, "abi_compatible": False,
                  "records": [], "errors": [str(exc)], "notes": [NOTE]}
    output = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    sys.stdout.write(output)
    return 0 if report["abi_compatible"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
