"""Check ELF ABI policy with mocked tool output and one real GNU-tools smoke."""
from __future__ import annotations

from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location(
    "tilevideo_audit_elf", Path(__file__).resolve().parents[1] / "packaging" / "audit_elf.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def elf_header(machine=62, elf_class=2):
    return b"\x7fELF" + bytes((elf_class, 1, 1)) + bytes(9) + struct.pack("<HH", 3, machine)


def metadata(*, needs=None, provides=(), isa="x86-64-baseline", soname=None):
    lines = []
    for library, versions in (needs or {}).items():
        lines.append(f" 0x0001 (NEEDED) Shared library: [{library}]")
    if soname:
        lines.append(f" 0x000e (SONAME) Library soname: [{soname}]")
    if isa:
        lines.append(f"      Properties: x86 ISA needed: {isa}")
    lines.append("Version definition section '.gnu.version_d' contains 3 entries:")
    for name in provides:
        lines.append(f" 0x0010: Rev: 1 Flags: none Index: 2 Cnt: 1 Name: {name}")
    lines.append("Version needs section '.gnu.version_r' contains 3 entries:")
    for library, versions in (needs or {}).items():
        lines.append(f" 000000: Version: 1 File: {library} Cnt: {len(versions)}")
        lines.extend(f" 0x0010: Name: {name} Flags: none Version: 2" for name in versions)
    return "\n".join(lines)


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="tilevideo-abi-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "bundle"
        self.root.mkdir()

    def binary(self, name, **kwargs):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(elf_header(**kwargs))
        return path

    def tools(self, descriptions, libraries=None):
        libraries = libraries or {}
        def run(command, **kwargs):
            path = Path(command[-1])
            relative = str(path.relative_to(self.root))
            if command[0] == "readelf":
                return subprocess.CompletedProcess(command, 0, descriptions[relative], "")
            rows = libraries.get(relative, {"libc.so.6": "/lib/x86_64-linux-gnu/libc.so.6"})
            output = "\n".join(f" {name} => {value} (0x001000)" if value != "not found"
                               else f" {name} => not found" for name, value in rows.items())
            return subprocess.CompletedProcess(command, 0, output, "")
        return patch.object(audit, "run_command", side_effect=run)

    def test_numeric_versions_and_needs_are_distinct_from_definitions(self):
        output = metadata(needs={"libc.so.6": ["GLIBC_2.9", "GLIBC_2.35"]},
                          provides=["GLIBC_2.99", "GLIBCXX_3.4.35"])
        parsed = audit.parse_version_info(output)
        required = parsed["required_by_library"]["libc.so.6"]
        self.assertEqual(audit.maximum_version(required, "GLIBC"), "2.35")
        self.assertIsNone(audit.maximum_version(required, "GLIBCXX"))
        self.assertIn("GLIBCXX_3.4.35", parsed["provided_versions"])
        self.assertGreater(audit.version_tuple("2.35"), audit.version_tuple("2.9"))

    def test_all_elf_files_include_extensionless_bootloader_and_internal_module(self):
        self.binary("tilevideofortar")
        self.binary("_internal/module.so")
        (self.root / "README").write_text("ordinary non-ELF content")
        descriptions = {name: metadata(needs={"libc.so.6": ["GLIBC_2.17"]})
                        for name in ("tilevideofortar", "_internal/module.so")}
        with self.tools(descriptions) as run:
            report = audit.audit_bundle(self.root)
        self.assertEqual(report["elf_count"], 2)
        self.assertTrue(report["abi_compatible"], report["errors"])
        ldd_calls = [call for call in run.call_args_list if call.args[0][0] == "ldd"]
        self.assertEqual(len(ldd_calls), 2)
        for call in ldd_calls:
            self.assertIn(str(self.root / "_internal"), call.kwargs["library_path"])

    def test_new_glibc_requirement_fails_but_high_definitions_do_not(self):
        self.binary("module.so")
        for requirement, compatible in (("GLIBC_2.35", True), ("GLIBC_2.38", False)):
            with self.subTest(requirement=requirement), self.tools({"module.so": metadata(
                    needs={"libc.so.6": [requirement]}, provides=["GLIBC_2.99"])}):
                report = audit.audit_bundle(self.root)
            self.assertEqual(report["abi_compatible"], compatible, report["errors"])
            self.assertEqual(report["max_glibc"], requirement.removeprefix("GLIBC_"))

    def test_wrong_machine_and_elf_class_are_rejected(self):
        self.binary("arm.so", machine=183)
        self.binary("x86_32.so", machine=3, elf_class=1)
        with self.tools({name: metadata() for name in ("arm.so", "x86_32.so")}):
            report = audit.audit_bundle(self.root)
        self.assertFalse(report["abi_compatible"])
        self.assertEqual(len([error for error in report["errors"] if "EM_X86_64" in error]), 2)

    def test_needed_isa_is_checked_without_rejecting_dispatched_isa_used(self):
        self.binary("module.so")
        baseline = metadata() + "\n Properties: x86 ISA used: x86-64-v3\n"
        with self.tools({"module.so": baseline}):
            self.assertTrue(audit.audit_bundle(self.root)["abi_compatible"])
        with self.tools({"module.so": metadata(isa="x86-64-baseline, x86-64-v2")}):
            report = audit.audit_bundle(self.root)
        self.assertFalse(report["abi_compatible"])
        self.assertTrue(any("ISA_1_NEEDED" in error for error in report["errors"]))

    def test_unresolved_dependency_and_host_library_map_are_recorded(self):
        self.binary("module.so")
        description = metadata(needs={"libmissing.so.1": ["EXAMPLE_1"]})
        libraries = {"module.so": {"libmissing.so.1": "not found", "libc.so.6": "/lib/libc.so.6"}}
        with self.tools({"module.so": description}, libraries):
            report = audit.audit_bundle(self.root)
        self.assertFalse(report["abi_compatible"])
        self.assertEqual(report["records"][0]["unresolved"], ["libmissing.so.1"])
        self.assertEqual(report["records"][0]["host_library_map"]["libc.so.6"], "/lib/libc.so.6")

    def test_unapproved_external_library_is_not_treated_as_bundled(self):
        self.binary("module.so")
        description = metadata(needs={"libjpeg.so.8": []})
        with self.tools({"module.so": description}, {"module.so": {"libjpeg.so.8": "/usr/lib/libjpeg.so.8"}}):
            report = audit.audit_bundle(self.root)
        self.assertFalse(report["abi_compatible"])
        self.assertTrue(any("allowlist" in error for error in report["errors"]))

    def test_glibc_loader_and_nvidia_are_never_bundled(self):
        names = ("_internal/libc.so.6", "_internal/ld-linux-x86-64.so.2", "_internal/libcuda.so.1")
        for name in names:
            self.binary(name)
        with self.tools({name: metadata() for name in names}):
            report = audit.audit_bundle(self.root)
        self.assertFalse(report["abi_compatible"])
        self.assertEqual(len([error for error in report["errors"] if "forbidden" in error]), 3)

    def test_glibc_mvec_is_allowed_from_system_but_forbidden_in_bundle(self):
        self.binary("module.so")
        descriptions = {"module.so": metadata(needs={"libmvec.so.1": ["GLIBC_2.22"]})}
        libraries = {"module.so": {"libmvec.so.1": "/lib/x86_64-linux-gnu/libmvec.so.1"}}
        with self.tools(descriptions, libraries):
            report = audit.audit_bundle(self.root)
        self.assertTrue(report["abi_compatible"], report["errors"])
        self.assertEqual(report["records"][0]["host_library_map"]["libmvec.so.1"],
                         "/lib/x86_64-linux-gnu/libmvec.so.1")
        self.binary("_internal/libmvec.so.1")
        descriptions["_internal/libmvec.so.1"] = metadata(needs={"libc.so.6": ["GLIBC_2.17"]})
        with self.tools(descriptions, libraries):
            report = audit.audit_bundle(self.root)
        self.assertFalse(report["abi_compatible"])
        self.assertTrue(any("libmvec.so.1" in error and "forbidden" in error for error in report["errors"]))

    def test_glibc_private_is_rejected_even_when_resolved_by_a_system_library(self):
        self.binary("module.so")
        description = metadata(needs={"libc.so.6": ["GLIBC_2.17", "GLIBC_PRIVATE"]})
        with self.tools({"module.so": description}):
            report = audit.audit_bundle(self.root)
        self.assertFalse(report["abi_compatible"])
        self.assertTrue(any("GLIBC_PRIVATE" in error for error in report["errors"]))

    def test_higher_cpp_abi_requires_a_compatible_bundled_provider(self):
        consumer = self.binary("_internal/module.so")
        provider = self.binary("_internal/libstdc++.so.6")
        descriptions = {str(consumer.relative_to(self.root)): metadata(needs={
            "libc.so.6": ["GLIBC_2.17"], "libstdc++.so.6": ["GLIBCXX_3.4.32", "CXXABI_1.3.15"]}),
            str(provider.relative_to(self.root)): metadata(needs={"libc.so.6": ["GLIBC_2.17"]},
                provides=["GLIBCXX_3.4.32", "CXXABI_1.3.15"], soname="libstdc++.so.6")}
        libraries = {str(consumer.relative_to(self.root)): {"libc.so.6": "/lib/libc.so.6", "libstdc++.so.6": str(provider)}}
        with self.tools(descriptions, libraries):
            report = audit.audit_bundle(self.root)
        self.assertTrue(report["abi_compatible"], report["errors"])
        self.assertEqual(report["max_glibcxx"], "3.4.32")
        descriptions[str(provider.relative_to(self.root))] = metadata(
            needs={"libc.so.6": ["GLIBC_2.38"]}, provides=["GLIBCXX_3.4.32", "CXXABI_1.3.15"])
        with self.tools(descriptions, libraries):
            self.assertFalse(audit.audit_bundle(self.root)["abi_compatible"])

    def test_higher_cpp_abi_from_host_is_rejected(self):
        self.binary("module.so")
        description = metadata(needs={"libstdc++.so.6": ["GLIBCXX_3.4.32"]})
        with self.tools({"module.so": description}, {"module.so": {"libstdc++.so.6": "/usr/lib/libstdc++.so.6"}}):
            report = audit.audit_bundle(self.root)
        self.assertFalse(report["abi_compatible"])
        self.assertTrue(any("no compatible bundled provider" in error for error in report["errors"]))

    def test_empty_bundle_cli_writes_failure_json_and_returns_one(self):
        output = Path(self.temporary.name) / "audit.json"
        with redirect_stdout(io.StringIO()):
            result = audit.main([str(self.root), "--output", str(output), "--max-glibc", "2.35"])
        self.assertEqual(result, 1)
        report = json.loads(output.read_text())
        self.assertFalse(report["abi_compatible"])
        self.assertEqual(report["elf_count"], 0)
        self.assertTrue(any("not a successful execution test" in note for note in report["notes"]))

    @unittest.skipUnless(shutil.which("readelf") and shutil.which("ldd") and Path("/bin/true").is_file()
                         and platform.machine().lower() in ("x86_64", "amd64"), "GNU Linux x86_64 tools unavailable")
    def test_real_extensionless_elf_with_gnu_tools(self):
        shutil.copy2("/bin/true", self.root / "bootloader")
        report = audit.audit_bundle(self.root, max_glibc="99.0")
        self.assertEqual(report["elf_count"], 1)
        self.assertTrue(report["abi_compatible"], report["errors"])
        self.assertIsNotNone(report["max_glibc"])
        self.assertIn("libc.so.6", report["records"][0]["host_library_map"])


if __name__ == "__main__":
    unittest.main()
