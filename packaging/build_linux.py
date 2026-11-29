#!/usr/bin/env python3
"""Build a clean-source, onedir Linux x86_64 release with bundled FFmpeg.

Install requirements-build.txt into an isolated Python 3.12 environment first.
The vendor directory is produced from pinned sources by build_ffmpeg.py.
This script does not download or install system packages.
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import time


REPO = Path(__file__).resolve().parents[1]
DEPENDENCIES = ("PyInstaller", "pyinstaller-hooks-contrib", "altgraph", "packaging", "setuptools", "numpy", "Pillow")
MEDIA_PROFILES = {
    "modern": dict(nvenc_api="12.1", minimum_linux_driver="530.41.03",
                   vendor_root="vendor/ffmpeg", bin_dir="bin"),
    "nvenc11": dict(nvenc_api="11.0", minimum_linux_driver="455.28",
                    vendor_root="vendor/ffmpeg-nvenc11", bin_dir="bin/nvenc11"),
}


def run(command, **kwargs):
    return subprocess.check_output(command, text=True, **kwargs).strip()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def version(source):
    for item in ast.parse(source).body:
        if isinstance(item, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__version__" for t in item.targets):
            return ast.literal_eval(item.value)
    raise RuntimeError("application version missing")


def validate_compat_arguments(app_version, compat_root, compat_manifest):
    """Keep historical 1.0 builds possible; 1.1+ releases must ship both tools."""
    if (compat_root is None) != (compat_manifest is None):
        raise ValueError("--compat-ffmpeg-root and --compat-vendor-manifest must be supplied together")
    match = re.match(r"^(\d+)\.(\d+)(?:\.|$)", app_version)
    if match is None:
        raise ValueError(f"invalid application version: {app_version}")
    if tuple(map(int, match.groups())) >= (1, 1) and compat_root is None:
        raise ValueError("version 1.1 and later require both modern and nvenc11 FFmpeg profiles")


def checked_sha256(path, expected, description):
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        raise ValueError(f"missing/invalid SHA256 for {description}")
    with Path(path).open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected.lower():
        raise ValueError(f"SHA256 mismatch for {description}: expected {expected}, actual {actual}")


def load_vendor_profile(root, manifest_path, profile_id):
    root, manifest_path = Path(root).resolve(), Path(manifest_path).resolve()
    info = json.loads(manifest_path.read_text(encoding="utf-8"))
    spec = MEDIA_PROFILES[profile_id]
    if not isinstance(info, dict):
        raise ValueError(f"invalid {profile_id} vendor manifest")
    # The original modern manifest predates profile labels. Its known source
    # header ref still identifies the API; compatibility manifests are explicit.
    inferred = None
    for item in info.get("sources", []):
        if item.get("name") == "nv-codec-headers":
            inferred = {"n12.1.14.0": "12.1", "n11.0.10.3": "11.0"}.get(item.get("ref"))
    actual_api = info.get("nvenc_api", inferred)
    if info.get("profile_id", "modern") != profile_id or actual_api != spec["nvenc_api"]:
        raise ValueError(f"vendor profile/API does not match {profile_id} / {spec['nvenc_api']}")
    if info.get("minimum_linux_driver", spec["minimum_linux_driver"]) != spec["minimum_linux_driver"]:
        raise ValueError(f"unexpected minimum Linux driver in {profile_id} manifest")
    for tool in ("ffmpeg", "ffprobe"):
        path = root / "bin" / tool
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f"vendor executable missing: {path}")
        checked_sha256(path, info.get("binaries", {}).get(tool, {}).get("sha256"), f"{profile_id}/{tool}")
    return dict(id=profile_id, **spec, root=root, manifest_path=manifest_path, build=info)


def copy_vendor_profile(profile, destination):
    target = destination / profile["vendor_root"]
    original = profile["root"]
    shutil.copytree(original, target, symlinks=True,
                    ignore=lambda directory, names: {"lib", "include"} if Path(directory) == original else set())
    shutil.copy2(profile["manifest_path"], target / "vendor-manifest.json")
    wrappers = destination / profile["bin_dir"]
    wrappers.mkdir(parents=True, exist_ok=True)
    for tool in ("ffmpeg", "ffprobe"):
        copied = target / "bin" / tool
        checked_sha256(copied, profile["build"]["binaries"][tool]["sha256"], f"copied {profile['id']}/{tool}")
        (wrappers / tool).symlink_to(os.path.relpath(copied, wrappers))


def vendor_license_inventory(profile, destination):
    """Inventory and verify each profile's retained sources and license files."""
    info = profile["build"]
    relative = Path(profile["vendor_root"]) / info.get("corresponding_sources", "sources")
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("unsafe corresponding_sources path")
    result = []
    for item in info.get("sources", []):
        name, archive = item["name"], item["archive"]
        if Path(name).name != name or Path(archive).name != archive:
            raise ValueError("unsafe source component/archive path")
        source_archive = relative / archive
        checked_sha256(destination / source_archive, item.get("sha256"), f"{profile['id']} source {name}")
        license_root = relative / "licenses" / name
        for filename in item.get("license_paths", []):
            path = Path(filename)
            if path.is_absolute() or ".." in path.parts or not (destination / license_root / path).is_file():
                raise ValueError(f"missing/unsafe {profile['id']} license: {name}/{filename}")
        files = sorted(str(path.relative_to(destination))
                       for path in (destination / license_root).rglob("*") if path.is_file())
        if not files:
            raise ValueError(f"license files missing for {profile['id']}/{name}")
        result.append(dict(component=name, profile_id=profile["id"], version=item.get("ref", ""),
                           source=item.get("url"), source_commit=item.get("commit"),
                           archive=str(source_archive), archive_sha256=item["sha256"], files=files))
    return result


def profile_metadata(profile, destination):
    ffmpeg = destination / profile["bin_dir"] / "ffmpeg"
    ffprobe = destination / profile["bin_dir"] / "ffprobe"
    ffmpeg_version = run([str(ffmpeg), "-version"]).splitlines()[0]
    ffprobe_version = run([str(ffprobe), "-version"]).splitlines()[0]
    if ffmpeg_version.split("version ", 1)[-1].split()[0] != ffprobe_version.split("version ", 1)[-1].split()[0]:
        raise ValueError(f"{profile['id']}: FFmpeg and ffprobe are from different releases")
    return dict(id=profile["id"], nvenc_api=profile["nvenc_api"],
                minimum_linux_driver=profile["minimum_linux_driver"],
                ffmpeg=str(ffmpeg.relative_to(destination)), ffprobe=str(ffprobe.relative_to(destination)),
                vendor_root=profile["vendor_root"], vendor_manifest=f"{profile['vendor_root']}/vendor-manifest.json",
                version=ffmpeg_version, ffprobe_version=ffprobe_version, build=profile["build"],
                nvenc_runtime_tested=False)


def validate_compat_check(report, destination):
    """A CPU-only check must still exercise the explicitly selected old tool."""
    if report.get("success") is not True:
        raise ValueError("nvenc11 explicit H264 environment check did not pass")
    for tool in ("ffmpeg", "ffprobe"):
        actual = report.get("checks", {}).get(tool, {}).get("path")
        expected = destination / "bin" / "nvenc11" / tool
        if not actual or Path(actual).resolve() != expected.resolve():
            raise ValueError(f"nvenc11 environment check used a different {tool}")
    configs = report.get("checks", {}).get("video", {}).get("configurations", [])
    if not configs or any(config.get("encoder") != "h264" or
                          Path(config.get("ffmpeg", "")).resolve() != (destination / "bin/nvenc11/ffmpeg").resolve()
                          for config in configs):
        raise ValueError("nvenc11 environment check did not use the explicit H264 toolchain")


def copy_licenses(destination, font_license, toc):
    directory = destination / "licenses"
    directory.mkdir()
    inventory = []
    for name in DEPENDENCIES:
        dist = metadata.distribution(name)
        files = []
        for entry in dist.files or []:
            low = str(entry).lower()
            if any(word in low for word in ("license", "copying", "notice")) and ".py" not in Path(low).suffix:
                source = Path(dist.locate_file(entry))
                if not source.is_file():
                    continue
                relative = Path(name) / Path(str(entry))
                if ".." in relative.parts:
                    continue
                target = directory / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                files.append(str(target.relative_to(destination)))
        if not files:
            raise RuntimeError(f"license files missing for {name}")
        inventory.append(dict(component=name, version=dist.version, files=files,
                              source=f"https://pypi.org/project/{name}/{dist.version}/#files"))
    python_license = Path(sysconfig.get_path("stdlib")) / "LICENSE.txt"
    if not python_license.is_file():
        python_license = Path(sys.base_prefix) / "LICENSE.txt"
    if not python_license.is_file():
        raise RuntimeError("Python LICENSE.txt missing")
    target = directory / "Python" / "LICENSE.txt"
    target.parent.mkdir()
    shutil.copy2(python_license, target)
    inventory.append(dict(component="Python", version=platform.python_version(),
                          files=[str(target.relative_to(destination))], source="https://www.python.org/downloads/source/"))
    target = directory / "NotoSansCJK" / "copyright"
    target.parent.mkdir()
    shutil.copy2(font_license, target)
    inventory.append(dict(component="Noto Sans CJK", files=[str(target.relative_to(destination))],
                          source="https://github.com/notofonts/noto-cjk"))
    # Native system dependencies copied by PyInstaller need their own notices.
    originals = {}
    def visit(value):
        if isinstance(value, (tuple, list)):
            if (len(value) == 3 and isinstance(value[0], str) and isinstance(value[1], str)
                    and value[2] in ("BINARY", "EXTENSION")):
                originals[value[0]] = value[1]
            else:
                for child in value:
                    visit(child)
    visit(ast.literal_eval(toc.read_text()))
    packages = set()
    for relative, original in originals.items():
        if not (destination/"_internal"/relative).exists() or not original.startswith(("/lib/", "/usr/lib/")):
            continue
        if not shutil.which("dpkg-query"):
            raise RuntimeError("dpkg-query is required to collect system-library copyright notices")
        candidates = [original, str(Path(original).resolve())]
        owner = None
        for candidate in candidates:
            result = subprocess.run(["dpkg-query", "-S", candidate], capture_output=True, text=True)
            if result.returncode == 0:
                owner = result.stdout.split(": ", 1)[0].splitlines()[0]
                break
        if not owner:
            raise RuntimeError(f"cannot find native-library license owner: {original}")
        packages.add(owner)
    for package in sorted(packages):
        files = run(["dpkg-query", "-L", package]).splitlines()
        copyrights = [Path(p) for p in files if p.endswith("/copyright") and Path(p).is_file()]
        if not copyrights:
            raise RuntimeError(f"copyright file missing for system package {package}")
        target = directory/"system"/package.replace(":", "_")/"copyright"
        target.parent.mkdir(parents=True)
        shutil.copy2(copyrights[0], target)
        inventory.append(dict(component=package, version=run(["dpkg-query", "-W", "-f=${Version}", package]),
                              files=[str(target.relative_to(destination))]))
    write_json(directory/"inventory.json", inventory)
    return inventory


def archive_bundle(folder, archive, stamp):
    def normalize(info):
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.mtime = stamp
        if info.isdir():
            info.mode = 0o755
        elif info.isfile():
            info.mode = 0o755 if info.mode & 0o111 else 0o644
        if info.issym() and (Path(info.linkname).is_absolute() or
                            not (folder/Path(info.name).relative_to(folder.name)).resolve().is_relative_to(folder.resolve())):
            raise RuntimeError(f"unsafe release symlink: {info.name}")
        return info
    with archive.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=stamp, compresslevel=6) as gz:
            with tarfile.open(fileobj=gz, mode="w") as tar:
                tar.add(folder, arcname=folder.name, filter=normalize)
    with archive.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    archive.with_suffix(archive.suffix+".sha256").write_text(f"{digest}  {archive.name}\n")
    return digest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ffmpeg-root", required=True, type=Path, help="extracted upstream root containing bin/ffmpeg and bin/ffprobe")
    p.add_argument("--vendor-manifest", required=True, type=Path, help="upstream version, URL, checksum and source information JSON")
    p.add_argument("--compat-ffmpeg-root", type=Path, help="nvenc11 vendor root (required for application 1.1 and later)")
    p.add_argument("--compat-vendor-manifest", type=Path, help="nvenc11 build manifest; supply with --compat-ffmpeg-root")
    p.add_argument("--font", type=Path, default=Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"))
    p.add_argument("--font-license", type=Path, default=Path("/usr/share/doc/fonts-noto-cjk/copyright"))
    p.add_argument("--output", type=Path, default=REPO/"dist")
    p.add_argument("--system-cxx", action="store_true", help="use standard OS libstdc++6/libgcc-s1 instead of bundling the build host's versions")
    args = p.parse_args(argv)
    if platform.system() != "Linux" or platform.machine() != "x86_64" or sys.version_info[:2] != (3, 12):
        p.error("build requires Linux x86_64 and Python 3.12")
    if (args.compat_ffmpeg_root is None) != (args.compat_vendor_manifest is None):
        p.error("--compat-ffmpeg-root and --compat-vendor-manifest must be supplied together")
    for value in (args.font, args.font_license, args.vendor_manifest, args.compat_vendor_manifest):
        if value is None:
            continue
        if not value.is_file():
            p.error(f"file missing: {value}")
    dirty = bool(run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=REPO))
    if dirty:
        p.error("commit source changes before a release build")
    commit = run(["git", "rev-parse", "HEAD"], cwd=REPO)
    stamp = int(run(["git", "show", "-s", "--format=%ct", "HEAD"], cwd=REPO))
    app_version = version(run(["git", "show", f"{commit}:tarvideo/__init__.py"], cwd=REPO))
    try:
        validate_compat_arguments(app_version, args.compat_ffmpeg_root, args.compat_vendor_manifest)
        profiles = [load_vendor_profile(args.ffmpeg_root, args.vendor_manifest, "modern")]
        if args.compat_ffmpeg_root is not None:
            profiles.append(load_vendor_profile(args.compat_ffmpeg_root, args.compat_vendor_manifest, "nvenc11"))
    except (OSError, ValueError, KeyError) as exc:
        p.error(str(exc))
    dependencies = {name: metadata.version(name) for name in DEPENDENCIES}
    pinned = {}
    for line in run(["git", "show", f"{commit}:packaging/requirements-build.txt"], cwd=REPO).splitlines():
        if line and not line.startswith("#"):
            name, required = line.split("==", 1)
            pinned[name] = required
    if dependencies != pinned:
        p.error(f"install the exact requirements-build.txt versions: {dependencies}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    name = f"tilevideofortar-{app_version}-linux-x86_64"
    destination = output/name
    archive = output/(name+".tar.gz")
    if destination.exists() or archive.exists():
        p.error(f"output already exists: {destination} or {archive}")
    vendor_info = profiles[0]["build"]
    (REPO/"build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="release-build-", dir=REPO/"build") as temporary:
        work = Path(temporary)
        snapshot = work/"source"
        snapshot.mkdir()
        subprocess.run(["git", "archive", "--format=tar", "--output", str(work/"source.tar"), commit],
                       cwd=REPO, check=True)
        with tarfile.open(work/"source.tar") as source:
            source.extractall(snapshot, filter="data")
        env = dict(os.environ, SOURCE_DATE_EPOCH=str(stamp), PYINSTALLER_CONFIG_DIR=str(work/"cache"))
        command = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--onedir", "--clean", "--noupx",
                   "--name", "tilevideofortar", "--paths", str(snapshot),
                   "--add-data", f"{args.font.resolve()}:assets", "--distpath", str(work/"dist"),
                   "--workpath", str(work/"work"), "--specpath", str(work/"spec"),
                   str(snapshot/"packaging/entrypoint.py")]
        with (work/"build.log").open("w") as logfile:
            subprocess.run(command, cwd=snapshot, env=env, stdout=logfile, stderr=subprocess.STDOUT, check=True)
        shutil.copytree(work/"dist/tilevideofortar", destination, symlinks=True)
        if args.system_cxx:
            for path in (destination/"_internal").rglob("*"):
                if path.name.startswith(("libstdc++", "libgcc_s")) and not path.is_dir():
                    path.unlink()
        for profile in profiles:
            copy_vendor_profile(profile, destination)
        shutil.copy2(snapshot/"packaging/README_ja.md", destination/"README_ja.md")
        # Preserve the source documentation's relative links, including code
        # and synthetic examples, using the same immutable source snapshot.
        shutil.copytree(snapshot, destination, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        # Ship the matching application source and rebuild helpers, excluding data and environments.
        source_archive = destination/"source.tar.gz"
        subprocess.run(["git", "archive", "--format=tar.gz", "--output", str(source_archive), commit], cwd=REPO, check=True)
        validation = destination/"validation"
        validation.mkdir()
        shutil.copy2(work/"build.log", validation/"build.log")
        inventory = copy_licenses(destination, args.font_license,
                                  work/"work/tilevideofortar/COLLECT-00.toc")
        for profile in profiles:
            inventory.extend(vendor_license_inventory(profile, destination))
        write_json(destination/"licenses/inventory.json", inventory)
        abi_path = validation/"abi.json"
        status = subprocess.run([sys.executable, str(snapshot/"packaging/audit_elf.py"), str(destination),
                                 "--output", str(abi_path), "--max-glibc", "2.35"],
                                capture_output=True, text=True)
        if status.returncode:
            raise RuntimeError(f"ABI audit failed: {abi_path}\n{status.stdout[-2000:]}\n{status.stderr[-1000:]}")
        abi = json.loads(abi_path.read_text())
        media_profiles = [profile_metadata(profile, destination) for profile in profiles]
        releases = {profile["version"].split("version ", 1)[-1].split()[0] for profile in media_profiles}
        if len(releases) != 1:
            raise RuntimeError("all bundled FFmpeg profiles must use the same FFmpeg release")
        ffmpeg_version = media_profiles[0]["version"]
        ffprobe_version = media_profiles[0]["ffprobe_version"]
        write_json(destination/"RELEASE.json", dict(
            name="tilevideofortar", version=app_version, source_commit=commit, dirty_source=dirty,
            platform="linux-x86_64", target_ubuntu=["22.04", "24.04"], python=platform.python_version(),
            build_os=platform.freedesktop_os_release(), build_libc=platform.libc_ver(),
            dependencies=dependencies, system_cxx=args.system_cxx,
            os_runtime=["glibc >= 2.35", "libstdc++6", "libgcc-s1"] if args.system_cxx else ["glibc >= 2.35"],
            ffmpeg=dict(version=ffmpeg_version, ffprobe_version=ffprobe_version, build=vendor_info),
            ffmpeg_profiles=media_profiles,
            abi=dict(compatible=abi.get("abi_compatible"), max_glibc=abi.get("max_glibc"), report="validation/abi.json"),
            ubuntu_runtime_validation="host CPU test in validation/; Ubuntu matrix results are separate",
            smoke_validation="required: default codec environment check, h264 variable-duration smoke and explicit nvenc11 H264 check when included",
            nvidia_validation="NVENC API profiles require target-machine driver and actual GPU probes; CPU checks do not validate old-driver NVENC",
            license_inventory="licenses/inventory.json", source_archive="source.tar.gz"))
        notice = ["# Third-party notices / 第三者の告知", "",
                  "各コンポーネントの全文ライセンスは licenses/ と各 vendor/ffmpeg*/ を参照してください。",
                  "本体のライセンス条件はリポジトリの指定に従い、このパッケージ作成では変更しません。", "",
                  "FFmpeg / ffprobe は同一の固定ソースからビルドしています。版・SHA256・ソース情報は RELEASE.json を参照してください。",
                  "対応する原ソース一式、ライセンス、ビルドコマンドとスクリプトは各 vendor/ffmpeg*/sources/ に保持しています。", "",
                  "| Component | Version | License files |", "| --- | --- | --- |"]
        for item in inventory:
            notice.append(f"| {item['component']} | {item.get('version','')} | {'; '.join(item['files'])} |")
        (destination/"THIRD_PARTY_NOTICES.md").write_text("\n".join(notice)+"\n")
        result = subprocess.run([str(destination/"tilevideofortar"), "--check-env", "--json"],
                                    capture_output=True, text=True, timeout=150)
        (validation/"check-env.log").write_text(result.stderr)
        (validation/"check-env.json").write_text(result.stdout)
        if result.returncode:
            raise RuntimeError(f"bundled runtime environment check failed: {validation/'check-env.json'}")
        if any(profile["id"] == "nvenc11" for profile in profiles):
            result = subprocess.run(
                [str(destination/"tilevideofortar"), "--check-env", "--encoder", "h264",
                 "--ffmpeg", str(destination/"bin/nvenc11/ffmpeg"), "--json"],
                capture_output=True, text=True, timeout=150)
            (validation/"check-env-nvenc11-h264.log").write_text(result.stderr)
            (validation/"check-env-nvenc11-h264.json").write_text(result.stdout)
            if result.returncode:
                raise RuntimeError(f"nvenc11 CPU H264 check failed: {validation/'check-env-nvenc11-h264.json'}")
            validate_compat_check(json.loads(result.stdout), destination)
        subprocess.run([sys.executable, str(snapshot/"packaging/smoke_release.py"),
                            str(destination/"tilevideofortar"), "--report", str(validation/"smoke.json")],
                           check=True, stdout=subprocess.DEVNULL, timeout=180)
    digest = archive_bundle(destination, archive, stamp)
    print(json.dumps(dict(directory=str(destination), archive=str(archive), sha256=digest,
                          source_commit=commit, dirty_source=dirty), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
