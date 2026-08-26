#!/usr/bin/env python3
"""Build a deterministic, metadata-neutral source artifact archive."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
import re
import tarfile
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_ROOT = "vow-artifact"

ROOT_FILES = {
    ".gitignore",
    ".python-version",
    "ARTIFACT.md",
    "LICENSE",
    "README.md",
    "THIRD_PARTY_NOTICES.md",
    "hatch_build.py",
    "pyproject.toml",
    "uv.lock",
}

EXACT_FILES = {
    "data/CHECKSUMS.sha256",
    "data/c4_realnewslike_subset_1000.jsonl",
    "data/pdw/params",
    "data/pdw/pk",
    "data/pdw/sk",
    "data/server_seed",
    "data/upv/combine_model.pt",
    "data/upv/private_detector.pt",
    "data/upv/private_detector_calibration.json",
    "experiments/benchmark_fpr_calibration.py",
    "experiments/run_inter_token_latency.py",
    "licenses/Apache-2.0.txt",
    "licenses/GPL-3.0-only.txt",
    "scripts/build_native.py",
    "scripts/build_release_archive.py",
    "scripts/check_environment.py",
    "scripts/download_assets.py",
    "voprf-py/Cargo.lock",
    "voprf-py/Cargo.toml",
    "voprf-py/pyproject.toml",
    "voprf-py/python/voprf_py/__init__.py",
    "voprf-py/python/voprf_py/py.typed",
    "voprf-py/python/voprf_py/voprf_py.pyi",
    "voprf-py/src/bindings.rs",
    "voprf-py/src/lib.rs",
}

TREE_RULES = {
    "experiments/plans": ({".yaml"}, set()),
    "src/watermark_suite": (
        {".c", ".py", ".pyi", ".pyx"},
        {"Makefile"},
    ),
    "tests": ({".py"}, set()),
}

IGNORED_PARTS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "dist",
    "output",
}
IGNORED_SUFFIXES = {".pyc", ".so"}
TEXT_SUFFIXES = {
    ".c",
    ".lock",
    ".md",
    ".py",
    ".pyi",
    ".pyx",
    ".rs",
    ".sha256",
    ".toml",
    ".txt",
    ".yaml",
}
LOCAL_PATH_PATTERNS = (
    re.compile(rb"/" + rb"home/[^/\s]+/"),
    re.compile(rb"/" + rb"Users/[^/\s]+/"),
    re.compile(rb"[A-Za-z]:\\\\Users\\\\"),
)


def _relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _selected_files() -> tuple[Path, ...]:
    relative_paths = set(ROOT_FILES) | set(EXACT_FILES)
    for directory, (suffixes, names) in TREE_RULES.items():
        root = ROOT / directory
        for path in root.rglob("*"):
            if path.is_file() and (path.suffix in suffixes or path.name in names):
                relative_paths.add(_relative(path))

    selected = tuple(ROOT / path for path in sorted(relative_paths))
    missing = [_relative(path) for path in selected if not path.is_file()]
    if missing:
        raise RuntimeError(f"release allowlist contains missing files: {missing}")
    symlinks = [_relative(path) for path in selected if path.is_symlink()]
    if symlinks:
        raise RuntimeError(f"release allowlist contains symlinks: {symlinks}")
    return selected


def _is_ignored(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    if relative.parts[:2] in {
        ("data", "eli5"),
        ("voprf-py", "target"),
    }:
        return True
    return bool(set(relative.parts) & IGNORED_PARTS or path.suffix in IGNORED_SUFFIXES)


def _check_no_unexpected_files(selected: tuple[Path, ...]) -> None:
    selected_set = {path.resolve() for path in selected}
    unexpected = [
        _relative(path)
        for path in ROOT.rglob("*")
        if path.is_file()
        and not _is_ignored(path)
        and path.resolve() not in selected_set
    ]
    if unexpected:
        raise RuntimeError(
            "files are neither allowlisted nor explicitly ignored: "
            f"{sorted(unexpected)}"
        )


def _check_local_paths(path: Path, payload: bytes) -> None:
    if path.suffix not in TEXT_SUFFIXES and path.name not in {
        ".python-version",
        "Makefile",
    }:
        return
    for pattern in LOCAL_PATH_PATTERNS:
        if pattern.search(payload):
            raise RuntimeError(f"local absolute path found in {_relative(path)}")


def _tar_info(name: str, payload: bytes, *, mode: int, epoch: int) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name=name)
    info.size = len(payload)
    info.mode = mode
    info.mtime = epoch
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    return info


def _add_bytes(
    archive: tarfile.TarFile,
    name: str,
    payload: bytes,
    *,
    mode: int,
    epoch: int,
) -> None:
    archive.addfile(
        _tar_info(name, payload, mode=mode, epoch=epoch),
        io.BytesIO(payload),
    )


def build_archive(output: Path, *, epoch: int) -> str:
    selected = _selected_files()
    _check_no_unexpected_files(selected)

    payloads: list[tuple[str, bytes, int]] = []
    manifest_lines = []
    for path in selected:
        relative = _relative(path)
        payload = path.read_bytes()
        _check_local_paths(path, payload)
        executable = (
            relative.startswith(("scripts/", "experiments/")) and path.suffix == ".py"
        )
        mode = 0o755 if executable else 0o644
        payloads.append((relative, payload, mode))
        manifest_lines.append(f"{hashlib.sha256(payload).hexdigest()}  {relative}")

    manifest = ("\n".join(manifest_lines) + "\n").encode("utf-8")
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as raw:
            temporary = Path(raw.name)
            with gzip.GzipFile(
                fileobj=raw,
                mode="wb",
                filename="",
                mtime=0,
            ) as zipped:
                with tarfile.open(
                    fileobj=zipped,
                    mode="w",
                    format=tarfile.PAX_FORMAT,
                ) as archive:
                    for relative, payload, mode in payloads:
                        _add_bytes(
                            archive,
                            f"{ARCHIVE_ROOT}/{relative}",
                            payload,
                            mode=mode,
                            epoch=epoch,
                        )
                    _add_bytes(
                        archive,
                        f"{ARCHIVE_ROOT}/MANIFEST.sha256",
                        manifest,
                        mode=0o644,
                        epoch=epoch,
                    )
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    print(f"Wrote {output}")
    print(f"SHA256 {digest}")
    return digest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "dist" / "vow-artifact-source.tar.gz",
    )
    parser.add_argument(
        "--source-date-epoch",
        type=int,
        default=int(os.environ.get("SOURCE_DATE_EPOCH", "0")),
        help="Normalized mtime stored for every tar member (default: 0).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.source_date_epoch < 0:
        raise ValueError("source date epoch must be non-negative")
    build_archive(args.output, epoch=args.source_date_epoch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
