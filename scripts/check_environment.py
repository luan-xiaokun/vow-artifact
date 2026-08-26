#!/usr/bin/env python3
"""Check the local toolchain and integrity of bundled artifact fixtures."""

from __future__ import annotations

import argparse
import ctypes.util
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_fixtures() -> list[str]:
    failures: list[str] = []
    checksum_file = ROOT / "data" / "CHECKSUMS.sha256"
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split(maxsplit=1)
        path = ROOT / "data" / relative.strip()
        if not path.is_file():
            failures.append(f"missing fixture: {path.relative_to(ROOT)}")
        elif sha256(path) != expected:
            failures.append(f"checksum mismatch: {path.relative_to(ROOT)}")
    return failures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Fail instead of warning when CUDA is unavailable.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    failures: list[str] = []
    if sys.version_info < (3, 13):
        failures.append("Python 3.13 or newer is required")

    for executable in ("git", "cargo", "rustc", "gcc", "make", "pkg-config"):
        if shutil.which(executable) is None:
            failures.append(f"missing executable: {executable}")

    if shutil.which("pkg-config") is not None:
        for package in ("openssl", "libffi"):
            probe = subprocess.run(
                ["pkg-config", "--exists", package],
                check=False,
                capture_output=True,
            )
            if probe.returncode != 0:
                failures.append(
                    f"missing development package visible to pkg-config: {package}"
                )
    if ctypes.util.find_library("gomp") is None:
        failures.append("missing GNU OpenMP runtime: libgomp")

    rdf_library = (
        ROOT
        / "src"
        / "watermark_suite"
        / "schemes"
        / "rdf"
        / "optimized_levenshtein_c.so"
    )
    if not rdf_library.is_file():
        failures.append(
            "RDF native library is not built; run "
            "`python scripts/build_native.py`"
        )

    try:
        import torch
    except ImportError:
        failures.append("PyTorch is not installed")
    else:
        if torch.cuda.is_available():
            memory_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
            print(f"CUDA: {torch.cuda.get_device_name(0)} ({memory_gib:.1f} GiB)")
        elif args.require_cuda:
            failures.append("CUDA is required but unavailable")
        else:
            print("CUDA: unavailable (GPU experiment plans will not run)")

    try:
        import voprf_py  # noqa: F401
    except ImportError:
        failures.append("voprf_py is not installed; run `uv sync --frozen --no-dev`")

    failures.extend(verify_fixtures())
    if failures:
        for failure in failures:
            print(f"ERROR: {failure}", file=sys.stderr)
        return 1

    print(f"Python: {sys.version.split()[0]}")
    print("Bundled fixture checksums: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
