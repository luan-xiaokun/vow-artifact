from __future__ import annotations

import hashlib
import importlib.util
import tarfile
from pathlib import Path


MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "build_release_archive.py"
)
SPEC = importlib.util.spec_from_file_location("build_release_archive", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

ARCHIVE_ROOT = MODULE.ARCHIVE_ROOT
build_archive = MODULE.build_archive


def test_release_archive_is_deterministic_and_metadata_neutral(tmp_path):
    first = tmp_path / "first.tar.gz"
    second = tmp_path / "second.tar.gz"

    first_digest = build_archive(first, epoch=0)
    second_digest = build_archive(second, epoch=0)

    assert first_digest == second_digest
    assert first.read_bytes() == second.read_bytes()
    assert first_digest == hashlib.sha256(first.read_bytes()).hexdigest()

    with tarfile.open(first, "r:gz") as archive:
        members = archive.getmembers()
        names = {member.name for member in members}
        assert f"{ARCHIVE_ROOT}/.gitignore" in names
        assert f"{ARCHIVE_ROOT}/MANIFEST.sha256" in names
        assert f"{ARCHIVE_ROOT}/voprf-py/Cargo.lock" in names
        assert (
            f"{ARCHIVE_ROOT}/src/watermark_suite/schemes/rdf/"
            "optimized_levenshtein_c.c"
        ) in names
        assert all(member.uid == 0 and member.gid == 0 for member in members)
        assert all(member.uname == "" and member.gname == "" for member in members)
        assert all(member.mtime == 0 for member in members)
        assert not any(member.issym() or member.islnk() for member in members)


def test_release_archive_ignores_native_build_outputs(tmp_path, monkeypatch):
    selected = tmp_path / "README.md"
    selected.write_text("artifact source\n", encoding="utf-8")

    native_output = tmp_path / "voprf-py" / "target" / "release" / ".cargo-lock"
    native_output.parent.mkdir(parents=True)
    native_output.write_text("generated\n", encoding="utf-8")

    monkeypatch.setattr(MODULE, "ROOT", tmp_path)

    MODULE._check_no_unexpected_files((selected,))


def test_release_archive_ignores_git_metadata(tmp_path, monkeypatch):
    selected = tmp_path / "README.md"
    selected.write_text("artifact source\n", encoding="utf-8")

    git_object = tmp_path / ".git" / "objects" / "ab" / "cdef"
    git_object.parent.mkdir(parents=True)
    git_object.write_bytes(b"generated git metadata")

    monkeypatch.setattr(MODULE, "ROOT", tmp_path)

    MODULE._check_no_unexpected_files((selected,))
