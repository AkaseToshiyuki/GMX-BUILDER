#!/usr/bin/env python3
"""Verify release distributions contain hydrated assets and no private payloads."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path

from check_public_export import classify


def verify_lipid_members(data: bytes) -> None:
    """Check the embedded payload once, after verifying its pinned digest."""
    with tarfile.open(fileobj=io.BytesIO(data), mode="r|xz") as bundle:
        for member in bundle:
            path = Path(member.name)
            if (
                path.is_absolute()
                or ".." in path.parts
                or not path.parts
                or path.parts[0] not in {"gaff2", "lipid_equilibrated"}
                or not (member.isdir() or member.isfile())
                or classify(member.name)
            ):
                raise ValueError(f"Unexpected lipid archive member: {member.name}")
            if member.isfile() and path.suffix == ".json":
                with bundle.extractfile(member) as handle:
                    record = handle.read()
                if any(
                    marker in record
                    for marker in (b"/home/", b"/Users/", b"/root/", b"Private/reports/")
                ):
                    raise ValueError(f"Local path in lipid metadata: {member.name}")


def verify(directory: Path) -> None:
    manifest = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "src/gmxbuilder/data/prebuilt_assets/manifest.json"
        ).read_text()
    )
    core = "martini_v3.0.0.itp"
    core_digest = json.loads(
        (
            Path(__file__).resolve().parents[1] / "src/gmxbuilder/data/martini3/manifest.json"
        ).read_text()
    )["files"][core]
    archives = [*directory.glob("*.whl"), *directory.glob("*.tar.gz")]
    assert len(archives) == 2, "expected one wheel and one source distribution"
    checked_payload = False
    for path in archives:
        source = path.name.endswith(".tar.gz")
        archive = tarfile.open(path) if source else zipfile.ZipFile(path)
        names = archive.getnames() if source else archive.namelist()
        root = path.name.removesuffix(".tar.gz") + "/" if source else ""
        payloads = 0
        core_count = 0
        for name in names:
            relative = name.removeprefix(root)
            canonical = relative if source else "src/" + relative
            assert classify(canonical) is None, f"private package member: {name}"
            assert not any(
                part in {"AGENTS.md", "CLAUDE.md", "Private"} for part in Path(name).parts
            )
            if canonical == f"src/gmxbuilder/data/martini3/v3.0.0/{core}":
                handle = archive.extractfile(name) if source else archive.open(name)
                with handle:
                    assert hashlib.sha256(handle.read()).hexdigest() == core_digest, name
                core_count += 1
            if relative.endswith(".tar.xz") and "/prebuilt_assets/" in relative:
                handle = archive.extractfile(name) if source else archive.open(name)
                with handle:
                    data = handle.read()
                assert hashlib.sha256(data).hexdigest() == manifest["archive_sha256"]
                assert len(data) == manifest["archive_bytes"]
                if not checked_payload:
                    verify_lipid_members(data)
                    checked_payload = True
                del data
                payloads += 1
        assert core_count == 1, f"missing Martini parameters in {path}"
        assert payloads == 1, f"missing bundled lipid archive in {path}"
        archive.close()
        print(f"{path.name}: {len(names)} members; hydrated lipid asset; private boundary passed")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
