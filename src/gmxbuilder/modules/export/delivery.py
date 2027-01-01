"""Prepare a portable distribution copy of a previously completed build."""

from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

from gmxbuilder.pipeline.provenance import (
    EXTERNAL_LIGAND_NOTE,
    describe_external_ligand_inputs,
    portable_ligand_provenance,
)

_README_INPUT = re.compile(r"(?m)^(\s*)(cgenff_parameters|charmm_compat_mol2) = (\{[^\n]*\})$")


def _portable_readme(text: str) -> str:
    def replace(match):
        indent, key, encoded = match.groups()
        original = json.loads(encoded)
        value = portable_ligand_provenance({key: original})[key]
        if value == original:
            return match.group()
        return f"{indent}{key} = {json.dumps(value, separators=(',', ':'))}"

    return _README_INPUT.sub(replace, text)


def verify_no_task_reference(bundle: zipfile.ZipFile, task_id: str, changes=None) -> None:
    """Inspect ZIP names, metadata and uncompressed members, including chunk boundaries."""
    if not re.fullmatch(r"(?:[0-9a-f]{12}|[0-9a-f]{32})", task_id):
        return  # Standalone CLI builds do not have a bearer capability.
    token = task_id.encode("ascii")
    message = "Package contains a private task reference"
    if token in bundle.comment.lower():
        raise ValueError(message)
    changes = changes or {}
    for member in bundle.infolist():
        if any(
            token in part.lower()
            for part in (member.filename.encode(), member.comment, member.extra)
        ):
            raise ValueError(message)
        if member.filename in changes:
            if token in changes[member.filename].lower():
                raise ValueError(message)
            continue
        with bundle.open(member) as stream:
            tail = b""
            while chunk := stream.read(1024 * 1024):
                if token in (tail + chunk).lower():
                    raise ValueError(message)
                tail = chunk[-(len(token) - 1) :]


def write_portable_archive(source: Path, destination: Path, *, task_id: str) -> bool:
    """Atomically write changed legacy documentation, preserving other ZIP members.

    Return False without creating a copy if the original documents are portable.
    The caller may use that original with a public download filename.
    """
    if destination.resolve() == source.resolve():
        raise ValueError("A separate destination is required for the portable package")
    with zipfile.ZipFile(source) as bundle:
        changes = {}
        names = set(bundle.namelist())
        for name in ("README.txt", "manifest.json"):
            if name not in names:
                continue
            info = bundle.getinfo(name)
            if info.file_size > 64 * 1024**2:
                raise ValueError("Legacy package documentation exceeds the supported size")
            original = bundle.read(info).decode("utf-8")
            if name == "README.txt":
                public = _portable_readme(original)
                if _README_INPUT.search(public) and EXTERNAL_LIGAND_NOTE not in public:
                    public = public.rstrip() + "\n\n" + EXTERNAL_LIGAND_NOTE + "\n"
            else:
                manifest = json.loads(original)
                portable = portable_ligand_provenance(manifest)
                describe_external_ligand_inputs(portable)
                if "README.txt" in changes and isinstance(portable, dict):
                    provenance = portable.get("provenance") or {}
                    files = provenance.get("files", [])
                    for entry in files:
                        if entry.get("path") == "README.txt":
                            entry["bytes"] = len(changes["README.txt"])
                    if "total_bytes" in provenance:
                        provenance["total_bytes"] = sum(entry["bytes"] for entry in files)
                public = original if portable == manifest else json.dumps(portable, indent=2) + "\n"
            if task_id and task_id in public:
                raise ValueError("Legacy package documentation contains a private task reference")
            if public != original:
                changes[name] = public.encode("utf-8")
        verify_no_task_reference(bundle, task_id, changes)
        if not changes:
            return False
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
            temporary = Path(temp.name)
        try:
            with zipfile.ZipFile(temporary, "w") as out:
                out.comment = bundle.comment
                for member in bundle.infolist():
                    if member.filename in changes:
                        out.writestr(copy.copy(member), changes[member.filename])
                    else:
                        with bundle.open(member) as src, out.open(copy.copy(member), "w") as dest:
                            shutil.copyfileobj(src, dest, length=1024 * 1024)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return True


def portable_legacy_download(source: Path, task_dir: Path) -> Path:
    """Inspect a legacy archive once per revision and reuse the private distribution copy."""
    info = source.stat()
    revision = repr(
        (source.relative_to(task_dir).as_posix(), info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    )
    key = hashlib.sha256(revision.encode()).hexdigest()
    cache = task_dir / ".delivery"
    if cache.is_symlink():
        raise ValueError("Invalid legacy package cache")
    cache.mkdir(mode=0o700, exist_ok=True)
    portable = cache / (key + ".zip")
    clean = cache / (key + ".clean")
    with (cache / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if portable.is_file() and not portable.is_symlink():
            return portable
        if clean.is_file() and not clean.is_symlink():
            return source
        if write_portable_archive(source, portable, task_id=task_dir.name):
            return portable
        clean.touch(mode=0o600)
        return source
