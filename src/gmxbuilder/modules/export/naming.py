"""Shared filename boundary for every generated export archive."""

from __future__ import annotations

import fcntl
import hashlib
import json
import re
import shutil
import tempfile
import uuid
import zipfile
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from gmxbuilder.core.exceptions import ModuleConfigError

MAX_SYSTEM_NAME_LENGTH = 64


def validated_system_name(value: object, *, default: str) -> str:
    """Return a portable archive stem with no path syntax."""
    candidate = default if value is None else value
    if not isinstance(candidate, str) or not candidate:
        raise ModuleConfigError("export.system_name must be a non-empty string")
    if len(candidate) > MAX_SYSTEM_NAME_LENGTH:
        raise ModuleConfigError(
            f"export.system_name must be at most {MAX_SYSTEM_NAME_LENGTH} characters"
        )
    if not all(character.isalnum() or character in "_-" for character in candidate):
        raise ModuleConfigError("export.system_name may contain only letters, numbers, '_' and '-'")
    return candidate


def confined_archive_path(output_dir: Path, system_name: str) -> Path:
    """Resolve an archive path and require it to remain a direct child."""
    root = output_dir.resolve()
    archive = (root / f"{system_name}.zip").resolve()
    if archive.parent != root:
        raise ModuleConfigError("Export archive path escapes the output directory")
    return archive


# Written beside a generated archive to name it as the authoritative one.
# Modification time is not a reliable answer: a workflow may legitimately write
# more than one archive into a directory, and two writes within a filesystem's
# timestamp resolution are indistinguishable.
ARCHIVE_MARKER_NAME = ".authoritative-archive"


def record_authoritative_archive(archive: Path) -> None:
    """Record *archive* as the archive that consumers should serve."""
    marker = archive.parent / ARCHIVE_MARKER_NAME
    marker.write_text(archive.name + "\n", encoding="utf-8")


def read_authoritative_archive(directory: Path) -> Path | None:
    """Return the recorded archive in *directory*, or None when unmarked.

    Returns None for a directory written before markers existed, so callers
    keep their previous behaviour for tasks that predate this.
    """
    marker = directory / ARCHIVE_MARKER_NAME
    if marker.is_symlink():
        return None
    try:
        name = marker.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    if not name or "/" in name or "\\" in name or name.startswith("."):
        return None
    archive = directory / name
    return (
        archive
        if archive.suffix == ".zip" and not archive.is_symlink() and archive.is_file()
        else None
    )


VALIDATED_ARCHIVE_NAME = ".validated-archive.json"


def record_validated_archive(archive: Path, *, task_id: str) -> None:
    """Bind final validation to the bytes of the staged archive before publication."""
    from gmxbuilder.modules.export.delivery import verify_no_task_reference

    with zipfile.ZipFile(archive) as bundle:
        verify_no_task_reference(bundle, task_id)
    digest = hashlib.sha256()
    with archive.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    info = archive.stat()
    record = {
        "schema": 1,
        "name": archive.name,
        "size": info.st_size,
        "mtime_ns": info.st_mtime_ns,
        "ctime_ns": info.st_ctime_ns,
        "sha256": digest.hexdigest(),
    }
    (archive.parent / VALIDATED_ARCHIVE_NAME).write_text(json.dumps(record), encoding="utf-8")


def read_validated_archive(directory: Path) -> Path | None:
    marker = directory / VALIDATED_ARCHIVE_NAME
    if marker.is_symlink():
        return None
    try:
        record = json.loads(marker.read_text(encoding="utf-8"))
        path = read_authoritative_archive(directory)
        if path is None or not isinstance(record, dict) or record.get("schema") != 1:
            return None
        digest = record.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            return None
        info = path.stat()
        if (
            record.get("name"),
            record.get("size"),
            record.get("mtime_ns"),
            record.get("ctime_ns"),
        ) != (path.name, info.st_size, info.st_mtime_ns, info.st_ctime_ns):
            return None
        return path
    except (OSError, ValueError):
        return None


GENERATION_ROOT = ".export-versions"
PUBLISHED_MARKER = ".published-export.json"


def published_export_directory(task_dir: Path) -> Path | None:
    """Resolve only the immutable generation named by the current export pointer."""
    from gmxbuilder.core.checkpoint_status import read_json

    versions = task_dir / GENERATION_ROOT
    marker = versions / PUBLISHED_MARKER
    if (
        versions.is_symlink()
        or marker.is_symlink()
        or marker.resolve() != task_dir.resolve() / marker.relative_to(task_dir)
    ):
        return None
    try:
        generation = read_json(marker)["generation"]
    except (KeyError, OSError, TypeError, ValueError):
        return None
    if not isinstance(generation, str) or not re.fullmatch("[0-9a-f]{32}", generation):
        return None
    path = versions / generation
    return path if path.is_dir() and not path.is_symlink() else None


@contextmanager
def staged_export_directory(task_dir: Path):
    """Recover unpublished files from interrupted attempts before reserving more storage."""
    versions = task_dir / GENERATION_ROOT
    if versions.is_symlink():
        raise OSError("Invalid export generation directory")
    versions.mkdir(mode=0o700, exist_ok=True)
    # Only one finalizer may own the temporary area, including separate processes.
    with (versions / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with _publication_lock(task_dir):
            current = published_export_directory(task_dir)
            _discard_other_generations(versions, current.name if current else None)
        for stale in versions.glob(".staging-*"):
            if stale.is_dir() and not stale.is_symlink():
                shutil.rmtree(stale)
        with tempfile.TemporaryDirectory(prefix=".staging-", dir=versions) as staging:
            yield Path(staging) / "candidate"


def capture_export_revision(task_dir: Path) -> str:
    """Establish a revision even before the first build has published anything."""
    from gmxbuilder.core.checkpoint_status import atomic_json

    with _publication_lock(task_dir) as versions:
        record = _read_publication(versions)
        revision = record.get("revision")
        if revision is None:
            revision = uuid.uuid4().hex
            atomic_json(versions / PUBLISHED_MARKER, {**record, "revision": revision})
        return revision


def _read_publication(versions: Path) -> dict:
    from gmxbuilder.core.checkpoint_status import read_json

    try:
        return read_json(versions / PUBLISHED_MARKER)
    except FileNotFoundError:
        return {"generation": None}


def publish_export_directory(candidate: Path, task_dir: Path, *, expected_revision: str) -> Path:
    """Switch the pointer only after installing a complete immutable generation.

    A crash before pointer replacement leaves the previous generation selected.
    Files already open for download survive unlinking their superseded generation.
    """
    with _publication_lock(task_dir) as versions:
        if _read_publication(versions).get("revision") != expected_revision:
            raise RuntimeError(
                "The checked system changed during finalization; confirm and build again"
            )
        live = task_dir / "steps" / "export"
        live.mkdir(exist_ok=True)
        generation = uuid.uuid4().hex
        installed = versions / generation
        candidate.rename(installed)
        _switch_generation(versions, generation)
        return installed


def revoke_export(task_dir: Path) -> None:
    """Persist invalidation across restarts, including earlier legacy output directories."""
    with _publication_lock(task_dir) as versions:
        _switch_generation(versions, None)


@contextmanager
def _publication_lock(task_dir: Path):
    versions = task_dir / GENERATION_ROOT
    if versions.is_symlink():
        raise OSError("Invalid export generation directory")
    versions.mkdir(mode=0o700, exist_ok=True)
    with (versions / ".publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield versions


def _switch_generation(versions: Path, generation: str | None) -> None:
    from gmxbuilder.core.checkpoint_status import atomic_json

    atomic_json(
        versions / PUBLISHED_MARKER, {"generation": generation, "revision": uuid.uuid4().hex}
    )
    _discard_other_generations(versions, generation)


def _discard_other_generations(versions, generation):
    for old in versions.iterdir():
        if (
            old.name != generation
            and re.fullmatch("[0-9a-f]{32}", old.name)
            and not old.is_symlink()
        ):
            shutil.rmtree(old, ignore_errors=True)


@lru_cache(maxsize=64)
def legacy_package_layout(path: Path, size: int, modified_ns: int, changed_ns: int) -> bool:
    """Confirm the current or flat historical package layout for unmarked singletons.

    The stat fields identify the inspected file revision for cache invalidation.
    """
    try:
        with zipfile.ZipFile(path) as bundle:
            names = set(bundle.namelist())
    except (OSError, ValueError, zipfile.BadZipFile):
        return False
    return {"structure/input.gro", "topology/topol.top"}.issubset(names) or {
        "input.gro",
        "topol.top",
    }.issubset(names)
