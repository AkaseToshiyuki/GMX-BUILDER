"""Bounded checkpoint summaries, published with scientific checkpoint writes."""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

MAX_STATUS_BYTES = 256 * 1024
PENDING = ".checkpoint-pending"
RECHECK = "Checkpoint publication is incomplete or changed. Run this step's Check again."


def require_complete(directory):
    if (Path(directory) / PENDING).exists():
        raise ValueError(RECHECK)


@contextmanager
def staged_checkpoint(directory):
    """Publish a complete set without relying on symlinks or rename-exchange support.

    The task writer lock serializes changes. Consumers reject the entire
    directory while the journal exists, including after an interrupted rename.
    The last unlink commits the generation at the established file paths.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory, prefix=".staging-") as temporary:
        stage = Path(temporary) / directory.absolute().name
        stage.mkdir(mode=0o700)
        yield stage
        status = read_status(stage)
        if status is None:
            raise ValueError(RECHECK)
        pending = directory / PENDING
        pending.touch(mode=0o600)
        for name in ("system.npz", "system.json", "index.ndx"):
            path = stage / name
            if path.is_file():
                os.replace(path, directory / name)
        # Renames can change inode ctime. Stamp the installed files while
        # readers still see the pending marker.
        status["stamp"] = checkpoint_stamp(directory)
        atomic_json(directory / "status.json", status)
        pending.unlink()


def file_stamp(path):
    stat = Path(path).stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def checkpoint_stamp(directory):
    return [file_stamp(Path(directory) / name) for name in ("system.json", "system.npz")]


def atomic_json(path, value):
    data = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    if len(data) > MAX_STATUS_BYTES:
        raise ValueError("Checkpoint status exceeds its bounded metadata budget")
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".status-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def read_json(path):
    with path.open("rb") as handle:
        data = handle.read(MAX_STATUS_BYTES + 1)
    if len(data) > MAX_STATUS_BYTES:
        raise ValueError("Oversized checkpoint status")
    return json.loads(data)


def write_status(system, directory, *, stamp=None):
    from gmxbuilder.core.step_metrics import compute_step_metrics

    directory = Path(directory)
    validation = system.metadata.get("input_validation")
    if not isinstance(validation, dict):
        validation = {}
    payload = {
        "schema": 1,
        "stamp": stamp if stamp is not None else checkpoint_stamp(directory),
        "input_validation": {
            "policy_version": validation.get("policy_version"),
            "can_proceed": validation.get("can_proceed") is True,
            "has_errors": bool(validation.get("errors")),
        },
        "system_confirmed": bool(system.metadata.get("system_confirmed")),
        "orientation_quality": compute_step_metrics(system, directory.name).get(
            "orientation_quality"
        )
        if directory.name in {"orient", "cg_orientation"}
        else None,
        "solvation_metrics": compute_step_metrics(system, "solvation")
        if directory.name == "solvation"
        else None,
        "membrane_metrics": compute_step_metrics(system, directory.name)
        if directory.name in {"membrane", "cg_environment"}
        else None,
    }
    atomic_json(directory / "status.json", payload)


def read_status(directory):
    directory = Path(directory)
    try:
        require_complete(directory)
        value = read_json(directory / "status.json")
        if value.get("schema") == 1 and value.get("stamp") == checkpoint_stamp(directory):
            require_complete(directory)
            return value
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    return None


def refresh_status(directory):
    """Legacy migration: call only from admitted construction/resume work."""
    from gmxbuilder.core.system import System

    directory = Path(directory)
    if all((directory / name).is_file() for name in ("system.json", "system.npz")):
        if (directory / PENDING).exists():
            return
        summary = read_status(directory)
        # Upgrade older membrane limits once on resume, never on status polls.
        membrane = ((summary or {}).get("membrane_metrics") or {}).get("membrane")
        if summary is None or (
            directory.name == "membrane"
            and membrane is not None
            and "z_padding_sides" not in membrane
        ):
            # Never bind an older System to file timestamps from a newer Check.
            before = checkpoint_stamp(directory)
            system = System.load_checkpoint(directory)
            require_complete(directory)
            if checkpoint_stamp(directory) != before:
                raise ValueError(RECHECK)
            write_status(system, directory, stamp=before)
