"""Validate and replace one replica under its existing cross-process writer lock."""

from __future__ import annotations

import fcntl
import json
import logging
import shutil
import uuid
import zipfile
import zlib
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def entry_lock(root, lipid_name, force_field):
    from gmxbuilder.modules.membrane.equilibrated_library import EquilibratedLipidLibrary

    safe = EquilibratedLipidLibrary._safe_component
    lipid = safe(str(lipid_name).strip().upper(), "lipid name")
    force = safe(str(force_field).strip().lower(), "force field")
    locks = Path(root).expanduser().resolve() / ".locks"
    locks.mkdir(parents=True, exist_ok=True)
    # Automatic and explicit Amber backends must contend for the same lock.
    with (locks / f"{force}-{lipid}.lock").open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def conformers_readable(directory: Path, metadata: dict) -> bool:
    """Whether the entry's conformers are on disk and can actually be read."""
    import numpy as np

    from gmxbuilder.modules.membrane.v4_reuse import reused_coordinates_valid

    if not reused_coordinates_valid(directory, metadata):
        return False

    files = sorted(directory.glob("conf_*.npz"))
    if not files:
        return False
    declared = metadata.get("n_conformations")
    if isinstance(declared, int) and declared != len(files):
        return False
    for conformer in files:
        try:
            with np.load(conformer) as stored:
                coordinates = np.asarray(stored["coords"], dtype=float)
                names = [str(name) for name in stored["atom_names"]]
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            EOFError,
            zipfile.BadZipFile,
            zlib.error,
        ) as exc:
            logging.getLogger(__name__).warning("Unreadable conformer %s: %s", conformer, exc)
            return False
        if coordinates.ndim != 2 or coordinates.shape[1] != 3:
            return False
        if metadata.get("atom_names") and names != metadata["atom_names"]:
            return False
        if len(names) != len(coordinates) or not names:
            return False
        if not np.isfinite(coordinates).all():
            return False
    return True


def _backup(target):
    return target.with_name(f".{target.name}.previous")


def _validate_candidate(directory):
    metadata = json.loads((directory / "metadata.json").read_text())
    if (
        not isinstance(metadata, dict)
        or not metadata.get("atom_names")
        or type(metadata.get("n_conformations")) is not int
        or not conformers_readable(directory, metadata)
    ):
        raise ValueError("Incomplete replica candidate. Original publication retained.")


def _retire_backup(target, backup):
    if target.name.endswith(".failed"):
        backup.rename(target.with_name(f".{target.name}.history-{uuid.uuid4().hex}"))
    else:
        shutil.rmtree(backup)


def recover_replica(target):
    """Reconcile an interrupted switch under the entry lock before any resume decision."""
    backup = _backup(target)
    if target.is_symlink() or backup.is_symlink():
        raise ValueError("Refusing a symbolic link at a replica publication path")
    if not backup.exists():
        return
    if not target.exists():
        backup.rename(target)
        return
    # The candidate rename committed before cleanup stopped. Never delete a
    # backup if the installed candidate is now unreadable.
    _validate_candidate(target)
    _retire_backup(target, backup)


def recover_for_queue(root, entry):
    """Check for interrupted publication before classifying retained work as missing."""
    from gmxbuilder.modules.membrane.equilibrated_library import EquilibratedLipidLibrary

    target = EquilibratedLipidLibrary._contained_entry(root, entry["family"], entry["lipid"])
    if _backup(target).exists():
        with entry_lock(root, entry["lipid"], entry["force_field"]):
            recover_replica(target)


def publish_replica(staging, target):
    """Keep the original intact until the prepared candidate has been installed."""
    recover_replica(target)
    _validate_candidate(staging)
    backup = _backup(target)
    if target.exists():
        target.rename(backup)
    try:
        staging.replace(target)
    except OSError:
        if backup.exists() and not target.exists():
            backup.rename(target)
        raise
    if backup.exists():
        _retire_backup(target, backup)
