"""Private, disposable display evidence. Production admission always inspects the library."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

from gmxbuilder.modules.membrane.equilibrated_library import LibraryEntry


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def restore(path, index, epoch, inventory):
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 8 * 1024**2:
        return
    document = json.loads(path.read_bytes())
    records = document["records"]
    if document["epoch"] != _digest(epoch) or document["checksum"] != _digest(records):
        return
    restored = {}
    for key, stamps, selected, metadata, scope in records:
        directories = index.library._candidate_dirs(*key)
        watched = index.watched_inputs(directories, key, metadata)
        if stamps != [[*k, inventory.get(k)] for k in watched]:
            continue
        location = Path(selected)
        if (
            location not in directories
            or (str(location.parent.parent), location.parent.name, location.name) not in inventory
            or not isinstance(metadata, dict)
            or not isinstance(scope, dict)
        ):
            continue
        restored[tuple(key)] = (watched, LibraryEntry(location, metadata, validation_summary=scope))
    index.records.update(restored)


def save(path, index, epoch, inventory):
    records = [
        [
            key,
            [[*k, inventory.get(k)] for k in watched],
            str(entry.path),
            entry.metadata,
            entry.validation_summary,
        ]
        for key, (watched, entry) in index.records.items()
        if entry is not None
    ]
    document = {"epoch": _digest(epoch), "checksum": _digest(records), "records": records}
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".catalog-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(document, stream, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
