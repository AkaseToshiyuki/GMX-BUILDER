"""Cache only derived display summaries. Task state and admission stay live."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path

from gmxbuilder import __version__

COMPACT_MEDIA_TYPE = "application/vnd.gmxbuilder.resume+json"
_MAX_BYTES = 8 * 1024**2


def _file_revision(path):
    try:
        stamp = path.lstat()
    except FileNotFoundError:
        return [str(path), None]
    if stat.S_ISLNK(stamp.st_mode):
        raise OSError("Uncacheable symbolic link")
    return [
        str(path),
        stamp.st_dev,
        stamp.st_ino,
        stamp.st_size,
        stamp.st_mtime_ns,
        stamp.st_ctime_ns,
    ]


def cached_summary(
    task_dir,
    role,
    selection,
    summarize,
    pdb_path,
    limits,
    display,
    extract,
    protein_resnames,
    metadata,
    source_path,
    readiness,
):
    from gmxbuilder.io.input_document import canonical_path
    from gmxbuilder.modules.input.validation import INPUT_VALIDATION_VERSION

    paths = [pdb_path, canonical_path(pdb_path)]
    if pdb_path.name == "viewer.pdb":
        paths.extend(pdb_path.parent / name for name in ("system.json", "system.npz"))
    if source_path is not None:
        paths.append(source_path)
    cache = task_dir / f".resume-{role}.cache"

    def revision():
        key = [
            __version__,
            INPUT_VALIDATION_VERSION,
            [_file_revision(path) for path in paths],
            asdict(limits),
            metadata,
            selection,
            readiness,
        ]
        return hashlib.sha256(json.dumps(key).encode()).hexdigest().encode()

    initial = None
    try:
        initial = revision()
        with open(cache, "rb", opener=_open_cache) as stream:
            header = stream.readline(132).rstrip(b"\n").split(b" ")
            if len(header) == 2 and header[0] == initial:
                data = stream.read(_MAX_BYTES + 1)
                if (
                    len(data) <= _MAX_BYTES
                    and hashlib.sha256(data).hexdigest().encode() == header[1]
                    and revision() == initial
                ):
                    return json.loads(data)
    except (OSError, ValueError):
        pass

    result = summarize(
        pdb_path, limits, display, extract, protein_resnames, metadata, source_path, readiness
    )
    if initial is None or len(result.get("pdb_content", "")) > _MAX_BYTES:
        return result
    temporary = None
    try:
        data = json.dumps(result, separators=(",", ":")).encode()
        if len(data) <= _MAX_BYTES and revision() == initial:
            with tempfile.NamedTemporaryFile(dir=task_dir, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(initial + b" " + hashlib.sha256(data).hexdigest().encode() + b"\n")
                stream.write(data)
            os.replace(temporary, cache)
    except (OSError, TypeError, ValueError):
        pass
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)
    return result


def _open_cache(name, flags):
    return os.open(name, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))


def compact_public_summary(public):
    """Reference identical fields in the opt-in browser representation."""
    selection = public.get("input_selection_summary")
    if not isinstance(selection, dict):
        return
    groups = {"task": public, "selection": selection, "upload": public.get("structure_summary")}
    fields = [
        ("selection", key, "task", key)
        for key in ("pdb_content", "sequences", "small_molecules", "chain_mapping")
    ]
    fields.extend(
        [
            ("task", "input_fragment_choices", "task", "sequences"),
            ("upload", "sequences", "selection", "sequences"),
            ("upload", "input_source_metadata", "task", "input_source_metadata"),
        ]
    )
    shared = []
    for dest, key, source, other in fields:
        target, origin = groups[dest], groups[source]
        if not isinstance(target, dict) or key not in target or other not in origin:
            continue
        left, right = target[key], origin[other]
        if left == right and (isinstance(left, str) or json.dumps(left) == json.dumps(right)):
            shared.append((dest, key, source, other))
    for dest, key, _, _ in shared:
        del groups[dest][key]
    public["shared_resume_fields"] = shared
