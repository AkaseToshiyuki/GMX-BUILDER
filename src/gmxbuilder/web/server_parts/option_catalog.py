"""Bounded, read-only UI snapshots. Production admission never reads this cache.

An old pinned publisher need not emit events: the worker checks file identities
between revisions. Changed entries are hidden before revalidation. No metadata
or conformer arrays are retained, only compact display records and stat digests.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import os
import re
import struct
import sys
import threading
import time
from pathlib import Path

from fastapi.responses import JSONResponse, Response

from gmxbuilder import __version__
from gmxbuilder.modules.membrane.equilibrated_library import (
    EquilibratedLipidLibrary,
    LibraryEntry,
    configured_library_root,
    task_equilibrated_library,
)
from gmxbuilder.modules.membrane.v4_availability import refresh_availability_list
from gmxbuilder.web.server_parts import catalog_checkpoint
from gmxbuilder.web.server_parts.web_options import build_ui_options

logger = logging.getLogger(__name__)
POLL_SECONDS = 15.0


def tree_stamp(root: Path, *, suffixes=None) -> str:
    """Include replacements, in-place writes and removals without reading bodies."""
    digest = hashlib.sha256()
    digest.update(str(root.resolve()).encode())
    if not root.exists():
        return digest.hexdigest()
    stat_record = struct.Struct(">QQQqq")

    def visit(directory, prefix):
        with os.scandir(directory) as entries:
            children = sorted(entries, key=lambda entry: entry.name)
        for entry in children:
            relative = prefix + os.fsencode(entry.name)
            if entry.is_dir():
                if not entry.is_symlink() and entry.name not in {"__pycache__", ".git"}:
                    visit(entry.path, relative + b"/")
                continue
            if suffixes is not None and os.path.splitext(entry.name)[1] not in suffixes:
                continue
            stat = entry.stat()
            digest.update(relative + b"\0")
            digest.update(
                stat_record.pack(
                    stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
                )
            )

    visit(root, b"")
    return digest.hexdigest()


def dependency_stamp() -> tuple:
    """Shared definitions and policies. Fitted GAFF templates are tracked separately."""
    from gmxbuilder.modules.membrane.lipids import LipidRegistry

    package = Path(__file__).resolve().parents[2]
    data = package / "data"
    roots = [package / "modules", package / "io", package / "geometry"]
    roots += [data / name for name in ("forcefields", "forcefield_overlays", "lipid21")]
    return (
        tuple(
            tree_stamp(
                p,
                suffixes={
                    ".py",
                    ".itp",
                    ".gro",
                    ".top",
                    ".str",
                    ".rtp",
                    ".tdb",
                    ".r2b",
                    ".hdb",
                    ".atp",
                    ".json",
                    ".yaml",
                    ".yml",
                    ".csv",
                },
            )
            for p in roots
        ),
        tree_stamp(data, suffixes={".json", ".yaml", ".yml", ".csv"}),
        tuple((name, repr(LipidRegistry.get(name))) for name in LipidRegistry.list()),
        __version__,
        sys.version,
        sys.prefix,
        os.environ.get("PATH", ""),
        os.environ.get("GMXBUILDER_GAFF_ENV", ""),
        os.environ.get("GMXBUILDER_GAFF_CHARGE_METHOD", ""),
        tree_stamp(package / "runtime", suffixes={".py"}),
    )


_GAFF = ("@parameters", "gaff2")
_SHARED = (*_GAFF, "unknown")
_ALL = (*_GAFF, "all")


def _gaff_inventory():
    """Group all cache versions by molecule. Unclassified files invalidate everything."""
    from gmxbuilder.modules.forcefield.gaff_backend import _cache_root, _safe_name
    from gmxbuilder.modules.membrane.lipids import LipidRegistry

    root = _cache_root(install=False).resolve()
    names = {_safe_name(name) for name in LipidRegistry.list_builtin()}
    groups = {}
    shared = hashlib.sha256(os.fsencode(root))
    if root.is_dir():
        for child in sorted(root.iterdir()):
            match = re.fullmatch(r"([A-Z0-9_]+)-[0-9a-f]{20}", child.name)
            digest = shared
            if child.is_dir():
                if match and match[1] in names and not child.is_symlink():
                    digest = groups.setdefault(match[1], hashlib.sha256())
                digest.update(tree_stamp(child).encode())
            else:
                stat = child.stat()
                digest.update(os.fsencode(child.name))
                digest.update(
                    str(
                        (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                    ).encode()
                )
    result = {(*_GAFF, name): digest.hexdigest() for name, digest in groups.items()}
    result[_SHARED] = shared.hexdigest()
    result[_ALL] = hashlib.sha256(str(sorted(result.items())).encode()).hexdigest()
    return result


class EntryIndex:
    """Per-entry reuse of strict results, bounded by the published inventory."""

    @staticmethod
    def watched_inputs(directories, key, metadata):
        """Mirror parameter_fingerprint's target + host, including mixed Amber entries."""
        from gmxbuilder.modules.forcefield.gaff_backend import _safe_name

        watched = [(str(p.parent.parent), p.parent.name, p.name) for p in directories]
        watched.append(_SHARED)
        name, _, source = key
        if source in {"gaff2", "amber-mixed"} or (
            metadata and metadata.get("lipid_ff") in {"gaff2", "amber-mixed"}
        ):
            if metadata is None:
                # A rejected entry has no trusted host information.
                watched.append(_ALL)
            else:
                watched.append((*_GAFF, _safe_name(name)))
                host = metadata.get("equilibration_host")
                if host:
                    watched.append((*_GAFF, _safe_name(host["lipid_name"])))
        return tuple(watched)

    def __init__(self, library):
        self.library = library
        self.roots = library.roots
        self._candidate_dirs = library._candidate_dirs
        self.records = {}
        self.stamps = {}
        self.epoch = None
        self.cancelled = lambda: False

    def inventory(self):
        return {
            (str(root), family.name, entry.name): tree_stamp(entry)
            for root in (path.resolve() for path in self.roots)
            if root.is_dir()
            for family in root.iterdir()
            if family.is_dir() and not family.is_symlink()
            for entry in family.iterdir()
            if entry.is_dir() and not entry.is_symlink()
        } | _gaff_inventory()

    def prepare(self, inventory, epoch):
        if epoch != self.epoch:
            self.records.clear()
        else:
            self.records = {
                key: value
                for key, value in self.records.items()
                if all(inventory.get(k) == self.stamps.get(k) for k in value[0])
            }
        self.stamps, self.epoch = inventory, epoch

    def inspect(self, name, force_field, lipid_ff):
        if self.cancelled():
            return None
        key = (name, force_field, lipid_ff)
        if key in self.records:
            return self.records[key][1]
        directories = self.library._candidate_dirs(name, force_field, lipid_ff)
        entry = self.library.inspect(name, force_field, lipid_ff)
        from gmxbuilder.modules.membrane.v4_evidence import validation_scope

        # Never retain the hundreds of MiB of trajectory evidence in the UI cache.
        compact = (
            None
            if entry is None
            else LibraryEntry(
                entry.path,
                {
                    **{
                        k: entry.metadata.get(k)
                        for k in (
                            "v4_protocol",
                            "n_conformations",
                            "lipid_ff",
                            "equilibration_host",
                        )
                    },
                },
                validation_summary=validation_scope(entry.metadata),
            )
        )
        watched = self.watched_inputs(directories, key, compact.metadata if compact else None)
        self.records[key] = (watched, compact)
        return compact


def display_library(root):
    library = EquilibratedLipidLibrary([root])
    library.require_v4 = True
    library.cache_admission = False
    return library


class OptionCatalog:
    def __init__(
        self, library=None, *, dependencies=dependency_stamp, interval=POLL_SECONDS, checkpoint=None
    ):
        self._parallel = library is None and dependencies is dependency_stamp
        if library is None:
            library = display_library(configured_library_root())
        self.checkpoint = checkpoint
        self._checked_disk = False
        self._encoded = {}
        self._encoded_state = None
        self.index = EntryIndex(library)
        self.dependencies = dependencies
        self.interval = interval
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.index.cancelled = self.stop.is_set
        self.thread = None
        self.revision = 0
        self.options = None
        self.signature = None
        self.availability = self._pending("checking")
        self.checked_at = 0.0

    def _pending(self, status):
        return {
            "schema_version": 1,
            "library_version": 4,
            "entries": [],
            "status": status,
            "revision": str(self.revision),
        }

    def start(self):
        with self.lock:
            if self.thread is None:
                self.thread = threading.Thread(
                    target=self._run, daemon=True, name="gmxbuilder-catalog"
                )
                self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=5)

    def _snapshot(self, options, availability):
        if not options:
            return availability
        if self.options is None:
            return {
                "status": "checking",
                "lipids": [],
                "water_models": [],
                "force_fields": [],
                "availability": availability,
            }
        result = {**self.options, "availability": availability, "status": "ready"}
        if availability["status"] != "ready":
            result["lipids"] = [
                {**lipid, "parameterizations": [], "parameterization": "Checking availability"}
                for lipid in result["lipids"]
            ]
        return result

    def read(self, *, options=False, http=False, validator=None):
        self.start()
        with self.lock:
            stale = bool(
                self.checked_at and time.monotonic() - self.checked_at > max(10, self.interval * 3)
            )
            availability = self._pending("checking") if stale else self.availability
            if not http:
                return copy.deepcopy(self._snapshot(options, availability))
            state = (self.revision, id(self.options), self.availability["status"], stale)
            if self._encoded_state != state:
                self._encoded.clear()
                self._encoded_state = state
            if False not in self._encoded:
                body = JSONResponse(availability).body
                tag = 'W/"' + hashlib.sha256(body).hexdigest() + '"'
                self._encoded[False] = body, tag
            if options and True not in self._encoded:
                values = self._snapshot(True, availability)
                values["availability_etag"] = self._encoded[False][1]
                body = JSONResponse(values).body
                self._encoded[True] = body, 'W/"' + hashlib.sha256(body).hexdigest() + '"'
            body, tag = self._encoded[options]
        headers = {"Cache-Control": "private, no-cache", "ETag": tag}
        tags = {part.strip().removeprefix("W/") for part in (validator or "").split(",")}
        if tag.removeprefix("W/") in tags or "*" in tags:
            return Response(status_code=304, headers=headers)
        return Response(body, media_type="application/json", headers=headers)

    def refresh(self):
        started = time.monotonic()
        if self.options is None:
            base = build_ui_options(availability=self._pending("checking"))
            with self.lock:
                self.options = base
        epoch = self.dependencies()
        inventory = self.index.inventory()
        signature = (epoch, inventory)
        if signature == self.signature:
            with self.lock:
                self.checked_at = time.monotonic()
            return
        with self.lock:
            self.revision += 1
            self.availability = self._pending("checking")
        self.index.prepare(inventory, epoch)
        if self.checkpoint is not None and not self._checked_disk:
            self._checked_disk = True
            try:
                catalog_checkpoint.restore(self.checkpoint, self.index, epoch, inventory)
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                logger.warning("Unreadable catalog checkpoint; rebuilding the display index")
        cached = sum(entry is not None for _, entry in self.index.records.values())
        scan_started = time.monotonic()
        if self._parallel:
            from gmxbuilder.web.server_parts.catalog_scan import prevalidate

            prevalidate(self.index)
        if self.stop.is_set():
            return
        payload = refresh_availability_list(library=self.index, write=False)
        if self.stop.is_set():
            return
        scan_seconds = time.monotonic() - scan_started
        # Conditions travel with the same revision as readiness, including after
        # an initial /options response while the library was still being checked.
        conditions = {}
        for row in payload["entries"]:
            if not self._parallel or not row["ready"]:
                continue
            name, source = row["lipid_name"], row["lipid_ff"]
            entry = self.index.records[name, row["force_field"], source][1]
            protocol = entry.metadata["v4_protocol"]
            conditions.setdefault(name, {})[source] = {
                k: protocol.get(k) for k in ("temperature_K", "environment")
            }
        if conditions:
            payload["conditions"] = conditions
        # Reuse only the default single-root strict scan. Unverified GAFF holds
        # still take the policy path, scoped to the display index.
        verified_gaff = frozenset(
            name for name, sources in conditions.items() if "gaff2" in sources
        )
        with task_equilibrated_library(self.index):
            options = build_ui_options(availability=payload, verified_gaff=verified_gaff)
        # Do not publish a result assembled across a concurrent install/publication.
        if self.dependencies() != epoch or self.index.inventory() != inventory:
            self.signature = None
            logger.info("Discarded UI catalog after a dependency or library change during scan")
            return
        payload.update(status="ready", revision=str(self.revision))
        with self.lock:
            self.signature = signature
            self.options = options
            self.availability = payload
            self.checked_at = time.monotonic()
        logger.info(
            "UI catalog ready in %.2fs (validation %.2fs, cached entries %d, ready %d/%d)",
            self.checked_at - started,
            scan_seconds,
            cached,
            sum(row["ready"] for row in payload["entries"]),
            len(payload["entries"]),
        )

        if self.checkpoint is not None:
            try:
                catalog_checkpoint.save(self.checkpoint, self.index, epoch, inventory)
            except OSError:
                logger.warning("Could not persist catalog checkpoint", exc_info=True)

    def _run(self):
        while not self.stop.is_set():
            try:
                self.refresh()
            except Exception:
                logger.exception("UI catalog refresh failed; production admission remains strict")
                with self.lock:
                    self.signature = None
                    self.availability = self._pending("error")
            self.stop.wait(self.interval)


_catalog = None
_catalog_lock = threading.Lock()


def get_catalog():
    global _catalog
    with _catalog_lock:
        if _catalog is None:
            from gmxbuilder.web.resource_policy import managed_root

            managed = managed_root()
            cache = (
                managed / ".control"
                if managed
                else Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "gmxbuilder"
            )
            checkpoint = (
                None
                if os.environ.get("GMXBUILDER_RESOURCE_WORKER") == "1"
                else cache / "ui-catalog-v1.json"
            )
            _catalog = OptionCatalog(checkpoint=checkpoint)
        return _catalog


def close_catalog():
    global _catalog
    with _catalog_lock:
        catalog, _catalog = _catalog, None
    if catalog is not None:
        catalog.close()
