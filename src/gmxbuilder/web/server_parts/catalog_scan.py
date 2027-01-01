"""Bounded parallel cold scan for the Web display only."""

from __future__ import annotations

import logging
import multiprocessing
import os
import time
from multiprocessing.connection import wait

from gmxbuilder.runtime.hardware import available_cpu_ids, configured_task_threads

logger = logging.getLogger(__name__)


def _scan(root, keys, epoch, output):
    from gmxbuilder.runtime.hardware import configure_native_threads

    configure_native_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    from gmxbuilder.modules.membrane.v4_availability import accepted_entry
    from gmxbuilder.web.server_parts.option_catalog import (
        EntryIndex,
        dependency_stamp,
        display_library,
    )

    with output:
        if dependency_stamp() != epoch:
            output.send(None)
            return
        index = EntryIndex(display_library(root))
        for key in keys:
            accepted_entry(index, *key)
        output.send(index.records)


def _batches(root, groups, epoch, cancelled):
    # Spawn without forking the threaded Web server. Pipes need no writable
    # /dev/shm in the managed service's filesystem sandbox.
    ctx = multiprocessing.get_context("spawn")
    children, pending = [], set()
    records = {}
    deadline = time.monotonic() + 180
    try:
        for keys in groups:
            reader, writer = ctx.Pipe(duplex=False)
            pending.add(reader)
            with writer:
                child = ctx.Process(target=_scan, args=(root, keys, epoch, writer), daemon=True)
                child.start()
                children.append(child)
        while pending:
            if cancelled():
                return {}
            if time.monotonic() > deadline:
                raise TimeoutError("Catalog scan stalled")
            for reader in wait(pending, timeout=0.25):
                with reader:
                    result = reader.recv()
                pending.remove(reader)
                if result is None:
                    raise RuntimeError("Catalog worker has different dependencies")
                records.update(result)
        return records
    finally:
        for reader in pending:
            reader.close()
        for child in children:
            if pending and child.is_alive():
                child.terminate()
            child.join(timeout=0.5)
            if child.is_alive():
                child.kill()
                child.join()
            child.close()


def prevalidate(index):
    """Pre-fill only missing display records. Unresolved keys take the normal path."""
    workers = min(4, configured_task_threads(), len(available_cpu_ids()))
    if workers < 2:
        return
    from gmxbuilder.modules.membrane.equilibrated_library import lipid_parameter_family
    from gmxbuilder.modules.membrane.lipids import LipidRegistry
    from gmxbuilder.modules.membrane.v4_availability import availability_sources

    root = index.roots[0].resolve()
    jobs = []
    for force_field, source in availability_sources():
        family = lipid_parameter_family(force_field, source)
        for name in LipidRegistry.list_builtin():
            key = (name, force_field, source)
            if key in index.records or (str(root), family, name) not in index.stamps:
                continue
            try:
                size = (root / family / name / "metadata.json").stat().st_size
            except OSError:
                continue
            jobs.append((size, key))
    if len(jobs) < 2 * workers:
        return
    # Stripe largest evidence files first. No raw evidence crosses the pipes.
    keys = [key for _, key in sorted(jobs, reverse=True)]
    groups = [keys[i::workers] for i in range(workers)]
    try:
        index.records.update(_batches(root, groups, index.epoch, index.cancelled))
    except (EOFError, OSError, RuntimeError, ValueError):
        logger.warning("Falling back to serial catalog inspection", exc_info=True)
