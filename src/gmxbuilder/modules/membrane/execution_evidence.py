"""Retain bounded execution metadata and complete failed GROMACS output."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import time
from pathlib import Path


def begin_mdrun(args: list[str], work: Path) -> dict:
    def option(name, default=None):
        return args[args.index(name) + 1] if name in args else default

    stage = option("-deffnm", "md")
    record = {"started_ns": time.time_ns(), "pid": os.getpid(), "command": list(args)}
    for key, filename in (
        ("input", option("-s", stage + ".tpr")),
        ("checkpoint_before", option("-cpi")),
    ):
        if filename is None:
            continue
        path = work / filename
        record[key] = {"path": filename, "exists": path.is_file()}
        if path.is_file():
            record[key]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return record


def finish_mdrun(work, record, *, returncode, stdout, stderr, timed_out=False):
    """Record failure before a caller truncates its exception message.

    This evidence does not certify a physically valid trajectory. In particular,
    neither an old GRO nor a successful subprocess is a scientific admission.
    """
    record = {**record, "finished_ns": time.time_ns(), "returncode": returncode}
    record["timed_out"] = timed_out
    if returncode is not None and returncode < 0:
        try:
            record["signal"] = signal.Signals(-returncode).name
        except ValueError:
            record["signal"] = f"signal {-returncode}"
    if returncode != 0 or timed_out:
        directory = work / "execution-failures"
        directory.mkdir(exist_ok=True)
        prefix = f"{record['started_ns']}-{record['pid']}"
        outputs = {}
        for name, value in (("stdout", stdout), ("stderr", stderr)):
            payload = value or ""
            if isinstance(payload, bytes):
                payload = payload.decode(errors="replace")
            path = directory / f"{prefix}.{name}.log"
            path.write_text(payload)
            outputs[name] = str(path.relative_to(work))
        record["outputs"] = outputs
        (directory / f"{prefix}.json").write_text(json.dumps(record, indent=2) + "\n")
    with (work / "execution-events.jsonl").open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    return record
