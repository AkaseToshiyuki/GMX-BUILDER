"""Systemd process-tree limits for Web operations, separate from offline V4."""

from __future__ import annotations

import asyncio
import errno
import os
import re
import sys
import time
from pathlib import Path

from gmxbuilder.web.resource_policy import ResourcePolicy

STOPPED_STATES = {"inactive", "failed", "missing"}
UNIT_PATTERN = re.compile(r"gmxbuilder-op-[0-9a-f]{32}\.service\Z")


def _process_descriptor(pid):
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    # Some Python distributions were built against older Linux headers.
    # Use the running system's libc when its public interface is available.
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    open_pid = getattr(libc, "pidfd_open", None)
    if open_pid is None:
        raise OSError(errno.ENOSYS, "pidfd_open unavailable")
    open_pid.argtypes = [ctypes.c_int, ctypes.c_uint]
    open_pid.restype = ctypes.c_int
    descriptor = open_pid(pid, 0)
    if descriptor < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return descriptor


class SystemdWorkers:
    def __init__(self, root: Path, policy: ResourcePolicy):
        self.root = root
        self.policy = policy
        self._quotas = {}

    async def command(self, *arguments):
        process = await asyncio.create_subprocess_exec(
            *arguments, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await process.communicate()
        return process.returncode, stdout.decode(errors="replace"), stderr.decode(errors="replace")

    async def launch(self, operation, threads):
        unit = f"gmxbuilder-op-{operation['id']}.service"
        ttl = max(1, int(operation["expires"] - time.time()))
        arguments = [
            "systemd-run",
            "--user",
            "--quiet",
            "--collect",
            f"--unit={unit}",
            f"--property=MemoryMax={self.policy.task_memory_bytes}",
            "--property=MemorySwapMax=0",
            "--property=OOMPolicy=kill",
            "--property=KillMode=control-group",
            "--property=TimeoutStopSec=5",
            f"--property=RuntimeMaxSec={ttl}",
            f"--property=CPUQuota={threads * 100}%",
            "--property=CPUAffinity="
            + " ".join(str(cpu) for cpu in sorted(os.sched_getaffinity(0))),
            "--property=StandardOutput=null",
            "--property=StandardError=null",
            "--setenv=PYTHONDONTWRITEBYTECODE=1",
        ]
        parent = os.environ.get("GMXBUILDER_SERVICE_UNIT", "")
        if parent:
            if not re.fullmatch(r"[a-zA-Z0-9_.@-]+\.service", parent):
                raise ValueError("Invalid GMXBUILDER_SERVICE_UNIT")
            arguments += [f"--property=PartOf={parent}", f"--property=After={parent}"]
        arguments += [
            sys.executable,
            "-m",
            "gmxbuilder.web.resource_worker",
            str(self.root),
            operation["id"],
            str(threads),
        ]
        code, _, _ = await self.command(*arguments)
        if code:
            raise RuntimeError("Cannot start the isolated worker; check the resource service")
        self._quotas[unit] = threads * 100
        return unit

    async def watch_exit(self, unit, notify):
        """Wake admission on exit. The next tick still verifies the unit and lease."""
        if not UNIT_PATTERN.fullmatch(unit):
            return None
        _, output, _ = await self.command(
            "systemctl", "--user", "show", unit, "--property=MainPID", "--value"
        )
        if not output.strip().isdigit() or int(output) <= 0:
            notify()
            return None
        loop = asyncio.get_running_loop()
        descriptor = _process_descriptor(int(output))

        def close():
            nonlocal descriptor
            if descriptor is not None:
                loop.remove_reader(descriptor)
                os.close(descriptor)
                descriptor = None

        def exited():
            close()
            notify()
            # systemd can publish its final state just after the main PID exits.
            loop.call_later(0.15, notify)

        try:
            loop.add_reader(descriptor, exited)
        except BaseException:
            os.close(descriptor)
            raise

        return close

    async def state(self, unit):
        if not UNIT_PATTERN.fullmatch(unit or ""):
            return "unknown"
        code, output, _ = await self.command(
            "systemctl",
            "--user",
            "show",
            unit,
            "--all",
            "--property=LoadState,ActiveState,MainPID,ControlPID,ControlGroup",
        )
        properties = dict(line.split("=", 1) for line in output.splitlines() if "=" in line)
        state = properties.get("ActiveState")
        # Transient units are collected. A failed D-Bus query alone is never
        # proof of collection, even when systemctl wrote nothing to stdout.
        if code in {0, 4} and properties.get("LoadState") == "not-found" and state == "inactive":
            return "missing"
        if code or properties.get("LoadState") != "loaded":
            return "unknown"
        if state not in {"inactive", "failed"}:
            return state or "unknown"
        if any(properties.get(key) != "0" for key in ("MainPID", "ControlPID")):
            return "unknown"
        group = properties.get("ControlGroup")
        if group is None:
            return "unknown"
        if group:
            events = Path("/sys/fs/cgroup") / group.lstrip("/") / "cgroup.events"
            try:
                if "populated 0" not in events.read_text().splitlines():
                    return "deactivating"
            except FileNotFoundError:
                pass  # The entire cgroup has already been removed.
            except OSError:
                return "unknown"
        return state

    async def stop(self, unit):
        if not UNIT_PATTERN.fullmatch(unit or ""):
            raise ValueError("Refusing to stop a unit outside the Web operation namespace")
        # The coordinator verifies exit independently after each stop request.
        await self.command("systemctl", "--user", "stop", unit)

    async def memory_current(self, unit):
        if not UNIT_PATTERN.fullmatch(unit or ""):
            return 0
        _, output, _ = await self.command(
            "systemctl", "--user", "show", unit, "--property=MemoryCurrent", "--value"
        )
        return int(output.strip()) if output.strip().isdigit() else 0

    async def rebalance(self, operations):
        units = {op.get("unit") for op in operations}
        self._quotas = {unit: value for unit, value in self._quotas.items() if unit in units}
        if not operations:
            return
        share = self.policy.cpu_cores / len(operations)
        # Reduce every oversized grant before expanding another one. systemd
        # controls allowed CPU time; existing external thread counts stay put.
        grants = [(op, share) for op in operations]
        grants.sort(
            key=lambda pair: (
                -self._quotas.get(
                    pair[0].get("unit"), (pair[0].get("threads") or self.policy.cpu_cores) * 100
                )
            )
        )
        for op, cores in grants:
            unit = op.get("unit")
            if not UNIT_PATTERN.fullmatch(unit or ""):
                continue
            quota = int(cores * 100)
            if self._quotas.get(unit) == quota:
                continue
            code, _, _ = await self.command(
                "systemctl",
                "--user",
                "set-property",
                "--runtime",
                unit,
                f"CPUQuota={quota}%",
            )
            if not code:
                self._quotas[unit] = quota
            if code and await self.state(unit) not in STOPPED_STATES:
                raise RuntimeError("Cannot adjust worker CPU quota")


def available_memory() -> int:
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, value = line.partition(":")
        values[key] = int(value.split()[0]) * 1024
    return values["MemAvailable"]
