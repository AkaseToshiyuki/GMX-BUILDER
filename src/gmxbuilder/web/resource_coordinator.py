"""Admission, persistent Web operations and pressure-driven task reclamation."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import stat
import time
import uuid
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

from fastapi.responses import FileResponse, JSONResponse

from gmxbuilder.web.resource_policy import USAGE_BATCH, USAGE_XATTR, ResourcePolicy
from gmxbuilder.web.resource_queue import ResourceQueue
from gmxbuilder.web.resource_workers import STOPPED_STATES, SystemdWorkers, available_memory
from gmxbuilder.web.server_parts.http_limits import (
    BodyLimitError,
    body_contract,
    positive_body_limit,
    positive_seconds,
)
from gmxbuilder.web.server_parts.resume_summary import COMPACT_MEDIA_TYPE

TASK_ID = re.compile(r"[0-9a-f]{12}(?:[0-9a-f]{20})?\Z")


async def _managed_upload_form(request):
    """Bound form errors and close partial spools, including parser failures."""
    try:
        from python_multipart.exceptions import MultipartParseError
    except ModuleNotFoundError:  # Older supported python-multipart distributions.
        from multipart.exceptions import MultipartParseError
    from starlette.formparsers import MultiPartException, MultiPartParser

    class CompleteFormParser(MultiPartParser):
        complete = False

        def on_end(self):
            self.complete = True

    parser = CompleteFormParser(request.headers, request.stream())
    succeeded = False
    try:
        form = await parser.parse()
        if not parser.complete:
            raise MultiPartException("Incomplete multipart body")
        succeeded = True
        return form
    except (MultipartParseError, MultiPartException) as exc:
        raise BodyLimitError(400, "Malformed multipart upload; send a complete form body") from exc
    finally:
        if not succeeded:
            # Starlette closes these for MultiPartException, but not low-level
            # multipart errors or cancellation after a file has been opened.
            for spool in parser._files_to_close_on_error:
                spool.close()


# Starlette's registered route and method determine the match. Only these
# operations run inside a managed worker.
_MANAGED_PATHS = {
    "/api/upload-pdb",
    "/api/orient-ppm",
    "/api/preview-pdb",
    "/api/protonate",
    "/api/apply-modifications",
    "/api/build",
    "/api/orient-preview/{task_id}",
    "/api/cg-orient-preview/{task_id}",
    "/api/filter-pdb/{task_id}",
    "/api/forcefield-compatibility/{task_id}",
    "/api/ligand-charge-suggestions/{task_id}",
    "/api/ligand-chemistry/{task_id}",
    "/api/ligand-chemistry-upload/{task_id}",
    "/api/cgenff-upload/{task_id}",
    "/api/step/{task_id}/{step_name}",
    "/api/step/{task_id}/{step_name}/viewer.pdb",
    "/api/step/{task_id}/{step_name}/viewer.json",
    "/api/task/{task_id}/resume",
}


def managed_route(method, path, routes):
    if method not in {"GET", "POST"} or not path.startswith("/api/"):
        return None
    for route in routes:
        if getattr(route, "path", None) in _MANAGED_PATHS and method in route.methods:
            match = route.path_regex.fullmatch(path)
            if match:
                return match
    return None


def task_from_path(path):
    parts = path.strip("/").split("/")
    if len(parts) >= 3 and TASK_ID.fullmatch(parts[2]):
        return parts[2]
    return None


class ResourceCoordinator:
    def __init__(self, root: Path, manager, *, workers=None, require_mount=True):
        self.root = root.resolve()
        self.manager = manager
        self.policy = ResourcePolicy.from_environment()
        if manager.root.resolve() != self.root / "tasks":
            raise RuntimeError("Managed task directory must be the quota volume's tasks directory")
        if require_mount:
            mounted = False
            for line in Path("/proc/self/mountinfo").read_text().splitlines():
                left, _, right = line.partition(" - ")
                fields = left.split()
                if fields[4].replace("\\040", " ") == str(self.root):
                    mounted = right.startswith("fuse") and "gmxbuilder-quota" in right
            if not mounted:
                raise RuntimeError(
                    "Managed resource volume is not mounted; refusing unbounded work"
                )
            actual = json.loads(os.getxattr(self.root, "user.gmxbuilder.quota"))
            if actual != {
                "total_bytes": self.policy.total_storage_bytes,
                "task_bytes": self.policy.task_storage_bytes,
            }:
                raise RuntimeError("Configured storage limits differ from the active quota volume")
        self.queue = ResourceQueue(root / ".control" / "queue.sqlite3")
        self.workers = workers or SystemdWorkers(root, self.policy)
        self.pause_reason = None
        self._lock = asyncio.Lock()
        self._wake = asyncio.Event()
        self._exit_watches = {}
        self._completion = {}
        # Backpressure during HTTP upload is separate from queue length. At
        # most a bounded share of the Web memory allowance is used for multipart
        # framing; waiting sockets do not materialize their request bodies.
        upload_limit = positive_body_limit("GMXBUILDER_UPLOAD_BODY_LIMIT", 128 * 1024**2)
        self._ingress = asyncio.Semaphore(
            min(self.policy.slots, max(1, self.policy.task_memory_bytes // (4 * upload_limit)))
        )
        self._control_ingress = asyncio.Semaphore(min(8, self.policy.slots))
        self._upload_clients = {}
        self._loop_task = None
        self._leases = {}
        self._maintenance_task = None
        self._maintenance_stop = asyncio.Event()
        self._health_probe = None
        self._health_checked = 0.0
        self._health_result = {"ready": False, "reason": "storage-check-pending"}

    def job_directory(self, operation):
        return self.manager.root / operation["task_id"] / ".operations" / operation["id"]

    async def start(self):
        allowed = {
            key: value
            for key, value in os.environ.items()
            if (key.startswith("GMX") or key in {"PATH", "PYTHONPATH", "LD_LIBRARY_PATH"})
            and not any(word in key for word in ("TOKEN", "PASSWORD", "AUTH_"))
        }
        environment_path = self.root / ".control" / "worker-environment.json"
        environment_path.write_text(json.dumps(allowed))
        environment_path.chmod(0o600)
        # Reconcile persisted tickets against the current creation-based TTL
        # before exposing status or starting any new worker.
        deadlines = {}
        await asyncio.to_thread(self.manager.expiry_candidates, deadlines)
        await asyncio.to_thread(self.queue.reconcile_deadlines, deadlines, time.time())
        for operation in self.queue.active():
            await self._stop_operation(
                operation, "Server restarted during this operation. Review and retry it."
            )
        self._loop_task = asyncio.create_task(self.run())
        self._maintenance_task = asyncio.create_task(self._maintain())

    async def _maintain(self):
        import logging

        deadlines = {}
        while not self._maintenance_stop.is_set():
            try:
                due = await asyncio.to_thread(self.manager.expiry_candidates, deadlines)
                cancelled = await asyncio.to_thread(
                    self.queue.reconcile_deadlines, deadlines, time.time()
                )
                if cancelled:
                    self._wake.set()
                for start in range(0, len(due), 16):
                    if self._maintenance_stop.is_set():
                        return
                    pending = await asyncio.to_thread(self.queue.pending_task_ids)
                    batch = [key for key in due[start : start + 16] if key not in pending]
                    if await asyncio.to_thread(self.manager.remove_expired, batch):
                        self._wake.set()
                await asyncio.to_thread(self.queue.prune, time.time())
            except Exception:
                logging.getLogger(__name__).exception("Task expiry maintenance failed")
            try:
                await asyncio.wait_for(self._maintenance_stop.wait(), timeout=5)
            except TimeoutError:
                pass

    def confine_web_writes(self):
        import logging
        import sys
        import tempfile

        from gmxbuilder.web.installation_guard import prepare_installation_lock
        from gmxbuilder.web.server_parts.task_security import (
            CapabilityRedactionFilter,
            CapabilityRedactionFormatter,
        )
        from gmxbuilder.web.write_sandbox import restrict_writes

        for name in ("logs", "tmp", "cache"):
            (self.root / name).mkdir(exist_ok=True, mode=0o700)
        # stderr is inherited from systemd and survives a lost quota mount.
        handler = logging.StreamHandler(sys.stderr)
        handler.addFilter(CapabilityRedactionFilter())
        handler.setFormatter(
            CapabilityRedactionFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        for name in ("", "uvicorn", "uvicorn.error", "uvicorn.access"):
            logger = logging.getLogger(name)
            logger.handlers = [handler]
            logger.propagate = False
        os.environ["TMPDIR"] = tempfile.tempdir = str(self.root / "tmp")
        os.environ["XDG_CACHE_HOME"] = str(self.root / "cache")
        sys.dont_write_bytecode = True
        prepare_installation_lock()
        restrict_writes(self.root)

    async def readiness(self):
        from gmxbuilder.web.storage_health import probe_storage

        now = time.monotonic()
        if self._health_probe is None or (
            self._health_probe.done() and now - self._health_checked > 2
        ):
            self._health_checked = now
            self._health_probe = asyncio.create_task(
                asyncio.to_thread(
                    probe_storage,
                    self.root,
                    {
                        "total_bytes": self.policy.total_storage_bytes,
                        "task_bytes": self.policy.task_storage_bytes,
                    },
                )
            )
        # Keep at most one outstanding filesystem probe, even if FUSE stalls.
        done, _pending = await asyncio.wait({self._health_probe}, timeout=1)
        if not done:
            return {"ready": False, "reason": "storage-check-timeout"}
        self._health_result = self._health_probe.result()
        if not self._health_result["ready"]:
            return self._health_result
        if self._loop_task is None or self._loop_task.done():
            return {"ready": False, "reason": "coordinator-unavailable"}
        if self.pause_reason == "Resource service needs attention; new starts are paused.":
            return {"ready": False, "reason": "coordinator-unavailable"}
        return self._health_result

    async def close(self):
        self._maintenance_stop.set()
        if self._loop_task:
            self._loop_task.cancel()
            await asyncio.gather(self._loop_task, return_exceptions=True)
        if self._maintenance_task is not None:
            await self._maintenance_task
        for operation in self.queue.active():
            await self._stop_operation(
                operation, "Server stopped during this operation. Checkpoints are retained."
            )

    async def _stop_operation(self, operation, error):
        # Persist stop intent before issuing a command. A failed query or a
        # process still shutting down keeps its slot, task exclusion and lease.
        self.queue.update(operation["id"], expected="running", error=error)
        try:
            await self.workers.stop(operation["unit"])
            state = await self.workers.state(operation["unit"])
        except (OSError, RuntimeError, TimeoutError):
            return
        if state in STOPPED_STATES:
            self._finish_operation(operation, error)

    def _finish_operation(self, operation, error=None):
        if not error and not (self.job_directory(operation) / "worker.done").is_file():
            error = (
                "Worker stopped before completion (memory, storage or process failure). "
                "Existing checkpoints are retained. Reduce the system or contact the administrator."
            )
        if operation["kind"] == "build":
            state = self.manager.get_state(operation["task_id"]) or {}
            build = state.get("build_status") or {}
            if build.get("operation_id") == operation["id"]:
                if build.get("status") == "completed":
                    error = None
                elif build.get("status") == "failed":
                    error = build.get("error") or "Build failed."
                else:
                    error = error or "Build stopped without a final result. Review and retry it."
        self.queue.update(
            operation["id"],
            expected="running",
            status="failed" if error else "completed",
            finished=time.time(),
            error=error,
        )
        if error and operation["kind"] == "build":
            try:
                self.manager.fail_interrupted_build(operation, error)
            except OSError:
                # Queue state remains authoritative if the task quota is full.
                logging.getLogger(__name__).warning("Unable to persist interrupted Build status")
        self.release(operation["id"])

    def release(self, operation_id):
        close = self._exit_watches.pop(operation_id, None)
        if close is not None:
            close()
        finished = self._completion.pop(operation_id, None)
        if finished is not None:
            finished.set()
        lease = self._leases.pop(operation_id, None)
        if lease:
            lease.__exit__(None, None, None)

    async def wait_for_worker(self, operation_id):
        """Wake a status request on worker release, with a one-second upper bound."""
        finished = self._completion.get(operation_id)
        if finished is None:
            return False
        try:
            await asyncio.wait_for(finished.wait(), timeout=1)
        except TimeoutError:
            pass
        return True

    async def finish_viewer_handoff(self, task_id, source):
        """Wait briefly for an already published read-only viewer to release its lease."""
        for operation in self.queue.active():
            if operation["task_id"] != task_id or operation["kind"] not in {"step", "viewer.json"}:
                continue
            finished = self._completion.get(operation["id"])
            directory = self.job_directory(operation)
            if finished is None or not (directory / "response.json").is_file():
                return
            try:
                request = json.loads((directory / "request.json").read_text())
            except (OSError, ValueError):
                return
            if (
                isinstance(request, dict)
                and request.get("method") == "GET"
                and request.get("path") == f"/api/step/{task_id}/{source}/viewer.json"
            ):
                self._wake.set()
                try:
                    await asyncio.wait_for(finished.wait(), timeout=2.25)
                except TimeoutError:
                    pass
            return

    def free_bytes(self):
        stats = os.statvfs(self.root)
        return stats.f_bavail * stats.f_frsize

    def reserved_bytes(self, active=None):
        # Each admitted task may still grow to its entire task quota. Files
        # already written release the corresponding unused reservation.
        if active is None:
            active = self.queue.active()
        reserved = 0
        for operation in active:
            path = self.manager.root / operation["task_id"]
            # Match quota accounting: one 4 KiB entry charge plus rounded file blocks.
            used = 4096
            for p in path.rglob("*"):
                st = p.lstat()
                used += 4096
                if stat.S_ISREG(st.st_mode):
                    used += ((st.st_size + 4095) // 4096) * 4096
            reserved += max(0, self.policy.task_storage_bytes - used)
        return reserved

    def _quota_snapshot(self, active):
        """Read free space and visible charges at one accounting revision."""
        ids = [op["task_id"] for op in active]
        if not all(TASK_ID.fullmatch(key) for key in ids):
            return None
        revision = None
        reserved = 0
        for start in range(0, len(ids), USAGE_BATCH):
            batch = ids[start : start + USAGE_BATCH]
            try:
                serial, free, charges = json.loads(
                    os.getxattr(self.root, USAGE_XATTR + ".".join(batch))
                )
                if (
                    not all(type(n) is int and n >= 0 for n in (serial, free, *charges))
                    or len(charges) != len(batch)
                    or (revision is not None and revision != serial)
                ):
                    return None
            except (OSError, TypeError, ValueError):
                return None
            revision = serial
            reserved += sum(max(0, self.policy.task_storage_bytes - charge) for charge in charges)
        return free, reserved

    def make_room(self, required, *, protected=(), reserving=()):
        # Ingress reserves new bytes. Dispatch reserves only each project's
        # remaining growth up to its hard quota, including the proposed batch.
        needed = required + 1024 * 1024
        active = self.queue.active()
        projects = [*active, *reserving]

        def fits():
            if self.free_bytes() >= needed + len(projects) * self.policy.task_storage_bytes:
                return True
            if not projects:
                return False
            snapshot = self._quota_snapshot(projects)
            if snapshot is not None:
                free, reserved = snapshot
            else:
                # On older mounts retain the previous active-project accounting
                # and reserve the full limit for every new start.
                reserved = (
                    self.reserved_bytes(active) + len(reserving) * self.policy.task_storage_bytes
                )
                free = self.free_bytes()
            return free >= needed + reserved

        # Admission never deletes user data. Only the expiry worker may reclaim
        # inactive projects after rechecking the deadline and exclusive lease.
        return fits()

    async def tick(self):
        async with self._lock:
            now = time.time()
            initial_active = self.queue.active()
            states = await asyncio.gather(
                *(self.workers.state(op["unit"]) for op in initial_active)
            )
            for operation, state in zip(initial_active, states, strict=True):
                if operation["error"]:
                    await self._stop_operation(operation, operation["error"])
                    continue
                if operation["expires"] <= now:
                    deadline = self.manager.deadline(operation["task_id"])
                    if deadline is not None and deadline <= now:
                        await self._stop_operation(operation, "Task expired.")
                        continue
                    if deadline is not None:
                        self.queue.update(operation["id"], expected="running", expires=deadline)
                if state in STOPPED_STATES:
                    self._finish_operation(operation)
            active = self.queue.active()
            self.pause_reason = None
            free_slots = self.policy.slots - len(active)
            ready = self.queue.ready(free_slots) if free_slots > 0 else []
            if ready:
                await self._dispatch(active, ready)
            else:
                await self.workers.rebalance(active)

    def _cancel_unavailable(self, operation):
        self.queue.update(
            operation["id"],
            expected="queued",
            status="cancelled",
            finished=time.time(),
            error="Task expired or was removed before this operation started.",
        )
        self._wake.set()

    async def _reserved_memory(self, active):
        usage = await asyncio.gather(*(self.workers.memory_current(op["unit"]) for op in active))
        return sum(max(0, self.policy.task_memory_bytes - used) for used in usage)

    async def _dispatch(self, active, ready):
        limit = self.policy.task_memory_bytes
        held = await self._reserved_memory(active)
        initial_free = available_memory()
        planned = []
        for op in ready:
            if self.manager.get_state(op["task_id"]) is None:
                self._cancel_unavailable(op)
                # Removing a project head can expose an older eligible ticket.
                break
            if min(initial_free, available_memory()) - held < limit * (len(planned) + 1):
                self.pause_reason = "Waiting for sufficient memory."
                break
            if not self.make_room(0, reserving=[*planned, op]):
                self.pause_reason = "Storage is full. New writes and starts are paused."
                break
            planned.append(op)

        try:
            if planned:
                threads = max(1, self.policy.cpu_cores // (len(active) + len(planned)))
                # Lower existing shares once before any new process starts.
                await self.workers.rebalance(active + [{} for _ in planned])
                for index, op in enumerate(planned):
                    if available_memory() - held < limit * (index + 1):
                        # Some reserved memory may now be resident in a worker.
                        current_hold = await self._reserved_memory(self.queue.active())
                        if available_memory() - current_hold < limit:
                            self.pause_reason = "Waiting for sufficient memory."
                            break
                    if not self.make_room(0, reserving=[op]):
                        self.pause_reason = "Storage is full. New writes and starts are paused."
                        break
                    await self._start_worker(op, threads)
        finally:
            await self.workers.rebalance(self.queue.active())

    async def _start_worker(self, operation, threads):
        operation_id = operation["id"]
        lease = self.manager.active_task(operation["task_id"])
        try:
            lease.__enter__()
        except FileNotFoundError:
            self._cancel_unavailable(operation)
            return
        self._leases[operation_id] = lease
        deadline = self.manager.deadline(operation["task_id"])
        if deadline is None or deadline <= time.time():
            self.release(operation_id)
            self._cancel_unavailable(operation)
            return
        unit = f"gmxbuilder-op-{operation_id}.service"
        try:
            admitted = self.queue.update(
                operation_id,
                expected="queued",
                status="running",
                started=time.time(),
                threads=threads,
                unit=unit,
                expires=deadline,
            )
        except Exception:
            self.release(operation_id)
            raise
        if not admitted:
            self.release(operation_id)
            return
        running = self.queue.get(operation_id)
        try:
            await self.workers.launch(running, threads)
        except Exception:
            # The D-Bus reply may have failed after the worker was created.
            await self._stop_operation(
                running, "Resource isolation is unavailable. Review and retry the operation."
            )
            self._wake.set()
            return
        self._completion[operation_id] = asyncio.Event()
        if isinstance(self.workers, SystemdWorkers):
            try:
                watch = await self.workers.watch_exit(unit, self._wake.set)
                if watch is not None:
                    self._exit_watches[operation_id] = watch
            except (OSError, NotImplementedError):
                pass  # Periodic reconciliation also covers kernels without pidfds.

    async def run(self):
        import logging

        while True:
            self._wake.clear()
            try:
                await self.tick()
            except Exception:
                self.pause_reason = "Resource service needs attention; new starts are paused."
                logging.getLogger("gmxbuilder.web").exception("Resource coordinator tick failed")
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=2)
            except TimeoutError:
                pass

    async def enqueue_request(self, request, route=None):
        if route is None:
            route = managed_route(request.method, request.url.path, request.app.routes)
        if route is None:
            return JSONResponse({"error": "Unknown managed operation"}, status_code=404)
        path_task = route.groupdict().get("task_id")
        if path_task is not None and not TASK_ID.fullmatch(path_task):
            return JSONResponse({"error": "Invalid task ID"}, status_code=400)
        contract = body_contract(request.scope)
        semaphore = self._ingress if contract.multipart else self._control_ingress
        identity = getattr(request.state, "gmxbuilder_client_identity", None)
        identity = identity or (request.client.host if request.client else "unknown")
        counted = False
        acquired = False

        async def acquire():
            nonlocal acquired
            await semaphore.acquire()
            acquired = True

        try:
            if contract.multipart:
                maximum = positive_body_limit("GMXBUILDER_CLIENT_UPLOADS", 2)
                if self._upload_clients.get(identity, 0) >= maximum:
                    return JSONResponse(
                        {"error": "Too many concurrent uploads from this client"},
                        status_code=429,
                        headers={"Retry-After": "1"},
                    )
                self._upload_clients[identity] = self._upload_clients.get(identity, 0) + 1
                counted = True
            try:
                await asyncio.wait_for(
                    acquire(), positive_seconds("GMXBUILDER_INGRESS_WAIT_TIMEOUT", 10)
                )
            except TimeoutError:
                return JSONResponse(
                    {"error": "Request admission is busy; retry shortly"},
                    status_code=503,
                    headers={"Retry-After": "1"},
                )
            return await self._enqueue_request(request, route.groupdict())
        except BodyLimitError as exc:
            return JSONResponse({"error": str(exc)}, status_code=exc.status)
        finally:
            if acquired:
                semaphore.release()
            if counted:
                remaining = self._upload_clients[identity] - 1
                if remaining:
                    self._upload_clients[identity] = remaining
                else:
                    self._upload_clients.pop(identity)

    async def _enqueue_request(self, request, path_params):
        path = request.url.path
        path_task = path_params.get("task_id")
        contract = body_contract(request.scope)
        multipart, limit = contract.multipart, contract.limit
        if contract.declared is not None and contract.declared > limit:
            raise BodyLimitError(413, "Request body exceeds the endpoint byte limit")
        # Body framing is cheap and bounded. Chemical parsing happens only in
        # the admitted worker. Starlette's cached body is reused for form fields.
        chunks, size = [], 0
        stream = request.stream().__aiter__()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + positive_seconds("GMXBUILDER_BODY_TOTAL_TIMEOUT", 300)
        while True:
            timeout = min(
                positive_seconds("GMXBUILDER_BODY_IDLE_TIMEOUT", 30), deadline - loop.time()
            )
            if timeout <= 0:
                raise BodyLimitError(408, "Request body deadline exceeded")
            try:
                chunk = await asyncio.wait_for(stream.__anext__(), timeout)
            except StopAsyncIteration:
                break
            except TimeoutError as exc:
                raise BodyLimitError(408, "Request body deadline exceeded") from exc
            if chunk and not contract.media_allowed:
                raise BodyLimitError(415, "Unsupported media type for this endpoint")
            size += len(chunk)
            if size > limit:
                return JSONResponse(
                    {"error": "Request body exceeds the upload limit"}, status_code=413
                )
            chunks.append(chunk)
        body = b"".join(chunks)
        request._body = body
        data = {}
        semantic_body = body
        if multipart:
            from starlette.datastructures import UploadFile

            form = await _managed_upload_form(request)
            try:
                if path == "/api/upload-pdb" and not isinstance(form.get("file"), UploadFile):
                    return JSONResponse({"error": "A structure file is required"}, status_code=422)
                data["task_id"] = form.get("task_id", "")
                parts = []
                for name, value in form.multi_items():
                    if isinstance(value, UploadFile):
                        digest = hashlib.sha256()
                        while chunk := await value.read(65536):
                            digest.update(chunk)
                        parts.append([name, value.filename, digest.hexdigest()])
                    else:
                        parts.append([name, value])
                semantic_body = json.dumps(parts, sort_keys=True).encode()
            finally:
                await form.close()
        elif body:
            try:
                data = json.loads(body)
                if not isinstance(data, dict):
                    raise ValueError
                semantic_body = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
            except (ValueError, UnicodeError):
                return JSONResponse(
                    {"error": "Request body must be a JSON object"}, status_code=400
                )
        supplied_task = data.get("task_id", "")
        if not isinstance(supplied_task, str) or (
            supplied_task and not TASK_ID.fullmatch(supplied_task)
        ):
            return JSONResponse({"error": "Invalid task ID"}, status_code=400)
        if path_task and supplied_task and path_task != supplied_task:
            return JSONResponse(
                {"error": "Task IDs in the path and body must match"}, status_code=400
            )
        task_id = path_task or supplied_task
        if not task_id and path not in {"/api/upload-pdb", "/api/protonate"}:
            return JSONResponse({"error": "task_id is required"}, status_code=400)
        if (
            not task_id
            and path == "/api/protonate"
            and (not data.get("residues") or data.get("tmp_path"))
        ):
            return JSONResponse(
                {"error": "Provide residues for a model-pKa calculation"}, status_code=400
            )
        async with self._lock:
            with ExitStack() as leases:
                if task_id:
                    try:
                        leases.enter_context(self.manager.active_task(task_id))
                    except FileNotFoundError:
                        return JSONResponse({"error": "Task not found or expired"}, status_code=410)
                    state = self.manager.get_state(task_id)
                    if state is None:
                        return JSONResponse({"error": "Task not found or expired"}, status_code=410)
                    if "step_name" in path_params:
                        from gmxbuilder.pipeline.step_executor import get_pipeline_steps

                        workflow = (state.get("task_type") or {}).get("id") or state.get(
                            "task_type_id"
                        )
                        try:
                            steps = get_pipeline_steps(workflow or "membrane-bilayer")
                        except ValueError:
                            return JSONResponse({"error": "Unknown task workflow"}, status_code=400)
                        if path_params["step_name"] not in steps:
                            return JSONResponse({"error": "Unknown checkpoint"}, status_code=400)
                if not self.make_room(size + 65536, protected=(task_id,) if task_id else ()):
                    return JSONResponse(
                        {"error": "Storage is full; new writes are paused."}, status_code=507
                    )
                if not task_id:
                    state = self.manager.create_task(
                        "pending upload" if multipart else "model protonation"
                    )
                    task_id = state["task_id"]
                    leases.enter_context(self.manager.active_task(task_id))
                    self.manager.update_state(task_id, {"resource_pending": True})
                operation_id = uuid.uuid4().hex
                directory = self.manager.root / task_id / ".operations" / operation_id
                try:
                    directory.mkdir(parents=True, mode=0o700)
                    descriptor = {
                        "method": request.method,
                        "path": request.url.path,
                        "query": request.url.query,
                        "headers": [
                            [key, value]
                            for key, value in request.headers.items()
                            if key.lower() in {"content-type", "content-length", "accept"}
                        ],
                    }
                    (directory / "request.json").write_text(json.dumps(descriptor))
                    (directory / "request.body").write_bytes(body)
                    signature = hashlib.sha256(
                        json.dumps(
                            {key: descriptor[key] for key in ("method", "path", "query")},
                            sort_keys=True,
                        ).encode()
                        + semantic_body
                    )
                    if (
                        request.url.path.endswith("/resume")
                        and request.headers.get("accept") == COMPACT_MEDIA_TYPE
                    ):
                        signature.update(b"compact-resume-v1")
                    kind = request.url.path.split("/")[2]
                    if kind == "step":
                        suffix = request.url.path.rsplit("/", 1)[-1]
                        kind = (
                            suffix
                            if suffix in {"viewer.json", "viewer.pdb"}
                            else "step:" + path_params["step_name"]
                        )
                    operation = self.queue.enqueue(
                        task_id,
                        signature.hexdigest(),
                        kind,
                        datetime.fromisoformat(state["expires_at"]).timestamp(),
                        operation_id=operation_id,
                    )
                    if operation["id"] != operation_id:
                        shutil.rmtree(directory)
                except OSError:
                    shutil.rmtree(directory, ignore_errors=True)
                    return JSONResponse(
                        {"error": "Task or server storage quota exceeded."}, status_code=507
                    )
            self._wake.set()
            return JSONResponse(
                self.queue.snapshot(
                    operation["id"], pause_reason=self.pause_reason, slots=self.policy.slots
                ),
                status_code=202,
                headers={"X-GMXBUILDER-Operation": operation["id"]},
            )

    def operation_response(self, operation_id, *, result=False):
        if not re.fullmatch(r"[0-9a-f]{32}", operation_id):
            return JSONResponse({"error": "Invalid operation ID"}, status_code=400)
        if not result:
            snapshot = self.queue.snapshot(
                operation_id, pause_reason=self.pause_reason, slots=self.policy.slots
            )
            if not snapshot or snapshot["expires_at"] <= time.time():
                return JSONResponse({"error": "Operation expired or was removed"}, status_code=410)
            directory = self.manager.root / snapshot["task_id"] / ".operations" / operation_id
            snapshot["response_ready"] = (
                snapshot["status"] == "completed" or (directory / "response.json").is_file()
            )
            return JSONResponse(snapshot)
        operation = self.queue.get(operation_id)
        if not operation or operation["expires"] <= time.time():
            return JSONResponse({"error": "Operation expired or was removed"}, status_code=410)
        if operation.get("status") in {"failed", "cancelled"}:
            return JSONResponse({"status": "failed", "error": operation["error"]}, status_code=422)
        path = self.job_directory(operation) / "response.json"
        if operation.get("kind") == "build" and operation.get("status") == "completed":
            # The durable terminal result can precede the worker's HTTP
            # acknowledgement. A later retry must not answer for this ticket.
            state = self.manager.get_state(operation["task_id"]) or {}
            build = state.get("build_status") or {}
            if build.get("operation_id") == operation_id and build.get("status") == "completed":
                return JSONResponse(
                    {"task_id": operation["task_id"], **build},
                    headers={"Cache-Control": "no-store"},
                )
        if path.is_file():
            response = json.loads(path.read_text())
            headers = {
                key: value for key, value in response["headers"] if key.lower() != "cache-control"
            }
            headers["Cache-Control"] = "no-store"
            return FileResponse(
                path.with_suffix(".body"),
                status_code=response["status"],
                headers=headers,
            )
        if operation["status"] == "completed":
            return JSONResponse(
                {"error": "Operation result is no longer available."}, status_code=410
            )
        return JSONResponse({"status": operation["status"]}, status_code=202)
