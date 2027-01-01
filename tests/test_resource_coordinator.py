"""Resource admission against independent fake process and storage state."""

import asyncio
import time
from datetime import datetime, timedelta, timezone

from gmxbuilder.web.resource_coordinator import ResourceCoordinator, managed_route
from gmxbuilder.web.resource_policy import GIB
from gmxbuilder.web.task_manager import TaskManager


class Workers:
    def __init__(self):
        self.started = []
        self.stopped = []
        self.grants = []
        self.states = {}

    async def launch(self, operation, threads):
        self.started.append((operation["id"], threads))
        self.states[operation["unit"]] = "active"
        return operation["unit"]

    async def state(self, unit):
        return self.states.get(unit, "inactive")

    async def stop(self, unit):
        self.stopped.append(unit)
        self.states[unit] = "inactive"

    async def memory_current(self, unit):
        return 0

    async def rebalance(self, operations):
        self.grants.append(len(operations))


def coordinator(tmp_path, monkeypatch):
    monkeypatch.setenv("GMXBUILDER_CPU_CORES", "8")
    monkeypatch.setenv("GMXBUILDER_MAX_BUILDS", "4")
    monkeypatch.setenv("GMXBUILDER_TASK_MEMORY_GIB", "16")
    workers = Workers()
    manager = TaskManager(tmp_path / "tasks")
    return ResourceCoordinator(tmp_path, manager, workers=workers, require_mount=False)


def ticket(co, *, age=0, expires=None):
    state = co.manager.create_task()
    state["created_at"] = (datetime.now(timezone.utc) - timedelta(hours=age)).isoformat()
    co.manager._write_state(co.manager.get_task_dir(state["task_id"]), state)
    operation = co.queue.enqueue(state["task_id"], "input", "step", expires or time.time() + 86400)
    co.job_directory(operation).mkdir(parents=True)
    return operation


def test_storage_pressure_retains_all_unexpired_work(tmp_path, monkeypatch):
    co = coordinator(tmp_path, monkeypatch)
    running = ticket(co, age=3)
    waiting = ticket(co, age=2)
    oldest_finished = ticket(co, age=1)
    younger = ticket(co, age=0)
    co.queue.update(oldest_finished["id"], status="completed")
    co.queue.update(younger["id"], status="completed")
    co.queue.update(running["id"], status="running")
    monkeypatch.setattr(
        co,
        "free_bytes",
        lambda: 4 * GIB if not co.manager.get_task_dir(oldest_finished["task_id"]).exists() else 0,
    )
    assert not co.make_room(0)
    assert co.manager.get_task_dir(running["task_id"]).exists()
    assert co.manager.get_task_dir(younger["task_id"]).exists()
    assert co.manager.get_task_dir(oldest_finished["task_id"]).exists()
    assert co.manager.get_task_dir(waiting["task_id"]).is_dir()
    assert co.queue.get(waiting["id"])["status"] == "queued"


def test_all_tasks_leased_pauses_without_deletion(tmp_path, monkeypatch):
    co = coordinator(tmp_path, monkeypatch)
    operation = ticket(co, age=3)
    co.queue.update(operation["id"], status="completed")
    monkeypatch.setattr(co, "free_bytes", lambda: 0)
    with co.manager.active_task(operation["task_id"]):
        assert not co.make_room(1)
        assert co.manager.get_task_dir(operation["task_id"]).exists()


def test_memory_reservations_limit_starts_not_queue_length(tmp_path, monkeypatch):
    co = coordinator(tmp_path, monkeypatch)
    for _ in range(8):
        ticket(co)
    monkeypatch.setattr(co, "free_bytes", lambda: 100 * GIB)
    monkeypatch.setattr("gmxbuilder.web.resource_coordinator.available_memory", lambda: 20 * GIB)
    asyncio.run(co.tick())
    assert len(co.workers.started) == 1
    assert co.workers.started[0][1] == 8
    assert co.queue.counts() == {"queued": 7, "running": 1}
    assert co.pause_reason == "Waiting for sufficient memory."
    for operation_id in list(co._leases):
        co.release(operation_id)


def test_no_waiting_work_does_not_poll_worker_memory(tmp_path, monkeypatch):
    co = coordinator(tmp_path, monkeypatch)
    operation = ticket(co)
    unit = "gmxbuilder-op-" + operation["id"] + ".service"
    co.queue.update(operation["id"], status="running", unit=unit)
    co.workers.states[unit] = "active"

    async def unexpected_read(unit):
        raise AssertionError("No memory admission is needed without queued work")

    monkeypatch.setattr(co.workers, "memory_current", unexpected_read)
    asyncio.run(co.tick())
    assert co.queue.get(operation["id"])["status"] == "running"


def test_expiry_stops_process_before_removing_directory(tmp_path, monkeypatch):
    co = coordinator(tmp_path, monkeypatch)
    operation = ticket(co, age=25, expires=time.time() - 1)
    unit = "gmxbuilder-op-" + operation["id"] + ".service"
    co.queue.update(operation["id"], status="running", unit=unit)
    co.workers.states[unit] = "active"
    deleted = []
    original = co.manager.delete_task

    def delete(task_id, *, expired_only=False):
        assert unit in co.workers.stopped
        assert expired_only
        deleted.append(task_id)
        return original(task_id, expired_only=expired_only)

    monkeypatch.setattr(co.manager, "delete_task", delete)
    asyncio.run(co.tick())
    assert not deleted
    co.manager.remove_expired(co.manager.expiry_candidates({}))
    assert deleted == [operation["task_id"]]
    assert not co.manager.get_task_dir(operation["task_id"]).exists()


def test_expired_queue_is_never_started(tmp_path, monkeypatch):
    co = coordinator(tmp_path, monkeypatch)
    operation = ticket(co, age=25, expires=time.time() - 1)
    asyncio.run(co.tick())
    assert co.workers.started == []
    assert co.queue.get(operation["id"])["status"] == "cancelled"


def test_expensive_entry_points_share_admission():
    from gmxbuilder.web.server import app

    for path in (
        "/api/upload-pdb",
        "/api/protonate",
        "/api/step/abc/input",
        "/api/forcefield-compatibility/abc",
        "/api/ligand-chemistry/abc",
        "/api/build",
        "/api/cgenff-upload/abc",
        "/api/preview-pdb",
    ):
        assert managed_route("POST", path, app.routes)
    assert managed_route("GET", "/api/step/abc/input/viewer.pdb", app.routes)
    assert not managed_route("POST", "/api/custom-lipid", app.routes)
    assert not managed_route("GET", "/api/operations/abc", app.routes)


def test_unchanged_grants_do_not_repeat_systemd_writes(tmp_path, monkeypatch):
    from gmxbuilder.web.resource_policy import ResourcePolicy
    from gmxbuilder.web.resource_workers import SystemdWorkers

    monkeypatch.setenv("GMXBUILDER_CPU_CORES", "8")
    workers = SystemdWorkers(tmp_path, ResourcePolicy.from_environment())
    calls = []

    async def command(*args):
        calls.append(args)
        return 0, "active", ""

    monkeypatch.setattr(workers, "command", command)
    first = {"unit": "gmxbuilder-op-" + "a" * 32 + ".service", "threads": 8}
    second = {"unit": "gmxbuilder-op-" + "b" * 32 + ".service", "threads": 4}
    asyncio.run(workers.rebalance([first]))
    asyncio.run(workers.rebalance([first]))
    assert len(calls) == 1
    asyncio.run(workers.rebalance([first, second]))
    assert len(calls) == 3
    assert calls[1][-2:] == (first["unit"], "CPUQuota=400%")


def test_malformed_managed_forms_release_admission_without_tasks(tmp_path, monkeypatch):
    from fastapi import FastAPI, Request
    from fastapi.testclient import TestClient

    co = coordinator(tmp_path, monkeypatch)
    app = FastAPI()

    @app.post("/api/upload-pdb")
    async def upload(request: Request):
        return await co.enqueue_request(request)

    ingress_before = co._ingress._value
    spools = []
    from starlette import formparsers

    original = formparsers.SpooledTemporaryFile

    def tracked_spool(*args, **kwargs):
        spool = original(*args, **kwargs)
        spools.append(spool)
        return spool

    monkeypatch.setattr(formparsers, "SpooledTemporaryFile", tracked_spool)
    bodies = [
        b'--b\\r\\nContent-Disposition: form-data; name="file"\\r\\n',
        b'--b\nContent-Disposition: form-data; name="file"\n',
        b'--b\r\nContent-Disposition: form-data; name="file"; filename="x.pdb"\r\n'
        b"\r\nATOM incomplete",
        b'--b\r\nContent-Disposition: form-data; name="file"; filename="x.pdb"\r\n'
        b"\r\nATOM\r\n--b\r\nInvalid Header@\r\n",
    ]
    with TestClient(app, raise_server_exceptions=False) as client:
        for body in bodies:
            result = client.post(
                "/api/upload-pdb",
                content=body,
                headers={"content-type": "multipart/form-data; boundary=b"},
            )
            assert result.status_code == 400, result.text
            assert "Malformed multipart" in result.json()["error"]
            assert co._ingress._value == ingress_before
            assert co._upload_clients == {}
            assert co.queue.counts() == {}
            assert not list(co.manager.root.glob("*/state.json"))
    assert spools and all(spool.closed for spool in spools)


def test_managed_admission_checks_task_before_storage_and_worker(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from gmxbuilder.web import server

    co = coordinator(tmp_path, monkeypatch)
    monkeypatch.setattr(server, "task_manager", co.manager)
    monkeypatch.setattr(server, "_resources", co)
    waiting = ticket(co)
    calls = []

    def full(_required, *, protected=()):
        calls.append(protected)
        return False

    monkeypatch.setattr(co, "make_room", full)
    client = TestClient(server.app)
    missing = "b" * 32
    assert client.get("/api/task/bad/resume").status_code == 400
    assert client.get(f"/api/task/{missing}/resume").status_code == 410
    assert client.get("/api/task/bad/extra/resume").status_code == 404
    assert client.post("/api/preview-pdb", json={}).status_code == 400
    assert client.post("/api/tasks", json={"task_type": "unknown"}).status_code == 400
    assert client.post(f"/api/step/{waiting['task_id']}/unknown", json={}).status_code == 400
    assert calls == []
    assert co.queue.counts() == {"queued": 1}
    assert len(list(co.manager.root.glob("*/state.json"))) == 1

    def verify_lease(required, *, protected=()):
        assert protected == (waiting["task_id"],)
        assert not co.manager.delete_task(waiting["task_id"])
        return True

    monkeypatch.setattr(co, "make_room", verify_lease)
    assert client.get(f"/api/task/{waiting['task_id']}/resume").status_code == 202
    assert co.queue.counts() == {"queued": 2}
    assert co._wake.is_set()
    url = f"/api/task/{waiting['task_id']}/resume"
    compact = client.get(url, headers={"Accept": "application/vnd.gmxbuilder.resume+json"})
    assert compact.status_code == 202 and co.queue.counts() == {"queued": 3}
    duplicate = client.get(url, headers={"Accept": "application/vnd.gmxbuilder.resume+json"})
    assert compact.json()["operation_id"] == duplicate.json()["operation_id"]


def test_managed_taskless_upload_and_model_calculation_still_receive_tickets(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from gmxbuilder.web import server

    co = coordinator(tmp_path, monkeypatch)
    monkeypatch.setattr(server, "task_manager", co.manager)
    monkeypatch.setattr(server, "_resources", co)
    monkeypatch.setattr(co, "free_bytes", lambda: 20 * GIB)
    client = TestClient(server.app)
    upload = client.post("/api/upload-pdb", files={"file": ("sample.pdb", b"END\n")})
    model = client.post("/api/protonate", json={"residues": ["ASP"], "pH": 7.0})
    assert upload.status_code == model.status_code == 202
    assert upload.json()["task_id"] != model.json()["task_id"]
    assert co.queue.counts() == {"queued": 2}
    monkeypatch.setattr(co, "free_bytes", lambda: 0)
    assert not co.make_room(1)
    assert all(co.manager.get_state(reply.json()["task_id"]) for reply in (upload, model))


def test_only_published_viewer_waits_for_actual_unit_exit(tmp_path, monkeypatch):
    import json

    co = coordinator(tmp_path, monkeypatch)
    monkeypatch.setattr(co, "free_bytes", lambda: 100 * GIB)
    monkeypatch.setattr("gmxbuilder.web.resource_coordinator.available_memory", lambda: 128 * GIB)
    op = ticket(co)
    directory = co.job_directory(op)
    task = op["task_id"]

    async def check():
        await co.tick()
        descriptor = directory / "request.json"
        (directory / "response.json").write_text("{}")
        for method, path in [
            ("POST", f"/api/step/{task}/ions"),
            ("GET", f"/api/step/{task}/input/viewer.json"),
        ]:
            descriptor.write_text(json.dumps({"method": method, "path": path}))
            await asyncio.wait_for(co.finish_viewer_handoff(task, "ions"), 0.5)
            assert not co._wake.is_set() and co.queue.task_active(task)
        descriptor.write_text(
            json.dumps({"method": "GET", "path": f"/api/step/{task}/ions/viewer.json"})
        )
        waiting = asyncio.create_task(co.finish_viewer_handoff(task, "ions"))
        await asyncio.wait_for(co._wake.wait(), 0.5)
        assert not waiting.done() and co.queue.task_active(task)
        co.workers.states[co.queue.get(op["id"])["unit"]] = "inactive"
        (directory / "worker.done").touch()
        await co.tick()
        await asyncio.wait_for(waiting, 0.5)
        assert not co.queue.task_active(task)

    asyncio.run(check())


def test_admission_uses_full_quota_bound_then_exact_disk_accounting(tmp_path, monkeypatch):
    co = coordinator(tmp_path, monkeypatch)
    op = ticket(co)
    co.queue.update(op["id"], status="running")
    root = co.manager.get_task_dir(op["task_id"])
    (root / "payload.bin").write_bytes(b"x" * 4100)
    # Every entry including the task root costs one block, plus regular-file data.
    import math

    used = 4096 + sum(
        4096 * (1 + (math.ceil(p.stat().st_size / 4096) if p.is_file() else 0))
        for p in root.rglob("*")
    )
    limit = co.policy.task_storage_bytes
    overhead = 65536 + 1024 * 1024
    free = overhead + limit
    calls = []
    original = co.reserved_bytes

    def scanned(active):
        calls.append(len(active))
        return original(active)

    monkeypatch.setattr(co, "reserved_bytes", scanned)
    monkeypatch.setattr(co, "free_bytes", lambda: free)
    assert co.make_room(65536)
    assert calls == []
    free -= used
    assert co.make_room(65536)
    free -= 1
    assert not co.make_room(65536)
    assert calls == [1, 1]
    assert (root / "payload.bin").is_file()


def test_quota_batches_require_one_accounting_revision(tmp_path, monkeypatch):
    import json

    from gmxbuilder.web.resource_policy import USAGE_BATCH, USAGE_XATTR

    co = coordinator(tmp_path, monkeypatch)
    ops = [{"task_id": f"{i:032x}"} for i in range(USAGE_BATCH + 1)]
    serials = iter([1, 1, 2, 3])

    def sample(root, key):
        ids = key.removeprefix(USAGE_XATTR).split(".")
        assert root == co.root and len(key) <= 255
        return json.dumps([next(serials), 10000, [4096] * len(ids)]).encode()

    monkeypatch.setattr("os.getxattr", sample)
    assert co._quota_snapshot(ops) == (10000, len(ops) * (co.policy.task_storage_bytes - 4096))
    assert co._quota_snapshot(ops) is None


def test_status_wait_wakes_on_release_without_holding_admission_lock(tmp_path, monkeypatch):
    co = coordinator(tmp_path, monkeypatch)

    async def check():
        op = "a" * 32
        assert not await co.wait_for_worker(op)
        co._completion[op] = asyncio.Event()
        waiting = asyncio.create_task(co.wait_for_worker(op))
        await asyncio.sleep(0)
        assert not waiting.done() and not co._lock.locked()
        co.release(op)
        assert await asyncio.wait_for(waiting, 0.5)

    asyncio.run(check())


def test_maintenance_wait_does_not_hold_admission_lock(tmp_path, monkeypatch):
    import threading

    co = coordinator(tmp_path, monkeypatch)
    entered, release = threading.Event(), threading.Event()

    def scan(_):
        entered.set()
        release.wait(3)
        return []

    monkeypatch.setattr(co.manager, "expiry_candidates", scan)

    async def run():
        task = asyncio.create_task(co._maintain())
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            async with asyncio.timeout(0.5), co._lock:
                assert not task.done()
        finally:
            co._maintenance_stop.set()
            release.set()
            await task

    asyncio.run(run())


def test_expiry_candidates_recheck_state_and_cross_process_lease(tmp_path, monkeypatch):
    co = coordinator(tmp_path, monkeypatch)
    m = co.manager
    item = m.create_task()
    tid = item["task_id"]
    cache = {}
    assert m.expiry_candidates(cache) == []
    expired = {**item, "created_at": (datetime.now(timezone.utc) - timedelta(days=3)).isoformat()}
    m._write_state(m.root / tid, expired)
    assert m.expiry_candidates(cache) == [tid]
    m._write_state(m.root / tid, item)
    assert m.remove_expired([tid]) == []
    m._write_state(m.root / tid, expired)
    other = TaskManager(m.root)
    with other.active_task(tid):
        assert m.remove_expired(m.expiry_candidates(cache)) == []
    assert m.remove_expired(m.expiry_candidates(cache)) == [tid]
    assert m.expiry_candidates(cache) == [] and not cache


def test_background_expiry_waits_for_initial_task_state(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    manager = TaskManager(tmp_path)
    writing, resume = Event(), Event()
    original = manager._write_state

    def pause(directory, state):
        writing.set()
        assert resume.wait(5)
        original(directory, state)

    monkeypatch.setattr(manager, "_write_state", pause)
    with ThreadPoolExecutor(2) as pool:
        create = pool.submit(manager.create_task)
        assert writing.wait(5)
        due = manager.expiry_candidates({})
        assert len(due) == 1
        sweep = pool.submit(manager.remove_expired, due)
        resume.set()
        state = create.result(5)
        assert sweep.result(5) == []
    assert manager.get_state(state["task_id"]) == state


def test_burst_grants_use_final_concurrency_and_recover_failed_start(tmp_path, monkeypatch):
    co = coordinator(tmp_path, monkeypatch)
    ops = [ticket(co) for _ in range(4)]
    monkeypatch.setattr(co, "free_bytes", lambda: 100 * GIB)
    monkeypatch.setattr("gmxbuilder.web.resource_coordinator.available_memory", lambda: 100 * GIB)
    original = co.workers.launch

    async def launch(operation, threads):
        if operation["id"] == ops[1]["id"]:
            raise RuntimeError("isolated launch failure")
        return await original(operation, threads)

    monkeypatch.setattr(co.workers, "launch", launch)
    asyncio.run(co.tick())
    assert [n for _, n in co.workers.started] == [2, 2, 2]
    assert co.workers.grants == [4, 3]
    assert co.queue.get(ops[1]["id"])["status"] == "failed"
    assert len(co._leases) == 3
    for key in list(co._leases):
        co.release(key)


def test_dispatch_reserves_remaining_charge_before_evicting(tmp_path, monkeypatch):
    co = coordinator(tmp_path, monkeypatch)
    candidate, idle = ticket(co), ticket(co)
    co.queue.update(idle["id"], status="completed")
    free = co.policy.task_storage_bytes // 2
    monkeypatch.setattr(co, "free_bytes", lambda: free)

    def snapshot(projects):
        assert [op["task_id"] for op in projects] == [candidate["task_id"]]
        return free, free - 1024**2

    monkeypatch.setattr(co, "_quota_snapshot", snapshot)
    assert co.make_room(0, reserving=[candidate])
    assert co.manager.get_state(idle["task_id"])


def test_runnable_position_skips_dependent_steps(tmp_path):
    from gmxbuilder.web.resource_queue import ResourceQueue

    q = ResourceQueue(tmp_path / "queue.sqlite3")
    first = q.enqueue("A", "1", "build", 1000, now=1)
    blocked = q.enqueue("A", "2", "step:ions", 1000, now=2)
    other = q.enqueue("B", "3", "viewer.json", 1000, now=3)
    assert q.ready(2) == [first, other]
    q.update(first["id"], status="running", started=4)
    assert q.snapshot(blocked["id"], now=5, slots=12)["wait_reason"] == "dependency"
    status = q.snapshot(other["id"], now=5, slots=12)
    assert (status["queue_position"], status["estimated_wait_seconds"]) == (1, 0)
    assert status["wait_reason"] == "dispatch"
    assert (
        q.snapshot(other["id"], now=5, slots=12, pause_reason="memory")["wait_reason"]
        == "resources"
    )
