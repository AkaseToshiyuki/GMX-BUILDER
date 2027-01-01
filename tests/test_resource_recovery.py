"""Recovery with a real SQLite queue, isolated tasks and a simulated process manager."""

import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from gmxbuilder.web import resource_coordinator, server
from gmxbuilder.web.resource_policy import GIB
from gmxbuilder.web.resource_workers import SystemdWorkers
from tests.test_resource_coordinator import coordinator, ticket


@pytest.fixture
def managed(tmp_path, monkeypatch):
    co = coordinator(tmp_path, monkeypatch)
    monkeypatch.setattr(co, "free_bytes", lambda: 100 * GIB)
    monkeypatch.setattr(resource_coordinator, "available_memory", lambda: 128 * GIB)
    monkeypatch.setattr(server, "task_manager", co.manager)
    monkeypatch.setattr(server, "_resources", co)
    yield co
    for key in list(co._leases):
        co.release(key)


def enqueue(co, tid, key, kind):
    op = co.queue.enqueue(tid, key, kind, co.manager.deadline(tid))
    co.job_directory(op).mkdir(parents=True)
    return op


@pytest.mark.parametrize("transition", ["deactivating", "bus failure", "populated", "reloading"])
@pytest.mark.parametrize("terminal", ["inactive", "failed", "collected"])
def test_keep_slot_and_lease_until_unit_exit(managed, monkeypatch, transition, terminal):
    co = managed
    old = ticket(co)
    new = enqueue(co, old["task_id"], "second", "step:input")
    asyncio.run(co.tick())
    workers = SystemdWorkers(co.root, co.policy)
    observed = transition

    async def command(*args):
        if observed == "bus failure":
            return 1, "", "Cannot contact the user bus"
        if observed == "collected":
            return 4, "LoadState=not-found\nActiveState=inactive\n", ""
        state = "failed" if observed == "populated" else observed
        group = "/synthetic" if observed == "populated" else ""
        return (
            0,
            (
                f"LoadState=loaded\nActiveState={state}\nMainPID=0\nControlPID=0\n"
                f"ControlGroup={group}\n"
            ),
            "",
        )

    workers.command = command
    monkeypatch.setattr(co.workers, "state", workers.state)
    if transition == "populated":
        original = Path.read_text

        def read(path, *args, **kwargs):
            if path.name == "cgroup.events":
                return "populated 1\n"
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", read)
    asyncio.run(co.tick())
    assert old["id"] in co._leases and co.queue.get(old["id"])["status"] == "running"
    assert co.queue.get(new["id"])["status"] == "queued"
    observed = terminal
    asyncio.run(co.tick())
    assert old["id"] not in co._leases and co.queue.get(old["id"])["status"] == "failed"
    assert co.queue.get(new["id"])["status"] == "running"
    assert [key for key, _ in co.workers.started] == [old["id"], new["id"]]


def test_unconfirmed_stop_blocks_dispatch_after_shutdown(managed, monkeypatch):
    co = managed
    old = ticket(co)
    following = enqueue(co, old["task_id"], "second", "step:input")
    asyncio.run(co.tick())

    async def delayed(unit):
        co.workers.states[unit] = "deactivating"

    with monkeypatch.context() as patch:
        patch.setattr(co.workers, "stop", delayed)
        asyncio.run(co.close())
        asyncio.run(co.tick())
        assert old["id"] in co._leases
        assert co.queue.get(following["id"])["status"] == "queued"
    asyncio.run(co.tick())
    assert co.queue.get(old["id"])["status"] == "failed"
    assert co.queue.get(following["id"])["status"] == "running"


@pytest.mark.parametrize("reason", ["storage", "slots"])
def test_expiry_sweeps_all_waiters_regardless_of_dispatch(managed, monkeypatch, reason):
    co = managed
    if reason == "slots":
        for _ in range(co.policy.slots):
            ticket(co)
    head = ticket(co, age=2)
    expired = ticket(co, age=25)
    stale = expired["task_id"]
    co.queue.enqueue(stale, "second", "build", time.time() + 3600)
    folder = co.manager.get_task_dir(stale)
    if reason == "storage":
        monkeypatch.setattr(co, "free_bytes", lambda: 0 if folder.exists() else 100 * GIB)

    async def once():
        co._maintenance_stop.set()

    monkeypatch.setattr(co._maintenance_stop, "wait", once)
    asyncio.run(co.tick())
    assert co.queue.get(head["id"])["status"] == "queued"
    asyncio.run(co._maintain())
    assert not folder.exists() and stale not in co.queue.pending_task_ids()
    assert co._wake.is_set()
    assert co.manager.get_state(head["task_id"])
    asyncio.run(co.tick())
    assert co.queue.get(head["id"])["status"] == ("running" if reason == "storage" else "queued")


def test_expiry_cancellation_cannot_overwrite_a_concurrent_start(managed):
    co = managed
    op = ticket(co)
    asyncio.run(co.tick())
    co.queue.reconcile_deadlines({op["task_id"]: (None, time.time() - 1)}, time.time())
    co._cancel_unavailable(op)
    assert co.queue.task_active(op["task_id"])
    duplicate = enqueue(co, op["task_id"], "other", "step:ions")
    co._cancel_unavailable(duplicate)
    asyncio.run(co._start_worker(duplicate, 1))
    assert len(co.workers.started) == 1
    assert co.queue.get(duplicate["id"])["status"] == "cancelled"


@pytest.mark.parametrize("hours", [1, 24, 48])
def test_current_ttl_applies_to_stored_and_new_tickets(managed, monkeypatch, hours):
    co = managed
    monkeypatch.setenv("GMXBUILDER_TASK_TTL_HOURS", "24")
    old = ticket(co, age=2)
    monkeypatch.setenv("GMXBUILDER_TASK_TTL_HOURS", str(hours))
    new = enqueue(co, co.manager.create_task()["task_id"], "new", "step:input")
    asyncio.run(co.tick())
    assert co.queue.get(new["id"])["expires"] == pytest.approx(
        co.manager.deadline(new["task_id"]), abs=0.001
    )
    if hours == 1:
        assert co.queue.get(old["id"])["status"] == "cancelled"
        return
    current = co.manager.deadline(old["task_id"])
    assert co.queue.get(old["id"])["expires"] == current
    if hours == 48:
        later = old["expires"] + 1
        monkeypatch.setattr(resource_coordinator, "time", SimpleNamespace(time=lambda: later))
        asyncio.run(co.tick())
        assert co.queue.task_active(old["task_id"])
        assert co.manager.get_task_dir(old["task_id"]).is_dir()


def test_ticket_expiry_and_unreadable_state_cannot_delete_files(managed):
    co = managed
    op = ticket(co)
    asyncio.run(co.tick())
    folder = co.manager.get_task_dir(op["task_id"])
    (folder / "state.json").write_text("incomplete")
    co.queue.update(op["id"], expires=time.time() - 1)
    asyncio.run(co.tick())
    assert co.manager.remove_expired(co.manager.expiry_candidates({})) == []
    assert folder.is_dir()


def persist(monkeypatch, tid, op_id, status, **details):
    with monkeypatch.context() as patch:
        patch.setenv("GMXBUILDER_RESOURCE_WORKER", "1")
        patch.setenv("GMXBUILDER_OPERATION_ID", op_id)
        server._persist_build_status(tid, status, **details)


def assert_visible(tid, expected):
    observed = asyncio.run(server.api_build_queue_status(tid))
    resume = asyncio.run(server.api_task_resume(tid))
    legacy = asyncio.run(server.api_status(tid))
    log = asyncio.run(server.api_build_log(tid))
    assert observed["status"] == resume["build_status"]["status"] == expected
    assert legacy.status_code == 200 and json.loads(legacy.body)["status"] == expected
    assert log["done"] == (expected in {"completed", "failed"})
    assert "/private/" not in str(log)
    return log


@pytest.mark.parametrize(
    "stage",
    ["before", "started", "completed", "retry", "quota", "before quota", "early completion"],
)
@pytest.mark.parametrize("exit_path", ["crash", "shutdown", "restart"])
def test_build_recovery_binds_the_exact_attempt(managed, monkeypatch, stage, exit_path):
    co = managed
    tid = co.manager.create_task()["task_id"]
    op = enqueue(co, tid, "first", "build")
    asyncio.run(co.tick())
    directory = co.job_directory(op)
    if stage not in {"before", "before quota", "early completion"}:
        persist(
            monkeypatch, tid, op["id"], "running", started_at=datetime.now(timezone.utc).isoformat()
        )
        assert_visible(tid, "running")
        (directory / "response.json").write_text(json.dumps({"status": 200, "headers": []}))
        (directory / "response.body").write_text(json.dumps({"status": "started", "task_id": tid}))
    if stage in {"completed", "early completion"}:
        persist(monkeypatch, tid, op["id"], "completed", result={"log": ["Done /home/private/f"]})
    elif stage == "retry":
        persist(monkeypatch, tid, "f" * 32, "running")
    elif stage in {"quota", "before quota"}:

        def full(*args):
            raise OSError("Task quota reached")

        monkeypatch.setattr(co.manager, "_write_state", full)

    if exit_path == "restart":

        async def restart():
            await co.start()
            await co.close()

        asyncio.run(restart())
    elif exit_path == "shutdown":
        asyncio.run(co.close())
    else:
        co.workers.states.clear()
        asyncio.run(co.tick())
    reply = co.operation_response(op["id"], result=True)
    expected = "completed" if stage in {"completed", "early completion"} else "failed"
    assert co.queue.get(op["id"])["status"] == expected
    if expected != "completed":
        assert reply.status_code == 422 and json.loads(reply.body)["status"] == "failed"
    else:
        assert reply.status_code == 200 and json.loads(reply.body)["status"] == "completed"
        assert json.loads(co.operation_response(op["id"]).body)["response_ready"]
    if stage == "retry":
        assert co.manager.get_state(tid)["build_status"]["operation_id"] == "f" * 32
        expected = "running"
    log = assert_visible(tid, expected)
    if expected != "running":
        assert log["lines"]
