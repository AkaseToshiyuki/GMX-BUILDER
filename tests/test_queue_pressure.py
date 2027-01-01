"""Queue persistence, estimates, and first-incomplete-step resume."""

from __future__ import annotations

import asyncio
import json
import time

import numpy as np
import pytest
from starlette.requests import Request

from gmxbuilder.core.structure import Structure
from gmxbuilder.core.system import System
from gmxbuilder.web import server
from gmxbuilder.web.task_manager import TaskManager
from gmxbuilder.web.task_types import get_task_type_detail


def _empty_system() -> System:
    return System(
        structure=Structure(
            coordinates=np.empty((0, 3)),
            box_vectors=np.eye(3),
        )
    )


def _json_request(payload: dict) -> Request:
    body = json.dumps(payload).encode()
    sent = False

    async def receive():
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/build",
            "headers": [(b"content-type", b"application/json")],
        },
        receive,
    )


class _NoSlotSemaphore:
    def acquire(self, blocking=False):
        assert blocking is False
        return False


def test_build_request_is_private_and_restart_loadable(tmp_path):
    manager = TaskManager(tmp_path / "tasks")
    task = manager.create_task("restart")
    request = {"task_id": task["task_id"], "modules": {"simparams": {}}}

    path = manager.save_build_request(task["task_id"], request)

    assert manager.load_build_request(task["task_id"]) == request
    assert path.stat().st_mode & 0o077 == 0


def test_queue_status_has_task_id_and_start_estimate(tmp_path, monkeypatch):
    manager = TaskManager(tmp_path / "tasks")
    monkeypatch.setattr(server, "task_manager", manager)
    task_id = manager.create_task()["task_id"]
    monkeypatch.setattr(server, "_MAX_CONCURRENT_BUILDS", 1)
    monkeypatch.setattr(server, "_build_queue", [(task_id, {})])
    monkeypatch.setattr(server, "_queue_enqueued_at", {task_id: time.time()})
    monkeypatch.setattr(server, "_building_tasks", {"b" * 32})
    monkeypatch.setattr(server, "_build_started_at", {"b" * 32: time.time() - 5.0})
    server._build_duration_history.clear()
    server._build_duration_history.append((20.0, 4))

    status = asyncio.run(server.api_build_queue_status(task_id))

    assert status["status"] == "queued"
    assert status["task_id"] == task_id
    assert status["queue_position"] == 1
    assert status["estimated_wait_seconds"] >= 1
    assert status["estimated_start_at"].endswith("+00:00")


def test_queue_estimate_accounts_for_positions_beyond_currently_free_slots(monkeypatch):
    now = time.time()
    monkeypatch.setattr(server, "_MAX_CONCURRENT_BUILDS", 4)
    monkeypatch.setattr(server, "_building_tasks", {"active"})
    monkeypatch.setattr(server, "_build_started_at", {"active": now})
    server._build_duration_history.clear()
    server._build_duration_history.append((20.0, 4))

    assert server._queue_estimate(3)["estimated_wait_seconds"] == 0
    assert server._queue_estimate(4)["estimated_wait_seconds"] >= 19


def test_resume_selects_first_incomplete_visible_step(tmp_path, monkeypatch):
    manager = TaskManager(tmp_path / "tasks")
    task = manager.create_task("pure")
    task_id = task["task_id"]
    detail = get_task_type_detail("pure-membrane")
    manager.update_state(
        task_id,
        {
            "task_type": detail,
            "task_type_id": "pure-membrane",
            "current_step": "forcefield",
        },
    )
    _empty_system().save_checkpoint(manager.get_task_dir(task_id) / "steps" / "forcefield")
    monkeypatch.setattr(server, "task_manager", manager)
    server._step_runners.pop(task_id, None)

    resumed = asyncio.run(server.api_task_resume(task_id))

    assert resumed["resume_step"] == "membrane"
    assert resumed["resume_step_number"] == 2
    assert resumed["resume_url"] == "/PureBilayerSystem/Step2"
    assert task_id not in resumed["resume_url"]


@pytest.mark.parametrize("replicas", [False, True])
def test_queue_admission_persists_request_and_returns_restorable_task_id(
    tmp_path, monkeypatch, replicas
):
    manager = TaskManager(tmp_path / "tasks")
    task = manager.create_task("pure")
    task_id = task["task_id"]
    detail = get_task_type_detail("pure-membrane")
    manager.update_state(
        task_id,
        {
            "task_type": detail,
            "task_type_id": "pure-membrane",
        },
    )
    step = "ions" if replicas else "membrane"
    _empty_system().save_checkpoint(manager.get_task_dir(task_id) / "steps" / step)
    monkeypatch.setattr(server, "task_manager", manager)
    monkeypatch.setattr(server, "_build_semaphore", _NoSlotSemaphore())
    monkeypatch.setattr(server, "_build_queue", [])
    monkeypatch.setattr(server, "_queue_enqueued_at", {})
    monkeypatch.setattr(server, "_tasks", {})
    monkeypatch.setattr(server, "_building_tasks", set())
    monkeypatch.setattr(server, "_MAX_QUEUED_BUILDS", 2)
    server._step_runners.pop(task_id, None)
    payload = {
        "task_id": task_id,
        "task_type": "pure-membrane",
        "system_name": "queued",
        "modules": {
            "solvation": {"enabled": replicas},
            "simparams": {},
            "export": {"write_mdp": replicas},
        },
    }

    if replicas:
        payload["modules"]["export"]["replica_count"] = 101
        assert asyncio.run(server.api_build(_json_request(payload))).status_code == 400
        payload["modules"]["export"]["replica_count"] = 2
    unconfirmed = asyncio.run(server.api_build(_json_request(payload)))
    assert unconfirmed.status_code == 409
    assert manager.load_build_request(task_id) is None
    _confirm_membrane(manager, task_id, step)
    response = asyncio.run(server.api_build(_json_request(payload)))
    result = json.loads(response.body)

    assert response.status_code == 200
    assert result["status"] == "queued"
    assert result["task_id"] == task_id
    assert result["queue_position"] == 1
    assert result["estimated_start_at"].endswith("+00:00")
    saved_request = manager.load_build_request(task_id)
    assert saved_request["task_id"] == task_id
    assert saved_request["task_type"] == "pure-membrane"
    assert saved_request["system_name"] == "queued"
    assert saved_request["source_step"] == step
    assert saved_request["modules"]["simparams"]["schema_version"] == 2
    assert set(saved_request["modules"]["simparams"]) == {
        "schema_version",
        "minimization",
        "eq_stages",
        "prod_iters",
    }
    assert saved_request["modules"]["execution"]["cpu_threads"] >= 1
    if replicas:
        assert saved_request["modules"]["export"]["replica_count"] == 2
        payload["modules"]["export"]["replica_count"] = 3
        asyncio.run(server.api_build(_json_request(payload)))
        assert manager.get_state(task_id)["replica_count"] == 2
        assert manager.load_build_request(task_id)["modules"]["export"]["replica_count"] == 2
    assert manager.get_state(task_id)["build_status"]["status"] == "queued"


def test_full_queue_does_not_persist_an_unaccepted_build(tmp_path, monkeypatch):
    manager = TaskManager(tmp_path / "tasks")
    task = manager.create_task("pure")
    task_id = task["task_id"]
    detail = get_task_type_detail("pure-membrane")
    manager.update_state(
        task_id,
        {
            "task_type": detail,
            "task_type_id": "pure-membrane",
        },
    )
    _empty_system().save_checkpoint(manager.get_task_dir(task_id) / "steps" / "membrane")
    monkeypatch.setattr(server, "task_manager", manager)
    monkeypatch.setattr(server, "_build_semaphore", _NoSlotSemaphore())
    monkeypatch.setattr(server, "_build_queue", [])
    monkeypatch.setattr(server, "_tasks", {})
    monkeypatch.setattr(server, "_building_tasks", set())
    monkeypatch.setattr(server, "_MAX_QUEUED_BUILDS", 0)
    server._step_runners.pop(task_id, None)
    payload = {
        "task_id": task_id,
        "task_type": "pure-membrane",
        "modules": {
            "solvation": {"enabled": False},
            "simparams": {},
            "export": {"write_mdp": False},
        },
    }

    _confirm_membrane(manager, task_id)
    response = asyncio.run(server.api_build(_json_request(payload)))

    assert response.status_code == 503
    assert manager.load_build_request(task_id) is None


def _confirm_membrane(manager, task_id, step="membrane"):
    from gmxbuilder.web.server_parts.viewer_data import checkpoint_revision

    directory = manager.get_task_dir(task_id) / "steps" / step
    response = asyncio.run(
        server.api_confirm_final_review(
            task_id,
            _json_request({"source_step": step, "revision": checkpoint_revision(directory)}),
        )
    )
    assert response["confirmed"] is True


def test_expired_task_stops_serving_in_memory_results_before_cleanup(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone

    from fastapi.testclient import TestClient

    from gmxbuilder.web import task_manager

    created = datetime(2026, 1, 1, tzinfo=timezone.utc)
    deadline = created + timedelta(hours=24)

    class Clock(datetime):
        now_utc = deadline - timedelta(microseconds=1)

        @classmethod
        def now(cls, tz=None):
            return cls.now_utc.astimezone(tz)

    monkeypatch.setenv("GMXBUILDER_TASK_TTL_HOURS", "24")
    monkeypatch.setattr(task_manager, "datetime", Clock)
    manager = TaskManager(tmp_path / "tasks")
    task = manager.create_task()
    task_id = task["task_id"]
    task["created_at"] = created.isoformat()
    manager._write_state(manager.get_task_dir(task_id), task)
    monkeypatch.setattr(server, "task_manager", manager)
    monkeypatch.setattr(
        server, "_tasks", {task_id: {"status": "completed", "progress": 100, "result": {}}}
    )
    monkeypatch.setattr(server, "_build_logs", {task_id: ["test result"]})
    client = TestClient(server.app)
    paths = (
        f"/api/status/{task_id}",
        f"/api/build/{task_id}/log",
        f"/api/build/{task_id}/queue-status",
    )
    for path in paths:
        response = client.get(path)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
    Clock.now_utc = deadline
    for path in paths:
        response = client.get(path)
        assert response.status_code == 404
        assert response.headers["cache-control"] == "no-store"
    assert manager.get_task_dir(task_id).is_dir()


def test_managed_build_uses_admitted_thread_budget(monkeypatch):
    from gmxbuilder.runtime.hardware import task_thread_scope

    monkeypatch.setenv("GMXBUILDER_CPU_CORES", "48")
    monkeypatch.setenv("GMXBUILDER_TASK_THREADS", "4")
    monkeypatch.setenv("GMXBUILDER_RESOURCE_WORKER", "1")
    assert server._build_thread_grant(1) == 4
    with task_thread_scope(3):
        assert server._build_thread_grant(1) == 3
    monkeypatch.delenv("GMXBUILDER_RESOURCE_WORKER")
    assert server._build_thread_grant(1) == 48


def test_build_progress_crosses_worker_boundary_without_reusing_a_previous_run(
    tmp_path, monkeypatch
):
    manager = TaskManager(tmp_path / "tasks")
    monkeypatch.setattr(server, "task_manager", manager)
    task_id = manager.create_task()["task_id"]
    monkeypatch.setattr(server, "_tasks", {task_id: {"status": "running"}})
    server._persist_build_status(task_id, "running", started_at="first", waited_seconds=4)
    phase = "GROMACS preflight — 3/9 passed"
    server._build_progress_sink(task_id, "first")(0.5, phase)
    for local in (True, False):
        if not local:
            server._tasks.clear()
        status = asyncio.run(server.api_build_queue_status(task_id))
        assert status["phase"] == phase and status["progress"] == 57
    assert status["waited_seconds"] == 4
    server._persist_build_status(task_id, "running", started_at="next")
    assert "phase" not in asyncio.run(server.api_build_queue_status(task_id))
    (manager.get_task_dir(task_id) / ".build-progress.json").write_text("{")
    assert asyncio.run(server.api_build_queue_status(task_id))["status"] == "running"
    server._persist_build_status(task_id, "completed")
    assert asyncio.run(server.api_build_queue_status(task_id))["status"] == "completed"
