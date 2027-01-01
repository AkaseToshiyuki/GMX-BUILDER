"""Delivery and control-plane responsiveness; no molecular computation."""

import threading
import time

import pytest
from fastapi.testclient import TestClient

from gmxbuilder import VERSION
from gmxbuilder.web import server


def test_versioned_static_assets_cache_and_compress_without_caching_private_api():
    with TestClient(server.app) as client:
        asset = client.get(f"/static/app.js?v={VERSION}", headers={"Accept-Encoding": "gzip"})
        assert asset.status_code == 200
        assert asset.headers["content-encoding"] == "gzip"
        assert "immutable" in asset.headers["cache-control"]
        assert "private" in asset.headers["cache-control"]
        assert "accept-encoding" in asset.headers["vary"].lower()
        plain = client.get("/static/app.js", headers={"Accept-Encoding": "identity"})
        assert plain.content == asset.content
        assert plain.headers["cache-control"] == "private, no-cache"
        invalid_version = client.get("/static/app.js?v=old")
        assert invalid_version.headers["cache-control"] == "private, no-cache"
        conditional = client.get(
            f"/static/app.js?v={VERSION}", headers={"If-None-Match": asset.headers["etag"]}
        )
        assert conditional.status_code == 304
        assert "immutable" in conditional.headers["cache-control"]
        home = client.get("/", headers={"Accept-Encoding": "gzip"})
        assert home.headers["content-encoding"] == "gzip"
        assert home.content == client.get("/", headers={"Accept-Encoding": "identity"}).content
        private = client.get("/api/task/" + "a" * 32)
        assert "immutable" not in private.headers.get("cache-control", "")
        assert "content-encoding" not in private.headers


@pytest.mark.parametrize("worker_count", [1, 2])
def test_api_control_read_does_not_wait_for_blocked_previews(monkeypatch, worker_count):
    monkeypatch.setattr(server, "_MAX_CONCURRENT_BUILDS", worker_count)
    release = threading.Event()
    entered = [threading.Event() for _ in range(worker_count)]

    def blocked(event):
        event.set()
        release.wait(5)

    with TestClient(server.app) as client:
        futures = [server._submit_interactive(blocked, event) for event in entered]
        try:
            assert all(event.wait(1) for event in entered)
            start = time.monotonic()
            response = client.get("/api/task-types")
            assert response.status_code == 200
            assert time.monotonic() - start < 1.0
            assert not any(future.done() for future in futures)
        finally:
            release.set()
            for future in futures:
                future.result(2)


def test_admin_task_list_bounds_state_reads_and_keeps_cached_summaries_current(
    tmp_path, monkeypatch
):
    from datetime import datetime, timedelta, timezone

    from gmxbuilder.web.task_manager import TaskManager

    manager = TaskManager(tmp_path / "tasks")
    monkeypatch.setattr(server, "task_manager", manager)
    monkeypatch.setenv("GMXBUILDER_ADMIN_TOKEN", "for-this-test")
    auth = {"X-Admin-Token": "for-this-test"}
    ids = sorted(manager.create_task("original.pdb")["task_id"] for _ in range(4))
    old = manager.get_state(ids[0])
    old["created_at"] = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    calls = []
    get_state = manager.get_state

    def counted(task_id):
        calls.append(task_id)
        return get_state(task_id)

    with TestClient(server.app) as client:
        manager._write_state(manager.get_task_dir(ids[0]), old)
        monkeypatch.setattr(manager, "get_state", counted)
        assert client.get("/api/tasks?limit=2").status_code == 403
        first = client.get("/api/tasks?limit=2", headers=auth)
        assert first.headers["x-next-offset"] == "2"
        assert [row["task_id"] for row in first.json()] == ids[1:2]
        assert set(first.json()[0]) == {
            "task_id",
            "created_at",
            "expires_at",
            "filename",
            "current_step",
        }
        assert calls == ids[:2]
        calls.clear()
        full = client.get("/api/tasks", headers=auth)
        assert [row["task_id"] for row in full.json()] == ids[1:]
        assert calls == ids[2:]
        second = client.get("/api/tasks?offset=2&limit=2", headers=auth)
        assert "x-next-offset" not in second.headers
        assert [row["task_id"] for row in second.json()] == ids[2:]
        manager.update_state(ids[2], {"current_step": "solvation"})
        calls.clear()
        changed = client.get("/api/tasks?offset=2&limit=2", headers=auth).json()
        assert changed[0]["current_step"] == "solvation"
        assert calls == [ids[2]]
        monkeypatch.setenv("GMXBUILDER_TASK_TTL_HOURS", "0.000000001")
        assert client.get("/api/tasks", headers=auth).json() == []


def test_admin_scan_does_not_block_liveness(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    entered = threading.Event()
    release = threading.Event()

    def blocked(offset, limit):
        entered.set()
        if not release.wait(5):
            raise TimeoutError("the event loop did not serve the liveness request")
        return [], None

    monkeypatch.setenv("GMXBUILDER_ADMIN_TOKEN", "for-this-test")
    monkeypatch.setattr(server.task_manager, "list_summaries", blocked)
    with TestClient(server.app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(client.get, "/api/tasks", headers={"X-Admin-Token": "for-this-test"})
        try:
            assert entered.wait(2)
            assert client.get("/health/live").status_code == 200
            assert not pending.done()
        finally:
            release.set()
        assert pending.result(timeout=2).json() == []


def test_control_deadline_includes_queue_time_and_retains_running_slots(monkeypatch):
    release = threading.Event()
    entered = [threading.Event() for _ in range(2)]
    admission = server.BoundedAdmission(3)
    monkeypatch.setattr(server, "_control_admission", admission)
    monkeypatch.setattr(server, "_CONTROL_TIMEOUT", 0.15)

    def stall(event):
        event.set()
        release.wait(5)

    with TestClient(server.app) as client:
        futures = [client.portal.start_task_soon(server._run_control, stall, e) for e in entered]
        try:
            assert all(event.wait(2) for event in entered)
            response = client.get("/api/task-types")
            assert response.status_code == 503
            assert response.headers["Retry-After"] == "1"
            for future in futures:
                with pytest.raises(server.WorkQueueFull):
                    future.result(2)
            assert client.get("/health/live").status_code == 200
            # The queued read was cancelled. Both executing calls are still charged.
            assert admission.try_acquire()
            assert not admission.try_acquire()
            admission.release()
        finally:
            release.set()
    for _ in range(3):
        assert admission.try_acquire()
