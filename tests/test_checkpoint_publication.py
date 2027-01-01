"""Publication, final review and task admission under controlled interruptions."""

import asyncio
import json
import os
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from starlette.datastructures import UploadFile

from gmxbuilder.core.checkpoint_status import PENDING, read_status, refresh_status
from gmxbuilder.core.system import System
from gmxbuilder.io.input_document import read_input
from gmxbuilder.pipeline.step_executor import StepRunner, _checkpoint_change_lock
from gmxbuilder.web import server
from gmxbuilder.web.server_parts import viewer_data
from gmxbuilder.web.task_manager import TaskManager
from gmxbuilder.web.task_types import get_task_type_detail
from tests.test_web_final_review import request, sample_system


def structure(x):
    obj = sample_system()
    obj.coordinates[0, 0] = x
    obj.metadata.update(
        source=str(x),
        cg_scientific_check={"passed": True},
        resolution="coarse-grained",
        system_confirmed=False,
    )
    return obj


@pytest.fixture
def task(tmp_path, monkeypatch):
    manager = TaskManager(tmp_path / "tasks")
    monkeypatch.setattr(server, "task_manager", manager)
    monkeypatch.setattr(server, "_resources", None)
    tid = manager.create_task()["task_id"]
    manager.update_state(tid, {"task_type": get_task_type_detail("martini3-bilayer")})
    return manager, tid, manager.get_task_dir(tid)


@pytest.mark.parametrize("name", ["system.npz", "system.json", "index.ndx", "status.json"])
@pytest.mark.parametrize("after", [False, True])
def test_interrupted_commit_never_mixes_checkpoints(tmp_path, monkeypatch, name, after):
    runner = StepRunner(tmp_path, "pure-membrane")
    directory = runner.step_dir("ions")

    def save(x):
        def write_index(obj, path):
            path.write_text(obj.metadata["source"])

        structure(x).save_checkpoint(directory, write_index=write_index)

    save(0.2)
    original = os.replace

    def fail(src, dst):
        if Path(dst) == directory / name:
            if after:
                original(src, dst)
            raise OSError("interrupted")
        original(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail)
        with pytest.raises(OSError, match="interrupted"):
            save(1.7)
    refresh_status(directory)
    assert read_status(directory) is None
    assert not runner.has_checkpoint("ions")
    with pytest.raises(ValueError, match="Check again"):
        System.load_checkpoint(directory)
    save(1.7)
    assert runner.has_checkpoint("ions")
    obj = System.load_checkpoint(directory)
    assert obj.coordinates[0, 0] == 1.7
    assert obj.metadata["source"] == (directory / "index.ndx").read_text() == "1.7"


@pytest.mark.parametrize("name", ["system.npz", "system.json", "status.json"])
def test_interrupted_staging_retains_previous_generation(tmp_path, monkeypatch, name):
    import builtins

    directory = tmp_path / "cg_system"
    structure(0.2).save_checkpoint(directory)
    original = builtins.open

    def interrupt(path, mode="r", *args, **kwargs):
        if "w" in mode and isinstance(path, Path) and path.name == name:
            raise OSError("interrupted")
        return original(path, mode, *args, **kwargs)

    def fail(*args, **kwargs):
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        if name == "system.npz":
            patch.setattr(np, "savez_compressed", fail)
        elif name == "system.json":
            patch.setattr(builtins, "open", interrupt)
        else:
            patch.setattr("gmxbuilder.core.checkpoint_status.atomic_json", fail)
        with pytest.raises(OSError, match="interrupted"):
            structure(1.7).save_checkpoint(directory)
    assert read_status(directory) and not (directory / PENDING).exists()
    restored = System.load_checkpoint(directory)
    assert restored.metadata["source"] == "0.2" and restored.coordinates[0, 0] == 0.2


def test_generation_id_rejects_substituted_arrays(tmp_path):
    directory = tmp_path / "cg_system"
    structure(0.2).save_checkpoint(directory)
    structure(1.7).save_checkpoint(tmp_path / "other")
    (tmp_path / "other" / "system.npz").replace(directory / "system.npz")
    with pytest.raises(ValueError, match="Check again"):
        System.load_checkpoint(directory)
    with pytest.raises(ValueError, match="Check again"):
        refresh_status(directory)
    assert read_status(directory) is None


@pytest.mark.parametrize("first", ["writer", "confirmation"])
def test_final_review_and_check_share_one_file_lock(task, monkeypatch, first):
    manager, tid, folder = task
    directory = folder / "steps/cg_system"
    structure(0.2).save_checkpoint(directory)
    shown = viewer_data.checkpoint_revision(directory)
    entered, proceed, writer_entered = Event(), Event(), Event()
    original = viewer_data.checkpoint_revision

    def paused_revision(directory):
        revision = original(directory)
        entered.set()
        assert proceed.wait(5)
        return revision

    def write():
        with _checkpoint_change_lock(folder):
            writer_entered.set()
            if first == "writer":
                assert proceed.wait(5)
            structure(1.7).save_checkpoint(directory)
            manager.update_state(tid, {"final_review": None})

    async def verify():
        monkeypatch.setattr(viewer_data, "checkpoint_revision", paused_revision)
        if first == "writer":
            writing = asyncio.create_task(asyncio.to_thread(write))
            assert await asyncio.to_thread(writer_entered.wait, 5)
        confirming = asyncio.create_task(
            server.api_confirm_final_review(
                tid, request({"source_step": "cg_system", "revision": shown})
            )
        )
        try:
            if first == "writer":
                for _ in range(100):
                    if server._step_admission.active(tid):
                        break
                    await asyncio.sleep(0.001)
                assert server._step_admission.active(tid)
                assert not await asyncio.to_thread(entered.wait, 0.1)
            else:
                assert await asyncio.to_thread(entered.wait, 5)
                writing = asyncio.create_task(asyncio.to_thread(write))
                assert not await asyncio.to_thread(writer_entered.wait, 0.1)
        finally:
            proceed.set()
        result = await confirming
        await writing
        if first == "writer":
            assert result.status_code == 409
        else:
            assert result["rendered_revision"] == shown

    asyncio.run(verify())
    saved = System.load_checkpoint(directory)
    assert saved.coordinates[0, 0] == 1.7 and not saved.metadata["system_confirmed"]
    assert manager.get_state(tid)["final_review"] is None
    with pytest.raises(ValueError, match="unconfirmed"):
        viewer_data.require_final_review(manager.get_state(tid), directory, shown)


def upload(tid, name, x):
    data = (
        f"ATOM      1  N   ALA A   1    {x:8.3f}   0.000   0.000  1.00 20.00           N\n"
        f"ATOM      2  CA  ALA A   1    {x + 1.45:8.3f}   0.000   0.000  1.00 20.00           C\n"
        "END\n"
    )
    return asyncio.run(
        server.api_upload_pdb(
            SimpleNamespace(headers={}),
            UploadFile(BytesIO(data.encode()), filename=name),
            "martini3-bilayer",
            tid,
        )
    )


@pytest.mark.parametrize("name", ["old.pdb", "new.pdb"])
def test_martini_reupload_rolls_back_or_revokes_all_prior_work(task, monkeypatch, name):
    manager, tid, root = task
    assert upload(tid, "old.pdb", 0)["task_id"] == tid
    assert server._filter_task_structure(tid, {"include_chains": ["A"]})["status"] == "ok"
    stage = root / "steps/cg_system"
    structure(0.2).save_checkpoint(stage)
    old = viewer_data.checkpoint_revision(stage)
    record = {"confirmed": True, "source_step": "cg_system", "revision": old}
    manager.update_state(
        tid, {"final_review": record, "step_input_config": {"include_protein": False}}
    )
    (root / ".export-versions").mkdir(exist_ok=True)
    marker = root / ".export-versions/.published-export.json"
    marker.write_text(json.dumps({"generation": "a" * 32}))
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}

    def fail(*args):
        raise OSError("quota reached during publication")

    with monkeypatch.context() as patch:
        patch.setattr(manager, "_write_state", fail)
        assert upload(tid, name, 8).status_code == 400
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
    viewer_data.require_final_review(manager.get_state(tid), stage, old)
    assert upload(tid, name, 8)["task_id"] == tid
    state = manager.get_state(tid)
    assert not state["final_review"] and "input_selection" not in state
    assert "step_input_config" not in state
    assert not marker.exists() and not stage.exists()
    assert read_input(server._resolve_input_pdb(tid)).coordinates[0, 0] == 0.8
    assert asyncio.run(server.api_task_resume(tid))["steps_completed"] == []


@pytest.mark.parametrize("cancel_at", ["queued", "running", "commit"])
def test_check_cancellation_commits_only_started_work(task, monkeypatch, cancel_at):
    manager, tid, folder = task
    manager.update_state(
        tid,
        {
            "task_type": get_task_type_detail("pure-membrane"),
            "step_membrane_config": {"label": "old"},
            "final_review": {"confirmed": True},
        },
    )
    runner = server._get_step_runner(tid, "pure-membrane")
    entered, proceed = Event(), Event()
    update = manager.update_state

    def barrier():
        entered.set()
        assert proceed.wait(5)

    def commit(task_id, updates):
        if cancel_at == "commit":
            barrier()
        return update(task_id, updates)

    def run(step, config, **kwargs):
        if cancel_at == "running":
            barrier()
        obj = structure(1.7)
        obj.metadata["label"] = config["label"]
        obj.save_checkpoint(runner.step_dir(step))
        return {"status": "ok", "step": step}

    monkeypatch.setattr(server, "_trusted_membrane_config", lambda tid, config: config)
    monkeypatch.setattr(runner, "run_step", run)
    monkeypatch.setattr(manager, "update_state", commit)

    async def check(pool):
        if cancel_at == "queued":
            pool.submit(barrier)
        future = asyncio.create_task(
            server.api_run_step(tid, "membrane", request({"config": {"label": "new"}}))
        )
        await asyncio.sleep(0)
        assert await asyncio.to_thread(entered.wait, 5)
        assert server._step_admission.active(tid)
        future.cancel()
        try:
            with pytest.raises(asyncio.CancelledError):
                await future
            if cancel_at != "queued":
                assert server._step_admission.active(tid)
            else:
                await asyncio.sleep(0)
        finally:
            proceed.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        monkeypatch.setattr(server, "_get_step_executor", lambda: pool)
        asyncio.run(check(pool))
    assert not server._step_admission.active(tid)
    state = asyncio.run(server.api_task_resume(tid))
    if cancel_at == "queued":
        assert not runner.has_checkpoint("membrane")
        assert state["step_membrane_config"]["label"] == "old" and state["final_review"]
    else:
        loaded = System.load_checkpoint(folder / "steps/membrane")
        assert loaded.metadata["label"] == state["step_membrane_config"]["label"] == "new"
        assert state["final_review"] is None and "membrane" in state["steps_completed"]
