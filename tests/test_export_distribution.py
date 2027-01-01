"""Public package boundaries, including archived builds from older releases."""

from __future__ import annotations

import asyncio
import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from gmxbuilder.modules.export.delivery import write_portable_archive
from gmxbuilder.modules.export.naming import (
    read_validated_archive,
    record_authoritative_archive,
    record_validated_archive,
)
from gmxbuilder.pipeline.provenance import (
    EXTERNAL_LIGAND_NOTE,
    build_manifest,
    readable_summary,
    record_step,
)
from gmxbuilder.web import server
from gmxbuilder.web.task_manager import TaskManager
from tests.test_finalization_security import _checkpoint_system


def test_ligand_provenance_is_portable_for_new_and_retained_checkpoints(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    system = _checkpoint_system()
    paths = {name: source / name for name in ("LIG.mol2", "LIG.str", "ligand.mol2")}
    for name, path in paths.items():
        path.write_text(name)
    config = {
        "_task_dir": str(tmp_path),
        "ligand_ff": "cgenff",
        "cgenff_parameters": {
            "LIG": {"mol2_path": str(paths["LIG.mol2"]), "str_path": str(paths["LIG.str"])}
        },
    }
    metrics = {
        "forcefield_resolution": {
            "ligand_parameters": {
                "LIG": {
                    "itp_path": str(source / "prepared.itp"),
                    "atomtypes_path": str(source / "types.itp"),
                }
            }
        }
    }
    record_step(system, "forcefield", config, metrics, 1)
    manifest = build_manifest(system, system_name="sample", seed=1, files=[])
    inputs = manifest["provenance"]["external_ligand_inputs"]
    assert inputs["./ligand-inputs/LIG/LIG.str"] == {
        "filename": "LIG.str",
        "bundled": False,
        "sha256": hashlib.sha256(b"LIG.str").hexdigest(),
    }
    assert "topology/LIG_atomtypes.itp" in json.dumps(manifest)
    assert str(tmp_path) not in json.dumps(manifest)
    assert EXTERNAL_LIGAND_NOTE in readable_summary(system)
    # A pre-upgrade checkpoint still contains server-side paths.
    step = system.metadata["provenance"]["steps"][0]
    step["config"] = {"charmm_compat_mol2": {"LIG": str(paths["ligand.mol2"])}}
    step["metrics"] = metrics
    manifest = build_manifest(system, system_name="sample", seed=1, files=[])
    assert str(tmp_path) not in json.dumps(manifest)
    assert "./ligand-inputs/LIG/ligand.mol2" in readable_summary(system)
    assert str(tmp_path) not in readable_summary(system)


def test_retained_archive_converts_docs_preserving_members_and_modes(tmp_path):
    token = "a" * 32
    host = "/private/tasks/" + token
    config = {
        "cgenff_parameters": {
            "LIG": {"str_path": host + "/LIG.str", "mol2_path": host + "/LIG.mol2"}
        }
    }
    outputs = {"ligand_parameters": {"LIG": {"itp_path": host + "/private.itp"}}}
    readme = "        cgenff_parameters = " + json.dumps(config["cgenff_parameters"]) + "\n"
    manifest = {
        "modules": {"forcefield": config},
        "provenance": {
            "steps": [{"inputs": config, "outputs": outputs}],
            "files": [{"path": "README.txt", "bytes": len(readme)}],
            "total_bytes": len(readme),
        },
    }
    old = tmp_path / "old.zip"
    run = zipfile.ZipInfo("run_md.sh")
    run.external_attr = 0o100755 << 16
    with zipfile.ZipFile(old, "w") as bundle:
        bundle.writestr("README.txt", readme)
        bundle.writestr("manifest.json", json.dumps(manifest))
        bundle.writestr(run, b"#!/bin/sh\n")
        bundle.writestr("topology/LIG.itp", b"test-topology")
    original = old.read_bytes()
    safe = tmp_path / "public.zip"
    assert write_portable_archive(old, safe, task_id=token)
    assert old.read_bytes() == original
    with zipfile.ZipFile(safe) as bundle:
        assert all(token.encode() not in bundle.read(name) for name in bundle.namelist())
        assert bundle.read("topology/LIG.itp") == b"test-topology"
        assert bundle.getinfo("run_md.sh").external_attr == run.external_attr
        proven = json.loads(bundle.read("manifest.json"))["provenance"]
        assert (
            proven["files"][0]["bytes"] == proven["total_bytes"] == len(bundle.read("README.txt"))
        )
        assert proven["external_ligand_inputs"]["./ligand-inputs/LIG/LIG.mol2"]["bundled"] is False
    assert not write_portable_archive(safe, tmp_path / "again.zip", task_id=token)
    assert not (tmp_path / "again.zip").exists()


@pytest.mark.parametrize("where", ["name", "bytes"])
def test_unresolved_private_reference_prevents_publication(tmp_path, where):
    token = "b" * 32
    source = tmp_path / "result.zip"
    with zipfile.ZipFile(source, "w") as bundle:
        if where == "name":
            bundle.writestr("note-" + token, b"hello")
        else:
            bundle.writestr("study.txt", b" " * (1024**2 - 3) + token.encode())
    record_authoritative_archive(source)
    with pytest.raises(ValueError, match="private task reference"):
        record_validated_archive(source, task_id=token)
    assert read_validated_archive(tmp_path) is None
    with pytest.raises(ValueError, match="private task reference"):
        write_portable_archive(source, tmp_path / "safe.zip", task_id=token)
    assert not (tmp_path / "safe.zip").exists()


@pytest.mark.parametrize(
    "route", [server.api_download, server.api_task_download, server.api_step_export_download]
)
def test_every_alias_requires_a_valid_package_and_gives_it_a_public_name(
    tmp_path, monkeypatch, route
):
    manager = TaskManager(tmp_path / "tasks")
    task_id = manager.create_task()["task_id"]
    monkeypatch.setattr(server, "task_manager", manager)
    directory = manager.get_task_dir(task_id) / "steps/export"
    directory.mkdir(parents=True)
    archive = directory / "example.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("README.txt", "example")
    record_authoritative_archive(archive)
    for status in ("queued", "running", "failed"):
        manager.update_state(task_id, {"build_status": {"status": status}})
        assert asyncio.run(route(task_id)).status_code == 404
    manager.update_state(task_id, {"build_status": {"status": "completed"}})
    legacy = asyncio.run(route(task_id))
    assert legacy.status_code == 200
    assert Path(legacy.path) == archive
    record_validated_archive(archive, task_id=task_id)
    result = asyncio.run(route(task_id))
    assert result.headers["content-disposition"] == 'attachment; filename="gmxbuilder-system.zip"'
    assert result.path == archive
    archive.write_bytes(b"interrupted")
    assert asyncio.run(route(task_id)).status_code == 404


def test_interrupted_publication_preserves_old_package_and_inflight_download(tmp_path, monkeypatch):
    from gmxbuilder.core import checkpoint_status
    from gmxbuilder.modules.export.naming import capture_export_revision, publish_export_directory
    from gmxbuilder.pipeline.step_executor import StepRunner

    manager = TaskManager(tmp_path / "tasks")
    task_id = manager.create_task()["task_id"]
    task = manager.get_task_dir(task_id)
    (task / "steps").mkdir()
    monkeypatch.setattr(server, "task_manager", manager)
    manager.update_state(task_id, {"build_status": {"status": "completed"}})

    def candidate(label):
        directory = task / label
        directory.mkdir()
        bundle = directory / "system.zip"
        with zipfile.ZipFile(bundle, "w") as out:
            out.writestr("README.txt", label)
        record_authoritative_archive(bundle)
        record_validated_archive(bundle, task_id=task_id)
        return directory

    first = (
        publish_export_directory(
            candidate("first"), task, expected_revision=capture_export_revision(task)
        )
        / "system.zip"
    )
    original = first.read_bytes()
    response = asyncio.run(server.api_task_download(task_id))
    with monkeypatch.context() as patch:

        def interrupted(*args):
            raise OSError("simulated interrupted pointer publication")

        patch.setattr(checkpoint_status, "atomic_json", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            publish_export_directory(
                candidate("second"), task, expected_revision=capture_export_revision(task)
            )
    assert server._authoritative_task_zip(task_id) == first
    from gmxbuilder.modules.export.naming import GENERATION_ROOT, staged_export_directory

    stale = task / GENERATION_ROOT / ".staging-abandoned"
    stale.mkdir()
    with staged_export_directory(task) as staging:
        assert not stale.exists()
        assert [p for p in (task / GENERATION_ROOT).iterdir() if len(p.name) == 32] == [
            first.parent
        ]
        candidate("third").rename(staging)
        latest = (
            publish_export_directory(staging, task, expected_revision=capture_export_revision(task))
            / "system.zip"
        )
    assert not first.exists() and server._authoritative_task_zip(task_id) == latest
    # The outstanding range must still come from the original archive.
    messages = []

    async def send(message):
        messages.append(message)

    async def receive():
        return {"type": "http.disconnect"}

    asyncio.run(
        response(
            {"type": "http", "method": "GET", "headers": [(b"range", b"bytes=10-39")]},
            receive,
            send,
        )
    )
    assert messages[0]["status"] == 206
    assert b"".join(item.get("body", b"") for item in messages) == original[10:40]

    # A legacy ZIP left on disk must never be rediscovered after invalidation.
    (manager.get_output_dir(task_id) / "obsolete.zip").write_bytes(original)
    runner = StepRunner(task, "pure-membrane")
    runner.invalidate_downstream("ions")
    assert server._authoritative_task_zip(task_id) is None


def test_markerless_legacy_export_with_two_candidates_needs_review(tmp_path, monkeypatch):
    manager = TaskManager(tmp_path / "tasks")
    task_id = manager.create_task()["task_id"]
    monkeypatch.setattr(server, "task_manager", manager)
    manager.update_state(task_id, {"build_status": {"status": "completed"}})
    output = manager.get_output_dir(task_id)
    for name in ("one.zip", "two.zip"):
        with zipfile.ZipFile(output / name, "w") as bundle:
            bundle.writestr("README.txt", name)
    assert asyncio.run(server.api_task_download(task_id)).status_code == 404
